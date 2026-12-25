"""Subtitle ingestion and NLP analysis for user-supplied dialogue."""

from __future__ import annotations

import html
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

_TAGS = re.compile(r"<[^>]*>|\{[^}]*\}")
_TIMESTAMP = re.compile(r"^\s*\d{1,2}:\d{2}:\d{2}[,.]\d+\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d+")


def _clean(text: str) -> str:
    text = re.sub(r"\\[Nn]", " ", text).replace(r"\h", " ")
    return " ".join(html.unescape(_TAGS.sub("", text)).split())


def parse_subtitles(path: str) -> list[str]:
    """Return dialogue in file order from an SRT, ASS, or plain-text file."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in {".srt", ".ass", ".txt"}:
        raise ValueError(f"Unsupported subtitle format {suffix!r}; use .srt, .ass, or .txt")
    try:
        text = source.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Could not read subtitles from {source}: {exc}") from exc

    if suffix == ".txt":
        return [cleaned for line in text.splitlines() if (cleaned := _clean(line))]
    if suffix == ".srt":
        result: list[str] = []
        cue: list[str] = []
        in_cue = False
        for line in text.splitlines() + [""]:
            if _TIMESTAMP.match(line):
                if cue:
                    result.append(_clean(" ".join(cue)))
                cue, in_cue = [], True
            elif not line.strip():
                if cue:
                    result.append(_clean(" ".join(cue)))
                cue, in_cue = [], False
            elif in_cue:
                cue.append(line)
        return [line for line in result if line]

    result = []
    in_events = False
    fields: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            in_events = stripped.lower() == "[events]"
            continue
        if not in_events or ":" not in line:
            continue
        kind, value = line.split(":", 1)
        if kind.strip().lower() == "format":
            fields = [field.strip().lower() for field in value.split(",")]
        elif kind.strip().lower() == "dialogue":
            if "text" not in fields:
                raise ValueError(f"ASS dialogue in {source} has no Events Format with a Text field")
            # ASS convention places Text last, allowing commas within dialogue.
            index = fields.index("text")
            if index != len(fields) - 1:
                raise ValueError("ASS Events Format must place Text last")
            parts = value.split(",", len(fields) - 1)
            if len(parts) != len(fields):
                raise ValueError(f"Malformed ASS dialogue in {source}: {line}")
            if cleaned := _clean(parts[index]):
                result.append(cleaned)
    return result


@lru_cache(maxsize=1)
def _classifier():
    try:
        from transformers import pipeline
        return pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
    except Exception as exc:
        raise RuntimeError(f"Could not load the zero-shot classification model: {exc}") from exc


def themes(lines: list[str], labels: list[str]) -> list[tuple[str, float]]:
    """Rank labels by mean multi-label zero-shot score across dialogue chunks."""
    labels = [label.strip() for label in labels if label.strip()]
    if not labels:
        raise ValueError("At least one non-empty theme label is required")
    if len(set(labels)) != len(labels):
        raise ValueError("Theme labels must be unique")
    chunks: list[str] = []
    current = ""
    for line in lines:
        line = line.strip()
        while line:
            remaining = 1500 - len(current) - (1 if current else 0)
            if remaining <= 0:
                chunks.append(current)
                current = ""
                continue
            part, line = line[:remaining], line[remaining:]
            current = f"{current} {part}" if current else part
    if current:
        chunks.append(current)
    if not chunks:
        return []
    totals = dict.fromkeys(labels, 0.0)
    try:
        classifier = _classifier()
        for start in range(0, len(chunks), 8):
            batch = chunks[start:start + 8]
            outputs = classifier(batch, candidate_labels=labels, multi_label=True, truncation=True, batch_size=8)
            if isinstance(outputs, dict):
                outputs = [outputs]
            for output in outputs:
                for label, score in zip(output["labels"], output["scores"]):
                    totals[label] += float(score)
    except Exception as exc:
        raise RuntimeError(f"Theme classification failed: {exc}") from exc
    return sorted(((label, score / len(chunks)) for label, score in totals.items()), key=lambda item: (-item[1], item[0]))


@lru_cache(maxsize=1)
def _ner():
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except Exception as exc:
        raise RuntimeError("Could not load spaCy en_core_web_sm; install the model before analyzing characters") from exc


def character_network(lines: list[str], window: int = 5) -> tuple[list[tuple[str, int]], list[tuple[str, str, int]]]:
    """Count PERSON mentions and co-occurrences within a sentence-distance window.

    Each pair of distinct sentences at distance less than ``window`` contributes
    once per character pair, as does each individual sentence. A character's
    node count is its number of entity mentions, not its number of sentences.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    if not any(line.strip() for line in lines):
        return [], []
    try:
        import networkx as nx
        nlp = _ner()
        graph = nx.Graph()
        previous: list[set[str]] = []
        for doc in nlp.pipe((line for line in lines if line.strip()), batch_size=32):
            for sentence in doc.sents:
                mentions = Counter(ent.text.strip() for ent in sentence.ents if ent.label_ == "PERSON" and ent.text.strip())
                names = set(mentions)
                for name, count in mentions.items():
                    if name not in graph:
                        graph.add_node(name, count=0)
                    graph.nodes[name]["count"] += count
                pairs = set()
                ordered = sorted(names)
                for i, left in enumerate(ordered):
                    for right in ordered[i + 1:]:
                        pairs.add((left, right))
                for left, right in pairs:
                    if graph.has_edge(left, right):
                        graph[left][right]["weight"] += 1
                    else:
                        graph.add_edge(left, right, weight=1)
                for earlier in previous:
                    pairs = {tuple(sorted((left, right))) for left in earlier for right in names if left != right}
                    for left, right in pairs:
                        if graph.has_edge(left, right):
                            graph[left][right]["weight"] += 1
                        else:
                            graph.add_edge(left, right, weight=1)
                previous.append(names)
                if len(previous) >= window:
                    previous.pop(0)
        nodes = sorted(((name, data["count"]) for name, data in graph.nodes(data=True)), key=lambda item: (-item[1], item[0]))
        edges = sorted(((min(a, b), max(a, b), data["weight"]) for a, b, data in graph.edges(data=True)), key=lambda item: (-item[2], item[0], item[1]))
        return nodes, edges
    except Exception as exc:
        raise RuntimeError(f"Character network analysis failed: {exc}") from exc


def character_network_episodes(episodes: list[list[str]], window: int = 5) -> tuple[list[tuple[str, int]], list[tuple[str, str, int]]]:
    """Combine mention and edge counts without co-occurrences across episodes."""
    nodes: Counter[str] = Counter()
    edges: Counter[tuple[str, str]] = Counter()
    for lines in episodes:
        episode_nodes, episode_edges = character_network(lines, window)
        nodes.update(dict(episode_nodes))
        edges.update({(left, right): count for left, right, count in episode_edges})
    return (
        sorted(nodes.items(), key=lambda item: (-item[1], item[0])),
        sorted(((left, right, count) for (left, right), count in edges.items()),
               key=lambda item: (-item[2], item[0], item[1])),
    )
