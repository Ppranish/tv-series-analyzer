"""Local Gradio interface for analysis of user-supplied series text."""
from html import escape
from itertools import chain
from pathlib import Path
import re

import gradio as gr
import matplotlib.pyplot as plt
from pyvis.network import Network

from analysis import character_network_episodes, parse_subtitles, themes
from chatbot import respond
from train import predict


def get_episodes(upload, text):
    if upload:
        episodes = [parse_subtitles(path) for path in upload]
    else:
        episodes = [[line.strip() for line in text.splitlines() if line.strip()]]
    if not any(episodes):
        raise gr.Error("Upload subtitle files or paste dialogue first.")
    return episodes


def analyze_themes(upload, text, labels):
    try:
        scores = themes(list(chain.from_iterable(get_episodes(upload, text))), [label.strip() for label in labels.split(",") if label.strip()])
        fig, ax = plt.subplots(figsize=(7, max(2.5, len(scores) * 0.45)))
        ax.barh([name for name, _ in scores], [score for _, score in scores])
        ax.invert_yaxis()
        ax.set_xlabel("Mean score")
        ax.set_xlim(0, 1)
        fig.tight_layout()
        plt.close(fig)
        return [[name, round(score, 4)] for name, score in scores], fig
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


def analyze_network(upload, text, window):
    try:
        nodes, edges = character_network_episodes(get_episodes(upload, text), int(window))
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    if nodes:
        graph = Network(height="600px", width="100%", cdn_resources="in_line")
        for name, count in nodes:
            graph.add_node(name, label=name, value=count, title=f"{escape(name)}: {count} mentions")
        for left, right, count in edges:
            graph.add_edge(left, right, value=count, title=f"{count} co-occurrences")
        document = graph.generate_html()
        # PyVis embeds vis-network inline but its template also adds optional
        # Bootstrap CDN assets, which are unnecessary for this visualization.
        document = re.sub(r'<link\b[^>]*\bhref=["\']https?://[^>]*>', '', document, flags=re.IGNORECASE)
        document = re.sub(r'<script\b[^>]*\bsrc=["\']https?://[^>]*>\s*</script\s*>', '', document, flags=re.IGNORECASE)
        visualization = f'<iframe title="Interactive character network" sandbox="allow-scripts" style="width:100%;height:620px;border:0" srcdoc="{escape(document, quote=True)}"></iframe>'
    else:
        visualization = "<p>No person names detected.</p>"
    return visualization, [[a, b, count] for a, b, count in edges], [[name, count] for name, count in nodes]


def classify(text, model_path):
    if not text.strip() or not model_path.strip():
        raise gr.Error("Enter text and the path to a trained model.")
    if not Path(model_path).is_dir():
        raise gr.Error("The trained model directory does not exist.")
    try:
        return [[label, round(score, 4)] for label, score in predict(text, model_path)]
    except (ValueError, OSError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


def chat(message, history, character, context, model_path):
    try:
        answer = respond(message, history, character, context, model_path)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    return "", history + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]


with gr.Blocks(title="TV Series Analyzer") as app:
    gr.Markdown("# TV Series Analyzer\nExplore themes, character relationships and dialogue with local NLP models. Use only material you are authorized to process.")
    with gr.Tab("Themes & characters"):
        with gr.Row():
            upload = gr.File(label="Subtitle files (.srt, .ass, .txt)", file_types=[".srt", ".ass", ".txt"], file_count="multiple", type="filepath")
            text = gr.Textbox(label="Or paste dialogue", lines=8, placeholder="Paste your own dialogue or subtitle text here")
        gr.Markdown("If both are supplied, uploaded files take precedence. Each file is treated as a separate episode for character co-occurrences. Models download on first use.")
        with gr.Row():
            with gr.Column():
                labels = gr.Textbox(label="Themes, comma-separated", value="friendship, betrayal, conflict, hope, sacrifice")
                theme_button = gr.Button("Analyze themes", variant="primary")
                theme_table = gr.Dataframe(headers=["Theme", "Mean score"], datatype=["str", "number"], interactive=False)
                theme_plot = gr.Plot(label="Theme scores")
            with gr.Column():
                window = gr.Slider(1, 20, value=5, step=1, label="Co-occurrence window (sentences)")
                network_button = gr.Button("Build character network")
                network_plot = gr.HTML(label="Character network")
                nodes_table = gr.Dataframe(headers=["Character", "Mentions"], datatype=["str", "number"], interactive=False)
                edges_table = gr.Dataframe(headers=["Character A", "Character B", "Co-occurrences"], datatype=["str", "str", "number"], interactive=False)
        theme_button.click(analyze_themes, [upload, text, labels], [theme_table, theme_plot])
        network_button.click(analyze_network, [upload, text, window], [network_plot, edges_table, nodes_table])
    with gr.Tab("Custom classifier"):
        gr.Markdown("Train a classifier locally with `python train.py --data dataset.csv --output model-dir`, then enter its path below.")
        model_path = gr.Textbox(label="Local model directory")
        sample = gr.Textbox(label="Text to classify", lines=4)
        classify_button = gr.Button("Classify", variant="primary")
        predictions = gr.Dataframe(headers=["Label", "Probability"], datatype=["str", "number"], interactive=False)
        classify_button.click(classify, [sample, model_path], predictions)
    with gr.Tab("Character chat"):
        gr.Markdown("Roleplay powered by a local language model. Responses are generated and may be inaccurate.")
        character = gr.Textbox(label="Character name")
        context = gr.Textbox(label="Background context", lines=5, placeholder="Describe the character using material you are authorized to use.")
        chat_model_path = gr.Textbox(label="Local or Hugging Face model path", value="HuggingFaceTB/SmolLM2-360M-Instruct")
        history = gr.Chatbot(label="Conversation", type="messages", height=350)
        message = gr.Textbox(label="Message")
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear conversation")
        send.click(chat, [message, history, character, context, chat_model_path], [message, history])
        message.submit(chat, [message, history, character, context, chat_model_path], [message, history])
        clear.click(lambda: [], outputs=history)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", inbrowser=True)
