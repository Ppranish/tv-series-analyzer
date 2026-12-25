"""Local Gradio interface for analysis of user-supplied series text."""
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import networkx as nx

from analysis import character_network, parse_subtitles, themes
from chatbot import respond
from train import predict


def get_lines(upload, text):
    if upload:
        lines = parse_subtitles(upload)
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise gr.Error("Upload a subtitle file or paste dialogue first.")
    return lines


def analyze_themes(upload, text, labels):
    try:
        scores = themes(get_lines(upload, text), [label.strip() for label in labels.split(",") if label.strip()])
        return [[name, round(score, 4)] for name, score in scores]
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


def analyze_network(upload, text, window):
    try:
        nodes, edges = character_network(get_lines(upload, text), int(window))
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    graph = nx.Graph()
    graph.add_nodes_from((name, {"count": count}) for name, count in nodes)
    graph.add_weighted_edges_from(edges)
    fig, ax = plt.subplots(figsize=(9, 6))
    if graph:
        positions = nx.spring_layout(graph, seed=42, weight="weight")
        nx.draw_networkx(graph, positions, ax=ax, node_color="#9ed1ed", edge_color="#8899aa",
                         node_size=[400 + 150 * graph.nodes[n]["count"] for n in graph],
                         width=[min(5, graph[u][v]["weight"]) for u, v in graph.edges], font_size=9)
    else:
        ax.text(0.5, 0.5, "No person names detected", ha="center", va="center")
    ax.axis("off")
    fig.tight_layout()
    return fig, [[a, b, count] for a, b, count in edges], [[name, count] for name, count in nodes]


def classify(text, model_path):
    if not text.strip() or not model_path.strip():
        raise gr.Error("Enter text and the path to a trained model.")
    if not Path(model_path).is_dir():
        raise gr.Error("The trained model directory does not exist.")
    try:
        return [[label, round(score, 4)] for label, score in predict(text, model_path)]
    except (ValueError, OSError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc


def chat(message, history, character, context):
    try:
        answer = respond(message, history, character, context)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    return "", history + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]


with gr.Blocks(title="TV Series Analyzer") as app:
    gr.Markdown("# TV Series Analyzer\nExplore themes, character relationships and dialogue with local NLP models. Use only material you are authorized to process.")
    with gr.Tab("Themes & characters"):
        with gr.Row():
            upload = gr.File(label="Subtitle file (.srt, .ass, .txt)", file_types=[".srt", ".ass", ".txt"], type="filepath")
            text = gr.Textbox(label="Or paste dialogue", lines=8, placeholder="Paste your own dialogue or subtitle text here")
        gr.Markdown("If both are supplied, the uploaded file takes precedence. Models download on first use.")
        with gr.Row():
            with gr.Column():
                labels = gr.Textbox(label="Themes, comma-separated", value="friendship, betrayal, conflict, hope, sacrifice")
                theme_button = gr.Button("Analyze themes", variant="primary")
                theme_table = gr.Dataframe(headers=["Theme", "Mean score"], datatype=["str", "number"], interactive=False)
            with gr.Column():
                window = gr.Slider(1, 20, value=5, step=1, label="Co-occurrence window (sentences)")
                network_button = gr.Button("Build character network")
                network_plot = gr.Plot(label="Character network")
                nodes_table = gr.Dataframe(headers=["Character", "Mentions"], datatype=["str", "number"], interactive=False)
                edges_table = gr.Dataframe(headers=["Character A", "Character B", "Co-occurrences"], datatype=["str", "str", "number"], interactive=False)
        theme_button.click(analyze_themes, [upload, text, labels], theme_table)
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
        history = gr.Chatbot(label="Conversation", type="messages", height=350)
        message = gr.Textbox(label="Message")
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Clear conversation")
        send.click(chat, [message, history, character, context], [message, history])
        message.submit(chat, [message, history, character, context], [message, history])
        clear.click(lambda: [], outputs=history)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", inbrowser=True)
