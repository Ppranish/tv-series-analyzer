# TV Series Analyzer

A local Python and Gradio project inspired by Code In a Jiffy's AI/NLP TV series analysis tutorial. Analyze dialogue you are authorized to use with Hugging Face Transformers and spaCy: rank narrative themes, visualize a character co-occurrence network, train a custom text classifier, and chat with a character using supplied background context.

## Setup (Windows)

Install Python 3.11 or 3.12. In PowerShell, from this directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python app.py
```

Open the local URL printed by Gradio. The app binds to `127.0.0.1`; your text is processed locally. Internet access is required initially to install packages and download models. Model weights can occupy several GB; CPU inference and training may be slow. GPU acceleration requires a compatible PyTorch installation. The first theme or chat request downloads its model from Hugging Face. After the required models are cached, those features work offline.

On macOS/Linux use `python3 -m venv .venv` and `source .venv/bin/activate` instead. Disable telemetry in your environment if needed under your organization's privacy requirements.

## Using the app

- **Themes & characters:** upload an `.srt`, `.ass`, or UTF-8 `.txt` file, or paste dialogue. Comma-separated labels control zero-shot theme scoring. spaCy extracts person names; edges count names appearing within a configurable sentence window. Co-occurrence is not proof of an interaction; NER can miss or merge fictional names.
- **Custom classifier:** train a model with the command below, then select its local directory and classify text.
- **Character chat:** enter a character name and background; the small locally run language model generates roleplay responses, which may be inaccurate. It is not a faithful reproduction of a real person or character.

The app uses `facebook/bart-large-mnli` for zero-shot classification, `en_core_web_sm` for NER, and `HuggingFaceTB/SmolLM2-360M-Instruct` for chat. See each model's Hugging Face/model-card license and limitations before use.

## Collecting and training on text

Scrape only pages you are authorized to access and reuse; comply with site terms, robots.txt, and applicable law. The bounded crawler stays on the starting domain and writes JSONL with URL and extracted text:

```powershell
python acquire.py https://example.com/ --output outputs/articles.jsonl --max-pages 20 --max-depth 2
```

For supervised training, prepare a UTF-8 CSV with `text,label` columns and at least several labeled examples per class. Collected articles are not automatically labeled. Example:

```csv
text,label
"A team helps a stranded traveler.",friendship
"An ally lies to gain power.",betrayal
```

The example illustrates the format only; a meaningful stratified evaluation needs substantially more examples per class.

```powershell
python train.py --data training.csv --output models/classifier --epochs 3
```

Training downloads DistilBERT on first run, splits labeled data for evaluation, prints accuracy and F1, and saves a model and tokenizer. Run `python train.py --help` for options. Do not commit private data, model weights, or credentials to GitHub. No TV-series subtitles or datasets are included.

## Limitations

Theme scores are model predictions, not measured ground truth. Classifier quality depends on the dataset and evaluation split; no performance claims are made here. Co-occurrence and generative chat can misrepresent a story. Verify permissions and model licenses before using any dataset or generated output.
