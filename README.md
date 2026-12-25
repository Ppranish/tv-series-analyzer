# TV Series Analyzer

A local Python and Gradio implementation of the workflow in [Code In a Jiffy's TV series analysis tutorial](https://github.com/abdullahtarek/analyze_series_with_NLP). Analyze authorized dialogue with Hugging Face Transformers and spaCy: rank narrative themes, explore an interactive PyVis character network, train a technique classifier, and fine-tune or load a character chatbot. This is an independent implementation, not a copy of the tutorial repository.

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

- **Themes & characters:** upload one or more `.srt`, `.ass`, or UTF-8 `.txt` files, or paste dialogue. Comma-separated labels control zero-shot theme scoring. The app displays a bar chart and an interactive PyVis graph. Each file is a separate episode; co-occurrence windows do not cross episode boundaries. spaCy can miss or merge fictional names, and co-occurrence does not prove interaction.
- **Custom classifier:** train a model with the command below, then select its local directory and classify text.
- **Character chat:** enter a character name and background, plus a Hugging Face model ID or local model/adapter directory. Generated responses may be inaccurate and are not a faithful reproduction of a real person or character.

The app uses `facebook/bart-large-mnli` for zero-shot classification, `en_core_web_sm` for NER, and `HuggingFaceTB/SmolLM2-360M-Instruct` for chat. See each model's Hugging Face/model-card license and limitations before use.

## Collecting and training on text

Scrape only pages you are authorized to access and reuse; comply with site terms, robots.txt, and applicable law. The bounded crawler stays on the starting domain and writes JSONL with URL and extracted text:

```powershell
python acquire.py https://example.com/ --output outputs/articles.jsonl --max-pages 20 --max-depth 2
```

For a tutorial-style technique dataset, use the labeled mode on a site you are permitted to scrape:

```powershell
python acquire.py https://example.org/wiki/Category:Techniques --mode techniques --output outputs/techniques.csv
```

It extracts article descriptions and recognized technique classifications into `text,label,name,source` CSV columns. Unlabeled, ambiguous and empty pages are skipped and counted in the log; `--multi-label first` resolves ambiguous pages by the priority shown in `--help`. Check the resulting labels manually before training. Actual site markup and access policies vary.

Alternatively, prepare a UTF-8 CSV with `text,label` columns and at least several labeled examples per class. Generic article collection does not label data. Example:

```csv
text,label
"A team helps a stranded traveler.",friendship
"An ally lies to gain power.",betrayal
```

The example illustrates the format only; a meaningful stratified evaluation needs substantially more examples per class.

```powershell
python train.py --data training.csv --output models/classifier --epochs 3
```

Training downloads DistilBERT on first run, splits labeled data for evaluation, prints accuracy and F1, and saves a model and tokenizer. Run `python train.py --help` for options.

## Fine-tuning a character chatbot

Provide an authorized UTF-8 transcript CSV with `name,line` columns in conversation order. The trainer pairs each target character's reply with the immediately preceding speaker's line and trains a LoRA adapter. For example:

```powershell
python train_chat.py --data transcript.csv --character "Alex" --output models/alex
```

Enter `models/alex` in the chat model field to load the adapter. The default base model is the smaller `HuggingFaceTB/SmolLM2-360M-Instruct`; even this can be slow on a CPU. To use the tutorial's Llama 3 8B base, request access and authenticate with Hugging Face, install a CUDA-enabled PyTorch and a compatible `bitsandbytes`, and pass `--model meta-llama/Meta-Llama-3-8B-Instruct --4bit`. This requires a sufficiently capable GPU and substantial storage; it is not practical on a typical CPU-only PC. Model weights and transcripts are not supplied. Run `python train_chat.py --help` for options.

Do not commit private data, model weights, or credentials to GitHub. No TV-series subtitles or datasets are included.

## Limitations

Theme scores are model predictions, not measured ground truth. Classifier quality depends on the dataset and evaluation split; no performance claims are made here. Co-occurrence and generative chat can misrepresent a story. Verify permissions and model licenses before using any dataset or generated output.
