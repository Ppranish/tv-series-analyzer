"""Fine-tune a text classifier: python train.py --data dataset.csv --output model-dir.

The CSV must contain text and label columns. Supply only data you are authorized to use.
"""

import argparse
import csv
import inspect
import json
from pathlib import Path


def predict(text: str, model_path: str) -> list[tuple[str, float]]:
    """Return locally saved classifier labels and probabilities, highest first."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
    model.eval()
    inputs = tokenizer(text, truncation=True, max_length=512, return_tensors="pt")
    with torch.inference_mode():
        probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0].tolist()
    return sorted(
        [(str(model.config.id2label[i]), float(probability)) for i, probability in enumerate(probabilities)],
        key=lambda item: item[1],
        reverse=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV file with text and label headers")
    parser.add_argument("--output", required=True, help="Directory for the trained model")
    parser.add_argument("--base-model", default="distilbert-base-uncased",
                        help="Pretrained model name or local directory (default: distilbert-base-uncased)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Evaluation fraction (default: 0.2)")
    parser.add_argument("--epochs", type=float, default=3, help="Training epochs (default: 3)")
    parser.add_argument("--batch-size", type=int, default=8, help="Per-device batch size (default: 8)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if an accelerator is available")
    args = parser.parse_args()
    if not 0 < args.test_size < 1 or args.epochs <= 0 or args.batch_size < 1:
        parser.error("--test-size must be between 0 and 1; --epochs and --batch-size must be positive")

    try:
        with open(args.data, encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames or not {"text", "label"}.issubset(reader.fieldnames):
                parser.error("CSV must have text and label headers")
            rows = []
            for line, row in enumerate(reader, start=2):
                text, label = row.get("text"), row.get("label")
                if text is None or label is None or not text.strip() or not label.strip():
                    parser.error(f"CSV row {line} has an empty text or label")
                rows.append((text.strip(), label.strip()))
    except (OSError, UnicodeError, csv.Error) as exc:
        parser.error(f"Cannot read dataset: {exc}")
    labels = sorted({label for _, label in rows})
    if len(labels) < 2:
        parser.error("Dataset must contain at least two distinct labels")
    label2id = {label: i for i, label in enumerate(labels)}

    try:
        import numpy as np
        from datasets import Dataset
        from sklearn.metrics import accuracy_score, f1_score
        from sklearn.model_selection import train_test_split
        from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                                  DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)
    except ImportError as exc:
        parser.error(f"Missing training dependency: {exc}. Install torch, transformers, datasets, scikit-learn, numpy and accelerate.")

    texts = [text for text, _ in rows]
    targets = [label2id[label] for _, label in rows]
    try:
        train_texts, eval_texts, train_labels, eval_labels = train_test_split(
            texts, targets, test_size=args.test_size, random_state=args.seed, stratify=targets
        )
    except ValueError as exc:
        parser.error(f"Cannot create stratified split: {exc}. Provide enough examples per label and a suitable --test-size.")

    set_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(labels), label2id=label2id,
        id2label={i: label for label, i in label2id.items()},
    )

    def prepare(texts, targets):
        dataset = Dataset.from_dict({"text": texts, "label": targets})
        return dataset.map(lambda batch: tokenizer(batch["text"], truncation=True, max_length=512), batched=True, remove_columns=["text"])

    def metrics(prediction):
        predicted = np.argmax(prediction.predictions, axis=-1)
        return {"accuracy": accuracy_score(prediction.label_ids, predicted),
                "f1": f1_score(prediction.label_ids, predicted, average="weighted", zero_division=0)}

    options = dict(output_dir=args.output, num_train_epochs=args.epochs,
                   per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
                   seed=args.seed, report_to="none", save_strategy="no")
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    options["eval_strategy" if "eval_strategy" in parameters else "evaluation_strategy"] = "epoch"
    if args.cpu:
        options["use_cpu" if "use_cpu" in parameters else "no_cuda"] = True
    trainer = Trainer(model=model, args=TrainingArguments(**options),
                      train_dataset=prepare(train_texts, train_labels),
                      eval_dataset=prepare(eval_texts, eval_labels),
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)
    trainer.train()
    results = trainer.evaluate()
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    output = Path(args.output)
    with (output / "label_mappings.json").open("w", encoding="utf-8") as destination:
        json.dump({"label2id": label2id, "id2label": {str(i): label for label, i in label2id.items()}}, destination, ensure_ascii=False, indent=2)
    print(f"Evaluation accuracy: {results['eval_accuracy']:.4f}; weighted F1: {results['eval_f1']:.4f}")
    print(f"Saved model, tokenizer, and label mappings to {output}")


if __name__ == "__main__":
    main()
