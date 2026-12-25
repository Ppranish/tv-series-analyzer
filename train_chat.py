"""Fine-tune a character dialogue adapter from an authorized CSV transcript."""

import argparse
import csv
import re
from pathlib import Path


def dialogue_pairs(path: str, character: str) -> list[tuple[str, str]]:
    """Pair a character's lines with the immediately preceding speaker's line."""
    with open(path, encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or not {"name", "line"}.issubset(reader.fieldnames):
            raise ValueError("Transcript CSV must have name and line columns")
        pairs = []
        previous = None
        for row in reader:
            name = (row.get("name") or "").strip()
            line = re.sub(r"\([^)]*\)", "", row.get("line") or "").strip()
            if not name or not line:
                previous = None
                continue
            if previous and name.casefold() == character.casefold() and previous[0].casefold() != name.casefold():
                pairs.append((previous[1], line))
            previous = (name, line)
    if not pairs:
        raise ValueError("No character replies found; check the name and transcript order")
    return pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV with name,line columns in dialogue order")
    parser.add_argument("--character", required=True, help="Character name in the name column")
    parser.add_argument("--output", required=True, help="Directory for the saved LoRA adapter")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M-Instruct", help="Hugging Face base model or local model directory")
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--4bit", dest="four_bit", action="store_true", help="Use NF4 quantization (requires CUDA and bitsandbytes)")
    args = parser.parse_args()
    if not args.character.strip() or args.max_steps < 1 or args.batch_size < 1 or args.max_length < 32:
        parser.error("Provide a character name, positive steps/batch size, and max length >= 32")
    try:
        pairs = dialogue_pairs(args.data, args.character.strip())
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.error(str(exc))

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed)

    if args.four_bit and not torch.cuda.is_available():
        parser.error("--4bit requires a CUDA-capable GPU and bitsandbytes")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.eos_token_id is None or not tokenizer.chat_template:
        parser.error("Base model must provide a chat template and end-of-sequence token")
    options = {}
    if args.four_bit:
        from peft import prepare_model_for_kbit_training
        options["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        options["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(args.model, **options)
    if args.four_bit:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(r=64, lora_alpha=16, lora_dropout=0.1,
                                            bias="none", task_type="CAUSAL_LM", target_modules="all-linear"))
    model.config.use_cache = False
    system = f"Roleplay as {args.character.strip()}. Respond in character."
    examples = []
    for question, answer in pairs:
        prefix = tokenizer.apply_chat_template([{"role": "system", "content": system},
                                                 {"role": "user", "content": question}],
                                                tokenize=True, add_generation_prompt=True)
        reply = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        reply = reply[:args.max_length - 1]
        prefix = prefix[-(args.max_length - len(reply)):]
        ids = prefix + reply
        examples.append({"input_ids": ids, "attention_mask": [1] * len(ids),
                         "labels": [-100] * len(prefix) + reply})
    dataset = Dataset.from_list(examples)
    training = TrainingArguments(output_dir=args.output, max_steps=args.max_steps,
                                 per_device_train_batch_size=args.batch_size,
                                 learning_rate=2e-4, save_strategy="no", logging_steps=10,
                                 report_to="none", remove_unused_columns=False)
    trainer = Trainer(model=model, args=training, train_dataset=dataset,
                      data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True))
    trainer.train()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print(f"Saved character adapter trained on {len(pairs)} dialogue pairs to {args.output}")


if __name__ == "__main__":
    main()
