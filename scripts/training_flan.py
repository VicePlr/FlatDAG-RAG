"""Fine-tune FLAN-T5-base on answerable MuSiQue questions."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import time


MODEL = "google/flan-t5-base"
DATASET = "bdsaglam/musique"
DATA_REVISION = "22873a4"
DATA_FILE = "musique_ans_v1.0_train.jsonl"
INPUT_LIMIT = 128
TARGET_LIMIT = 192


@dataclass
class Example:
    id: str
    question: str
    steps: list[str]
    components: frozenset[int]

    @property
    def target(self):
        return " ;; ".join(self.steps)


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_examples(path):
    examples, questions, ids = [], set(), set()
    incompatible_ids = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("answerable", True):
                continue
            question = row["question"].strip()
            key = " ".join(question.casefold().split())
            if key in questions or row["id"] in ids:
                continue
            steps = [step["question"].strip() for step in row["question_decomposition"]]
            if not question or not 2 <= len(steps) <= 4 or not all(steps):
                raise ValueError(f"Invalid decomposition for {row['id']}")
            if any(";;" in step or any(not 1 <= int(ref) < i for ref in re.findall(r"#(\d+)", step))
                   for i, step in enumerate(steps, 1)):
                # The inference format reserves #k for dependencies, including in literal titles.
                incompatible_ids.append(str(row["id"]))
                continue
            components = frozenset(step["id"] for step in row["question_decomposition"])
            examples.append(Example(str(row["id"]), question, steps, components))
            questions.add(key)
            ids.add(row["id"])
    return examples, incompatible_ids


def split_examples(examples, seed, val_per_hop):
    rng = random.Random(seed)
    ordered = list(examples)
    rng.shuffle(ordered)
    frequency = Counter(c for ex in ordered for c in ex.components)
    ordered.sort(key=lambda ex: sum(frequency[c] for c in ex.components))
    validation_components = set()
    for hops in (4, 3, 2):
        selected = [ex for ex in ordered if len(ex.steps) == hops][:val_per_hop]
        if not selected:
            raise ValueError(f"No {hops}-hop examples available for validation.")
        for ex in selected:
            validation_components.update(ex.components)
    partitions = {"train": [], "validation": [], "excluded_shared_components": []}
    for ex in examples:
        if ex.components <= validation_components:
            key = "validation"
        elif ex.components.isdisjoint(validation_components):
            key = "train"
        else:
            key = "excluded_shared_components"
        partitions[key].append(ex)
    for key in ("train", "validation"):
        if {len(ex.steps) for ex in partitions[key]} != {2, 3, 4}:
            raise ValueError(f"Expected 2-, 3-, and 4-hop examples in {key}.")
    return partitions


def tune(train, validation, output, args, smoke=False):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    log(f"Loading {args.model} for {'smoke test' if smoke else 'training'} on {device} "
        f"with {'BF16 autocast' if bf16 else 'FP32'}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model).to(device)

    def collate(rows):
        batch = tokenizer([ex.question for ex in rows], padding=True, truncation=True,
                          max_length=INPUT_LIMIT, return_tensors="pt")
        labels = tokenizer(text_target=[ex.target for ex in rows], padding=True,
                           truncation=True, max_length=TARGET_LIMIT, return_tensors="pt").input_ids
        labels[labels == tokenizer.pad_token_id] = -100
        return batch.to(device), labels.to(device)

    if smoke:
        pilot_rng = random.Random(args.seed)
        train = pilot_rng.sample(train, min(args.batch_size, len(train)))
        validation = pilot_rng.sample(validation, min(6, len(validation)))
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate)
    accumulation = 1 if smoke else args.grad_accum
    epochs = 1 if smoke else args.epochs
    steps_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.05 * total_steps), total_steps)
    checkpoint = output / "best_checkpoint"
    history, best_loss, updates, best_epoch = [], math.inf, 0, None
    log(f"Starting {epochs} epoch(s), {len(train):,} train and {len(validation):,} validation examples")
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss, train_tokens = torch.zeros((), device=device), torch.zeros((), device=device)
        for i, (batch, labels) in enumerate(train_loader, 1):
            group_size = min(accumulation, len(train_loader) - ((i - 1) // accumulation) * accumulation)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = model(**batch, labels=labels).loss
            (loss / group_size).backward()
            tokens = labels.ne(-100).sum()
            train_loss += loss.detach() * tokens
            train_tokens += tokens
            if i % accumulation == 0 or i == len(train_loader):
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"Non-finite gradient at optimizer update {updates + 1}")
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if updates == 1 or updates % 25 == 0 or i == len(train_loader):
                    log(f"Epoch {epoch}/{epochs} · update {updates}/{total_steps} · "
                        f"training loss {float(train_loss / train_tokens):.4f}")
        log(f"Epoch {epoch}/{epochs} · validating")
        model.eval()
        val_loss, val_tokens = torch.zeros((), device=device), torch.zeros((), device=device)
        with torch.inference_mode():
            for batch, labels in val_loader:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    loss = model(**batch, labels=labels).loss
                tokens = labels.ne(-100).sum()
                val_loss += loss * tokens
                val_tokens += tokens
        current_loss = float(val_loss / val_tokens)
        if not math.isfinite(current_loss):
            raise FloatingPointError(f"Non-finite validation loss at epoch {epoch}")
        history.append(dict(epoch=epoch, optimizer_updates=updates,
                            train_loss=float(train_loss / train_tokens), validation_loss=current_loss))
        log(f"Epoch {epoch}/{epochs} · validation loss {current_loss:.4f}")
        if current_loss < best_loss:
            log(f"Saving best checkpoint for epoch {epoch}")
            model.save_pretrained(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            best_loss, best_epoch = current_loss, epoch
        save_json(output / "training_metrics.json", dict(
            history=history, best_epoch=best_epoch, best_validation_loss=best_loss,
            model=args.model, seed=args.seed, learning_rate=args.learning_rate,
            batch_size=args.batch_size, grad_accum=accumulation, precision="bf16" if bf16 else "fp32",
            accelerator=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            input_limit=INPUT_LIMIT, target_limit=TARGET_LIMIT,
        ))

    del optimizer, schedule, model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    log("Reloading the saved checkpoint and generating validation examples")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).to(device).eval()
    sample = random.Random(args.seed).sample(validation, min(6, len(validation)))
    inputs, _ = collate(sample)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=TARGET_LIMIT, num_beams=4, do_sample=False)
    outputs = tokenizer.batch_decode(generated, skip_special_tokens=True)
    save_json(output / "validation_predictions.json", [
        dict(id=ex.id, question=ex.question, gold=ex.target, prediction=prediction)
        for ex, prediction in zip(sample, outputs, strict=True)
    ])
    log(f"Saved and verified epoch {best_epoch} in {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--val-per-hop", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--require-gpu", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.grad_accum, args.val_per_hop) < 1 or not args.learning_rate > 0:
        parser.error("Epochs, batch size, accumulation, validation size and learning rate must be positive.")
    if args.require_gpu:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("This job requires a GPU.")
        log(f"GPU ready: {torch.cuda.get_device_name(0)}")
    if args.train_file is None:
        from huggingface_hub import hf_hub_download
        log(f"Fetching official MuSiQue training data: {DATA_FILE}")
        path = Path(hf_hub_download(DATASET, DATA_FILE, repo_type="dataset", revision=DATA_REVISION))
    else:
        path = args.train_file
    log("Reading answerable training examples and creating a component-disjoint validation split")
    examples, incompatible_ids = load_examples(path)
    partitions = split_examples(examples, args.seed, args.val_per_hop)
    if incompatible_ids:
        log(f"Excluded {len(incompatible_ids)} rows with incompatible separator or reference syntax")
    log("Split sizes: " + ", ".join(f"{name}={len(rows):,}" for name, rows in partitions.items()))
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "split_manifest.json", dict(
        seed=args.seed, source_file=path.name,
        dataset=DATASET if args.train_file is None else None,
        revision=DATA_REVISION if args.train_file is None else None,
        incompatible_format_ids=incompatible_ids,
        ids={key: [ex.id for ex in rows] for key, rows in partitions.items()},
        hop_counts={key: dict(Counter(len(ex.steps) for ex in rows)) for key, rows in partitions.items()},
    ))
    train, validation = partitions["train"], partitions["validation"]
    if not args.skip_smoke:
        import tempfile
        with tempfile.TemporaryDirectory(prefix="flan-training-smoke-") as smoke_path:
            tune(train, validation, Path(smoke_path), args, smoke=True)
        log("Training smoke test passed. Starting a fresh model for the full run.")
    tune(train, validation, args.output, args)
    log("Full training complete.")


if __name__ == "__main__":
    main()
