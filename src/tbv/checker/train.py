"""Train the ModernBERT token-classification fact-checker.

Stage 1: python -m tbv.checker.train --data data/processed/ragtruth.jsonl --out models/checker_stage1
Stage 2: python -m tbv.checker.train --model models/checker_stage1/final \
         --data data/processed/synthetic_finance.jsonl data/processed/ragtruth.jsonl:5000 --out models/checker_stage2"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification,
                          Trainer, TrainingArguments)

from tbv.io import read_jsonl

IGNORE = -100


def encode(tokenizer, example, max_length):
    """Tokenise (context, response); label response tokens 1 if they overlap a hallucinated span, context tokens -100."""
    # truncate only the context so the response is always seen in full; fall back if the response alone is too long
    try:
        enc = tokenizer(example["context"], example["response"], truncation="only_first", max_length=max_length,
                        return_offsets_mapping=True)
    except Exception:
        enc = tokenizer(example["context"], example["response"], truncation="longest_first", max_length=max_length,
                        return_offsets_mapping=True)
    spans = [(s["start"], s["end"]) for s in example["spans"]]
    labels = []
    for seq, (start, end) in zip(enc.sequence_ids(), enc["offset_mapping"]):
        if seq != 1 or start == end:
            labels.append(IGNORE)
        else:
            labels.append(int(any(start < e and s < end for s, e in spans)))
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


class TokenDataset(Dataset):
    """Wrap pre-encoded examples for the Hugging Face Trainer."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def token_metrics(pred, labels):
    """Token-level and example-level precision, recall and F1, ignoring positions labelled IGNORE.

    An example counts as flagged (or hallucinated) if any of its response tokens is.
    """
    mask = labels != IGNORE
    p, y = pred[mask], labels[mask]
    tp, fp, fn = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    ex_pred = np.array([(row_p[row_m] == 1).any() for row_p, row_m in zip(pred, mask)])
    ex_true = np.array([(row_y[row_m] == 1).any() for row_y, row_m in zip(labels, mask)])
    etp, efp, efn = int((ex_pred & ex_true).sum()), int((ex_pred & ~ex_true).sum()), int((~ex_pred & ex_true).sum())
    ep = etp / (etp + efp) if etp + efp else 0.0
    er = etp / (etp + efn) if etp + efn else 0.0
    return {"token_precision": precision, "token_recall": recall, "token_f1": f1,
            "example_precision": ep, "example_recall": er, "example_f1": 2 * ep * er / (ep + er) if ep + er else 0.0}


def compute_metrics(eval_pred):
    pred, labels = eval_pred
    return token_metrics(np.asarray(pred), np.asarray(labels))


def argmax_logits(logits, labels):
    """Reduce logits to predicted labels during evaluation, so the Trainer does not keep full logits in memory."""
    return logits.argmax(dim=-1)


def load_splits(specs, limit=None, seed=42):
    """Each spec is `path` or `path:N` (keep a random N of that file's training rows). The first file's val split
    selects the best epoch; every file's val/test splits are reported."""
    train, evals = [], {}
    for i, spec in enumerate(specs):
        path, _, n = spec.partition(":")
        rows = read_jsonl(path)
        part = [r for r in rows if r["split"] == "train"]
        if n:
            part = random.Random(seed).sample(part, min(int(n), len(part)))
        train += part[:limit]
        for split in ("val", "test"):
            rs = [r for r in rows if r["split"] == split][:limit]
            if rs:
                evals[split if i == 0 else f"{Path(path).stem}_{split}"] = rs
    return train, evals


def main():
    parser = argparse.ArgumentParser(description="Train a token-level hallucination detector "
                                                 "(stage 1: RAGTruth; stage 2: continue on synthetic finance + a RAGTruth sample).")
    parser.add_argument("--data", nargs="+", default=["data/processed/ragtruth.jsonl"],
                        help="jsonl files, each optionally `path:N` to sample N training rows; the first file's val split picks the best epoch")
    parser.add_argument("--model", default="answerdotai/ModernBERT-base", help="base model or a stage-1 checkpoint to continue from")
    parser.add_argument("--out", default="models/checker_stage1")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="use only the first N examples per split (smoke test)")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train, evals = load_splits(args.data, args.limit)
    data = {"train": TokenDataset([encode(tokenizer, r, args.max_length) for r in train]),
            **{s: TokenDataset([encode(tokenizer, r, args.max_length) for r in rs]) for s, rs in evals.items()}}
    print({s: len(d) for s, d in data.items()})

    model = AutoModelForTokenClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "supported", 1: "hallucinated"}, label2id={"supported": 0, "hallucinated": 1})
    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        # warm up over the first 10% of optimiser steps
        warmup_steps=math.ceil(math.ceil(len(data["train"]) / (args.batch_size * args.grad_accum)) * args.epochs * 0.1),
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="token_f1",
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=data["train"], eval_dataset=data["val"],
                      data_collator=DataCollatorForTokenClassification(tokenizer),
                      compute_metrics=compute_metrics, preprocess_logits_for_metrics=argmax_logits)
    # resume after a Colab/Kaggle disconnect if a checkpoint already exists
    resume = any(Path(args.out).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)

    results = {s: trainer.evaluate(data[s], metric_key_prefix=s) for s in evals}
    results["args"] = vars(args)
    final = Path(args.out) / "final"
    trainer.save_model(final)
    tokenizer.save_pretrained(final)
    (Path(args.out) / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
