"""Score a trained checker (or the number_match rule) on span-labelled data, and save its predictions.

Usage: python -m tbv.checker.evaluate --model models/checker_stage2/final --data labelled.jsonl --split all --out results/...json"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from tbv.checker import number_match
from tbv.checker.train import IGNORE, encode, token_metrics
from tbv.io import read_jsonl


def pad(rows, value):
    width = max(len(r) for r in rows)
    return np.array([list(r) + [value] * (width - len(r)) for r in rows])


def to_spans(probs, offsets, seq_ids, threshold):
    """Merge consecutive response tokens above the threshold into character spans of the response."""
    spans = []
    for p, (start, end), seq in zip(probs, offsets, seq_ids):
        if seq != 1 or start == end or p < threshold:
            continue
        if spans and start - spans[-1]["end"] <= 1:
            spans[-1]["end"] = end
        else:
            spans.append({"start": start, "end": end})
    return spans


@torch.no_grad()
def model_probs(model_dir, rows, max_length, batch_size):
    """Return, per row, the hallucination probability of every token plus the offsets needed to map tokens back to text."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForTokenClassification.from_pretrained(model_dir).to(device).eval()
    out = []
    for i in range(0, len(rows), batch_size):
        part = rows[i:i + batch_size]
        # same pairing and truncation as in training: context first, response second, context truncated
        enc = tokenizer([r["context"] for r in part], [r["response"] for r in part], truncation="only_first",
                        max_length=max_length, return_offsets_mapping=True, padding=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping").tolist()
        with torch.autocast(device, enabled=device == "cuda"):
            logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
        probs = logits.float().softmax(-1)[..., 1].cpu().numpy()
        for j in range(len(part)):
            n = int(enc["attention_mask"][j].sum())
            out.append({"probs": probs[j][:n], "offsets": offsets[j][:n], "seq_ids": enc.sequence_ids(j)[:n]})
    return out


def score(tokenizer, rows, predicted, max_length):
    """Token and example metrics of predicted character spans against the gold spans, on the detector's tokens."""
    gold = [encode(tokenizer, r, max_length)["labels"] for r in rows]
    pred = [encode(tokenizer, {**r, "spans": p}, max_length)["labels"] for r, p in zip(rows, predicted)]
    return token_metrics(pad(pred, IGNORE), pad(gold, IGNORE))


def main():
    parser = argparse.ArgumentParser(description="Score a checker (a trained model directory or `number_match`) on labelled data.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test", help="split to score, or `all`")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.5])
    parser.add_argument("--tokenizer", default="answerdotai/ModernBERT-base", help="tokenizer used to score number_match")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None, help="write metrics here (.json); predictions at threshold 0.5 (or the first threshold) go next to it (.predictions.jsonl)")
    args = parser.parse_args()

    rows = [r for r in read_jsonl(args.data) if args.split == "all" or r["split"] == args.split][:args.limit]
    for r in rows:
        if isinstance(r["spans"], str):
            r["spans"] = json.loads(r["spans"])
    if args.model == "number_match":
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
        predictions = {"-": [number_match.predict(r["context"], r["response"]) for r in rows]}
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        probs = model_probs(args.model, rows, args.max_length, args.batch_size)
        predictions = {t: [to_spans(p["probs"], p["offsets"], p["seq_ids"], t) for p in probs] for t in args.thresholds}

    if args.model == "number_match":
        metrics = {"-": score(tokenizer, rows, predictions["-"], args.max_length)}
    else:
        # threshold the stored probabilities directly instead of re-encoding the spans for each threshold
        gold = pad([encode(tokenizer, r, args.max_length)["labels"] for r in rows], IGNORE)
        tok = pad([p["probs"] for p in probs], 0.0)[:, :gold.shape[1]]
        metrics = {str(t): token_metrics((tok >= t).astype(int), gold) for t in args.thresholds}
    results = {"model": args.model, "data": args.data, "split": args.split, "n": len(rows), "by_threshold": metrics}
    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))
        saved = predictions.get(0.5, next(iter(predictions.values())))
        with open(Path(args.out).with_suffix(".predictions.jsonl"), "w") as f:
            for r, p in zip(rows, saved):
                f.write(json.dumps({"id": r.get("id", r.get("financebench_id")), "response": r["response"],
                                    "gold": r["spans"], "predicted": p}) + "\n")


if __name__ == "__main__":
    main()
