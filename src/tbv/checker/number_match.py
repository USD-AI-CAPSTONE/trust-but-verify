"""Rule-based baseline checker: flag every number in the answer that does not appear in the context.

Usage: python -m tbv.checker.number_match --data data/processed/synthetic_finance.jsonl --split val"""

import argparse
import json
import re

import numpy as np
from transformers import AutoTokenizer

from tbv.checker.train import encode, token_metrics
from tbv.io import read_jsonl

# a number with optional $, thousands separators, decimals and a unit word (percent, million, ...)
NUMBER = re.compile(r"(?<![\w.])\$?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?\s*(%|percent|thousand|million|billion|trillion)?", re.I)
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}


def numbers(text):
    """Yield (start, end, value, scale) for every number in the text."""
    for m in NUMBER.finditer(text):
        value = float(m.group(1).replace(",", "") + (m.group(2) or ""))
        unit = (m.group(3) or "").lower()
        yield m.start(), m.end(), value, SCALE.get(unit, 1.0)


def supported(value, scale, context_values):
    """A number is supported if it matches a context number at the same or a different scale, to the precision shown."""
    target = value * scale
    for v, s in context_values:
        # also try other scales, so "$1.58 billion" matches "1,577" stated in millions
        for alt in {s, 1.0, 1e3, 1e6, 1e9}:
            # 0.5% tolerance allows for rounding in the answer
            if abs(v * alt - target) <= max(abs(target) * 0.005, 1e-9):
                return True
    return False


def predict(context, response):
    """Character spans of numbers in the response that no context number supports."""
    context_values = {(v, s) for _, _, v, s in numbers(context)}
    return [{"start": a, "end": b} for a, b, v, s in numbers(response) if not supported(v, s, context_values)]


def main():
    parser = argparse.ArgumentParser(description="Baseline checker: flag numbers in the response that do not appear in the context.")
    parser.add_argument("--data", default="data/processed/synthetic_finance.jsonl")
    parser.add_argument("--split", default="val")
    parser.add_argument("--tokenizer", default="answerdotai/ModernBERT-base")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = [r for r in read_jsonl(args.data) if r["split"] == args.split]
    width = args.max_length
    pred = np.full((len(rows), width), -100)
    gold = np.full((len(rows), width), -100)
    for i, r in enumerate(rows):
        y = encode(tokenizer, r, args.max_length)["labels"]
        p = encode(tokenizer, {**r, "spans": predict(r["context"], r["response"])}, args.max_length)["labels"]
        gold[i, :len(y)], pred[i, :len(p)] = y, p
    metrics = token_metrics(pred, gold)
    print(json.dumps({"data": args.data, "split": args.split, "n": len(rows), **metrics}, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"data": args.data, "split": args.split, "n": len(rows), **metrics}, f, indent=2)


if __name__ == "__main__":
    main()
