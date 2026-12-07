"""Analyse checkers on the labelled pipeline answers (report Section 5.5).

Reports flag rates per verdict, how many unsupported numbers each checker catches (split into numbers
that appear elsewhere in the context and numbers absent from it), example-level F1, and a paired
bootstrap of the F1 difference between two checkers."""

import argparse
import json
import random
import re

from tbv.io import read_jsonl

NUMBER = re.compile(r"\d[\d,]*\.?\d*")


def numbers(text):
    """All numbers in the text, with thousands separators removed."""
    return [n.replace(",", "") for n in NUMBER.findall(text)]


def overlaps(a, b):
    """True if two character spans overlap."""
    return a["start"] < b["end"] and b["start"] < a["end"]


def example_f1(ids, labels, flagged):
    """F1 of answer-level flags against hallucinated labels, over the given ids (repeats allowed)."""
    tp = sum(flagged[i] and labels[i] for i in ids)
    fp = sum(flagged[i] and not labels[i] for i in ids)
    fn = sum(labels[i] and not flagged[i] for i in ids)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def analyse(rows, predictions):
    """Flag rates by verdict, unsupported numbers caught, and example-level F1 per checker."""
    ids = [r["financebench_id"] for r in rows]
    by_id = {r["financebench_id"]: r for r in rows}
    labels = {i: by_id[i]["verdict"] == "hallucinated" for i in ids}
    out = {"n": len(rows), "verdicts": {v: sum(r["verdict"] == v for r in rows) for v in ("hallucinated", "supported", "refused")}}
    for name, pred in predictions.items():
        flagged = {i: bool(pred[i]) for i in ids}
        res = {f"flagged_{v}": sum(flagged[i] for i in ids if by_id[i]["verdict"] == v) for v in out["verdicts"]}
        caught = {"in_context": [0, 0], "absent": [0, 0]}
        for i in ids:
            context = by_id[i]["context"].replace(",", "")
            for span in by_id[i]["spans"]:
                found = numbers(span["text"])
                if not found:
                    continue
                # in_context: real numbers attached to the wrong item or year; absent: numbers not in the context at all
                kind = "in_context" if all(n in context for n in found) else "absent"
                caught[kind][0] += 1
                caught[kind][1] += any(overlaps(span, p) for p in pred[i])
        res["numeric_spans"] = {k: {"total": t, "caught": c} for k, (t, c) in caught.items()}
        res["example_f1"] = example_f1(ids, labels, flagged)
        out[name] = res
    return out


def bootstrap(rows, pred_a, pred_b, n=2000, seed=42):
    """Paired bootstrap of example-level F1(a) - F1(b): point estimate, 95% interval, share of resamples <= 0."""
    ids = [r["financebench_id"] for r in rows]
    labels = {r["financebench_id"]: r["verdict"] == "hallucinated" for r in rows}
    fa = {i: bool(pred_a[i]) for i in ids}
    fb = {i: bool(pred_b[i]) for i in ids}
    rng = random.Random(seed)
    diffs = sorted(example_f1(s, labels, fa) - example_f1(s, labels, fb) for s in ([rng.choice(ids) for _ in ids] for _ in range(n)))
    return {"diff": example_f1(ids, labels, fa) - example_f1(ids, labels, fb),
            "ci95": [diffs[int(0.025 * n)], diffs[int(0.975 * n) - 1]], "p_le_0": sum(d <= 0 for d in diffs) / n}


def main():
    parser = argparse.ArgumentParser(description="Analyse checkers on the labelled pipeline answers (Section 5.5 of the report).")
    parser.add_argument("--labelled", default="data/processed/labelling/labelled.jsonl")
    parser.add_argument("--predictions", nargs="+", required=True, help="name=path to a .predictions.jsonl written by tbv.checker.evaluate")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="bootstrap example-F1 difference A - B")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rows = read_jsonl(args.labelled)
    predictions = {}
    for spec in args.predictions:
        name, path = spec.split("=", 1)
        predictions[name] = {r["id"]: r["predicted"] for r in read_jsonl(path)}
    result = analyse(rows, predictions)
    if args.compare:
        result["bootstrap"] = {f"{args.compare[0]}-{args.compare[1]}": bootstrap(rows, predictions[args.compare[0]], predictions[args.compare[1]])}
    print(json.dumps(result, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
