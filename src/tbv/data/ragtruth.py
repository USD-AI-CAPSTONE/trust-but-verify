"""Download RAGTruth and convert it to the span-labelled format used to train the checker (stage 1).

Usage: python -m tbv.data.ragtruth"""

import argparse
import json
import random
from pathlib import Path

import requests

RAW_BASE = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset"
FILES = ("response.jsonl", "source_info.jsonl")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def download(out_dir):
    """Fetch the RAGTruth response and source files unless already present."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = out_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        resp = requests.get(f"{RAW_BASE}/{name}", timeout=120)
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def merge_spans(labels):
    """Merge overlapping hallucination spans into one, joining their label types with " + "."""
    spans = sorted(({"start": l["start"], "end": l["end"], "label_type": l["label_type"]} for l in labels),
                   key=lambda s: s["start"])
    merged = []
    for s in spans:
        if merged and s["start"] < merged[-1]["end"]:
            last = merged[-1]
            last["end"] = max(last["end"], s["end"])
            if s["label_type"] not in last["label_type"].split(" + "):
                last["label_type"] += " + " + s["label_type"]
        else:
            merged.append(dict(s))
    return merged


def build(raw_dir, out_path, val_frac=0.1, seed=42):
    """Write one row per usable response with its context, response and character spans."""
    raw_dir = Path(raw_dir)
    responses = read_jsonl(raw_dir / "response.jsonl")
    sources = {s["source_id"]: s for s in read_jsonl(raw_dir / "source_info.jsonl")}

    # validation holds out whole sources, so no source document appears in both train and val
    train_sources = sorted({r["source_id"] for r in responses if r["split"] == "train"})
    rng = random.Random(seed)
    val_sources = set(rng.sample(train_sources, int(len(train_sources) * val_frac)))

    rows, dropped = [], 0
    for r in responses:
        # RAGTruth marks refusals and truncated responses as quality != "good"
        if r["quality"] != "good":
            dropped += 1
            continue
        src = sources[r["source_id"]]
        split = "val" if r["source_id"] in val_sources else r["split"]
        spans = merge_spans(r["labels"])
        rows.append({
            "id": r["id"],
            "source_id": r["source_id"],
            "task_type": src["task_type"],
            "source": src["source"],
            "model": r["model"],
            "split": split,
            "context": src["prompt"],
            "response": r["response"],
            "spans": [{**s, "text": r["response"][s["start"]:s["end"]]} for s in spans],
        })

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
    print(f"kept {len(rows)} responses, dropped {dropped} (refusals / truncated); splits {counts} -> {out_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Download RAGTruth and build a cleaned span-labelled file with a source-grouped val split.")
    parser.add_argument("--raw", default="data/raw/ragtruth")
    parser.add_argument("--out", default="data/processed/ragtruth.jsonl")
    parser.add_argument("--val-frac", type=float, default=0.1)
    args = parser.parse_args()
    download(args.raw)
    build(args.raw, args.out, args.val_frac)


if __name__ == "__main__":
    main()
