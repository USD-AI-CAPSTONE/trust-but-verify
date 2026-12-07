"""Re-rank the top hits of a retrieval run with a cross-encoder (bge-reranker-base).

Usage: python -m tbv.retrieval.rerank --run dense.jsonl --out reranked.jsonl"""

import argparse
import json
from pathlib import Path

import torch
from sentence_transformers import CrossEncoder

from tbv.io import read_jsonl


def rerank(questions, chunks, run, model_name="BAAI/bge-reranker-base", top_n=50, batch_size=16):
    """Score each question against its top_n hits with a cross-encoder and re-sort; the old score is kept."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(model_name, device=device, max_length=512)
    if device == "cuda":
        model.model.half()
    text = {c["chunk_id"]: c["text"] for c in chunks}
    question = {q["financebench_id"]: q["question"] for q in questions}
    rows = []
    for r in run:
        hits = r["hits"][:top_n]
        scores = model.predict([(question[r["financebench_id"]], text[h["chunk_id"]]) for h in hits],
                               batch_size=batch_size, show_progress_bar=False)
        ranked = sorted(({**h, "first_stage_score": h["score"], "score": float(s)} for h, s in zip(hits, scores)),
                        key=lambda h: -h["score"])
        rows.append({**r, "hits": ranked})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Re-rank a retrieval run with a cross-encoder.")
    parser.add_argument("--run", required=True, help="retrieval run (.jsonl) from bm25 or dense")
    parser.add_argument("--chunks", default="data/interim/financebench/chunks.jsonl")
    parser.add_argument("--questions", default="data/raw/financebench/financebench_open_source.jsonl")
    parser.add_argument("--model", default="BAAI/bge-reranker-base")
    parser.add_argument("--top-n", type=int, default=50)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = rerank(read_jsonl(args.questions), read_jsonl(args.chunks), read_jsonl(args.run), args.model, args.top_n)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} questions -> {args.out}")


if __name__ == "__main__":
    main()
