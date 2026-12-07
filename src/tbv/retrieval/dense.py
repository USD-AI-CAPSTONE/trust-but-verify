"""Dense retrieval with a sentence-embedding model (BGE-base by default) over filing chunks.

Usage: python -m tbv.retrieval.dense --chunks ... --cache emb.npy --out run.jsonl"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from tbv.io import read_jsonl

# BGE models expect this instruction before queries (not before passages)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_model(name):
    """Load a SentenceTransformer on GPU in half precision if available, else on CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(name, device=device)
    if device == "cuda":
        model.half()
    return model


def embed_chunks(model, chunks, cache=None, batch_size=32):
    """Normalised chunk embeddings, read from or saved to the .npy cache when given."""
    if cache and Path(cache).exists():
        emb = np.load(cache)
        if len(emb) == len(chunks):
            return emb
    emb = model.encode([c["text"] for c in chunks], batch_size=batch_size, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True).astype(np.float16)
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, emb)
    return emb


def retrieve(questions, chunks, model, emb, scope="shared", k=50, query_prefix=BGE_QUERY_PREFIX):
    """Top-k chunks per question by cosine similarity; scope="doc" restricts the search to the question's filing."""
    queries = model.encode([query_prefix + q["question"] for q in questions], normalize_embeddings=True,
                           convert_to_numpy=True).astype(np.float32)
    emb = emb.astype(np.float32)
    doc_of = np.array([c["doc_name"] for c in chunks])
    rows = []
    for q, qv in zip(questions, queries):
        scores = emb @ qv
        if scope == "doc":
            scores = np.where(doc_of == q["doc_name"], scores, -np.inf)
        top = np.argsort(-scores)[:k]
        hits = [{"chunk_id": chunks[i]["chunk_id"], "doc_name": chunks[i]["doc_name"], "page": chunks[i]["page"],
                 "score": float(scores[i])} for i in top if np.isfinite(scores[i])]
        rows.append({"financebench_id": q["financebench_id"], "scope": scope, "hits": hits})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Dense (embedding) retrieval of FinanceBench evidence chunks.")
    parser.add_argument("--chunks", default="data/interim/financebench/chunks.jsonl")
    parser.add_argument("--questions", default="data/raw/financebench/financebench_open_source.jsonl")
    parser.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--scope", choices=["doc", "shared"], default="shared")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--cache", default=None, help="where to store chunk embeddings (.npy)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    chunks = read_jsonl(args.chunks)
    model = load_model(args.model)
    emb = embed_chunks(model, chunks, args.cache)
    rows = retrieve(read_jsonl(args.questions), chunks, model, emb, args.scope, args.k)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} questions -> {args.out}")


if __name__ == "__main__":
    main()
