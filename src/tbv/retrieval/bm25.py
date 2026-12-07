"""BM25 keyword retrieval baseline over filing chunks.

Usage: python -m tbv.retrieval.bm25 --scope shared|doc"""

import argparse
import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from tbv.io import read_jsonl

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text):
    """Lower-case word and number tokens; thousands separators are removed so 1,577 matches 1577."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())
    return TOKEN.findall(text)


class BM25Retriever:
    """BM25 index over a list of chunks."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.index = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=20):
        scores = self.index.get_scores(tokenize(query))
        top = scores.argsort()[::-1][:k]
        return [{**self._meta(i), "score": float(scores[i])} for i in top]

    def _meta(self, i):
        c = self.chunks[i]
        return {"chunk_id": c["chunk_id"], "doc_name": c["doc_name"], "page": c["page"]}


def retrieve(questions, chunks, scope="shared", k=20):
    """Top-k chunks per question, searching every filing (shared) or only the question's own filing (doc)."""
    if scope == "shared":
        retrievers = {None: BM25Retriever(chunks)}
    else:
        by_doc = {}
        for c in chunks:
            by_doc.setdefault(c["doc_name"], []).append(c)
        retrievers = {doc: BM25Retriever(cs) for doc, cs in by_doc.items()}
    rows = []
    for q in questions:
        retriever = retrievers[None if scope == "shared" else q["doc_name"]]
        rows.append({"financebench_id": q["financebench_id"], "scope": scope, "hits": retriever.search(q["question"], k)})
    return rows


def main():
    parser = argparse.ArgumentParser(description="BM25 retrieval of FinanceBench evidence chunks.")
    parser.add_argument("--chunks", default="data/interim/financebench/chunks.jsonl")
    parser.add_argument("--questions", default="data/raw/financebench/financebench_open_source.jsonl")
    parser.add_argument("--scope", choices=["doc", "shared"], default="shared",
                        help="doc: search only the question's filing; shared: search every filing in --chunks")
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    rows = retrieve(read_jsonl(args.questions), read_jsonl(args.chunks), args.scope, args.k)
    out = Path(args.out or f"data/processed/retrieval/bm25_{args.scope}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} questions -> {out}")


if __name__ == "__main__":
    main()
