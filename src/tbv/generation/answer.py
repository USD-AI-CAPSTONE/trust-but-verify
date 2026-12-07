"""Answer FinanceBench questions from the top retrieved chunks with the generator LLM.

Usage: python -m tbv.generation.answer --run reranked.jsonl --out answers.jsonl"""

import argparse
import json
from pathlib import Path

from tbv.generation.llm import DEFAULT_MODEL, generate, load_llm
from tbv.io import read_jsonl

SYSTEM = ("You are a financial analyst answering questions about SEC filings. Answer only from the excerpts provided. "
          "Cite the source of every figure as [doc_name, p. N]. If a calculation is needed, show it briefly. "
          "If the excerpts do not contain the information, say that it is not available in the provided excerpts. "
          "Keep the answer under 120 words.")


def build_context(hits, text, k=5):
    """Join the top-k chunks, each headed by [doc_name, p. N] (1-based page) so the model can cite it."""
    return "\n\n".join(f"[{h['doc_name']}, p. {h['page'] + 1}]\n{text[h['chunk_id']]}" for h in hits[:k])


def main():
    parser = argparse.ArgumentParser(description="Answer FinanceBench questions from retrieved chunks with an LLM.")
    parser.add_argument("--run", required=True, help="retrieval run (.jsonl)")
    parser.add_argument("--chunks", default="data/interim/filings/chunks.jsonl")
    parser.add_argument("--questions", default="data/raw/financebench/financebench_open_source.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    run = {r["financebench_id"]: r for r in read_jsonl(args.run)}
    needed = {h["chunk_id"] for r in run.values() for h in r["hits"][:args.k]}
    text = {c["chunk_id"]: c["text"] for c in read_jsonl(args.chunks) if c["chunk_id"] in needed}
    questions = [q for q in read_jsonl(args.questions) if q["financebench_id"] in run][:args.limit]

    contexts = [build_context(run[q["financebench_id"]]["hits"], text, args.k) for q in questions]
    messages = [[{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": f"Excerpts:\n\n{ctx}\n\nQuestion: {q['question']}"}]
                for q, ctx in zip(questions, contexts)]
    model, tokenizer = load_llm(args.model, not args.no_4bit)
    answers = generate(model, tokenizer, messages, batch_size=args.batch_size)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for q, ctx, a in zip(questions, contexts, answers):
            hits = run[q["financebench_id"]]["hits"][:args.k]
            f.write(json.dumps({"financebench_id": q["financebench_id"], "question": q["question"],
                                "gold_answer": q["answer"], "doc_name": q["doc_name"], "context": ctx, "response": a,
                                "chunk_ids": [h["chunk_id"] for h in hits], "model": args.model}) + "\n")
    print(f"{len(answers)} answers -> {args.out}")


if __name__ == "__main__":
    main()
