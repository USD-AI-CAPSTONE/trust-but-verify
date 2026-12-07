"""Generate question/answer pairs from filing chunks (outside the evaluation set) to train the retriever.

Resumable: chunks already in --out are skipped, and --shard/--num-shards split the work across GPUs.

Usage: python -m tbv.generation.gen_queries --out data/processed/retriever_train_queries.jsonl"""

import argparse
import json
import random
import re
from pathlib import Path

from tbv.generation.llm import DEFAULT_MODEL, generate, load_llm
from tbv.io import read_jsonl

NUMBER = re.compile(r"\d[\d,]*\.?\d*")
DOC_TYPES = {"10k": "10-K annual report", "10q": "10-Q quarterly report", "8k": "8-K filing", "earnings": "earnings release"}
PROMPT = """Below is an excerpt from the {doc_type} of {company} for fiscal period {period}.

{text}

Write {n} questions that a financial analyst could answer from this excerpt alone, in the style of: "What is the FY2019 operating margin for Boeing?" or "How much did Amazon spend on capital expenditures in FY2017 (in USD millions)?".
Rules: each question must name {company} and the fiscal year or quarter; prefer questions about specific figures; use common analyst terms rather than copying the excerpt's wording; give the exact answer from the excerpt.
Reply with only a JSON list: [{{"question": "...", "answer": "..."}}]"""


def pick_chunks(chunks, eval_docs, per_doc, min_numbers, seed):
    """Sample up to per_doc number-rich chunks from each filing that is not in the evaluation set."""
    rng = random.Random(seed)
    by_doc = {}
    for c in chunks:
        if c["doc_name"] not in eval_docs and c["n_words"] >= 100 and len(NUMBER.findall(c["text"])) >= min_numbers:
            by_doc.setdefault(c["doc_name"], []).append(c)
    picked = []
    for doc in sorted(by_doc):
        picked += rng.sample(by_doc[doc], min(per_doc, len(by_doc[doc])))
    return picked


def usable(item, company):
    """Keep questions that name the company and have a real answer."""
    q, a = item["question"].lower(), item["answer"].lower()
    return company.split()[0].lower() in q and not any(w in a for w in ("not provided", "not available", "not mentioned"))


def parse(reply):
    """Extract the JSON list of {question, answer} items from a model reply; malformed replies give []."""
    match = re.search(r"\[.*\]", reply, re.S)
    try:
        items = json.loads(match.group()) if match else []
    except json.JSONDecodeError:
        return []
    return [i for i in items if isinstance(i, dict) and isinstance(i.get("question"), str) and isinstance(i.get("answer"), str)
            and i["question"].strip() and i["answer"].strip()]


def main():
    parser = argparse.ArgumentParser(description="Generate retriever training questions from filings outside the evaluation set.")
    parser.add_argument("--chunks", default="data/interim/filings/chunks.jsonl")
    parser.add_argument("--questions", default="data/raw/financebench/financebench_open_source.jsonl")
    parser.add_argument("--docs", default="data/raw/financebench/financebench_document_information.jsonl")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--per-doc", type=int, default=12)
    parser.add_argument("--per-chunk", type=int, default=2)
    parser.add_argument("--min-numbers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--out", default="data/processed/retriever_train_queries.jsonl")
    args = parser.parse_args()

    eval_docs = {q["doc_name"] for q in read_jsonl(args.questions)}
    info = {d["doc_name"]: d for d in read_jsonl(args.docs)}
    picked = pick_chunks(read_jsonl(args.chunks), eval_docs, args.per_doc, args.min_numbers, seed=42)[:args.limit][args.shard::args.num_shards]
    out = Path(args.out)
    done = {r["chunk_id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [c for c in picked if c["chunk_id"] not in done]
    print(f"{len(picked)} chunks picked, {len(done)} already done, {len(todo)} to go")

    model, tokenizer = load_llm(args.model, not args.no_4bit)
    out.parent.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(todo), args.save_every):
        part = todo[i:i + args.save_every]
        messages = [[{"role": "user", "content": PROMPT.format(
            doc_type=DOC_TYPES.get(info[c["doc_name"]]["doc_type"].lower(), "filing"), company=info[c["doc_name"]]["company"],
            period=info[c["doc_name"]]["doc_period"], text=c["text"], n=args.per_chunk)}] for c in part]
        replies = generate(model, tokenizer, messages, max_new_tokens=200, batch_size=args.batch_size)
        with open(out, "a") as f:
            for c, reply in zip(part, replies):
                d = info[c["doc_name"]]
                items = [i for i in parse(reply) if usable(i, d["company"])]
                for j, item in enumerate(items[:args.per_chunk]):
                    f.write(json.dumps({"query_id": f"{c['chunk_id']}_q{j}", "question": str(item["question"]).strip(),
                                        "answer": str(item["answer"]).strip(), "chunk_id": c["chunk_id"],
                                        "doc_name": c["doc_name"], "company": d["company"], "gics_sector": d["gics_sector"],
                                        "page": c["page"]}) + "\n")
        print(f"{min(i + args.save_every, len(todo))}/{len(todo)} chunks", flush=True)


if __name__ == "__main__":
    main()
