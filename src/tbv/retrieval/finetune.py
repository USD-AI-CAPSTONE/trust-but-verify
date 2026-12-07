"""Fine-tune the dense retriever on generated questions with mined hard negatives.

Validation uses questions from held-out companies. This experiment did not improve FinanceBench
retrieval, so the pipeline keeps the off-the-shelf model (report Section 5.2).

Usage: python -m tbv.retrieval.finetune --negatives same_company,same_sector,same_filing"""

import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import CrossEncoder, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.evaluation import InformationRetrievalEvaluator
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

from tbv.io import read_jsonl
from tbv.retrieval.dense import BGE_QUERY_PREFIX, embed_chunks, load_model

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
KINDS = ("same_company", "same_sector", "same_filing")


def answer_keys(answer):
    """Strings whose presence in a chunk suggests it also answers the question (consecutive filings repeat figures)."""
    nums = {n.replace(",", "").rstrip(".") for n in NUMBER.findall(answer)}
    nums = {n for n in nums if len(n.replace(".", "")) >= 3}
    return nums or ({answer.lower()} if len(answer) <= 60 else set())


def contains_answer(text, keys):
    """True if any answer key appears in the text (ignoring commas and case)."""
    flat = text.replace(",", "").lower()
    return any(k in flat for k in keys)


def mine_negatives(queries, chunks, emb, model, info, kinds=KINDS, reranker=None, margin=1.0, top=300, batch=256):
    """For each query pick the highest-scoring chunk from (a) another filing of the same company,
    (b) another company in the same sector and (c) another page of the same filing; fall back to any other filing.
    With a reranker, skip candidates the cross-encoder scores within `margin` of the positive (likely false negatives)."""
    index = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    doc = np.array([c["doc_name"] for c in chunks])
    page = np.array([c["page"] for c in chunks])
    company = np.array([info[d]["company"] for d in doc])
    sector = np.array([info[d]["gics_sector"] for d in doc])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    E = torch.from_numpy(emb).to(device)
    qv = model.encode([BGE_QUERY_PREFIX + q["question"] for q in queries], normalize_embeddings=True,
                      convert_to_tensor=True, batch_size=64).to(E.dtype)
    rows = []
    for s in range(0, len(queries), batch):
        top_idx = (qv[s:s + batch] @ E.T).topk(top, dim=1).indices.cpu().numpy()
        for q, cand in zip(queries[s:s + batch], top_idx):
            pos = index[q["chunk_id"]]
            keys = answer_keys(q["answer"])
            # never use the positive page itself, or any chunk that seems to contain the answer, as a negative
            ok = [i for i in cand if not (doc[i] == doc[pos] and page[i] == page[pos])
                  and not contains_answer(chunks[i]["text"], keys)]
            if reranker is not None:
                ok = ok[:30]
                probs = reranker.predict([(q["question"], chunks[i]["text"]) for i in [pos] + ok], batch_size=32,
                                         show_progress_bar=False).clip(1e-6, 1 - 1e-6)
                # convert probabilities back to logits so the margin is on the cross-encoder's own scale
                scores = np.log(probs / (1 - probs))
                ok = [i for i, sc in zip(ok, scores[1:]) if sc < scores[0] - margin]
            rule = {
                "same_company": lambda i: company[i] == company[pos] and doc[i] != doc[pos],
                "same_sector": lambda i: sector[i] == sector[pos] and company[i] != company[pos],
                "same_filing": lambda i: doc[i] == doc[pos],
            }
            picks = {k: next((i for i in ok if rule[k](i)), None) for k in kinds}
            fallback = iter(i for i in ok if doc[i] != doc[pos] and i not in picks.values())
            negs = [p if p is not None else next(fallback, None) for p in picks.values()]
            # every training row needs the same number of negatives
            if None in negs:
                continue
            rows.append({"anchor": BGE_QUERY_PREFIX + q["question"], "positive": chunks[pos]["text"],
                         **{f"negative_{k + 1}": chunks[n]["text"] for k, n in enumerate(negs)},
                         "found": [p is not None for p in picks.values()]})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Fine-tune the dense retriever on generated questions with mined hard negatives.")
    parser.add_argument("--queries", default="data/processed/retriever_train_queries.jsonl")
    parser.add_argument("--chunks", default="data/interim/filings/chunks.jsonl")
    parser.add_argument("--docs", default="data/raw/financebench/financebench_document_information.jsonl")
    parser.add_argument("--emb", default="data/interim/embeddings/bge-base_filings.npy", help="base-model chunk embeddings (.npy)")
    parser.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--out", default="models/retriever")
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mini-batch-size", type=int, default=16)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--negatives", default=",".join(KINDS),
                        help="comma-separated hard-negative kinds to mine; empty for in-batch negatives only")
    parser.add_argument("--reranker", default=None, help="cross-encoder used to drop likely false negatives, e.g. BAAI/bge-reranker-base")
    parser.add_argument("--margin", type=float, default=1.0, help="a negative must score this far below the positive (cross-encoder logits)")
    args = parser.parse_args()
    kinds = tuple(k for k in args.negatives.split(",") if k)
    assert set(kinds) <= set(KINDS), kinds

    info = {d["doc_name"]: d for d in read_jsonl(args.docs)}
    chunks = read_jsonl(args.chunks)
    queries = read_jsonl(args.queries)
    model = load_model(args.model)
    emb = embed_chunks(model, chunks, args.emb)

    # hold out whole companies so validation measures transfer to unseen filings
    companies = sorted({q["company"] for q in queries})
    val_companies = set(random.Random(args.seed).sample(companies, max(1, round(len(companies) * args.val_frac))))
    train_q = [q for q in queries if q["company"] not in val_companies]
    val_q = [q for q in queries if q["company"] in val_companies]

    if kinds:
        reranker = CrossEncoder(args.reranker) if args.reranker else None
        rows = mine_negatives(train_q, chunks, emb, model, info, kinds, reranker, args.margin)
        found = np.array([r.pop("found") for r in rows])
        negatives_found = dict(zip(kinds, found.mean(axis=0).round(3).tolist()))
    else:
        index = {c["chunk_id"]: c for c in chunks}
        rows = [{"anchor": BGE_QUERY_PREFIX + q["question"], "positive": index[q["chunk_id"]]["text"]} for q in train_q]
        negatives_found = {}
    print(f"{len(rows)}/{len(train_q)} training questions kept; share of negatives found per kind:", negatives_found)
    train = Dataset.from_list(rows)

    val_docs = {q["doc_name"] for q in val_q}
    corpus = {c["chunk_id"]: c["text"] for c in chunks if c["doc_name"] in val_docs}
    pages = {}
    for c in chunks:
        if c["doc_name"] in val_docs:
            pages.setdefault((c["doc_name"], c["page"]), set()).add(c["chunk_id"])
    evaluator = InformationRetrievalEvaluator(
        queries={q["query_id"]: BGE_QUERY_PREFIX + q["question"] for q in val_q}, corpus=corpus,
        relevant_docs={q["query_id"]: pages[(q["doc_name"], q["page"])] for q in val_q},
        accuracy_at_k=[1, 5, 10], precision_recall_at_k=[10], mrr_at_k=[10], ndcg_at_k=[10], map_at_k=[10],
        name="val", show_progress_bar=False)
    print(f"validation: {len(val_q)} questions from {sorted(val_companies)}, corpus {len(corpus)} chunks")
    baseline = evaluator(model)

    model.float()
    training_args = SentenceTransformerTrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr, per_device_train_batch_size=args.batch_size,
        warmup_steps=math.ceil(math.ceil(len(rows) / args.batch_size) * args.epochs * 0.1), weight_decay=0.01, fp16=torch.cuda.is_available(), batch_sampler=BatchSamplers.NO_DUPLICATES,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1, load_best_model_at_end=True,
        metric_for_best_model="eval_val_cosine_accuracy@10", logging_steps=20, report_to="none", seed=args.seed)
    # cached MNRL gives large effective batches (more in-batch negatives) within GPU memory
    loss = CachedMultipleNegativesRankingLoss(model, scale=20.0, mini_batch_size=args.mini_batch_size)
    trainer = SentenceTransformerTrainer(model=model, args=training_args, train_dataset=train, loss=loss, evaluator=evaluator)
    trainer.train()

    final = Path(args.out) / "final"
    model.save(str(final))
    results = {"baseline": baseline, "finetuned": evaluator(model), "n_train": len(rows), "n_val": len(val_q),
               "val_companies": sorted(val_companies), "negatives_found": negatives_found,
               "args": vars(args)}
    (Path(args.out) / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ("baseline", "finetuned")}, indent=2))


if __name__ == "__main__":
    main()
