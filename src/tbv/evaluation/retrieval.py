"""Retrieval metrics: rank of the first chunk on a gold evidence page, recall@k and MRR."""

def gold_pages(question):
    """Set of (doc_name, page) pairs holding the question's gold evidence."""
    return {(e["doc_name"], e["evidence_page_num"]) for e in question["evidence"]}


def first_hit_rank(hits, gold):
    """1-based rank of the first hit on a gold page, or None if no hit is."""
    for rank, hit in enumerate(hits, start=1):
        if (hit["doc_name"], hit["page"]) in gold:
            return rank
    return None


def score(questions, rows, ks=(1, 5, 10, 20)):
    """Per-question rank of the first chunk on a gold evidence page, plus recall@k and MRR."""
    by_id = {q["financebench_id"]: q for q in questions}
    ranks = [first_hit_rank(r["hits"][:max(ks)], gold_pages(by_id[r["financebench_id"]])) for r in rows]
    n = len(ranks)
    metrics = {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    metrics["mrr"] = sum(1 / r for r in ranks if r is not None) / n
    return ranks, metrics
