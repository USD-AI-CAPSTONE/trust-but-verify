"""Build the synthetic finance training set for checker stage 2.

Sentences are taken from filings outside the FinanceBench evaluation set; about half get one planted
error (year shift, unit swap, number or percent change, company swap, direction flip) whose new value
does not appear on the page, and the edited span is labelled hallucinated.

Usage: python -m tbv.data.synthetic_errors"""

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

# numbers with thousands separators, decimals, or at least two digits; skips digits inside words and codes
NUMBER = re.compile(r"(?<![\w.])\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\$?\d+\.\d+|(?<![\w.,])\$?\d{2,}(?![\w,])")
YEAR = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
PERCENT = re.compile(r"(\d+(?:\.\d+)?)(\s?%| percent)")
UNITS = {"million": "billion", "billion": "million", "thousand": "million"}
DIRECTIONS = {"increased": "decreased", "decreased": "increased", "increase": "decrease", "decrease": "increase",
              "higher": "lower", "lower": "higher", "grew": "declined", "declined": "grew"}
ERROR_TYPES = ("year_shift", "unit_swap", "number_change", "percent_change", "entity_swap", "direction_flip")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sentences(text):
    """Yield prose sentences (8-60 words, mostly alphabetic) that contain at least one digit."""
    flat = re.sub(r"\s+", " ", text)
    for s in re.split(r"(?<=[a-z0-9%)][.;])\s+(?=[A-Z])", flat):
        words = s.split()
        if not 8 <= len(words) <= 60:
            continue
        alpha = sum(w.isalpha() for w in words) / len(words)
        if alpha >= 0.6 and re.search(r"\d", s):
            yield s.strip()


def format_like(original, value):
    """Format value with the same $ sign, thousands separators and decimal places as original."""
    core = original.lstrip("$")
    decimals = len(core.split(".")[1]) if "." in core else 0
    out = f"{value:,.{decimals}f}" if "," in core else f"{value:.{decimals}f}"
    return ("$" if original.startswith("$") else "") + out


def candidate_edits(sentence, company, other_companies, rng):
    """List every possible (error_type, start, end, replacement) edit in the sentence."""
    edits = []
    for m in YEAR.finditer(sentence):
        new = str(int(m.group()) + rng.choice([-2, -1, 1, 2]))
        edits.append(("year_shift", m.start(), m.end(), new))
    for m in re.finditer(r"\b(" + "|".join(UNITS) + r")\b", sentence):
        edits.append(("unit_swap", m.start(), m.end(), UNITS[m.group()]))
    for m in PERCENT.finditer(sentence):
        old = float(m.group(1))
        delta = max(0.5, round(old * rng.uniform(0.15, 0.6), 1)) * rng.choice([-1, 1])
        new = format_like(m.group(1), max(0.1, old + delta))
        if new != m.group(1):
            edits.append(("percent_change", m.start(1), m.end(1), new))
    # percentages were already handled above, and years are handled by year_shift
    percent_starts = {m.start(1) for m in PERCENT.finditer(sentence)}
    for m in NUMBER.finditer(sentence):
        if YEAR.fullmatch(m.group().lstrip("$")) or m.start() in percent_starts:
            continue
        old = float(m.group().lstrip("$").replace(",", ""))
        new = format_like(m.group(), old * (1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.4)))
        if new != m.group():
            edits.append(("number_change", m.start(), m.end(), new))
    if company:
        for m in re.finditer(re.escape(company), sentence, re.I):
            edits.append(("entity_swap", m.start(), m.end(), rng.choice(other_companies)))
    for m in re.finditer(r"\b(" + "|".join(DIRECTIONS) + r")\b", sentence):
        edits.append(("direction_flip", m.start(), m.end(), DIRECTIONS[m.group()]))
    return edits


def make_example(sentence, context, company, other_companies, rng):
    """Apply one random edit and return (edited sentence, labelled span), or None if no valid edit exists."""
    # drop edits whose new value is printed elsewhere on the page, so the label is never wrong
    edits = [e for e in candidate_edits(sentence, company, other_companies, rng) if e[3] not in context]
    if not edits:
        return None
    by_type = {}
    for e in edits:
        by_type.setdefault(e[0], []).append(e)
    # pick the error type first so frequent types (numbers) do not crowd out rare ones (direction words)
    error_type = rng.choice(sorted(by_type))
    _, start, end, new = rng.choice(by_type[error_type])
    response = sentence[:start] + new + sentence[end:]
    span = {"start": start, "end": start + len(new), "label_type": error_type, "text": new}
    return response, span


def build(pages_path, questions_path, docs_path, out_path, per_doc=60, error_rate=0.5, val_frac=0.1, seed=42):
    """Sample sentences from non-evaluation filings, plant errors in about error_rate of them, and write the dataset.

    The validation split holds out whole companies.
    """
    rng = random.Random(seed)
    eval_docs = {q["doc_name"] for q in read_jsonl(questions_path)}
    company_of = {d["doc_name"]: d["company"] for d in read_jsonl(docs_path)}
    companies = sorted(set(company_of.values()))
    val_companies = set(rng.sample(companies, max(1, int(len(companies) * val_frac))))

    by_doc = {}
    for p in read_jsonl(pages_path):
        if p["doc_name"] not in eval_docs:
            by_doc.setdefault(p["doc_name"], []).append(p)

    rows = []
    for doc_name in sorted(by_doc):
        company = company_of.get(doc_name, "")
        others = [c for c in companies if c != company]
        pool = [(s, p) for p in by_doc[doc_name] for s in sentences(p["text"])]
        rng.shuffle(pool)
        for i, (sentence, page) in enumerate(pool[:per_doc]):
            context = re.sub(r"\s+", " ", page["text"])
            row = {
                "id": f"{doc_name}_p{page['page']}_{i}",
                "doc_name": doc_name,
                "company": company,
                "page": page["page"],
                "split": "val" if company in val_companies else "train",
                "context": context,
            }
            made = make_example(sentence, context, company, others, rng) if rng.random() < error_rate else None
            if made:
                row.update(response=made[0], spans=[made[1]], error_type=made[1]["label_type"])
            else:
                row.update(response=sentence, spans=[], error_type="none")
            rows.append(row)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"{len(rows)} examples from {len(by_doc)} non-eval filings -> {out_path}")
    print("error types:", dict(Counter(r["error_type"] for r in rows)))
    print("splits:", dict(Counter(r["split"] for r in rows)))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Plant labelled numeric errors in sentences from filings outside the FinanceBench evaluation set.")
    parser.add_argument("--pages", default="data/interim/filings/pages.jsonl")
    parser.add_argument("--questions", default="data/raw/financebench/financebench_open_source.jsonl")
    parser.add_argument("--docs", default="data/raw/financebench/financebench_document_information.jsonl")
    parser.add_argument("--out", default="data/processed/synthetic_finance.jsonl")
    parser.add_argument("--per-doc", type=int, default=60)
    parser.add_argument("--error-rate", type=float, default=0.5)
    args = parser.parse_args()
    build(args.pages, args.questions, args.docs, args.out, args.per_doc, args.error_rate)


if __name__ == "__main__":
    main()
