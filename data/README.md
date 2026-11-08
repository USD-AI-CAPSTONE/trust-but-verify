# Data

Nothing under `raw/`, `interim/` or `processed/` is committed. Each teammate downloads locally or to Kaggle.

| Dataset | Source | Save to | Owner |
|---|---|---|---|
| FinanceBench open sample | https://github.com/patronus-ai/financebench | `raw/financebench/` | Kiran |
| RAGTruth | https://github.com/ParticleMedia/RAGTruth | `raw/ragtruth/` | Paul |
| SEC EDGAR filings | https://www.sec.gov/edgar/search/ | `raw/edgar/` | Rahul |

## FinanceBench

Run from the repo root:

```bash
python -m tbv.data.financebench   # 150 questions, doc metadata, 84 PDFs (~160 MB) -> data/raw/financebench
python -m tbv.data.pdf_parse      # pages.jsonl + chunks.jsonl -> data/interim/financebench
```

- `pages.jsonl`: one row per PDF page: `doc_name`, `page`, `text`.
- `chunks.jsonl`: 300-word windows with 50-word overlap, never crossing a page: `chunk_id`, `doc_name`, `page`, `text`, `n_words`.
- `page` is 0-indexed, the same as FinanceBench's `evidence_page_num`.

EDGAR requires a descriptive User-Agent header (name and email) on automated requests.
