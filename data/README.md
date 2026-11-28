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

## Full filing corpus (distractors + synthetic source)

```bash
python -m tbv.data.financebench --all-pdfs           # all 361 metadata rows -> 360 unique PDFs (~670 MB)
python -m tbv.data.pdf_parse --out data/interim/filings
```

## RAGTruth

```bash
python -m tbv.data.ragtruth   # -> data/processed/ragtruth.jsonl
```

Drops refusals and truncated responses, merges overlapping spans and adds a `val` split of 10% of train source prompts. Fields: `id`, `source_id`, `task_type`, `source`, `model`, `split`, `context`, `response`, `spans` (`start`, `end`, `label_type`, `text`; character offsets into `response`).

## Synthetic finance errors

```bash
python -m tbv.data.synthetic_errors   # -> data/processed/synthetic_finance.jsonl
```

Sentences with numbers from the 276 non-evaluation filings, about 38% with one planted error (`year_shift`, `unit_swap`, `number_change`, `percent_change`, `entity_swap`, `direction_flip`). Same fields as RAGTruth plus `doc_name`, `company`, `page`, `error_type`. Split by company.

## BM25 retrieval baseline

```bash
python -m tbv.retrieval.bm25 --scope doc      # search only the question's own filing
python -m tbv.retrieval.bm25 --scope shared   # search all 84 evaluation filings
python -m tbv.retrieval.bm25 --scope shared --chunks data/interim/filings/chunks.jsonl --out data/processed/retrieval/bm25_full.jsonl
```

Writes the top 20 chunks per question (`financebench_id`, `scope`, `hits`: `chunk_id`, `doc_name`, `page`, `score`) to `data/processed/retrieval/`. `tbv.evaluation.retrieval.score` computes recall@k and MRR against the gold evidence pages; see `notebooks/04_bm25_baseline.ipynb`.

## Dense retrieval and re-ranking (GPU)

```bash
python -m tbv.retrieval.dense --scope shared --cache data/interim/embeddings/bge-base_financebench.npy --out data/processed/retrieval/bge_shared.jsonl
python -m tbv.retrieval.rerank --run data/processed/retrieval/bge_shared.jsonl --out data/processed/retrieval/bge_rerank_shared.jsonl
```

`kaggle/retrieval_dense_rerank.ipynb` runs all three scopes on a Kaggle T4. It expects a private Kaggle dataset built from the files listed below and a `GITHUB_TOKEN` secret:

```bash
zip -r tbv-data.zip data/raw/financebench/*.jsonl data/interim/*/chunks.jsonl data/processed/*.jsonl data/processed/retrieval/bm25_*.jsonl
```

## Fact-checker stage 1 (GPU)

```bash
python -m tbv.checker.train --out models/checker_stage1      # ModernBERT-base on data/processed/ragtruth.jsonl
python -m tbv.checker.train --limit 40 --epochs 1 --max-length 1024 --out /tmp/smoke   # quick check on any machine
```

Writes the best checkpoint to `models/checker_stage1/final` and val/test token- and example-level precision, recall and F1 to `models/checker_stage1/metrics.json`. `kaggle/checker_stage1_ragtruth.ipynb` runs it on a Kaggle T4.

## Answer generation and retriever training questions (GPU)

```bash
python -m tbv.generation.answer --run data/processed/retrieval/bge_rerank_full.jsonl --out data/processed/answers/qwen7b_bge_rerank_full.jsonl
python -m tbv.generation.gen_queries --out data/processed/retriever_train_queries.jsonl   # add --shard i --num-shards n to split across GPUs
```

Qwen2.5-7B-Instruct in 4-bit (needs `bitsandbytes` and a CUDA GPU). `colab/answer_financebench.ipynb` and `kaggle/gen_retriever_queries.ipynb` run them.

## Retriever fine-tuning (GPU)

```bash
python -m tbv.retrieval.finetune --queries data/processed/retriever_train_queries.jsonl --out models/retriever
python -m tbv.retrieval.dense --model models/retriever/final --scope shared --cache data/interim/embeddings/ft_financebench.npy --out data/processed/retrieval/ft_shared.jsonl
```

Mines three hard negatives per question with the base model (same company other filing, same-sector peer, same filing other page; chunks containing the answer are skipped), trains with the cached multiple negatives ranking loss and keeps the epoch with the best validation accuracy@10 on held-out companies. `colab/retriever_finetune.ipynb` runs training and the FinanceBench scoring.

## Number-matching baseline checker

```bash
python -m tbv.checker.number_match --data data/processed/synthetic_finance.jsonl --split val --out data/processed/checker/number_match_synthetic_val.json
```

## Hand-labelled test set

```bash
python -m tbv.evaluation.labelling export --answers data/processed/answers/qwen7b_bge_rerank_full.jsonl --out labels_blank.csv
python -m tbv.evaluation.labelling merge --answers data/processed/answers/qwen7b_bge_rerank_full.jsonl --labels labels_kiran.csv --out data/processed/labels/kiran.jsonl
```

`export` also writes the labelling guide next to the sheet. `merge` turns each copied phrase into a character span and lists rows to check.

EDGAR requires a descriptive User-Agent header (name and email) on automated requests.
