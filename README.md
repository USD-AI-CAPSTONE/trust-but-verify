# Trust but Verify: Detecting Hallucinated Numbers in Financial Question Answering

AAI-590 Capstone, University of San Diego. Team: Kiran Joseph, Paul Ittoopunny, Rahul Pawar.

A retrieval-augmented assistant that answers questions about SEC 10-K / 10-Q filings with page citations, and a fine-tuned token-level fact-checker that flags answer spans (especially numbers) not supported by the retrieved filing text.

## Pipeline

```
question -> retriever -> top-k chunks -> LLM answer -> fact-checker -> answer + flagged spans
```

| Stage | Model | Trained by us |
|---|---|---|
| Retrieve | BGE-base-en-v1.5 dense retriever (top 50) + bge-reranker-base cross-encoder (top 5); BM25 baseline | Fine-tuning tried, not used (see Results) |
| Generate | Qwen2.5-7B-Instruct, 4-bit | No |
| Verify | ModernBERT-base token classifier, 4,096-token input: stage 1 on RAGTruth, stage 2 on synthetic finance errors + RAGTruth | Yes |

## Repository layout

```
data/
  raw/          original downloads (not committed)
  interim/      parsed / partially cleaned (not committed)
  processed/    final model-ready files (not committed)
notebooks/      EDA and experiments, numbered: 01_financebench_eda.ipynb
kaggle/, colab/ GPU notebooks (clone this repo, run a pipeline step, save outputs to Drive / for download)
results/        metrics, training logs, labels and predictions behind every number in the report (committed)
src/tbv/
  data/         download, PDF parsing, chunking, synthetic error generation
  retrieval/    BM25, dense retriever, fine-tuning, reranker
  generation/   LLM loading and prompting
  checker/      fact-checker training and inference
  evaluation/   metrics and baselines
demo/           Streamlit app
report/figures/ figures used in the report
models/         local checkpoints (not committed)
```

## Datasets

| Dataset | Use | License |
|---|---|---|
| FinanceBench (open sample, 150 Q&A) | Evaluation | CC BY-NC 4.0 |
| RAGTruth | Fact-checker stage 1 training | see source |
| SEC EDGAR 10-K / 10-Q filings | Retrieval corpus, synthetic errors, extra questions | Public |

Raw data is not committed. See `data/README.md` for how to download each dataset.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

GPU work (fine-tuning, LLM inference) runs on Kaggle or Colab T4 GPUs.

## Demo

```bash
streamlit run demo/app.py
```

Browse the 150 FinanceBench answers (`data/processed/answers/qwen7b_bge_rerank_full.jsonl`) with unsupported spans highlighted, or paste your own context and answer. Pick the checker in the sidebar: the number-matching baseline, or a trained checker directory (defaults to `models/checker_stage2`, then `models/checker_stage1`). A `.predictions.jsonl` file written by `tbv.checker.evaluate --out` can be loaded instead of running the model live. Runs on CPU.

## Results

All numbers below are rebuilt from `results/` by `notebooks/06_results_analysis.ipynb`.

| Component | Result |
|---|---|
| Retrieval (FinanceBench, recall@10, all 360 filings) | BM25 10.0%, BGE-base 32.7%, BGE-base + re-ranker 33.3%. Own filing only: BGE-base 71.3% |
| Retriever fine-tuning (3 negative-sampling strategies) | Validation accuracy@10 up from 47.4% to 69.7-79.8%, but no run beats BGE-base on FinanceBench (negative result) |
| Checker, RAGTruth test | Stage 1 token F1 0.543, example F1 0.784 (published LettuceDetect-base: 0.554 / 0.761); rule baseline 0.039 / 0.337 |
| Checker, 150 labelled pipeline answers | Example F1: rule 0.44, stage 1 0.58, stage 2 0.58. Stage 2 raises token precision from 0.11 to 0.28 |
| Error analysis | 51 of 78 unsupported numbers appear in the retrieved text but are attached to the wrong year, segment or item |

The synthetic finance validation scores (stage 2 token F1 0.99) are inflated: most synthetic answers are near-copies of their context, so the model can find the edit by comparison.

**Labels.** The 150 pipeline answers were labelled automatically by a language model following the labelling guide in `src/tbv/evaluation/labelling.py`, without access to the gold answers. Labels are in `results/labelled/labels.csv`; treat the Section 5.5 figures as estimates until checked by human annotators.

## Reproducing

Data preparation, retrieval, generation and training commands are in [`data/README.md`](data/README.md), in pipeline order. GPU steps have matching notebooks in `colab/` and `kaggle/`. Evaluation on the labelled answers:

```bash
python -m tbv.evaluation.labelling merge --answers data/processed/answers/qwen7b_bge_rerank_full.jsonl --labels results/labelled/labels.csv --out data/processed/labelling/labelled.jsonl
python -m tbv.checker.evaluate --model models/checker_stage2 --data data/processed/labelling/labelled.jsonl --split all --out results/labelled/stage2_labelled.json
python -m tbv.checker.evaluate --model models/checker_stage1 --data data/processed/labelling/labelled.jsonl --split all --out results/labelled/stage1_labelled.json
python -m tbv.checker.evaluate --model number_match --data data/processed/labelling/labelled.jsonl --split all --out results/labelled/number_match_labelled.json
python -m tbv.evaluation.labelled_analysis --predictions number_match=results/labelled/number_match_labelled.predictions.jsonl stage1=results/labelled/stage1_labelled.predictions.jsonl stage2=results/labelled/stage2_labelled.predictions.jsonl --compare stage2 number_match --out results/labelled/labelled_analysis.json
```

## Notebooks

| Notebook | Contents |
|---|---|
| `01_financebench_eda` | FinanceBench questions, filings and evidence pages |
| `02_ragtruth_eda` | RAGTruth hallucination rates, span types and lengths |
| `03_filings_and_synthetic_eda` | Full filing corpus and synthetic error set |
| `04_bm25_baseline` | BM25 retrieval baseline |
| `05_dense_retrieval` | Dense retrieval and re-ranking |
| `06_results_analysis` | Final results tables and figures, rebuilt from `results/` |

PDF copies of all six are in `report/notebooks_pdf/`.

## Workflow

- Branch from `main`, open a pull request, and get one teammate's approval before merging.
- Notebooks must run top to bottom. Clear large outputs before committing.
- Fix random seeds and keep train / test splits separate.
