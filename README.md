# Trust but Verify: Detecting Hallucinated Numbers in Financial Question Answering

AAI-590 Capstone, University of San Diego. Team: Kiran Joseph, Paul Ittoopunny, Rahul Pawar.

A retrieval-augmented assistant that answers questions about SEC 10-K / 10-Q filings with page citations, and a fine-tuned token-level fact-checker that flags answer spans (especially numbers) not supported by the retrieved filing text.

## For the instructor: where to find each submission item

| Required item | Location in this repository |
|---|---|
| `.py` files for all raw Python code | [`src/tbv/`](src/tbv) (19 modules: data, retrieval, generation, checker, evaluation) and [`demo/app.py`](demo/app.py). Each file starts with a docstring describing what it does and how to run it. |
| `.pdf` files for all Jupyter notebook work | [`report/notebooks_pdf/`](report/notebooks_pdf) (15 PDFs: the 6 analysis notebooks in `notebooks/` and the 9 GPU notebooks in `colab/` and `kaggle/`) |
| Original notebooks | [`notebooks/`](notebooks), [`colab/`](colab), [`kaggle/`](kaggle) |
| Results behind every number in the report | [`results/`](results) |
| List of files with descriptions | [Files](#files) section below |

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

### Files

| File | Description |
|---|---|
| **Source code** (`src/tbv/`) | |
| `io.py` | Shared helper to read JSON-lines files |
| `data/financebench.py` | Downloads the FinanceBench questions, document metadata and filing PDFs |
| `data/pdf_parse.py` | Extracts page text from PDFs and splits pages into 300-word chunks with 50-word overlap |
| `data/ragtruth.py` | Downloads RAGTruth and builds the span-labelled file used for checker stage 1 |
| `data/synthetic_errors.py` | Plants numeric errors (year, unit, number, percent, company, direction) in filing sentences for checker stage 2 |
| `retrieval/bm25.py` | BM25 keyword retrieval baseline |
| `retrieval/dense.py` | Dense retrieval with BGE-base-en-v1.5 embeddings |
| `retrieval/rerank.py` | Cross-encoder re-ranking (bge-reranker-base) of the top retrieved chunks |
| `retrieval/finetune.py` | Retriever fine-tuning with mined hard negatives (negative result, not used in the final pipeline) |
| `generation/llm.py` | Loads Qwen2.5-7B-Instruct (4-bit) and runs batched greedy generation |
| `generation/answer.py` | Answers FinanceBench questions from the top 5 retrieved chunks, with page citations |
| `generation/gen_queries.py` | Generates question/answer pairs from non-evaluation filings to train the retriever |
| `checker/train.py` | Trains the ModernBERT token-classification fact-checker (stage 1 and stage 2); token and example metrics |
| `checker/evaluate.py` | Scores a trained checker or the number rule on labelled data and saves its predictions |
| `checker/number_match.py` | Rule-based baseline: flags answer numbers not found in the context |
| `evaluation/retrieval.py` | Retrieval metrics: recall@k and MRR against gold evidence pages |
| `evaluation/labelling.py` | Exports answers for labelling, writes the HTML labelling tool, merges labels back as spans |
| `evaluation/labelling_tool.html` | Template for the browser-based labelling page |
| `evaluation/labelled_analysis.py` | Checker results on the 150 labelled answers: flag rates, numbers caught, example F1, paired bootstrap |
| **Demo** | |
| `demo/app.py` | Streamlit app: browse pipeline answers with flagged spans, or check your own text |
| **Notebooks** | |
| `notebooks/01`–`06_*.ipynb` | EDA, retrieval baselines and final results analysis (see [Notebooks](#notebooks)) |
| `colab/answer_financebench.ipynb` | Answers the 150 FinanceBench questions with Qwen2.5-7B from the retrieved chunks |
| `colab/checker_stage1_ragtruth.ipynb`, `kaggle/checker_stage1_ragtruth.ipynb` | Trains checker stage 1 on RAGTruth (Colab and Kaggle versions) |
| `colab/checker_stage2_eval.ipynb` | Trains checker stage 2 and evaluates every checker |
| `colab/gen_retriever_queries.ipynb`, `kaggle/gen_retriever_queries.ipynb` | Generates retriever training questions |
| `colab/retrieval_dense_rerank.ipynb`, `kaggle/retrieval_dense_rerank.ipynb` | Embeds the 360-filing corpus, retrieves and re-ranks |
| `colab/retriever_finetune.ipynb` | Retriever fine-tuning experiments |
| **Results** (`results/`) | |
| `retrieval/financebench_retrieval.json` | Recall@k and MRR for BM25, dense and re-ranked retrieval |
| `retrieval/ft_*_metrics.json`, `ft_*_trainer_state.json` | Retriever fine-tuning metrics and training logs per negative-sampling strategy |
| `checker/checker_stage{1,2}_metrics.json`, `*_trainer_state.json` | Checker training metrics and per-epoch logs |
| `checker/{stage1,stage2,number_match}_{ragtruth_test,synthetic_val}.json` | Checker scores on RAGTruth test and synthetic validation |
| `labelled/labels.csv` | Verdicts and unsupported phrases for the 150 pipeline answers |
| `labelled/*_labelled.json`, `*.predictions.jsonl` | Checker scores and span predictions on the labelled answers |
| `labelled/labelled_analysis.json` | Output of `labelled_analysis.py` (Section 5.5 of the report) |
| **Other** | |
| `report/figures/` | Figures used in the report |
| `report/notebooks_pdf/` | PDF copies of every notebook |
| `requirements.txt`, `pyproject.toml` | Python dependencies and package definition |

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

PDF copies of these and of the `colab/` and `kaggle/` notebooks are in `report/notebooks_pdf/`.

## Workflow

- Branch from `main`, open a pull request, and get one teammate's approval before merging.
- Notebooks must run top to bottom. Clear large outputs before committing.
- Fix random seeds and keep train / test splits separate.
