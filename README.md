# Trust but Verify: Detecting Hallucinated Numbers in Financial Question Answering

AAI-590 Capstone, University of San Diego. Team: Kiran Joseph, Paul Ittoopunny, Rahul Pawar.

A retrieval-augmented assistant that answers questions about SEC 10-K / 10-Q filings with page citations, and a fine-tuned token-level fact-checker that flags answer spans (especially numbers) not supported by the retrieved filing text.

## Pipeline

```
question -> retriever -> top-k chunks -> LLM answer -> fact-checker -> answer + flagged spans
```

| Stage | Model | Trained by us |
|---|---|---|
| Retrieve | BM25 baseline, fine-tuned BGE/E5 embedder, cross-encoder reranker | Yes |
| Generate | Qwen / Llama 7-8B, 4-bit | No |
| Verify | ModernBERT / DeBERTa token classifier (RAGTruth, then synthetic finance errors) | Yes |

## Repository layout

```
data/
  raw/          original downloads (not committed)
  interim/      parsed / partially cleaned (not committed)
  processed/    final model-ready files (not committed)
notebooks/      EDA and experiments, numbered: 01_financebench_eda.ipynb
kaggle/         GPU notebooks to run on Kaggle (clone this repo, write run files for download)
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

## Workflow

- Branch from `main`, open a pull request, and get one teammate's approval before merging.
- Notebooks must run top to bottom. Clear large outputs before committing.
- Fix random seeds and keep train / test splits separate.
