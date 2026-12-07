"""Download the FinanceBench open-source questions, document metadata and filing PDFs.

Usage: python -m tbv.data.financebench [--all-pdfs]"""

import argparse
import json
from pathlib import Path

import requests

RAW_BASE = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QUESTIONS_FILE = "financebench_open_source.jsonl"
DOCS_FILE = "financebench_document_information.jsonl"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def fetch(url, dest, session):
    """Download url to dest unless it already exists; return True if a download happened."""
    if dest.exists() and dest.stat().st_size > 0:
        return False
    resp = session.get(url, timeout=120)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return True


def download(out_dir, all_pdfs=False):
    """Fetch the question and document files, then the PDFs; return the names of filings that failed."""
    out_dir = Path(out_dir)
    pdf_dir = out_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    with requests.Session() as session:
        for name in (QUESTIONS_FILE, DOCS_FILE):
            fetch(f"{RAW_BASE}/data/{name}", out_dir / name, session)

        questions = read_jsonl(out_dir / QUESTIONS_FILE)
        # the evaluation needs only the 84 filings the questions use; --all-pdfs gets the full 361 for the search corpus
        if all_pdfs:
            doc_names = sorted(d["doc_name"] for d in read_jsonl(out_dir / DOCS_FILE))
        else:
            doc_names = sorted({q["doc_name"] for q in questions})

        failed = []
        for i, doc in enumerate(doc_names, 1):
            try:
                new = fetch(f"{RAW_BASE}/pdfs/{doc}.pdf", pdf_dir / f"{doc}.pdf", session)
                print(f"[{i}/{len(doc_names)}] {doc} {'downloaded' if new else 'exists'}")
            except requests.RequestException as e:
                failed.append(doc)
                print(f"[{i}/{len(doc_names)}] {doc} FAILED: {e}")

    print(f"{len(questions)} questions, {len(doc_names) - len(failed)}/{len(doc_names)} PDFs in {pdf_dir}")
    return failed


def main():
    parser = argparse.ArgumentParser(description="Download the FinanceBench open-source sample and its filings.")
    parser.add_argument("--out", default="data/raw/financebench")
    parser.add_argument("--all-pdfs", action="store_true", help="download all 361 filings, not only the 84 used by the 150 questions")
    args = parser.parse_args()
    failed = download(args.out, args.all_pdfs)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
