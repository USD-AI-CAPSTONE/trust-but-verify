"""Extract page text from filing PDFs and split each page into overlapping word chunks for retrieval.

Usage: python -m tbv.data.pdf_parse --pdf-dir data/raw/financebench/pdfs --out data/interim/financebench"""

import argparse
import json
import re
from pathlib import Path

import pymupdf


def clean_text(text):
    """Normalise whitespace in extracted page text (non-breaking spaces, runs of spaces, blank lines)."""
    text = text.replace(" ", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def parse_pdf(path):
    """Return one record per page: doc_name, 0-based page number and cleaned text."""
    doc_name = Path(path).stem
    with pymupdf.open(path) as pdf:
        return [
            {"doc_name": doc_name, "page": i, "text": clean_text(page.get_text())}
            for i, page in enumerate(pdf)
        ]


def chunk_page(page, chunk_words=300, overlap=50):
    """Split a page into windows of chunk_words words; consecutive windows share overlap words."""
    words = page["text"].split()
    if not words:
        return []
    step = chunk_words - overlap
    chunks = []
    # stop before a final window that would contain only words already in the previous one
    for start in range(0, max(len(words) - overlap, 1), step):
        piece = words[start:start + chunk_words]
        chunks.append({
            "chunk_id": f"{page['doc_name']}_p{page['page']}_c{len(chunks)}",
            "doc_name": page["doc_name"],
            "page": page["page"],
            "text": " ".join(piece),
            "n_words": len(piece),
        })
    return chunks


def write_jsonl(rows, path):
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def parse_dir(pdf_dir, out_dir, chunk_words=300, overlap=50):
    """Parse every PDF in pdf_dir and write pages.jsonl and chunks.jsonl to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pages, chunks, failed = [], [], []
    pdf_paths = sorted(Path(pdf_dir).glob("*.pdf"))
    for i, path in enumerate(pdf_paths, 1):
        try:
            doc_pages = parse_pdf(path)
        except Exception as e:
            failed.append(path.name)
            print(f"[{i}/{len(pdf_paths)}] {path.name} FAILED: {e}")
            continue
        pages.extend(doc_pages)
        for p in doc_pages:
            chunks.extend(chunk_page(p, chunk_words, overlap))
        print(f"[{i}/{len(pdf_paths)}] {path.name}: {len(doc_pages)} pages")

    write_jsonl(pages, out_dir / "pages.jsonl")
    write_jsonl(chunks, out_dir / "chunks.jsonl")
    print(f"{len(pdf_paths) - len(failed)} docs, {len(pages)} pages, {len(chunks)} chunks -> {out_dir}")
    return failed


def main():
    parser = argparse.ArgumentParser(description="Extract page text from filings and split pages into overlapping word chunks.")
    parser.add_argument("--pdf-dir", default="data/raw/financebench/pdfs")
    parser.add_argument("--out", default="data/interim/financebench")
    parser.add_argument("--chunk-words", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()
    failed = parse_dir(args.pdf_dir, args.out, args.chunk_words, args.overlap)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
