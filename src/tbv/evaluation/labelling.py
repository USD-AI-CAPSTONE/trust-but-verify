"""Labelling workflow for the pipeline's answers.

export: write a CSV sheet and labelling guide; tool: write an HTML labelling page;
merge: join a filled-in sheet back to the answers, turning phrases into character spans."""

import argparse
import csv
import json
from pathlib import Path

from tbv.io import read_jsonl

COLUMNS = ["financebench_id", "question", "gold_answer", "response", "verdict", "unsupported_phrases", "notes", "context"]
VERDICTS = {"supported", "hallucinated", "refused"}
GUIDE = """Labelling guide (one row per answer):
- Read the RESPONSE against the CONTEXT only (the retrieved excerpts), not against the gold answer or your own knowledge.
- verdict: supported = every claim is backed by the context; hallucinated = at least one claim is not; refused = the model says the information is not available and makes no unsupported claim (if it says "not available" but then guesses a number, that is hallucinated).
- unsupported_phrases: copy each unsupported phrase exactly as it appears in the response, separated by || . Keep phrases short: the wrong number with its unit (e.g. "$1.7 billion"), a wrong year, a wrong company, or a wrong direction word.
- A number is supported if the context states it, or it follows from context numbers by a simple calculation that the response shows.
- notes: anything unclear. Label independently; do not compare with your teammate before both are done."""


def export(answers_path, out_path):
    """Write an empty labelling sheet (CSV) plus the labelling guide next to it."""
    rows = read_jsonl(answers_path)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r.get(k, "") for k in COLUMNS}, "verdict": "", "unsupported_phrases": "", "notes": ""})
    Path(out_path).with_suffix(".guide.txt").write_text(GUIDE)
    print(f"{len(rows)} answers -> {out_path}")


def tool(answers_path, out_path):
    """Write a self-contained HTML page for labelling, with the answers embedded as JSON."""
    rows = [{"id": r["financebench_id"], "doc": r["doc_name"].replace("_", " "), "question": r["question"], "response": r["response"], "context": r["context"]}
            for r in read_jsonl(answers_path)]
    template = (Path(__file__).parent / "labelling_tool.html").read_text()
    # escape "</" so answer text cannot close the <script> tag it is embedded in
    data = json.dumps(rows).replace("</", "<\\/")
    Path(out_path).write_text(template.replace("/*DATA*/null", data))
    print(f"{len(rows)} answers -> {out_path}")


def load_labels(answers_path, labels_path):
    """Join one annotator's sheet back to the answers; phrases become character spans in the response."""
    answers = {r["financebench_id"]: r for r in read_jsonl(answers_path)}
    rows, problems = [], []
    with open(labels_path, newline="") as f:
        for lab in csv.DictReader(f):
            r = answers[lab["financebench_id"]]
            verdict = lab["verdict"].strip().lower()
            if verdict not in VERDICTS:
                problems.append((lab["financebench_id"], f"verdict '{lab['verdict']}'"))
            spans = []
            # the HTML tool saves character offsets; the CSV route gives phrases that are located in the response
            offsets = json.loads(lab.get("spans") or "[]")
            for start, end in offsets:
                spans.append({"start": start, "end": end, "label_type": "human", "text": r["response"][start:end]})
            for phrase in [] if offsets else filter(None, (p.strip() for p in lab["unsupported_phrases"].split("||"))):
                start = r["response"].find(phrase)
                if start < 0:
                    problems.append((lab["financebench_id"], f"phrase not found: {phrase!r}"))
                else:
                    spans.append({"start": start, "end": start + len(phrase), "label_type": "human", "text": phrase})
            if verdict == "hallucinated" and not spans:
                problems.append((lab["financebench_id"], "hallucinated but no phrase"))
            rows.append({**r, "split": "test", "verdict": verdict, "spans": spans})
    return rows, problems


def main():
    parser = argparse.ArgumentParser(description="Export pipeline answers to a labelling sheet, or merge a labelled sheet back.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--answers", required=True)
    e.add_argument("--out", required=True)
    t = sub.add_parser("tool", help="Write a self-contained HTML labelling page")
    t.add_argument("--answers", required=True)
    t.add_argument("--out", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--answers", required=True)
    m.add_argument("--labels", required=True, help="CSV filled in by one annotator")
    m.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.cmd == "export":
        export(args.answers, args.out)
        return
    if args.cmd == "tool":
        tool(args.answers, args.out)
        return
    rows, problems = load_labels(args.answers, args.labels)
    for p in problems:
        print("CHECK", *p)
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} labelled answers, {len(problems)} problems -> {args.out}")


if __name__ == "__main__":
    main()
