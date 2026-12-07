"""Streamlit demo: browse the pipeline's answers with unsupported spans highlighted, or check your own text.

Run from the repository root: streamlit run demo/app.py"""

import html
import re
import sys
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
# make the tbv package importable without installing it
sys.path.insert(0, str(ROOT / "src"))

from tbv.checker import number_match  # noqa: E402
from tbv.checker.evaluate import to_spans  # noqa: E402
from tbv.io import read_jsonl  # noqa: E402

ANSWERS = ROOT / "data/processed/answers/qwen7b_bge_rerank_full.jsonl"
HEADER = re.compile(r"^\[([^\]]+), p\. (\d+)\]$", re.M)
# prefer the stage-2 checker, fall back to stage 1 if only that one is present
DEFAULT_MODEL = next((str(p) for p in (ROOT / "models/checker_stage2", ROOT / "models/checker_stage1") if p.exists()), "")


@st.cache_resource
def load_model(path):
    """Load the checker once per session (cached by Streamlit)."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return AutoTokenizer.from_pretrained(path), AutoModelForTokenClassification.from_pretrained(path).to(device).eval(), device


@st.cache_data
def load_answers():
    return read_jsonl(ANSWERS)


@st.cache_data
def load_predictions(path):
    return {r["id"]: r["predicted"] for r in read_jsonl(path)}


@torch.no_grad()
def model_spans(path, context, response, threshold, max_length=4096):
    """Flagged spans of the response, each with the highest token probability inside it."""
    tokenizer, model, device = load_model(path)
    enc = tokenizer(context, response, truncation="only_first", max_length=max_length,
                    return_offsets_mapping=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    probs = model(**{k: v.to(device) for k, v in enc.items()}).logits.float().softmax(-1)[0, :, 1].cpu().numpy()
    seq_ids = enc.sequence_ids(0)
    spans = to_spans(probs, offsets, seq_ids, threshold)
    for s in spans:
        s["prob"] = max(float(p) for p, (a, b), q in zip(probs, offsets, seq_ids) if q == 1 and a < s["end"] and b > s["start"])
    return spans


def check(checker, path, context, response, threshold):
    """Run the selected checker: the number_match rule or the trained model."""
    if checker == "number_match":
        return number_match.predict(context, response)
    return model_spans(path, context, response, threshold)


def to_words(text, spans):
    """Widen spans to whole words and merge overlaps."""
    out = []
    for s in sorted(spans, key=lambda s: s["start"]):
        a, b = s["start"], s["end"]
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if a == b:
            continue
        while a > 0 and not text[a - 1].isspace():
            a -= 1
        while b < len(text) and not text[b].isspace():
            b += 1
        if out and a <= out[-1]["end"]:
            out[-1]["end"] = max(out[-1]["end"], b)
            probs = [p for p in (out[-1]["prob"], s.get("prob")) if p is not None]
            out[-1]["prob"] = max(probs) if probs else None
        else:
            out.append({"start": a, "end": b, "prob": s.get("prob")})
    return out


def highlight(text, spans):
    """HTML for the text with flagged spans highlighted; hovering shows the probability."""
    parts, last = [], 0
    for s in spans:
        tip = f' title="p = {s["prob"]:.2f}"' if s.get("prob") else ""
        parts += [html.escape(text[last:s["start"]]),
                  f'<mark style="background:#ffd5c2"{tip}>{html.escape(text[s["start"]:s["end"]])}</mark>']
        last = s["end"]
    parts.append(html.escape(text[last:]))
    return '<div style="white-space:pre-wrap;line-height:1.6">' + "".join(parts) + "</div>"


def excerpts(context):
    """Split the retrieved context into ("doc, p. N", text) pairs using its [doc, p. N] headers."""
    heads = list(HEADER.finditer(context))
    for h, nxt in zip(heads, heads[1:] + [None]):
        yield f"{h.group(1)}, p. {h.group(2)}", context[h.end():nxt.start() if nxt else len(context)].strip()


def show(text, spans):
    """Render the highlighted text and a caption with the number of flagged spans."""
    spans = to_words(text, spans)
    st.markdown(highlight(text, spans), unsafe_allow_html=True)
    st.caption(f"{len(spans)} flagged span(s)" if spans else "No unsupported spans flagged.")
    return spans


st.set_page_config(page_title="Trust but Verify", layout="wide")
st.title("Trust but Verify")
st.caption("Answers about SEC filings, with spans the fact-checker finds unsupported by the retrieved text highlighted.")

with st.sidebar:
    checker = st.radio("Checker", ["model directory", "number_match"], index=0 if DEFAULT_MODEL else 1)
    model_path = st.text_input("Model directory", DEFAULT_MODEL, disabled=checker == "number_match")
    threshold = st.slider("Threshold", 0.05, 0.95, 0.5, 0.05, disabled=checker == "number_match")
    pred_path = st.text_input("Precomputed predictions (optional)", "")
    if checker != "number_match" and not Path(model_path or "-").exists():
        st.warning("Model directory not found; choose number_match or enter a valid path.")

browse, own = st.tabs(["Browse answers", "Check your own"])

with browse:
    rows = load_answers()
    i = st.selectbox("Question", range(len(rows)), format_func=lambda i: f"{rows[i]['doc_name']}: {rows[i]['question'][:120]}")
    r = rows[i]
    st.markdown(f"**Question.** {r['question']}")
    precomputed = load_predictions(pred_path).get(r["financebench_id"]) if pred_path and Path(pred_path).exists() else None
    if precomputed is not None:
        spans = precomputed
        st.caption(f"Flags from {pred_path}")
    elif checker == "number_match" or Path(model_path or "-").exists():
        with st.spinner("Checking answer..."):
            spans = check(checker, model_path, r["context"], r["response"], threshold)
    else:
        spans = []
    st.markdown("**Answer**")
    show(r["response"], spans)
    if st.checkbox("Show gold answer"):
        st.info(r["gold_answer"])
    with st.expander("Retrieved excerpts"):
        for title, body in excerpts(r["context"]):
            st.markdown(f"**{title}**")
            st.text(body)

with own:
    context = st.text_area("Context (source text)", height=220)
    answer = st.text_area("Answer to check", height=120)
    if st.button("Check", disabled=not (context and answer)):
        if checker != "number_match" and not Path(model_path or "-").exists():
            st.error("Model directory not found.")
        else:
            with st.spinner("Checking..."):
                spans = show(answer, check(checker, model_path, context, answer, threshold))
            if checker != "number_match" and spans:
                st.table([{"span": answer[s["start"]:s["end"]], "max probability": round(s["prob"] or 0, 3)} for s in spans])
