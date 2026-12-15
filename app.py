"""Chat UI for the grounded RAG pipeline.

    streamlit run app.py

Each question goes through the same steps as `python main.py`: retrieval, the evidence
gate, generation (semantic cache, then LLM or extractive) and the validation gate. The UI
shows the answer, its sources, and how it was produced.
"""

from __future__ import annotations

import json
import logging

import streamlit as st

from rag.config import FALLBACK_TOKEN, ROOT, Settings, load_environment
from rag.io_utils import InputError, parse_documents
from rag.openai_client import OpenAIUnavailable
from rag.service import RAGService

st.set_page_config(page_title="Support Assistant · Grounded RAG", page_icon="💬", layout="centered")
load_environment()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

MODE_LABELS = {
    "auto": "Auto (OpenAI if a key is set)",
    "openai": "OpenAI (LLM + embeddings)",
    "offline": "Offline (BM25 + extractive, free)",
}
SOURCE_LABELS = {
    "llm": "🤖 written by the LLM from the retrieved passages",
    "semantic_cache": "♻️ reused the answer to a similar earlier question (no LLM call)",
    "extractive": "📄 sentences extracted from the knowledge base",
    "none": "⛔ refused before generation (weak evidence)",
}
CHECK_LABELS = {
    "V1": "Answer has at least one citation",
    "V2": "Cited documents were retrieved for this question",
    "V3": "Inline [doc_id] markers match the citations",
    "V4": "Each claim is supported by the cited text",
    "V5": "No numbers missing from the cited text",
    "V6": "No flipped meaning (e.g. accepted vs not accepted)",
    "V7": "Fallback / answer is well-formed",
}


@st.cache_resource(show_spinner="Building the knowledge-base index…")
def get_service(mode: str, retriever: str, kb_text: str | None, semantic: bool, threshold: float) -> RAGService:
    settings = Settings(mode=mode, retriever=retriever, semantic_cache=semantic, semantic_threshold=threshold)
    docs = parse_documents(json.loads(kb_text), "uploaded knowledge base") if kb_text else None
    return RAGService(settings, docs)


def example_questions() -> list[str]:
    try:
        return [q["question"] for q in json.loads((ROOT / "queries.json").read_text(encoding="utf-8"))]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def render_answer(payload: dict, show_details: bool) -> None:
    ans, val, rec = payload["answer"], payload["validation"], payload["retrieval"]
    titles = {r["doc_id"]: r["title"] for r in rec["results"]}

    if ans["used_fallback"]:
        st.warning("**I don't have enough evidence in the knowledge base to answer this reliably.** "
                   "Please contact a support agent or rephrase your question.")
        st.caption(f"Reason: {ans['fallback_reason']}")
        draft = ans.get("draft_answer")
        if show_details and draft and draft != FALLBACK_TOKEN:
            st.caption(f"Rejected draft: _{draft}_")
    else:
        st.markdown(ans["answer"])
        st.markdown("**Sources:** " + " · ".join(f"`{c}` {titles.get(c, '')}" for c in ans["citations"]))

    source = ans.get("answer_source") or "none"
    label = SOURCE_LABELS.get(source, source)
    if source == "semantic_cache" and ans.get("semantic_match"):
        m = ans["semantic_match"]
        label += f": “{m['question']}” (similarity {m['similarity']:.3f})"
    if val["action"] == "kept":
        gate = "✅ passed validation"
    elif val["action"] == "converted_to_fallback":
        gate = "🛡️ failed validation, converted to fallback"
    else:
        gate = "🛡️ safe fallback"
    st.caption(f"{label}  \n{gate}")

    if not show_details:
        return
    with st.expander("Retrieved evidence (top 3)"):
        for r in rec["results"]:
            cited = " · 📌 **cited**" if r["doc_id"] in ans["citations"] else ""
            dense = f" · cosine {r['dense']:.3f}" if r.get("dense") is not None else ""
            st.markdown(f"**#{r['rank']} {r['doc_id']}: {r['title']}**{cited}  \n"
                        f"<small>score {r['score']:.4f} · bm25 {r['bm25']:.2f} · term coverage {r['coverage']:.2f}{dense}</small>",
                        unsafe_allow_html=True)
            st.caption(r["chunk_text"])
        if rec.get("terms_not_in_kb"):
            st.caption("Question terms not found anywhere in the KB: " + ", ".join(f"`{t}`" for t in rec["terms_not_in_kb"]))
        st.caption(f"Retriever: `{rec['retriever']}`")
    with st.expander("Validation checks"):
        rows = []
        for cid, ok in val["checks"].items():
            mark = "✅" if ok is True else ("❌" if ok is False else "–")
            rows.append(f"| {cid} | {CHECK_LABELS.get(cid, cid)} | {mark} |")
        st.markdown("| check | what it verifies | result |\n|---|---|---|\n" + "\n".join(rows))
        for issue in val["issues"]:
            st.error(issue)


# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    mode = st.radio("Mode", list(MODE_LABELS), format_func=MODE_LABELS.get)
    retriever = st.selectbox("Retriever", ["auto", "hybrid", "bm25", "dense"],
                             help="auto = hybrid with OpenAI, BM25 offline")
    semantic = st.toggle("Reuse answers to similar questions", value=True,
                         help="Saves LLM credits. A reused answer still has to pass validation.")
    threshold = st.slider("Similarity threshold", 0.80, 0.99, 0.90, 0.01, disabled=not semantic)
    show_details = st.toggle("Show evidence & validation details", value=True)

    st.divider()
    st.subheader("📚 Knowledge base")
    uploaded = st.file_uploader("Use another kb_documents.json (optional)", type="json")
    kb_text = uploaded.getvalue().decode("utf-8") if uploaded else None

try:
    service = get_service(mode, retriever, kb_text, semantic, threshold)
except (InputError, OpenAIUnavailable, ValueError) as exc:
    st.error(f"Could not start the assistant: {exc}")
    st.stop()

with st.sidebar:
    st.caption(f"{len(service.docs)} documents · {len(service.chunks)} chunks  \n"
               f"mode `{service.mode}` · retriever `{service.method}`  \ngenerator `{service.generator_name}`")
    with st.expander("Browse documents"):
        for d in service.docs:
            st.markdown(f"**{d.doc_id}: {d.title}**")
            st.caption(d.text)

    examples = example_questions()
    if examples:
        st.divider()
        st.subheader("💡 Try a question")
        for i, q in enumerate(examples):
            if st.button(q, key=f"example-{i}", use_container_width=True):
                st.session_state.pending = q
    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []

# ----------------------------------------------------------------------------- chat
st.title("💬 Support Assistant")
st.caption("Answers come only from the knowledge base, with citations. "
           "If the evidence is weak, the assistant says so instead of guessing.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            render_answer(msg["payload"], show_details)

prompt = st.chat_input("Ask a support question…")
if not prompt and st.session_state.get("pending"):
    prompt = st.session_state.pop("pending")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Searching the knowledge base…"):
            try:
                n = sum(m["role"] == "user" for m in st.session_state.messages)
                payload = service.ask(prompt, query_id=f"chat-{n}")
            except Exception as exc:  # keep the UI alive on unexpected errors
                logging.exception("question failed")
                st.error(f"Something went wrong while answering: {exc}")
                payload = None
        if payload:
            render_answer(payload, show_details)
            st.session_state.messages.append({"role": "assistant", "payload": payload})

stats = service.stats()
with st.sidebar:
    st.divider()
    st.subheader("📊 Session usage")
    c1, c2, c3 = st.columns(3)
    c1.metric("API calls", stats["api_calls"])
    c2.metric("Cache hits", stats["exact_cache_hits"])
    c3.metric("Reused", stats["semantic_reuses"], help="Answers reused from similar questions")
