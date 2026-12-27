"""Streamlit interface. Run: streamlit run app.py"""
import hashlib

import streamlit as st

from embeddings import Embedder
from llm_engine import MODEL
from rag_pipeline import RAGPipeline

st.set_page_config(page_title="Local Document Assistant", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    return Embedder()


def show_sources(result: dict):
    label = "Closest passages checked" if result["rejected"] else "Sources"
    pages = ", ".join(str(p) for p in sorted({s["page"] for s in result["sources"]}))
    with st.expander(f"{label} (pages {pages}) · {result['seconds']:.1f}s"):
        for s in result["sources"]:
            st.markdown(f"**Page {s['page']}** · similarity {s['score']:.2f}")
            st.text(s["text"])


state = st.session_state
state.setdefault("chat", [])
state.setdefault("rag", None)
state.setdefault("doc", None)

st.title("📄 On-Device Document Assistant")
st.caption(f"Runs locally with {MODEL}. Your document never leaves this computer.")

with st.sidebar:
    file = st.file_uploader("Upload a PDF", type="pdf")
    size = st.slider("Chunk size (words)", 100, 320, 180, 20)
    data = file.getvalue() if file else None
    key = (hashlib.sha256(data).hexdigest(), size) if data else None
    if state.doc and state.doc["key"] != key:  # file or setting changed
        state.doc, state.rag, state.chat = None, None, []
    if st.button("Process document", type="primary", disabled=not data):
        with st.status("Processing...") as status:
            try:
                rag = RAGPipeline(load_embedder())
                info = rag.index(data, chunk_size=size)
                state.rag, state.chat = rag, []
                state.doc = {"key": key, "name": file.name, **info}
                status.update(label="Document ready", state="complete")
            except Exception as exc:
                status.update(label="Processing failed", state="error")
                st.error(str(exc))
    if state.doc:
        d = state.doc
        st.subheader(d["name"])
        a, b, c = st.columns(3)
        a.metric("Pages", d["pages"])
        b.metric("Words", d["words"])
        c.metric("Chunks", d["chunks"])
        if d["pages"] < 40:
            st.warning("Under 40 pages. The assignment asks for at least 40.")
        if d["empty_pages"]:
            st.warning(f"{d['empty_pages']} page(s) have no extractable text.")
    if st.button("Clear chat"):
        state.chat = []

if not state.rag:
    st.info("Upload a PDF and click Process document.")

for turn in state.chat:
    st.chat_message("user").write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        show_sources(turn)

question = st.chat_input("Ask about the document", disabled=not state.rag)
if question:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                result = state.rag.ask(question)
            st.write(result["answer"])
            show_sources(result)
            state.chat.append({"question": question, **result})
        except Exception as exc:
            st.error(str(exc))
