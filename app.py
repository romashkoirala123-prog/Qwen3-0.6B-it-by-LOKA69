import os
from typing import Dict, List

import streamlit as st
from pypdf import PdfReader

from model import LocalSafetensorsModel
from vector_store import VectorStore

DB_PATH = "vectors.db"
DEFAULT_MODEL_PATH = os.getenv("LOKA69/Qwen3-0.6B-it-student")


@st.cache_resource
def load_vector_store() -> VectorStore:
    return VectorStore(db_path=DB_PATH)


@st.cache_resource
def load_model(model_path: str) -> LocalSafetensorsModel:
    return LocalSafetensorsModel(model_path_or_id=model_path)


def extract_text(uploaded_file) -> str:
    if uploaded_file.name.lower().endswith(".pdf"):
        reader = PdfReader(uploaded_file)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.read().decode("utf-8", errors="ignore")


def build_messages(
    history: list[dict[str, str]],
    hits: list[dict],
) -> list[dict[str, str]]:
    question = history[-1]["content"]
    if not hits:
        return [{"role": "user", "content": "Reply only: No documents are indexed."}]

    context = "\n\n".join(
        f"Excerpt {i + 1}:\n{h['content']}" for i, h in enumerate(hits)
    )
    grounded_prompt = (
        "Answer the question using ONLY the excerpts below. "
        "Do NOT add outside facts. "
        'If the excerpts do not contain the answer, say "Not found in the manual."\n\n'
        f"{context}\n\n"
        f"Question: {question}"
    )
    return [{"role": "user", "content": grounded_prompt}]


st.set_page_config(page_title="Local RAG Chatbot", layout="wide")
st.title("Local RAG Chatbot (sqlite-vec + .safetensors)")

store = load_vector_store()

with st.sidebar:
    st.header("Model")
    model_path = st.text_input(
        "Model Folder or HF Repo ID",
        value=DEFAULT_MODEL_PATH,
        help="Path to the directory containing your .safetensors, config.json, and tokenizer files.",
    )

    st.header("Retrieval & Generation")
    top_k = st.slider("Retrieved chunks (k)", 1, 8, 3)
    temperature = st.slider("Temperature", 0.0, 1.2, 0.3, 0.1)
    max_tokens = st.slider("Max tokens", 64, 1024, 256, 64)

    st.header("Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload .txt, .md, or .pdf",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )
    if st.button("Index Files") and uploaded_files:
        added = 0
        with st.spinner("Embedding and indexing into sqlite-vec..."):
            for f in uploaded_files:
                added += store.add_document(f.name, extract_text(f))
        st.success(f"Indexed {added} chunks.")

    chunk_count = store.count()
    sources = store.list_sources()
    st.caption(f"Stored chunks: {chunk_count} across {len(sources)} file(s)")
    if sources:
        with st.expander("Indexed Files"):
            for s in sources:
                st.write(f"- {s}")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat"):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("Clear DB"):
            store.clear()
            st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    hits = store.search(prompt, top_k=top_k) if chunk_count > 0 else []
    llm_messages = build_messages(st.session_state.messages, hits)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Loading model..."):
                model = load_model(model_path)

            reply = st.write_stream(
                model.stream_chat(
                    messages=llm_messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            )
            if hits:
                with st.expander("Retrieved Sources"):
                    for h in hits:
                        st.markdown(
                            f"**{h['source']}** (`dist={h['distance']:.3f}`)\n\n{h['content']}"
                        )
            st.session_state.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            st.error(f"Error: {e}")