"""Streamlit front-end for the RAG chatbot.

Improvements over the previous version:

* Uploaded files are tracked by name+size in session state so Streamlit's
  automatic reruns never re-ingest the same document twice (the old code would
  crash with ChromaDB's DuplicateIDError on the second rerun).
* Assistant answers are streamed token-by-token via ``st.write_stream``.
* Retrieved sources are shown with a relevance score and a copyable excerpt.
* A "Top K" slider controls how many chunks are retrieved per question.
* PDFs are written to a temporary directory instead of the project root.
"""

import os
import tempfile
from typing import Dict, List

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from rag_engine import RAGEngine
from prompts import (
    DEFAULT_SYSTEM_PROMPT,
    build_messages,
    load_system_prompt,
)

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")


# --------------------------------------------------------------------------- #
# Session state bootstrap
# --------------------------------------------------------------------------- #
if "rag" not in st.session_state:
    st.session_state.rag = RAGEngine()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "api_key" not in st.session_state:
    st.session_state.api_key = os.getenv("OPENROUTER_API_KEY", "")
if "model" not in st.session_state:
    st.session_state.model = os.getenv(
        "OPENROUTER_MODEL", "google/gemini-2.0-flash-exp:free"
    )
if "system_prompt" not in st.session_state:
    st.session_state.system_prompt = load_system_prompt()
if "temperature" not in st.session_state:
    st.session_state.temperature = float(os.getenv("TEMPERATURE", "0.2"))
if "top_k" not in st.session_state:
    st.session_state.top_k = int(os.getenv("TOP_K", "4"))
# Names/sizes of files already ingested this session -> prevents duplicate adds.
if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()


# --------------------------------------------------------------------------- #
# LLM call
# --------------------------------------------------------------------------- #
def stream_openrouter_response(
    messages: List[Dict],
    model: str,
    api_key: str,
    temperature: float = 0.2,
):
    """Yield text chunks from OpenRouter for streaming into the UI.

    Returns the error string (as a single chunk) instead of raising so the chat
    never breaks the render loop.
    """
    if not api_key:
        yield "⚠️ Please enter your OpenRouter API key in the sidebar."
        return

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            # The first content chunk often has empty choices; guard for that.
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content
    except Exception as exc:  # surface the error but keep the chat alive
        yield f"\n\n❌ Error contacting the model: {exc}"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Settings")

    api_key = st.text_input(
        "OpenRouter API Key", value=st.session_state.api_key, type="password"
    )
    st.session_state.api_key = api_key

    model = st.text_input("Model", value=st.session_state.model)
    st.session_state.model = model

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=st.session_state.temperature,
        step=0.05,
        help="Lower values make RAG answers more deterministic and grounded.",
    )
    st.session_state.temperature = temperature

    top_k = st.slider(
        "Top K (chunks retrieved)",
        min_value=1,
        max_value=10,
        value=st.session_state.top_k,
        step=1,
        help="How many document chunks to feed into the model for each question.",
    )
    st.session_state.top_k = top_k

    st.divider()
    st.subheader("🧠 System Prompt")
    st.caption("Controls the model's behaviour and how it uses retrieved context.")
    if st.button("↩️ Reset to default"):
        st.session_state.system_prompt = DEFAULT_SYSTEM_PROMPT
        st.rerun()
    st.text_area("System prompt", key="system_prompt", height=220)

    st.divider()
    st.subheader("📄 Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs", type=["pdf"], accept_multiple_files=True
    )
    if uploaded_files:
        newly_added = 0
        for uploaded_file in uploaded_files:
            # Unique key per file content; skip if already ingested this session.
            file_key = f"{uploaded_file.name}:{uploaded_file.size}"
            if file_key in st.session_state.processed_files:
                continue
            with tempfile.TemporaryDirectory() as tmp_dir:
                temp_path = os.path.join(tmp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                chunks = st.session_state.rag.add_pdf(
                    temp_path, source=uploaded_file.name
                )
            st.session_state.processed_files.add(file_key)
            newly_added += 1
            st.toast(f"Indexed {uploaded_file.name}: {chunks} chunks", icon="✅")
        if newly_added == 0:
            st.caption("These files are already indexed.")

    with st.expander("Or add raw text"):
        raw_text = st.text_area("Paste text here", height=180)
        if st.button("Add text") and raw_text.strip():
            chunks = st.session_state.rag.add_text(raw_text)
            st.toast(f"Added text: {chunks} chunks", icon="✅")

    st.divider()
    stats = st.session_state.rag.get_stats()
    st.metric("Total Chunks", stats["total_chunks"])

    sources = st.session_state.rag.list_sources()
    with st.expander(f"Indexed sources ({len(sources)})"):
        if sources:
            for src in sources:
                st.caption(f"• {src}")
        else:
            st.caption("No documents yet.")

    if st.button("🗑️ Clear All Documents"):
        st.session_state.rag.clear()
        st.session_state.processed_files = set()
        st.toast("Cleared all documents", icon="🗑️")

    st.divider()
    if st.button("🆕 New Chat"):
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------------------------------- #
# Main chat area
# --------------------------------------------------------------------------- #
st.title("🤖 RAG Chatbot")
st.caption(f"Powered by OpenRouter | Model: {st.session_state.model}")

# Render existing conversation.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


if user_input := st.chat_input("Ask a question..."):
    if not st.session_state.api_key:
        st.error("Please enter your OpenRouter API key in the sidebar.")
        st.stop()

    # Persist + display the user turn.
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Retrieve relevant context (history slice excludes the just-added turn;
    # build_messages injects the templated question itself).
    context_docs = st.session_state.rag.search(
        user_input, n_results=st.session_state.top_k
    )
    history = st.session_state.messages[:-1]
    request_messages = build_messages(
        history=history,
        question=user_input,
        documents=context_docs,
        system_prompt=st.session_state.system_prompt,
    )

    with st.chat_message("assistant"):
        if not context_docs:
            st.info(
                "No matching documents found — answering without retrieval context.",
                icon="ℹ️",
            )
        # Stream the answer and keep the full text for session state.
        stream = stream_openrouter_response(
            request_messages,
            st.session_state.model,
            st.session_state.api_key,
            st.session_state.temperature,
        )
        response = st.write_stream(stream)

        if context_docs:
            with st.expander("📚 Sources"):
                for i, doc in enumerate(context_docs, start=1):
                    score = doc.get("score")
                    score_txt = f" · match {score:.2f}" if score is not None else ""
                    st.markdown(f"**{i}. {doc['source']}**{score_txt}")
                    st.text(
                        doc["text"][:500] + ("..." if len(doc["text"]) > 500 else "")
                    )
                    st.divider()

    st.session_state.messages.append({"role": "assistant", "content": response})
