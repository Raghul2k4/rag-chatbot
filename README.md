# 🤖 RAG Chatbot

A production-minded Retrieval-Augmented Generation (RAG) chatbot with a
[Streamlit](https://streamlit.io) front-end. Upload PDFs or paste text, then ask
questions that are answered **only** from your documents.

## How it works

```
question ──► embed query ──► vector search (top-K chunks) ──► prompt ──► LLM ──► streamed answer
                ▲
   PDFs / text ──► chunk (tiktoken, overlapping) ──► embed & store (ChromaDB)
```

* **Embeddings:** ChromaDB's built-in `DefaultEmbeddingFunction`
  (`all-MiniLM-L6-v2` via ONNX Runtime). No PyTorch/transformers required; the
  model downloads once and then runs fully offline.
* **Vector store:** ChromaDB, persisted to `./chroma_store` so uploaded
  knowledge survives app restarts.
* **Chunking:** overlapping token windows (`tiktoken`, `cl100k_base`).
* **LLM:** any OpenAI-compatible chat endpoint via [OpenRouter](https://openrouter.ai).

## Setup

```bash
# 1. (recommended) create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux

# 2. install dependencies
pip install -r requirements.txt

# 3. configure secrets
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux
# then edit .env and set OPENROUTER_API_KEY
```

### Environment variables (`.env`)

| Variable | Default | Description |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | — | **Required.** Your OpenRouter API key. |
| `OPENROUTER_MODEL` | `google/gemini-2.0-flash-exp:free` | Chat model id. |
| `CHUNK_SIZE` | `500` | Tokens per chunk. |
| `CHUNK_OVERLAP` | `50` | Overlapping tokens between chunks. |
| `TOP_K` | `4` | Chunks retrieved per question. |
| `CHROMA_DIR` | `./chroma_store` | Vector-store directory. |
| `TEMPERATURE` | `0.2` | Sampling temperature. |
| `SYSTEM_PROMPT` | built-in default | Override the system prompt. |

You can also paste the API key directly into the sidebar at runtime.

## Run

```bash
streamlit run app.py
```

Then open the printed URL (default http://localhost:8501).

## Using it

1. Add knowledge:
   * **Upload PDFs** in the sidebar, or
   * **Paste raw text** under “Or add raw text”.
2. Ask a question in the chat box.
3. Expand **📚 Sources** under any answer to see the retrieved chunks and their
   match scores.

## Tests

```bash
python test_rag.py
```

Runs 21 checks covering chunking, ingestion, idempotent re-ingestion (the
Streamlit rerun case), persistence, retrieval, and prompt building. It uses a
throwaway vector-store directory and does not touch the app's real store.

## Project layout

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI, streaming chat, source display. |
| `rag_engine.py` | Chunking, embedding, vector store, retrieval. |
| `prompts.py` | System prompt + message assembly. |
| `test_rag.py` | Standalone end-to-end tests. |
| `requirements.txt` | Python dependencies. |
| `.env.example` | Configuration template. |
