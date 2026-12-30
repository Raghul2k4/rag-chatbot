"""Best-practice, working RAG engine for the Streamlit chatbot.

Design decisions (validated against this environment):

* Embeddings use ChromaDB's built-in ``DefaultEmbeddingFunction``
  (all-MiniLM-L6-v2 served through ONNX Runtime). This is the *same* model the
  previous code intended to use, but it runs fully offline after a one-time
  download, starts in ~1.5s, and needs no PyTorch/transformers stack. The old
  ``EmbeddingModel`` (torch) was loaded but never actually used by add/search.
* The vector store is persisted to disk so uploaded knowledge survives app
  restarts.
* Writes use ``upsert`` with deterministic ids -> re-processing the same file
  (which Streamlit does on every rerun) is idempotent instead of crashing with
  ``DuplicateIDError``.
* ``search`` returns a relevance score alongside each chunk so the UI can show
  how well each source matched.
"""

from __future__ import annotations

import hashlib
import os
from typing import Dict, List, Optional

import chromadb
import tiktoken
from pypdf import PdfReader


def _stable_id(*parts: str) -> str:
    """Deterministic id so identical inputs map to the same vector (upsert)."""
    return hashlib.md5("::".join(parts).encode("utf-8")).hexdigest()


class RAGEngine:
    """A small, dependency-light retrieval-augmented generation engine."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: str = "rag_documents",
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> None:
        self.persist_dir = persist_dir or os.getenv("CHROMA_DIR", "./chroma_store")
        self.collection_name = collection_name
        self.chunk_size = int(chunk_size or os.getenv("CHUNK_SIZE", "500"))
        self.chunk_overlap = int(chunk_overlap or os.getenv("CHUNK_OVERLAP", "50"))

        if self.chunk_overlap >= self.chunk_size:
            # Guard against pathological configs that would loop forever.
            self.chunk_overlap = max(0, self.chunk_size // 5)

        # Tokenizer for chunking (downloaded once, then cached on disk).
        self.encoding = tiktoken.get_encoding("cl100k_base")

        # Persistent, disk-backed client. Documents survive restarts.
        os.makedirs(self.persist_dir, exist_ok=True)
        self.client = chromadb.PersistentClient(path=self.persist_dir)

        # ChromaDB's default embedding function: offline ONNX all-MiniLM-L6-v2.
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    # ------------------------------------------------------------------ #
    # Chunking
    # ------------------------------------------------------------------ #
    def _chunk_text(self, text: str, source: str) -> List[Dict]:
        """Split ``text`` into overlapping token windows.

        Returns a list of ``{"text", "source", "chunk_index"}`` dicts.
        """
        text = (text or "").strip()
        if not text:
            return []

        tokens = self.encoding.encode(text)
        chunks: List[Dict] = []
        step = max(1, self.chunk_size - self.chunk_overlap)

        index = 0
        start = 0
        while start < len(tokens):
            end = start + self.chunk_size
            window = tokens[start:end]
            chunk_text = self.encoding.decode(window).strip()
            if chunk_text:
                chunks.append(
                    {"text": chunk_text, "source": source, "chunk_index": index}
                )
                index += 1
            if end >= len(tokens):
                break
            start += step
        return chunks


    # ------------------------------------------------------------------ #
    # Ingestion
    # ------------------------------------------------------------------ #
    def _ingest(self, text: str, source: str) -> int:
        chunks = self._chunk_text(text, source)
        if not chunks:
            return 0
        self.collection.upsert(
            ids=[_stable_id(source, str(c["chunk_index"])) for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[
                {"source": c["source"], "chunk_index": c["chunk_index"]}
                for c in chunks
            ],
        )
        return len(chunks)

    def add_pdf(self, file_path: str, source: Optional[str] = None) -> int:
        """Extract text from a PDF and index it. Returns the chunk count."""
        source = source or os.path.basename(file_path)
        reader = PdfReader(file_path)
        pages: List[str] = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                # Skip pages that fail to parse rather than aborting the file.
                pages.append("")
        text = "\n".join(pages)
        return self._ingest(text, source=source)

    def add_text(self, text: str, source: Optional[str] = None) -> int:
        """Index raw text. A unique source is derived when none is given so
        separate pastes never overwrite each other."""
        if source is None:
            # Content-hashed source: identical text dedupes, distinct text
            # gets its own namespace (fixes the old 'manual_input' collision).
            source = f"manual_{_stable_id(text)[:8]}"
        return self._ingest(text, source=source)

    # ------------------------------------------------------------------ #
    # Retrieval
    # ------------------------------------------------------------------ #
    def search(self, query: str, n_results: int = 5) -> List[Dict]:
        """Return the ``n_results`` most relevant chunks with a match score."""
        total = self.collection.count()
        if total == 0:
            return []

        n = max(1, min(n_results, total))
        results = self.collection.query(
            query_texts=[query],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        output: List[Dict] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            # Lower distance == more relevant. Convert to a 0..1-ish score for
            # display only; embeddings are cosine-normalised by the EF.
            score = 1.0 / (1.0 + float(dist)) if dist is not None else None
            output.append(
                {
                    "text": doc,
                    "source": (meta or {}).get("source", "unknown"),
                    "chunk_index": (meta or {}).get("chunk_index"),
                    "distance": float(dist) if dist is not None else None,
                    "score": score,
                }
            )
        return output

    # ------------------------------------------------------------------ #
    # Admin helpers
    # ------------------------------------------------------------------ #
    def get_stats(self) -> Dict:
        return {"total_chunks": self.collection.count()}

    def list_sources(self) -> List[str]:
        """Return the distinct source names currently indexed."""
        total = self.collection.count()
        if total == 0:
            return []
        got = self.collection.get(include=["metadatas"])
        sources = {
            (m or {}).get("source", "unknown") for m in got.get("metadatas", [])
        }
        return sorted(s for s in sources if s)

    def clear(self) -> None:
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
