"""End-to-end tests for the RAG engine and prompt builder.

Run with:  python test_rag.py
(No pytest required; exits non-zero on the first failure.)

Uses a throwaway ChromaDB directory so it never touches the app's real store.
"""

import os
import sys
import tempfile

# Make sure the app modules are importable when run from the project root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rag_engine import RAGEngine, _stable_id  # noqa: E402
from prompts import (  # noqa: E402
    DEFAULT_SYSTEM_PROMPT,
    build_context_text,
    build_messages,
    load_system_prompt,
)

FAILURES = []


def check(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    if not condition:
        FAILURES.append(name)


def main():
    tmp = tempfile.mkdtemp(prefix="rag_test_")
    eng = RAGEngine(persist_dir=tmp, chunk_size=40, chunk_overlap=10)

    # --- stable id -------------------------------------------------------- #
    check("stable_id deterministic", _stable_id("a", "b") == _stable_id("a", "b"))
    check("stable_id varies with input", _stable_id("a") != _stable_id("b"))

    # --- chunking --------------------------------------------------------- #
    long_text = "The quick brown fox jumps over the lazy dog. " * 20
    chunks = eng._chunk_text(long_text, source="doc1")
    check("chunking produces chunks", len(chunks) > 1)
    check("chunk indices sequential", [c["chunk_index"] for c in chunks] == list(range(len(chunks))))
    check("empty text -> no chunks", eng._chunk_text("   ", "x") == [])

    # --- ingestion + retrieval ------------------------------------------- #
    eng.add_text("Paris is the capital of France.", source="geo")
    eng.add_text("Cats are domesticated mammals that purr.", source="animals")
    check("stats reflect 2 sources", len(eng.list_sources()) == 2)

    res = eng.search("What is the capital of France?", n_results=2)
    check("search returns results", len(res) >= 1)
    check("top hit is the France doc", res and "Paris" in res[0]["text"])
    check("results carry a score", res and res[0]["score"] is not None)

    # --- idempotent upsert (the Streamlit rerun case) -------------------- #
    before = eng.get_stats()["total_chunks"]
    eng.add_text("Paris is the capital of France.", source="geo")
    after = eng.get_stats()["total_chunks"]
    check("re-adding same source is idempotent", before == after)

    # --- distinct pastes get distinct sources ---------------------------- #
    eng.add_text("Dogs bark and are loyal companions.")
    eng.add_text("Whales are large marine mammals.")
    check("distinct pastes -> distinct sources", len(eng.list_sources()) == 4)

    # --- persistence across instances ------------------------------------ #
    expected_total = eng.get_stats()["total_chunks"]
    eng2 = RAGEngine(persist_dir=tmp, chunk_size=40, chunk_overlap=10)
    check("persistence survives re-init", eng2.get_stats()["total_chunks"] == expected_total)
    check("persisted retrieval works",
          "Paris" in eng2.search("capital of France?", n_results=1)[0]["text"])

    # --- search on empty store ------------------------------------------- #
    eng2.clear()
    check("clear empties store", eng2.get_stats()["total_chunks"] == 0)
    check("search on empty store returns []", eng2.search("anything") == [])

    # --- prompt builder --------------------------------------------------- #
    check("load_system_prompt default", load_system_prompt("") == DEFAULT_SYSTEM_PROMPT)
    ctx = build_context_text([{"source": "geo", "text": "Paris is capital."}])
    check("context includes source", "[Source: geo]" in ctx and "Paris" in ctx)
    msgs = build_messages(
        history=[{"role": "user", "content": "hi"}],
        question="capital?",
        documents=[{"source": "geo", "text": "Paris"}],
    )
    check("messages start with system", msgs[0]["role"] == "system")
    check("history preserved", any(m["content"] == "hi" for m in msgs))
    check("last turn is templated user", msgs[-1]["role"] == "user" and "<context>" in msgs[-1]["content"])
    check("empty context still builds", "<context>" in build_messages([], "q", [])[-1]["content"])

    print("\n" + ("ALL TESTS PASSED" if not FAILURES else f"FAILURES: {FAILURES}"))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
