"""Centralized prompt definitions for the RAG chatbot.

Keeping the system prompt in one place makes it easy to review, override via
environment variables, or tune from the Streamlit sidebar.
"""

import os
from typing import Dict, List, Optional

DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using the \
retrieved documents provided inside the <context> block.

Rules:
1. Base your answer ONLY on the content inside the <context> block.
2. If the context does not contain enough information to answer, reply exactly with: \
"I could not find this information in the uploaded documents."
3. Never invent facts, sources, or quotations that are not in the <context> block.
4. If the context is empty, say that no documents have been added yet.
5. When you use information from a source, cite it inline like [Source: <name>] \
so the user can verify it.
6. Be concise, well structured, and use Markdown formatting.
"""

# Separator used to delimit documents in the context block.
SOURCE_SEPARATOR = "\n\n---\n\n"


def load_system_prompt(env_value: Optional[str] = None) -> str:
    """Resolve the system prompt.

    Precedence: explicit ``env_value`` > ``SYSTEM_PROMPT`` env var > default.
    A blank/whitespace-only value falls through to the default so the assistant
    never ends up without instructions.
    """
    candidate = env_value if env_value is not None else os.getenv("SYSTEM_PROMPT", "")
    candidate = (candidate or "").strip()
    return candidate or DEFAULT_SYSTEM_PROMPT


def build_context_text(documents: List[Dict]) -> str:
    """Join retrieved documents into a single delimited context string."""
    if not documents:
        return ""
    return SOURCE_SEPARATOR.join(
        f"[Source: {doc.get('source', 'unknown')}]\n{doc.get('text', '')}"
        for doc in documents
    )


def build_user_content(question: str, documents: List[Dict]) -> str:
    """Build the current user turn from the question plus retrieved context."""
    context_text = build_context_text(documents)
    if not context_text:
        return f"<context>\n\n</context>\n\nQuestion: {question}"
    return f"<context>\n{context_text}\n</context>\n\nQuestion: {question}"


def build_messages(
    history: List[Dict],
    question: str,
    documents: List[Dict],
    system_prompt: Optional[str] = None,
) -> List[Dict]:
    """Assemble the full message list for the LLM.

    Returns brand new dicts for every turn so the caller's session state is
    never mutated by the context injection.
    """
    messages: List[Dict] = [
        {"role": "system", "content": load_system_prompt(system_prompt)}
    ]
    for message in history:
        role = message.get("role")
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": message.get("content", "")})
    messages.append({"role": "user", "content": build_user_content(question, documents)})
    return messages
