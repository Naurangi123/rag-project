"""
Prompt construction lives here so you can iterate on prompt wording without
touching pipeline logic. Keep prompts explicit about grounding rules —
this is the biggest lever against hallucination in a RAG system.
"""

SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the provided context.

Rules:
- If the answer is not contained in the context, say "I don't have enough information to answer that."
- Do not use outside knowledge, even if you know the answer.
- When possible, mention which source the answer came from.
- Be concise and direct."""


def build_context_block(chunks: list[dict]) -> str:
    """
    Formats retrieved chunks into a numbered context block with source tags,
    so the model can cite which chunk it drew from.
    """
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "unknown")
        text = chunk.get("text", "")
        parts.append(f"[{i}] (source: {source})\n{text}")
    return "\n\n".join(parts)


def build_rag_prompt(query: str, chunks: list[dict]) -> list[dict]:
    """Returns a chat-completions style messages list ready to send to the LLM."""
    context = build_context_block(chunks)
    user_message = f"""Context:
{context}

Question: {query}

Answer using only the context above."""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
