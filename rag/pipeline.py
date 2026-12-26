"""
The single entry point for asking a question against your knowledge base.
Every caller — CLI script, API route, tests — should go through
`answer()` rather than re-implementing retrieval + generation themselves.
"""
from dataclasses import dataclass, field

from config.settings import settings
from generation.llm_client import generate
from generation.prompt_templates import build_rag_prompt
from retrieval.hybrid_search import hybrid_search


@dataclass
class RAGResponse:
    answer: str
    sources: list[str] = field(default_factory=list)
    retrieved_chunks: list[dict] = field(default_factory=list)


def answer(query: str, top_k: int | None = None, use_reranker: bool = False) -> RAGResponse:
    """
    Runs the full RAG flow: retrieve relevant chunks (hybrid dense + BM25),
    optionally re-rank them, build a grounded prompt, and generate an answer.
    """
    top_k = top_k or settings.TOP_K

    chunks = hybrid_search(query, top_k=top_k * 2 if use_reranker else top_k)

    if use_reranker:
        from retrieval.reranker import rerank

        chunks = rerank(query, chunks, top_k=top_k)

    if not chunks:
        return RAGResponse(
            answer="I don't have enough information to answer that.",
            sources=[],
            retrieved_chunks=[],
        )

    messages = build_rag_prompt(query, chunks)
    response_text = generate(messages)

    sources = sorted(set(c.get("source", "unknown") for c in chunks))
    return RAGResponse(answer=response_text, sources=sources, retrieved_chunks=chunks)
