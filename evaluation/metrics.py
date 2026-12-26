"""
Simple, dependency-light evaluation metrics to start with. Swap in RAGAS or
TruLens later for more rigorous faithfulness/relevance scoring — these
functions are intentionally easy to understand and debug first.
"""
from rag.pipeline import RAGResponse


def retrieval_hit(response: RAGResponse, expected_source_contains: str) -> bool:
    """True if any retrieved chunk's source matches the expected source hint."""
    return any(expected_source_contains.lower() in s.lower() for s in response.sources)


def answer_contains(response: RAGResponse, expected_substring: str) -> bool:
    """True if the generated answer contains the expected substring (case-insensitive)."""
    return expected_substring.lower() in response.answer.lower()


def evaluate_case(response: RAGResponse, case: dict) -> dict:
    return {
        "question": case["question"],
        "retrieval_hit": retrieval_hit(response, case.get("expected_source_contains", "")),
        "answer_correct": answer_contains(response, case.get("expected_answer_contains", "")),
        "generated_answer": response.answer,
        "sources": response.sources,
    }


def summarize(results: list[dict]) -> dict:
    total = len(results)
    if total == 0:
        return {"total": 0}
    return {
        "total": total,
        "retrieval_hit_rate": sum(r["retrieval_hit"] for r in results) / total,
        "answer_accuracy": sum(r["answer_correct"] for r in results) / total,
    }
