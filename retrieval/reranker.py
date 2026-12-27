"""
Optional re-ranking step. Retrieval (dense/BM25/hybrid) is optimized for
recall over the whole corpus; a cross-encoder re-ranker then looks at
query+chunk pairs directly for much higher precision on the final shortlist.

Load the model on the first reranked query and reuse it across requests.
"""
from threading import Lock

_model = None
_lock = Lock()


class RerankerUnavailable(RuntimeError):
    """The cross-encoder dependency or model could not be loaded."""


def _get_model():
    global _model
    with _lock:
        if _model is None:
            try:
                from sentence_transformers import CrossEncoder

                _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except (ImportError, OSError, RuntimeError) as exc:
                raise RerankerUnavailable(
                    "Cannot load the reranker. Check installed dependencies and "
                    "model download access, or retry with use_reranker=false."
                ) from exc
    return _model


def rerank(query: str, results: list[dict], top_k: int = 5) -> list[dict]:
    """
    Re-scores a list of {id, text, source, ...} results against the query
    using a cross-encoder, and returns the top_k re-sorted by that score.
    """
    if not results:
        return []

    model = _get_model()
    pairs = [(query, r["text"]) for r in results]
    scores = model.predict(pairs)

    for r, score in zip(results, scores):
        r["rerank_score"] = float(score)

    reranked = sorted(results, key=lambda r: r["rerank_score"], reverse=True)
    return reranked[:top_k]
