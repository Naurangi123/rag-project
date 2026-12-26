"""
Optional re-ranking step. Retrieval (dense/BM25/hybrid) is optimized for
recall over the whole corpus; a cross-encoder re-ranker then looks at
query+chunk pairs directly for much higher precision on the final shortlist.

This is intentionally optional and lazy-loaded (sentence-transformers is a
heavier dependency) — only import/use it if you install
`sentence-transformers` and call rerank() explicitly.
"""

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder

        # A small, fast, well-regarded cross-encoder for reranking.
        _model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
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
