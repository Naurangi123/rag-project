"""
Combines dense (semantic) and BM25 (keyword) retrieval. Since a single
Pinecone document-schema search can only rank by one score_by type at a
time, hybrid here means: run both searches, then merge with weighted
reciprocal-rank fusion. This is the standard, DB-agnostic way to combine
two ranked lists without needing the DB to support fused scoring natively.
"""
from ingestion.embedder import embed_query
from retrieval.vector_store import bm25_search, dense_search


def _reciprocal_rank_fusion(
    result_lists: list[list[str]], k: int = 60
) -> dict[str, float]:
    """
    Standard RRF: score(doc) = sum(1 / (k + rank)) across every ranked list
    the doc appears in. k=60 is the commonly used default from the original
    RRF paper; it dampens the impact of any single list's top rank.
    """
    scores: dict[str, float] = {}
    for result_list in result_lists:
        for rank, doc_id in enumerate(result_list):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


def hybrid_search(query: str, top_k: int = 5, filter: dict | None = None) -> list[dict]:
    """
    Runs dense + BM25 search in parallel-ish fashion (sequential calls here
    for simplicity), fuses rankings, and returns the top_k merged results
    with their original text/source metadata.
    """
    query_vector = embed_query(query)

    dense_results = dense_search(query_vector, top_k=top_k * 2, filter=filter)
    bm25_results = bm25_search(query, top_k=top_k * 2, filter=filter)

    dense_ids = [m._id for m in dense_results.matches]
    bm25_ids = [m._id for m in bm25_results.matches]

    fused_scores = _reciprocal_rank_fusion([dense_ids, bm25_ids])

    # Build a lookup so we can attach text/source back onto the fused ranking
    lookup = {m._id: m for m in dense_results.matches}
    lookup.update({m._id: m for m in bm25_results.matches})

    ranked_ids = sorted(fused_scores, key=lambda doc_id: fused_scores[doc_id], reverse=True)

    results = []
    for doc_id in ranked_ids[:top_k]:
        match = lookup[doc_id]
        results.append(
            {
                "id": doc_id,
                "text": getattr(match, "text", ""),
                "source": getattr(match, "source", ""),
                "fused_score": fused_scores[doc_id],
            }
        )
    return results
