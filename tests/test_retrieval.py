from retrieval.hybrid_search import _reciprocal_rank_fusion


def test_rrf_favors_docs_ranked_high_in_both_lists():
    dense = ["a", "b", "c"]
    bm25 = ["b", "a", "d"]
    scores = _reciprocal_rank_fusion([dense, bm25])

    # "a" and "b" both appear near the top of both lists, so they should
    # outscore "c" and "d", which only appear once each.
    assert scores["a"] > scores["c"]
    assert scores["b"] > scores["d"]


def test_rrf_handles_empty_lists():
    scores = _reciprocal_rank_fusion([[], []])
    assert scores == {}


def test_rrf_single_list_preserves_order():
    scores = _reciprocal_rank_fusion([["x", "y", "z"]])
    assert scores["x"] > scores["y"] > scores["z"]
