"""
These tests mock out retrieval and generation so they run without real
API keys or network access — useful for CI. For true end-to-end testing
against live Pinecone/OpenAI, use scripts/query_test.py manually.
"""
from unittest.mock import patch

from rag.pipeline import answer


@patch("rag.pipeline.generate")
@patch("rag.pipeline.hybrid_search")
def test_answer_returns_response_with_sources(mock_hybrid_search, mock_generate):
    mock_hybrid_search.return_value = [
        {"id": "doc1-0", "text": "Acme was founded in 2015.", "source": "company_info.txt"}
    ]
    mock_generate.return_value = "Acme was founded in 2015."

    result = answer("When was Acme founded?")

    assert result.answer == "Acme was founded in 2015."
    assert "company_info.txt" in result.sources
    assert len(result.retrieved_chunks) == 1


@patch("rag.pipeline.hybrid_search")
def test_answer_handles_no_retrieved_chunks(mock_hybrid_search):
    mock_hybrid_search.return_value = []

    result = answer("Some question with no matching chunks")

    assert "don't have enough information" in result.answer.lower()
    assert result.sources == []
