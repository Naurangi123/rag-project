from ingestion.chunking import chunk_document
from ingestion.loaders import load_string


def test_chunk_document_produces_chunks():
    doc = load_string("word " * 1000, source="test.txt")
    chunks = chunk_document(doc, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk.source == "test.txt"
        assert chunk.text.strip() != ""


def test_chunk_document_short_text_single_chunk():
    doc = load_string("This is a short sentence.", source="short.txt")
    chunks = chunk_document(doc, chunk_size=500, chunk_overlap=50)
    assert len(chunks) == 1
    assert "short sentence" in chunks[0].text


def test_chunk_overlap_must_be_smaller_than_size():
    doc = load_string("word " * 100, source="test.txt")
    try:
        chunk_document(doc, chunk_size=50, chunk_overlap=50)
        assert False, "expected ValueError"
    except ValueError:
        pass
