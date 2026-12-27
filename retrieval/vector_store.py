"""
Owns the Pinecone client, index creation, and the raw upsert/search calls.
Nothing outside this file should talk to Pinecone directly — that keeps a
future swap to another vector DB (Weaviate, Qdrant, pgvector...) to a
single-file change.
"""
import time
from functools import lru_cache
from types import SimpleNamespace

from pinecone import Pinecone, SchemaBuilder

from config.settings import settings
from ingestion.chunking import Chunk

_pc = Pinecone(api_key=settings.PINECONE_API_KEY)


def create_index_if_not_exists() -> None:
    """
    Creates the document-schema index with a BM25-enabled text field and a
    dense vector field, so the same index supports both keyword and
    semantic search (see full-text-search + hybrid patterns).
    """
    existing = [idx.name for idx in _pc.indexes.list()]
    if settings.PINECONE_INDEX_NAME in existing:
        print(f"Index '{settings.PINECONE_INDEX_NAME}' already exists.")
        return

    schema = (
        SchemaBuilder()
        .add_string_field(name="text", full_text_search={"language": "en"})
        .add_dense_vector_field(
            name="embedding",
            dimension=settings.EMBEDDING_DIMENSION,
            metric="cosine",
        )
        .build()
    )

    print(f"Creating index '{settings.PINECONE_INDEX_NAME}' ...")
    _pc.indexes.create(name=settings.PINECONE_INDEX_NAME, schema=schema)

    # Wait for the index to become ready before anyone tries to upsert/search.
    while not _pc.indexes.describe(name=settings.PINECONE_INDEX_NAME).status.ready:
        time.sleep(2)
    print("Index is ready.")


@lru_cache(maxsize=1)
def get_index():
    """Only the project's document schema has named embedding and text fields."""
    info = _pc.indexes.describe(name=settings.PINECONE_INDEX_NAME)
    documents = {"embedding", "text"}.issubset(info.schema.fields)
    return _pc.Index(host=info.host), documents


def upsert_chunks(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    """Store text and provenance alongside each embedding."""
    index, documents = get_index()
    records = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        page = chunk.metadata.get("page")
        prefix = chunk.source if page is None else f"{chunk.source}-page-{page}"
        doc_id = f"{prefix}-{chunk.chunk_index}"
        fields = {**chunk.metadata, "text": chunk.text, "source": chunk.source}
        if documents:
            records.append({"_id": doc_id, "embedding": vector, **fields})
        else:
            records.append({"id": doc_id, "values": vector, "metadata": fields})
    if documents:
        index.documents.upsert(namespace=settings.NAMESPACE, documents=records)
    else:
        index.upsert(namespace=settings.NAMESPACE, vectors=records)


def dense_search(query_vector: list[float], top_k: int, filter: dict | None = None):
    """Semantic search ranked by embedding similarity."""
    index, documents = get_index()
    if not documents:
        response = index.query(
            namespace=settings.NAMESPACE, vector=query_vector, top_k=top_k,
            filter=filter, include_metadata=True,
        )
        # Match the document fields consumed by reciprocal rank fusion.
        return SimpleNamespace(matches=[
            SimpleNamespace(
                _id=m.id, text=(m.metadata or {}).get("text", ""),
                source=(m.metadata or {}).get("source", ""),
            )
            for m in response.matches
        ])
    return index.documents.search(
        namespace=settings.NAMESPACE,
        top_k=top_k,
        score_by=[{"type": "dense_vector", "fields": ["embedding"], "values": query_vector}],
        filter=filter,
        include_fields=["text", "source"],
    )


def bm25_search(query_text: str, top_k: int, filter: dict | None = None):
    """Keyword/BM25 search over the 'text' field."""
    index, documents = get_index()
    if not documents:
        return SimpleNamespace(matches=[])
    return index.documents.search(
        namespace=settings.NAMESPACE,
        top_k=top_k,
        score_by=[{"type": "text", "fields": ["text"], "query": query_text}],
        filter=filter,
        include_fields=["text", "source"],
    )
