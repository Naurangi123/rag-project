"""
Splits documents into overlapping chunks. Uses tiktoken so chunk sizes are
measured in actual model tokens rather than characters or words, which
keeps chunks consistently sized regardless of content density.
"""
from dataclasses import dataclass, field

import tiktoken

from config.settings import settings
from ingestion.loaders import LoadedDocument

_encoding = None


def _get_encoding():
    """Lazy-loaded so importing this module never requires network access
    until you actually chunk something."""
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding("cl100k_base")
    return _encoding


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


def _split_tokens(tokens: list[int], size: int, overlap: int) -> list[list[int]]:
    if overlap >= size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + size
        chunks.append(tokens[start:end])
        if end >= len(tokens):
            break
        start = end - overlap
    return chunks


def chunk_document(
    doc: LoadedDocument,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Chunk]:
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    encoding = _get_encoding()
    tokens = encoding.encode(doc.text)
    token_chunks = _split_tokens(tokens, chunk_size, chunk_overlap)

    chunks = []
    for i, token_chunk in enumerate(token_chunks):
        text = encoding.decode(token_chunk).strip()
        if not text:
            continue
        chunks.append(
            Chunk(
                text=text,
                source=doc.source,
                chunk_index=i,
                metadata=doc.metadata,
            )
        )
    return chunks


def chunk_documents(docs: list[LoadedDocument], **kwargs) -> list[Chunk]:
    all_chunks: list[Chunk] = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc, **kwargs))
    return all_chunks
