"""
Orchestrates the full ingestion flow: load raw files -> chunk -> embed ->
upsert into the vector store. This is the function scripts/ingest_documents.py
calls; keep it the single entry point so ingestion logic never gets
duplicated between the CLI and, say, a future Django/Celery task.
"""
from tqdm import tqdm

from ingestion.chunking import chunk_documents
from ingestion.embedder import embed_texts
from ingestion.loaders import load_directory
from retrieval.vector_store import upsert_chunks


def ingest_directory(dir_path: str, batch_size: int = 100) -> int:
    """
    Loads every supported file under dir_path, chunks it, embeds the chunks,
    and upserts them into the configured Pinecone index.
    Returns the number of chunks upserted.
    """
    print(f"Loading documents from {dir_path} ...")
    docs = load_directory(dir_path)
    if not docs:
        print("No documents found. Check the path and file extensions (.txt, .pdf).")
        return 0
    print(f"Loaded {len(docs)} document(s)/page(s).")

    chunks = chunk_documents(docs)
    print(f"Split into {len(chunks)} chunk(s).")

    total_upserted = 0
    for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding + upserting"):
        batch = chunks[i : i + batch_size]
        texts = [c.text for c in batch]
        vectors = embed_texts(texts)
        upsert_chunks(batch, vectors)
        total_upserted += len(batch)

    print(f"Done. Upserted {total_upserted} chunk(s).")
    return total_upserted
