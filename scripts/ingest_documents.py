"""
Run with: python -m scripts.ingest_documents data/raw
Loads every .txt/.pdf under the given directory, chunks, embeds, and
upserts into the vector store.
"""
import sys

from ingestion.pipeline import ingest_directory

if __name__ == "__main__":
    directory = sys.argv[1] if len(sys.argv) > 1 else "data/raw"
    ingest_directory(directory)
