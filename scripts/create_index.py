"""
Run once before your first ingestion: python -m scripts.create_index
"""
from retrieval.vector_store import create_index_if_not_exists

if __name__ == "__main__":
    create_index_if_not_exists()
