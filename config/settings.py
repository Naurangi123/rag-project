"""
Central configuration for the RAG project.
All modules read settings from here instead of calling os.environ directly,
so there is exactly one place to change defaults or add new config.
"""
import os
from dotenv import load_dotenv

load_dotenv()


def _require(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(
            f"Missing required environment variable: {name}. "
            f"Copy .env.example to .env and fill it in."
        )
    return value


class Settings:
    # --- API keys ---
    OPENAI_API_KEY: str = _require("OPENAI_API_KEY")
    PINECONE_API_KEY: str = _require("PINECONE_API_KEY")

    # --- Vector store ---
    PINECONE_INDEX_NAME: str = os.environ.get("PINECONE_INDEX_NAME", "rag-project")
    NAMESPACE: str = os.environ.get("PINECONE_NAMESPACE", "default")

    # --- Models ---
    EMBEDDING_MODEL: str = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")
    EMBEDDING_DIMENSION: int = int(os.environ.get("EMBEDDING_DIMENSION", 1536))
    LLM_MODEL: str = os.environ.get("LLM_MODEL", "gpt-4o-mini")

    # --- Chunking ---
    CHUNK_SIZE: int = int(os.environ.get("CHUNK_SIZE", 500))
    CHUNK_OVERLAP: int = int(os.environ.get("CHUNK_OVERLAP", 50))

    # --- Retrieval ---
    TOP_K: int = int(os.environ.get("TOP_K", 5))


settings = Settings()
