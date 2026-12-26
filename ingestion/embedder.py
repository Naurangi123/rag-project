"""
Thin wrapper around the embedding API. Keeping this isolated means you can
swap OpenAI for Cohere, a local sentence-transformers model, etc. by editing
only this file — nothing else in the project needs to know the difference.
"""
from openai import OpenAI

from config.settings import settings

_client = OpenAI(api_key=settings.OPENAI_API_KEY)

_BATCH_SIZE = 100  # OpenAI accepts up to 2048 inputs per call; keep batches modest


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embeds a list of strings, batching requests to stay within API limits."""
    if not texts:
        return []

    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), _BATCH_SIZE):
        batch = texts[i : i + _BATCH_SIZE]
        response = _client.embeddings.create(model=settings.EMBEDDING_MODEL, input=batch)
        all_embeddings.extend([item.embedding for item in response.data])
    return all_embeddings


def embed_query(text: str) -> list[float]:
    """Embeds a single query string."""
    return embed_texts([text])[0]
