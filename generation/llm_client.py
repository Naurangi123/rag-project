"""
Wraps the chat completion call. Swap providers (Anthropic, local model, etc.)
by editing only this file.
"""
from openai import OpenAI

from config.settings import settings

_client = OpenAI(api_key=settings.OPENAI_API_KEY)


def generate(messages: list[dict], temperature: float = 0.0) -> str:
    """
    Calls the LLM with the given chat messages and returns the text response.
    temperature=0.0 by default since RAG answers should be grounded and
    reproducible, not creative.
    """
    response = _client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content
