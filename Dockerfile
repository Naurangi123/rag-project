# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 \
    && pip install -r requirements.txt \
    && python -c "from sentence_transformers import CrossEncoder"

COPY api ./api
COPY config ./config
COPY generation ./generation
COPY ingestion ./ingestion
COPY rag ./rag
COPY retrieval ./retrieval
COPY data ./data

RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8002

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8002"]
