# RAG Project — Starter Kit

A beginner-to-advanced Retrieval-Augmented Generation (RAG) pipeline using
OpenAI embeddings + chat completions and Pinecone as the vector store, with
hybrid (dense + BM25) retrieval, optional re-ranking, evaluation tooling,
and a FastAPI service layer.

## Architecture

```
Documents -> Loaders -> Chunking -> Embeddings -> Vector Store (Pinecone)
                                                          |
User Query -> Embed Query -> Hybrid Search (dense + BM25) -> [Rerank]
                                                          |
                                          Prompt Template -> LLM -> Answer
```

## 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy the env file and fill in your keys:

```bash
cp .env.example .env
```

Edit `.env`:
```
OPENAI_API_KEY=sk-...
PINECONE_API_KEY=pcsk-...
```

## 2. Create the vector index (one time)

```bash
python -m scripts.create_index
```

## 3. Ingest documents

Drop `.txt` or `.pdf` files into `data/raw/` (a sample file is already
there), then run:

```bash
python -m scripts.ingest_documents data/raw
```

This loads → chunks → embeds → upserts every file it finds.

## 4. Query interactively

```bash
python -m scripts.query_test
```

```
> When was Acme Robotics founded?
Answer: Acme Robotics was founded in 2015 [source: sample_company_info.txt].
Sources: ['sample_company_info.txt']
```

## 5. Run as an API

```bash
uvicorn api.main:app --reload
```

Then:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "When was Acme Robotics founded?"}'
```

### Docker

Docker Compose reads the API keys and configuration from your existing `.env`
file; do not put secrets in the image. Build and start the API with:

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`, including
`GET /health`. Open http://localhost:8000/docs, expand `POST /ingest`, click
**Try it out**, choose a TXT or PDF file, and click **Execute**. Alternatively,
send the file as multipart form data with curl (use `curl.exe` in PowerShell).

```bash
curl -F "file=@data/raw/sample_company_info.txt" http://localhost:8000/ingest
```

Stop it with `docker compose down`.

## 6. Evaluate

Edit `evaluation/eval_set.json` with real questions/expected answers for
your data, then:

```bash
python -m evaluation.run_eval
```

## 7. Run tests

```bash
pytest
```

(Pipeline tests are mocked so they run without live API calls; retrieval
and chunking tests are fully self-contained.)

## Beginner → Advanced path

| Level | What to do |
|---|---|
| **Beginner** | Get the sample document ingested and query it via `scripts/query_test.py`. Understand the load → chunk → embed → search → generate flow. |
| **Intermediate** | Swap in your own documents. Tune `CHUNK_SIZE`/`CHUNK_OVERLAP` in `.env`. Add metadata filters (e.g. `category`, `year`) at upsert time and pass a `filter` into search. |
| **Advanced** | Pass `use_reranker=true` in the JSON request. The first reranked query downloads the model from Hugging Face. Add streaming responses. Wire ingestion into Celery for async processing. Add per-source access control. Track evaluation metrics over time (RAGAS/TruLens). |

## Key design decisions

- **Hybrid search via RRF**: Pinecone's document-schema search ranks by one
  `score_by` type per request, so hybrid here means two searches (dense +
  BM25) merged client-side with reciprocal rank fusion — the standard
  DB-agnostic approach.
- **Token-based chunking**: chunk size is measured in real model tokens
  (via `tiktoken`), not characters, so chunks stay consistently sized.
- **Isolated layers**: `ingestion/`, `retrieval/`, `generation/` never
  import from each other directly except through `rag/pipeline.py` — swap
  any provider (embeddings, vector DB, LLM) by editing one file.
- **Reranker is optional and lazy-loaded**: the heavier
  `sentence-transformers` dependency is only imported if you actually use
  `use_reranker=True`.

## Extending to Django (e.g. for a Jarvis-style platform)

Wrap `ingestion/pipeline.ingest_directory` and `rag/pipeline.answer` as
Celery tasks / DRF view calls instead of CLI scripts — the core logic
doesn't change, only the entry points do.
# rag-project
