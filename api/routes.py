"""
DRF/Flask users will recognize this shape: thin routes that call into the
`rag` and `ingestion` packages, with no business logic living in the route
functions themselves.
"""
from fastapi import APIRouter
from pydantic import BaseModel

from ingestion.pipeline import ingest_directory
from rag.pipeline import answer

router = APIRouter()


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = None
    use_reranker: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


class IngestRequest(BaseModel):
    directory: str


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    result = answer(request.query, top_k=request.top_k, use_reranker=request.use_reranker)
    return QueryResponse(answer=result.answer, sources=result.sources)


@router.post("/ingest")
def ingest(request: IngestRequest):
    count = ingest_directory(request.directory)
    return {"chunks_ingested": count}
