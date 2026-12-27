"""
DRF/Flask users will recognize this shape: thin routes that call into the
`rag` and `ingestion` packages, with no business logic living in the route
functions themselves.
"""
from pathlib import Path, PureWindowsPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf.errors import PyPdfError

from ingestion.pipeline import ingest_directory
from rag.pipeline import answer
from retrieval.reranker import RerankerUnavailable

router = APIRouter()
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def _save_original(file: UploadFile, name: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / name
    try:
        output = path.open("xb")
    except FileExistsError:
        path = RAW_DIR / f"{path.stem}-{uuid4().hex}{path.suffix}"
        output = path.open("xb")
    try:
        with output:
            copyfileobj(file.file, output)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


class QueryRequest(BaseModel):
    query: str
    top_k: int | None = None
    use_reranker: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        result = answer(request.query, top_k=request.top_k, use_reranker=request.use_reranker)
    except RerankerUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    return QueryResponse(answer=result.answer, sources=result.sources)


@router.post("/ingest")
def ingest(file: UploadFile = File(..., description="Choose a TXT or PDF file")):
    name = PureWindowsPath(file.filename or "").name
    if Path(name).suffix.lower() not in {".txt", ".pdf"}:
        raise HTTPException(415, "Choose a .txt or .pdf file.")
    if ":" in name or PureWindowsPath(name).is_reserved():
        raise HTTPException(400, "Invalid filename.")
    if file.size == 0:
        raise HTTPException(400, "The uploaded file is empty.")

    saved = _save_original(file, name)
    try:
        # Isolate this upload from all other files in the mounted directory.
        with TemporaryDirectory() as directory:
            with saved.open("rb") as source, (Path(directory) / saved.name).open("wb") as destination:
                copyfileobj(source, destination)
            count = ingest_directory(directory)
    except PyPdfError as exc:
        saved.unlink(missing_ok=True)
        raise HTTPException(400, "Unable to read the PDF.") from exc
    return {"chunks_ingested": count, "filename": saved.name}
