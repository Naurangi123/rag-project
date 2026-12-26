"""
Run with: uvicorn api.main:app --reload
Exposes the RAG pipeline as an HTTP service.
"""
from fastapi import FastAPI

from api.routes import router

app = FastAPI(title="RAG Project API", version="0.1.0")
app.include_router(router)


@app.get("/health")
def health():
    return {"status": "ok"}
