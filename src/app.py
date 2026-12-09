"""FastAPI app: POST /ingest (PDF/text upload), POST /ask, GET /health.

In-memory store (demo scope): restarting the server clears ingested documents.
Run:  uvicorn src.app:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

from src.rag import VectorStore, answer_question, make_embedder

app = FastAPI(title="rag-pdf-qa")
_store = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore(embedder=make_embedder())
    return _store


class AskRequest(BaseModel):
    question: str
    top_k: int = 3


@app.get("/health")
def health():
    store = get_store()
    return {"status": "ok", "documents_chunks": len(store.chunks)}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    data = await file.read()
    n = get_store().add_document(file.filename, data)
    return {"source": file.filename, "chunks_added": n, "total_chunks": len(get_store().chunks)}


@app.post("/ask")
def ask(req: AskRequest):
    result = answer_question(get_store(), req.question, top_k=req.top_k)
    result.pop("sources", None)  # keep the API response small; citations carry provenance
    return result
