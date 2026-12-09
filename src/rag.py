"""Core RAG primitives: text extraction, chunking, embeddings, FAISS lookup, answering."""

import hashlib
import io
import json
import os
import urllib.request
from dataclasses import dataclass, field

import numpy as np


def extract_text(filename: str, data: bytes) -> list:
    """Return [(page_number_1based, text), ...] for a PDF or plain-text upload."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages)]
    return [(1, data.decode("utf-8", errors="ignore"))]


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list:
    text = " ".join(text.split())
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks, start = [], 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = start + chunk_size
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start += step
    return chunks


class HashEmbedder:
    """Deterministic hashed bag-of-words embedder (offline, for tests/demo).

    Not semantic — two paraphrases may not match. Use SentenceTransformerEmbedder
    for real semantic search; this keeps the app runnable with zero downloads.
    """

    dim = 384

    def embed(self, texts: list) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            for tok in text.lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        getter = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(getter())

    def embed(self, texts: list) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        vecs = np.asarray(vecs, dtype="float32")
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms


def make_embedder(name: str | None = None):
    name = (name or os.environ.get("EMBEDDER", "sentence-transformer")).lower()
    if name in {"hash", "hashing"}:
        return HashEmbedder()
    return SentenceTransformerEmbedder()


@dataclass
class Chunk:
    text: str
    source: str
    page: int
    chunk_id: int


@dataclass
class VectorStore:
    embedder: object
    chunks: list = field(default_factory=list)
    _index: object = None
    _vectors: np.ndarray = None

    def _rebuild_index(self):
        import faiss

        self._vectors = self.embedder.embed([c.text for c in self.chunks]).astype("float32")
        idx = faiss.IndexFlatIP(self._vectors.shape[1])
        idx.add(self._vectors)
        self._index = idx

    def add_document(self, filename: str, data: bytes) -> int:
        pages = extract_text(filename, data)
        added = 0
        for page_no, text in pages:
            for piece in chunk_text(text):
                self.chunks.append(Chunk(text=piece, source=filename, page=page_no, chunk_id=len(self.chunks)))
                added += 1
        if added:
            self._rebuild_index()
        return added

    def search(self, query: str, top_k: int = 3) -> list:
        if not self.chunks:
            return []
        import faiss

        q = self.embedder.embed([query]).astype("float32")
        scores, idxs = self._index.search(q, min(top_k, len(self.chunks)))
        hits = []
        for score, idx in zip(scores[0], idxs[0]):
            c = self.chunks[int(idx)]
            hits.append({**c.__dict__, "score": round(float(score), 4)})
        return hits


def find_api_key() -> str | None:
    """LLM key from env, or the local llm.asm-nim key file if present (never committed)."""
    for var in ("OPENROUTER_API_KEY", "NVIDIA_API_KEY"):
        if os.environ.get(var):
            return os.environ[var]
    local = os.path.expanduser("~/.llm.asm-nim/api_key")
    if os.path.exists(local):
        return open(local, encoding="utf-8").read().strip() or None
    return None


def call_llm(question: str, hits: list, api_key: str, model: str | None = None) -> str:
    """Chat-completions call routed by key type.

    NVIDIA keys (``nvapi-...``) go to integrate.api.nvidia.com; other keys are
    treated as OpenRouter keys. Raises on HTTP/network error so callers can
    fall back explicitly.
    """
    if api_key.startswith("nvapi-"):
        endpoint = "https://integrate.api.nvidia.com/v1/chat/completions"
        model = model or os.environ.get("LLM_MODEL", "minimaxai/minimax-m3.1-flash")
    else:
        endpoint = "https://openrouter.ai/api/v1/chat/completions"
        model = model or os.environ.get("LLM_MODEL", "openrouter/free")
    context = "\n\n".join(
        f"[{h['source']} p.{h['page']}] {h['text']}" for h in hits
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Answer only from the context. Cite sources like [file.pdf p.1]."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:  # noqa: S310 - fixed https API host
        body = json.loads(resp.read().decode())
    return body["choices"][0]["message"]["content"]


def answer_question(store: VectorStore, question: str, top_k: int = 3, api_key: str | None = None) -> dict:
    hits = store.search(question, top_k=top_k)
    citations = [{"source": h["source"], "page": h["page"], "chunk_id": h["chunk_id"], "score": h["score"]} for h in hits]
    if not hits:
        return {"answer": "No documents ingested yet. Upload a PDF or text file first.", "mode": "none", "citations": []}
    key = api_key if api_key is not None else find_api_key()
    if key:
        try:
            return {"answer": call_llm(question, hits, key), "mode": "llm", "citations": citations, "sources": hits}
        except Exception as exc:  # fall through to extractive mode, but say so
            return {
                "answer": hits[0]["text"],
                "mode": "extractive_fallback",
                "error": f"LLM call failed ({type(exc).__name__}); returning top retrieved chunk.",
                "citations": citations,
                "sources": hits,
            }
    return {"answer": hits[0]["text"], "mode": "extractive", "citations": citations, "sources": hits}
