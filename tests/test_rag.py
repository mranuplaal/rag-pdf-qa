import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import HashEmbedder, VectorStore, answer_question, chunk_text, extract_text

TXT = b"Safetensors files start with an 8-byte header length. The header is JSON and describes every tensor dtype and shape."


def test_chunking_overlap_and_bounds():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 5
    assert all(len(c) <= 100 for c in chunks)
    assert chunk_text("short text") == ["short text"]
    assert chunk_text("   ") == []


def test_extract_text_txt_and_pdf(tmp_path):
    pages = extract_text("a.txt", TXT)
    assert pages[0][0] == 1 and "8-byte" in pages[0][1]
    pdf = next(Path(__file__).resolve().parents[1].glob("docs/*.pdf"), None)
    assert pdf is not None, "sample PDFs must be generated (scripts/make_sample_pdfs.py)"
    pages = extract_text(pdf.name, pdf.read_bytes())
    assert pages and pages[0][1]


def test_store_search_and_extractive_answer():
    store = VectorStore(embedder=HashEmbedder())
    assert store.add_document("guide.txt", TXT) >= 1
    hits = store.search("8-byte header length", top_k=1)
    assert hits and hits[0]["source"] == "guide.txt"
    res = answer_question(store, "What starts a safetensors file?", api_key="")
    assert res["mode"] == "extractive"
    assert res["citations"] and res["citations"][0]["source"] == "guide.txt"


def test_api_health_ingest_ask(monkeypatch):
    monkeypatch.setenv("EMBEDDER", "hash")
    from fastapi.testclient import TestClient

    import src.app as appmod

    appmod._store = None  # force a fresh hash-embedder store for the test
    client = TestClient(appmod.app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/ingest", files={"file": ("g.txt", TXT, "text/plain")})
    assert r.status_code == 200 and r.json()["chunks_added"] >= 1
    r = client.post("/ask", json={"question": "8-byte header length?", "top_k": 1})
    assert r.status_code == 200 and r.json()["citations"]
