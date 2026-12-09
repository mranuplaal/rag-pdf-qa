"""One live end-to-end check: ingest sample PDFs, ask one question.

Requires an LLM key (OPENROUTER_API_KEY / NVIDIA_API_KEY env, or the local
~/.llm.asm-nim/api_key file). Without a working key it prints the extractive
fallback result instead of failing. Run: python scripts/check_live_llm.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import VectorStore, answer_question, make_embedder

ROOT = Path(__file__).resolve().parents[1]

store = VectorStore(embedder=make_embedder())
for pdf in sorted((ROOT / "docs").glob("*.pdf")):
    store.add_document(pdf.name, pdf.read_bytes())
result = answer_question(store, "How many bytes is the safetensors header length prefix, and are tensors padded?")
print("mode:", result["mode"])
if result.get("error"):
    print("error:", result["error"])
print("answer:", result["answer"][:500])
print("citations:", result["citations"])
