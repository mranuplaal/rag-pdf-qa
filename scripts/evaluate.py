"""Retrieval evaluation over docs/*.pdf with the real sentence-transformer embedder.

Metrics per question: top-1 source correct, expected source in top-3,
and all expected keywords present in the top-3 retrieved chunks.
Run: python scripts/evaluate.py [--top-k 3] [--embedder sentence-transformer|hash]
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag import VectorStore, make_embedder

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--embedder", default="sentence-transformer")
    ap.add_argument("--docs", default=str(ROOT / "docs"))
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "results"))
    args = ap.parse_args()

    store = VectorStore(embedder=make_embedder(args.embedder))
    for pdf in sorted(Path(args.docs).glob("*.pdf")):
        n = store.add_document(pdf.name, pdf.read_bytes())
        print(f"ingested {pdf.name}: {n} chunks")
    print(f"total chunks: {len(store.chunks)}")

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    rows, t0 = [], time.time()
    for q in questions:
        hits = store.search(q["question"], top_k=args.top_k)
        top_text = " ".join(h["text"] for h in hits).lower()
        rows.append({
            "question": q["question"],
            "expected_source": q["expected_source"],
            "top1_source": hits[0]["source"] if hits else "",
            "top1_correct": bool(hits and hits[0]["source"] == q["expected_source"]),
            "source_in_topk": q["expected_source"] in {h["source"] for h in hits},
            "keywords_hit": all(kw.lower() in top_text for kw in q["keywords"]),
            "keywords": ";".join(q["keywords"]),
        })
        print(f"[{'OK ' if rows[-1]['source_in_topk'] else 'MISS'}] {q['question'][:70]}")
    elapsed = round(time.time() - t0, 2)

    summary = {
        "embedder": args.embedder,
        "top_k": args.top_k,
        "n_questions": len(rows),
        "n_chunks": len(store.chunks),
        "top1_source_accuracy": round(sum(r["top1_correct"] for r in rows) / len(rows), 4),
        "source_recall_at_k": round(sum(r["source_in_topk"] for r in rows) / len(rows), 4),
        "keyword_hit_rate": round(sum(r["keywords_hit"] for r in rows) / len(rows), 4),
        "eval_seconds": elapsed,
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / "eval_details.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
