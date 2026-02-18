# eval/eval_runner.py
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import List, Dict, Any

from rag_core.pipeline import Pipeline
from rag_core.retrieval.vector_store import VectorStore
from rag_core.retrieval.bm25_store import BM25Store
from rag_core.config import settings
from eval.metrics import EvalRow, score_row, aggregate

def load_queries() -> List[str]:
    qpath = os.path.join("data", "eval_questions", "queries_only.txt")
    if os.path.exists(qpath):
        with open(qpath, "r", encoding="utf-8") as f:
            qs = [ln.strip() for ln in f.readlines() if ln.strip()]
        return qs
    # fallback tiny default
    return [
        "What is the notice period?",
        "What is the leave policy?",
        "What is the work from home policy?"
    ]

def dummy_llm(_: str) -> str:
    # CI-safe: no API key required
    return "Not available in documents."

def build_pipeline(smoke: bool) -> Pipeline:
    vector_store = VectorStore()
    bm25_store = BM25Store()

    raw_dir = getattr(settings, "RAW_PDF_DIR", "data/raw_pdfs")
    # build only if not built yet OR smoke wants quick refresh
    # (your stores already try_load(), so rebuild isn't always needed)
    if smoke or vector_store.index is None or bm25_store.bm25 is None:
        if os.path.isdir(raw_dir):
            vector_store.build(raw_dir)
            bm25_store.build(raw_dir)

    llm = dummy_llm  # by default (safe)
    return Pipeline(vector_store=vector_store, bm25_store=bm25_store, llm=llm)

def run_eval(k: int, smoke: bool) -> Dict[str, Any]:
    pipeline = build_pipeline(smoke=smoke)
    queries = load_queries()

    if smoke:
        queries = queries[: max(1, min(k, 3))]
    else:
        queries = queries[: max(1, k)]

    rows = []
    row_metrics = []

    for q in queries:
        # pipeline.run uses llm; in smoke it returns Not available -> ok
        answer, citations, docs = pipeline.run(q)

        retrieved_docs = []
        for d in docs:
            retrieved_docs.append({
                "source": getattr(d, "source", ""),
                "chunk_index": getattr(d, "chunk_index", 0),
                "score": getattr(d, "score", 0.0),
                "method": getattr(d, "method", ""),
                "text": (getattr(d, "text", "") or "")[:600],  # truncate
            })

        row = EvalRow(
            query=q,
            answer=answer,
            citations=citations or [],
            retrieved_docs=retrieved_docs,
        )
        m = score_row(row)

        rows.append({
            "query": q,
            "answer": answer,
            "citations": citations,
            "metrics": m,
        })
        row_metrics.append(m)

    summary = aggregate(row_metrics)

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "smoke": smoke,
        "k": k,
        "summary": summary,
        "rows": rows,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--smoke", type=str, default="false")
    args = ap.parse_args()

    smoke = str(args.smoke).strip().lower() in {"1", "true", "yes", "y", "on"}

    report = run_eval(k=args.k, smoke=smoke)

    os.makedirs("eval_reports", exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    out_json = os.path.join("eval_reports", f"eval_{stamp}.json")

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("Eval complete.")
    print("Summary:", report["summary"])
    print("Saved:", out_json)

if __name__ == "__main__":
    main()
