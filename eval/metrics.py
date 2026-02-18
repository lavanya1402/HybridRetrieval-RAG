# eval/metrics.py
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List, Dict, Any

@dataclass
class EvalRow:
    query: str
    answer: str
    citations: List[str]
    retrieved_docs: List[Dict[str, Any]]  # {source, chunk_index, text, score, method}

def _extract_inline_citations(text: str) -> List[str]:
    # matches: [file.pdf | chunk 12]
    return re.findall(r"\[([^\]]+?\|\s*chunk\s*\d+)\]", text or "", flags=re.IGNORECASE)

def _has_answer_content(ans: str) -> bool:
    a = (ans or "").strip().lower()
    if not a:
        return False
    if a == "not available in documents.":
        return False
    return True

def score_row(row: EvalRow) -> Dict[str, float]:
    """
    Lightweight, offline-safe metrics (no LLM judging).
    Works in CI without API keys.

    Metrics:
    - answer_rate: 1 if answer is not "Not available...", else 0
    - inline_citation_rate: 1 if inline citations exist when answer exists, else 0
    - citations_match_sources: fraction of inline citations whose file exists in retrieved sources
    - avg_retrieval_score: mean score of retrieved docs (if available)
    """
    ans_ok = 1.0 if _has_answer_content(row.answer) else 0.0

    inline = _extract_inline_citations(row.answer)
    inline_ok = 1.0 if (ans_ok > 0 and len(inline) > 0) else (1.0 if ans_ok == 0 else 0.0)

    retrieved_sources = {d.get("source", "") for d in (row.retrieved_docs or [])}
    matched = 0
    for c in inline:
        # c like "file.pdf | chunk 12" -> take file part
        file_part = c.split("|")[0].strip()
        if file_part in retrieved_sources:
            matched += 1
    match_frac = (matched / len(inline)) if inline else (1.0 if ans_ok == 0 else 0.0)

    scores = []
    for d in (row.retrieved_docs or []):
        s = d.get("score", None)
        if isinstance(s, (int, float)):
            scores.append(float(s))
    avg_score = sum(scores) / len(scores) if scores else 0.0

    return {
        "answer_rate": ans_ok,
        "inline_citation_rate": inline_ok,
        "citations_match_sources": match_frac,
        "avg_retrieval_score": avg_score,
    }

def aggregate(metrics_list: List[Dict[str, float]]) -> Dict[str, float]:
    if not metrics_list:
        return {}
    keys = sorted(metrics_list[0].keys())
    out = {}
    for k in keys:
        vals = [m.get(k, 0.0) for m in metrics_list]
        out[k] = sum(vals) / len(vals)
    return out
