# rag_core/reranking/cross_encoder.py
from __future__ import annotations
from typing import List

from rag_core.schemas import DocChunk

class CrossEncoderReranker:
    """
    Optional Cross-Encoder reranker.
    Requires: sentence-transformers (CrossEncoder)
    If not installed, use LLMReranker or disable rerank.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
        except Exception as e:
            raise RuntimeError(
                "CrossEncoder not available. Install sentence-transformers.\n"
                "pip install sentence-transformers"
            ) from e

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, docs: List[DocChunk], top_k: int = 5) -> List[DocChunk]:
        if not docs:
            return []
        pairs = [(query, (d.text or "")[:2000]) for d in docs]
        scores = self.model.predict(pairs)

        scored = []
        for d, s in zip(docs, scores):
            d2 = d.model_copy() if hasattr(d, "model_copy") else d
            d2.score = float(s)
            d2.method = "cross_encoder"
            scored.append(d2)

        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[: max(1, min(top_k, len(scored)))]
