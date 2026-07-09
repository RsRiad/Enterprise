"""Module 5 — Cross-Encoder Re-ranker.

Bi-encoder retrieval (bge in the vector store) scores query and passage
independently, so it is fast but coarse. A cross-encoder reads the
(query, passage) pair jointly and gives a much sharper relevance score. We run
it over the deduped candidate set and use its score as the ``rerank`` term in
confidence-aware fusion (the strongest single relevance signal we have).

Model: ``BAAI/bge-reranker-large`` via sentence-transformers ``CrossEncoder``.
Lazy-loaded so importing the package never triggers a download. Raw scores are
logits (unbounded); fusion normalizes per query, so we pass them through as-is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from ..kb.kb_loader import KnowledgeBase
from .config import RetrievalConfig


@dataclass
class RerankedCandidate:
    chunk_id: str
    rerank_score: float


class Reranker:
    def __init__(self, kb: KnowledgeBase, cfg: RetrievalConfig, model=None):
        self.kb = kb
        self.cfg = cfg
        self._model = model   # injectable for tests; else lazy

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.cfg.rerank.model_name)
        return self._model

    def rerank(self, query: str, chunk_ids: List[str]) -> List[RerankedCandidate]:
        """Score each candidate against the ORIGINAL (unprefixed) query. The bge
        query prefix is for the bi-encoder only; the cross-encoder wants natural
        text. Returns candidates sorted by descending score."""
        if not chunk_ids:
            return []
        model = self._ensure()
        pairs = [[query, self.kb.get_text(cid) or ""] for cid in chunk_ids]
        scores = model.predict(pairs, batch_size=self.cfg.rerank.batch_size)
        ranked = [RerankedCandidate(cid, float(s)) for cid, s in zip(chunk_ids, scores)]
        ranked.sort(key=lambda r: r.rerank_score, reverse=True)
        return ranked
