"""Module 2 — Vector Retriever.

Dense retrieval over the frozen Phase 1 FAISS store. Given the prefixed
embedding query, encode it with the SAME bge model that embedded the passages,
search the index, and return candidate chunks.

Phase 1 invariant we rely on (do not break):
    FAISS row i  <->  id_map[i]  <->  chunk_id
so every nearest-neighbour hit maps back to an exact chunk and its metadata.

The index is ``IndexFlatIP`` over L2-normalized vectors, so inner product IS
cosine similarity; we normalize the query the same way. The ``QueryEmbedder``
here is deliberately separable and injectable so the KG retriever (entity
linking) can reuse ONE loaded bge model instead of loading a second copy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from ..kb.kb_loader import KnowledgeBase
from .config import RetrievalConfig
from .query_processor import resolve_embed_model


@dataclass
class Candidate:
    chunk_id: str
    faiss_score: float   # cosine similarity in [-1, 1]
    rank: int            # 0-based position in the dense result list


class QueryEmbedder:
    """bge encoder for the query side. Lazy-loaded; normalizes to match the
    stored (normalized) passage vectors. Reusable across branches."""

    def __init__(self, model_name: str, normalize: bool = True):
        self.model_name = model_name
        self.normalize = normalize
        self._model = None

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure()
        return model.encode(
            list(texts), normalize_embeddings=self.normalize,
            convert_to_numpy=True, show_progress_bar=False,
        ).astype(np.float32)


class VectorRetriever:
    def __init__(self, kb: KnowledgeBase, cfg: RetrievalConfig,
                 embedder: Optional[QueryEmbedder] = None):
        self.kb = kb
        self.cfg = cfg
        self.embedder = embedder or QueryEmbedder(resolve_embed_model(kb, cfg))

    def retrieve(self, embedding_query: str,
                 top_n: Optional[int] = None) -> List[Candidate]:
        """Top-N dense candidates for an already-prefixed embedding query."""
        top_n = top_n or self.cfg.retrieval.top_n
        index, id_map = self.kb.load_faiss()
        vec = self.embedder.encode([embedding_query])          # [1, dim]
        scores, idxs = index.search(vec, top_n)                # [1, top_n]
        out: List[Candidate] = []
        for rank, (i, s) in enumerate(zip(idxs[0], scores[0])):
            if i < 0:            # FAISS pads with -1 when fewer than top_n exist
                continue
            out.append(Candidate(chunk_id=id_map[i], faiss_score=float(s), rank=rank))
        return out
