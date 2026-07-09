"""Module 4 — Deduplicator.

Adjacent chunks of the same article (or near-identical chunks across articles)
often say the same thing. Feeding duplicates to the cross-encoder wastes its
(expensive) budget and lets one fact crowd out the top-k. So we dedup BEFORE
reranking.

Cheap by design: we reuse the Phase 1 ``embeddings.npy`` (already computed,
L2-normalized, row-aligned to id_map) — no re-encoding. Cosine >= threshold
means near-duplicate. We keep one representative per cluster (the higher-ranked
candidate) and record what was dropped, so downstream logging/eval never mistakes
silent truncation for full coverage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..kb.kb_loader import KnowledgeBase
from .config import RetrievalConfig


@dataclass
class DedupResult:
    kept: List[str]                                  # representative chunk_ids, order preserved
    dropped: Dict[str, str] = field(default_factory=dict)  # dropped_id -> representative_id


class Deduplicator:
    def __init__(self, kb: KnowledgeBase, cfg: RetrievalConfig):
        self.kb = kb
        self.cfg = cfg
        self._emb = None
        self._row: Optional[Dict[str, int]] = None   # chunk_id -> embeddings.npy row

    def _ensure(self):
        if self._emb is None:
            self._emb = self.kb.load_embeddings()
            _, id_map = self.kb.load_faiss()          # id_map row-aligned to embeddings
            self._row = {cid: i for i, cid in enumerate(id_map)}
        return self._emb, self._row

    def deduplicate(self, chunk_ids: List[str]) -> DedupResult:
        """``chunk_ids`` must be in priority order (best first): the first member
        of a duplicate cluster is the one kept."""
        if not self.cfg.dedup.enabled or len(chunk_ids) <= 1:
            return DedupResult(kept=list(chunk_ids))

        emb, row = self._ensure()
        thr = self.cfg.dedup.cosine_threshold
        kept: List[str] = []
        kept_vecs: List[np.ndarray] = []
        dropped: Dict[str, str] = {}

        for cid in chunk_ids:
            r = row.get(cid)
            if r is None:                    # not in the store (shouldn't happen) -> keep
                kept.append(cid)
                continue
            v = emb[r]
            is_dup = False
            for rep_id, rep_v in zip(kept, kept_vecs):
                if float(v @ rep_v) >= thr:  # both normalized -> dot == cosine
                    dropped[cid] = rep_id
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cid)
                kept_vecs.append(v)
        return DedupResult(kept=kept, dropped=dropped)
