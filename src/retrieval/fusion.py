"""Module 6 — Confidence-Aware Fusion (retained as an ABLATION, not the ranker).

    final = alpha * norm(rerank)   # semantic relevance  (cross-encoder)
          + beta  * norm(kg)       # structural support  (graph proximity)
          + gamma * meta           # source reliability   (article_type prior)

EMPIRICAL FINDING (expertwritten, 1k KB — see wixqa-phase2-decisions memory):
fusion did NOT beat the cross-encoder alone. Per-query diagnosis showed the KG
proximity term helps ONLY when the linked query entities are discriminative
(e.g. "CMS collection", "discounts") and actively misleads when they are hubs
(e.g. "site", "email", "payments") — so as a *ranking* signal it is net-negative
on this corpus. Both additive (min-max flattens the reranker's top margin) and
banded (the reranker's top scores form a plateau, so KG reorders freely inside
one big tie-band) variants regressed below rerank.

DECISION (Option A): the PRODUCTION ranker is the cross-encoder rerank order.
KG is retained for EVIDENCE, not scoring — its triples still flow into the UEC
(chunk_triples / kg_facts) for the Phase 4 generator and Phase 6 verifier. This
module stays so the ablation ("cross-encoder dominates; graph proximity is too
noisy to improve ranking here") is reproducible from the eval ladder, and as the
hook for a future precision-gated KG experiment (validate on full 200, not 10).

Both modes (`banded` default, `additive`) are kept behind cfg.fusion.mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..kb.kb_loader import KnowledgeBase
from .config import RetrievalConfig


@dataclass
class FusedCandidate:
    chunk_id: str
    final_score: float
    rerank_score: float
    kg_score: float
    meta_score: float
    components: Dict[str, float] = field(default_factory=dict)  # normalized parts (audit)


def _minmax(values: Dict[str, float]) -> Dict[str, float]:
    """Scale a dict of scores to [0, 1]. Constant input -> all 0.0 (the signal
    carries no discriminative information for this query)."""
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi <= lo:
        return {k: 0.0 for k in values}
    span = hi - lo
    return {k: (v - lo) / span for k, v in values.items()}


def _sigmoid(x: float) -> float:
    """Cross-encoder logit -> calibrated probability in (0, 1). Used so the
    tie_band is expressed in probability units, independent of the model's
    logit scale."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def _minmax_positive(values: Dict[str, float]) -> Dict[str, float]:
    """Scale positive scores to (0, 1] by dividing by the max — used for the
    gated KG boost so the weakest supported chunk still gets a small positive
    bump (not 0 as min-max would give it), while unsupported chunks stay at 0."""
    if not values:
        return {}
    hi = max(values.values())
    if hi <= 0:
        return {k: 0.0 for k in values}
    return {k: v / hi for k, v in values.items()}


class Fusion:
    def __init__(self, kb: KnowledgeBase, cfg: RetrievalConfig):
        self.kb = kb
        self.cfg = cfg

    def _meta_reliability(self, chunk_id: str) -> float:
        md = self.kb.get_metadata(chunk_id) or {}
        atype = md.get("article_type")
        return self.cfg.fusion.meta_reliability.get(atype, self.cfg.fusion.meta_default)

    def fuse(self,
             rerank_scores: Dict[str, float],
             kg_scores: Optional[Dict[str, float]] = None,
             top_k: Optional[int] = None) -> List[FusedCandidate]:
        """Combine per-chunk signals into a ranked list.

        ``rerank_scores`` defines the candidate universe (chunks the reranker
        scored). ``kg_scores`` is a sparse boost map; chunks absent from it get
        kg=0. Returns the top-k, ranked per ``cfg.fusion.mode``.
        """
        kg_scores = kg_scores or {}
        top_k = top_k or self.cfg.retrieval.final_k
        # POOL BOUND: rank by rerank, keep the plausible head for fusion.
        pool = sorted(rerank_scores, key=lambda c: rerank_scores[c], reverse=True)
        pool = pool[: max(self.cfg.fusion.pool_size, top_k)]

        if self.cfg.fusion.mode == "banded":
            fused = self._fuse_banded(pool, rerank_scores, kg_scores)
        else:
            fused = self._fuse_additive(pool, rerank_scores, kg_scores)
        fused.sort(key=lambda c: c.final_score, reverse=True)
        return fused[:top_k]

    def _fuse_banded(self, pool, rerank_scores, kg_scores) -> List[FusedCandidate]:
        """Rerank is authoritative; KG/meta only reorder statistically-tied chunks.

        The reranker's raw logit -> sigmoid gives a calibrated probability. Two
        chunks within ``tie_band`` probability are a tie the reranker couldn't
        separate; only there do we let KG (then meta) decide. Across ties, rerank
        order is preserved exactly -> fusion can NEVER demote a chunk the reranker
        clearly preferred, so fusion >= rerank by construction. The additive
        weighted-sum kept regressing because min-max flattened that top margin.
        """
        f = self.cfg.fusion
        # KG boost normalized over the supported subset (pure positive signal).
        supported = {cid: kg_scores[cid] for cid in pool if kg_scores.get(cid, 0.0) > 0.0}
        norm_kg = _minmax_positive(supported)

        # Sort key: (rerank band DESC, kg DESC, meta DESC). Chunks in the same
        # band share a band index, so the secondary keys break only real ties.
        ordered = sorted(pool, key=lambda c: rerank_scores[c], reverse=True)
        band_of: Dict[str, int] = {}
        band, top_p = 0, _sigmoid(rerank_scores[ordered[0]]) if ordered else 0.0
        for cid in ordered:
            p = _sigmoid(rerank_scores[cid])
            if top_p - p > f.tie_band:      # opened a new (lower) band
                band += 1
                top_p = p
            band_of[cid] = band

        fused: List[FusedCandidate] = []
        for cid in pool:
            g = norm_kg.get(cid, 0.0)
            m = self._meta_reliability(cid)
            # rank key encoded as a single descending score: band dominates, then
            # kg, then meta — all within-band. final_score is monotone in this key.
            final = -band_of[cid] + f.beta * g + f.gamma * m
            fused.append(FusedCandidate(
                chunk_id=cid, final_score=final,
                rerank_score=rerank_scores[cid], kg_score=kg_scores.get(cid, 0.0),
                meta_score=m,
                components={"rerank": _sigmoid(rerank_scores[cid]),
                            "band": band_of[cid], "kg": g, "meta": m},
            ))
        return fused

    def _fuse_additive(self, pool, rerank_scores, kg_scores) -> List[FusedCandidate]:
        """Legacy weighted sum alpha*r+beta*g+gamma*m (kept for ablation)."""
        f = self.cfg.fusion
        norm_rerank = _minmax({cid: rerank_scores[cid] for cid in pool})

        # KG normalization. With the gate on, normalize only over chunks that
        # actually carry KG support so a weakly-supported chunk still gets a
        # small positive bump and unsupported chunks sit at exactly 0 (a pure
        # additive boost). Off => legacy behaviour (normalize over whole pool).
        if f.kg_gate:
            supported = {cid: kg_scores[cid] for cid in pool
                         if kg_scores.get(cid, 0.0) > 0.0}
            norm_kg_sub = _minmax_positive(supported)
            norm_kg = {cid: norm_kg_sub.get(cid, 0.0) for cid in pool}
        else:
            norm_kg = _minmax({cid: kg_scores.get(cid, 0.0) for cid in pool})

        fused: List[FusedCandidate] = []
        for cid in pool:
            r = norm_rerank.get(cid, 0.0)
            g = norm_kg.get(cid, 0.0)
            m = self._meta_reliability(cid)
            final = f.alpha * r + f.beta * g + f.gamma * m
            fused.append(FusedCandidate(
                chunk_id=cid,
                final_score=final,
                rerank_score=rerank_scores[cid],
                kg_score=kg_scores.get(cid, 0.0),
                meta_score=m,
                components={"rerank": r, "kg": g, "meta": m},
            ))
        return fused
