"""Module 6 — Confidence-Aware Fusion (the research contribution).

Ordinary hybrid RAG merges two result lists. We instead score each candidate
chunk by *evidence quality*, combining three complementary signals:

    final = alpha * norm(rerank)   # semantic relevance  (cross-encoder)
          + beta  * norm(kg)       # structural support  (graph proximity)
          + gamma * meta           # source reliability   (article_type prior)

Design choices that make this defensible rather than hand-wavy:

  * The semantic term is the CROSS-ENCODER score, not the raw bge cosine — the
    strongest relevance signal available, so fusion combines the best dense
    signal with structure.
  * The KG term is per-chunk graph proximity from the KG retriever, which is
    non-zero only for chunks their evidence actually supports (via
    evidence_chunk_id). This is what ties the two branches to a common object
    (the chunk) instead of merging incompatible types.
  * The metadata term is a source-type prior WixQA hands us for free (article >
    known_issue > feature_request).
  * rerank and kg are min-max normalized PER QUERY, so the weights are
    comparable across queries and the term magnitudes don't drift with query
    difficulty.
  * alpha/beta/gamma are TUNED on a dev split (see evaluate_retrieval.py), and
    each term is ablatable — if a signal doesn't move the metric, its weight
    goes to zero with evidence.
"""

from __future__ import annotations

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
        kg=0. Returns the top-k by final_score.
        """
        kg_scores = kg_scores or {}
        f = self.cfg.fusion
        top_k = top_k or self.cfg.retrieval.final_k

        norm_rerank = _minmax(rerank_scores)
        # normalize KG over the SAME candidate universe so a chunk with no KG
        # support scores 0, not an artifact of the min over a sparse subset.
        kg_over_cands = {cid: kg_scores.get(cid, 0.0) for cid in rerank_scores}
        norm_kg = _minmax(kg_over_cands)

        fused: List[FusedCandidate] = []
        for cid in rerank_scores:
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
        fused.sort(key=lambda c: c.final_score, reverse=True)
        return fused[:top_k]
