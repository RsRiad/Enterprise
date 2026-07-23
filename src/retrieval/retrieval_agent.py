"""Module 8 — Retrieval Agent (orchestrator).

Thin conductor over Modules 1–7. It owns nothing but wiring: build the shared
models once, run the corrected pipeline, hand back a UEC.

Pipeline (note the order — dedup BEFORE the expensive reranker, fusion LAST):

    query
      -> QueryProcessor         (embedding_query + entities)
      -> VectorRetriever        (FAISS top-N candidates)
      -> KGRetriever            (entity-link + traverse -> chunk boosts + triples)
      -> Deduplicator           (drop near-duplicates on stored embeddings)
      -> Reranker               (cross-encoder scores the survivors)
      -> Fusion                 (alpha*rerank + beta*kg + gamma*meta)
      -> build_uec

One bge model is shared between the vector and KG branches (passed into both) so
we never load bge twice on a T4.

The ``flags`` argument drives the evaluation ablation ladder through ONE code
path — dense-only, +rerank, +kg, +fusion — so the numbers we report come from
the exact pipeline that runs in production, not a parallel reimplementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

from ..kb.kb_loader import KnowledgeBase
from .config import RetrievalConfig
from .query_processor import QueryProcessor, resolve_embed_model
from .vector_retriever import VectorRetriever, QueryEmbedder, Candidate
from .kg_retriever import KGRetriever, KGResult
from .deduplicator import Deduplicator
from .reranker import Reranker
from .fusion import Fusion, FusedCandidate
from .unified_context import build_uec


@dataclass
class RetrievalFlags:
    """Ablation switches. The DEFAULT is the production system (Option A):

    rerank decides the ranking; the KG branch still runs so its triples enrich
    the UEC as evidence, but KG proximity does NOT reorder results. On WixQA the
    cross-encoder dominates and KG-as-a-ranking-signal was a net negative (it
    helps only when its linked entities are discriminative, hurts on hub
    entities) — see the fusion ablation. So we keep KG for evidence, not scoring.

    Set use_fusion=True to run the (ablation-only) confidence-aware fusion path.
    """
    use_kg: bool = True        # run KG branch -> triples in the UEC (evidence)
    use_dedup: bool = True
    use_rerank: bool = True
    use_fusion: bool = False   # OFF by default (Option A). True = fusion ablation.


class RetrievalAgent:
    def __init__(self, kb: KnowledgeBase, cfg: RetrievalConfig,
                 embedder: Optional[QueryEmbedder] = None,
                 reranker: Optional[Reranker] = None,
                 query_llm=None):
        self.kb = kb
        self.cfg = cfg
        # One bge embedder shared across query encoding, vector search, and KG
        # entity linking.
        self.embedder = embedder or QueryEmbedder(resolve_embed_model(kb, cfg))
        self.query_processor = QueryProcessor(kb, cfg, llm=query_llm)
        self.vector = VectorRetriever(kb, cfg, embedder=self.embedder)
        self.kg = KGRetriever(kb, cfg, embedder=self.embedder)
        self.dedup = Deduplicator(kb, cfg)
        self.reranker = reranker or Reranker(kb, cfg)
        self.fusion = Fusion(kb, cfg)

    def retrieve(self, query: str, flags: Optional[RetrievalFlags] = None,
                 top_k: Optional[int] = None) -> dict:
        flags = flags or RetrievalFlags()
        # Production UEC keeps final_k evidence chunks; evaluation asks for a
        # deeper list (via top_k) so metrics like recall@10 aren't capped by the
        # generator's context budget.
        top_k = top_k or self.cfg.retrieval.final_k

        # 1. understand — only extract entities if the KG branch will use them
        pq = self.query_processor.process(query, with_entities=flags.use_kg)

        # 2. dense candidates
        candidates: List[Candidate] = self.vector.retrieve(pq.embedding_query)
        cand_ids = [c.chunk_id for c in candidates]
        faiss_score = {c.chunk_id: c.faiss_score for c in candidates}

        # 3. KG branch (optional): boosts + triples, plus any KG-only chunks
        kg = KGResult()
        if flags.use_kg and pq.entities:
            kg = self.kg.retrieve(pq.entities)
            for cid in kg.chunk_scores:
                if cid not in faiss_score:
                    cand_ids.append(cid)          # KG surfaced a chunk dense retrieval missed

        # 4. dedup (before the expensive reranker). Order by dense rank so the
        #    best dense hit represents each duplicate cluster.
        dropped: Dict[str, str] = {}
        if flags.use_dedup:
            dr = self.dedup.deduplicate(cand_ids)
            cand_ids, dropped = dr.kept, dr.dropped

        # 5. relevance scoring
        if flags.use_rerank:
            reranked = self.reranker.rerank(pq.original_query, cand_ids)
            relevance = {r.chunk_id: r.rerank_score for r in reranked}
        else:
            # fall back to dense score as the relevance signal (KG-only chunks
            # get the min so they rank below dense hits absent other signal)
            floor = min(faiss_score.values()) if faiss_score else 0.0
            relevance = {cid: faiss_score.get(cid, floor) for cid in cand_ids}

        # 6. fusion (or plain relevance ranking when ablated)
        if flags.use_fusion:
            fused: List[FusedCandidate] = self.fusion.fuse(
                relevance, kg_scores=kg.chunk_scores if flags.use_kg else None,
                top_k=top_k)
        else:
            ordered = sorted(relevance.items(), key=lambda kv: kv[1], reverse=True)
            fused = [FusedCandidate(cid, s, s, 0.0, 0.0,
                                    {"rerank": s, "kg": 0.0, "meta": 0.0})
                     for cid, s in ordered[:top_k]]

        # 7. package
        diagnostics = {
            "linked_entities": kg.linked_entities,
            "n_dense_candidates": len(candidates),
            "n_after_dedup": len(cand_ids),
            "dropped_duplicates": dropped,
            "entities": pq.entities,
            "kg_chunk_ids": list(kg.chunk_scores.keys()),  # chunks the KG branch scored
            "flags": flags.__dict__,
        }
        return build_uec(
            self.kb, pq.original_query, fused,
            chunk_triples=kg.chunk_triples, all_triples=kg.triples,
            diagnostics=diagnostics,
        )
