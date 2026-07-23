"""Module 3 — Knowledge-Graph Retriever (parquet + networkx).

The KG is the parquet export from Phase 1 (nodes/edges); Neo4j was deliberately
deferred. For the 1–2 hop neighbourhood lookups retrieval needs, loading the two
parquet files into an in-memory graph is faster, reproducible on ephemeral
Kaggle kernels, and zero-infra.

Graph schema (from Phase 1 PHASE1_OUTPUTS.md):
    nodes: node_id, label(Article|Chunk|Entity), name, type, url, title, ...
    edges: src, dst, type(HAS_CHUNK|MENTIONS|REL), relation, evidence_chunk_id
      * MENTIONS: chunk_id -> entity_node        (evidence_chunk_id = the chunk)
      * REL:      entity   -> entity   (relation, evidence_chunk_id = source chunk)
    Entity node_id is the lowercased name.

Why this matters for fusion: every KG signal traces back to a ``chunk_id`` via
``evidence_chunk_id``. So instead of ranking triples against chunks (incompatible
objects), the KG produces a per-chunk BOOST plus the supporting triples. The UEC
stays chunk-centric.

Two-stage retrieval:
  1. Entity linking — free-text query entities rarely string-match graph node
     names ("custom domain" vs "Custom Domains"), so we link by bge embedding
     cosine, not exact match. This is the hard part and the reason the branch
     works at all.
  2. Traversal — BFS over REL edges from the linked entities up to ``max_hops``.
     An entity reached at hop h contributes ``link_sim * hop_decay**h`` to every
     chunk that MENTIONS it. Triples among the reached entities are collected as
     evidence, keyed to their ``evidence_chunk_id``.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..kb.kb_loader import KnowledgeBase
from .config import RetrievalConfig
from .vector_retriever import QueryEmbedder
from .query_processor import resolve_embed_model


@dataclass
class KGResult:
    chunk_scores: Dict[str, float] = field(default_factory=dict)      # chunk_id -> kg score
    chunk_triples: Dict[str, List[dict]] = field(default_factory=dict)  # chunk_id -> [triple]
    triples: List[dict] = field(default_factory=list)                 # all supporting triples
    linked_entities: List[dict] = field(default_factory=list)         # audit: query->node links


class KGRetriever:
    """Loads the parquet graph once (lazy) and answers entity-seeded queries."""

    def __init__(self, kb: KnowledgeBase, cfg: RetrievalConfig,
                 embedder: Optional[QueryEmbedder] = None):
        self.kb = kb
        self.cfg = cfg
        # Share the bge embedder with the vector branch so we never load bge twice.
        self.embedder = embedder or QueryEmbedder(resolve_embed_model(kb, cfg))
        self._built = False
        # populated by _build()
        self._mentions: Dict[str, List[str]] = {}     # entity_node -> [chunk_id]
        self._rel_adj: Dict[str, List[Tuple[str, dict]]] = {}  # entity -> [(nbr, triple)]
        self._entity_names: List[str] = []             # row-aligned to _entity_ids/_emb
        self._entity_ids: List[str] = []
        self._entity_emb: Optional[np.ndarray] = None
        self._idf: Dict[str, float] = {}              # entity_node -> IDF weight

    # --- one-time graph assembly ------------------------------------------
    def _build(self) -> None:
        if self._built:
            return
        nodes, edges = self.kb.load_graph()

        entity_mask = nodes["label"] == "Entity"
        ent_nodes = nodes[entity_mask]
        # Prefer the display name; fall back to node_id (which is the lc name).
        self._entity_ids = ent_nodes["node_id"].astype(str).tolist()
        self._entity_names = (
            ent_nodes["name"].fillna(ent_nodes["node_id"]).astype(str).tolist()
        )

        mentions: Dict[str, List[str]] = defaultdict(list)
        rel_adj: Dict[str, List[Tuple[str, dict]]] = defaultdict(list)
        for e in edges.itertuples(index=False):
            etype = getattr(e, "type", None)
            if etype == "MENTIONS":
                # src = chunk_id, dst = entity node
                mentions[str(e.dst)].append(str(e.src))
            elif etype == "REL":
                triple = {
                    "head": str(e.src),
                    "relation": getattr(e, "relation", None),
                    "tail": str(e.dst),
                    "evidence_chunk_id": getattr(e, "evidence_chunk_id", None),
                }
                # undirected adjacency so traversal reaches both endpoints
                rel_adj[str(e.src)].append((str(e.dst), triple))
                rel_adj[str(e.dst)].append((str(e.src), triple))
        self._mentions = dict(mentions)
        self._rel_adj = dict(rel_adj)

        # IDF over the mention graph: an entity mentioned by many chunks is a hub
        # (low information); a rare entity is discriminative. idf = ln(1 + N/df).
        # N = number of distinct chunks that appear in any MENTIONS edge.
        mentioned_chunks = {c for cids in mentions.values() for c in cids}
        n_chunks = max(len(mentioned_chunks), 1)
        self._idf = {
            node: math.log(1.0 + n_chunks / max(len(set(cids)), 1))
            for node, cids in mentions.items()
        }

        if self._entity_names:
            self._entity_emb = self.embedder.encode(self._entity_names)  # normalized
        self._built = True

    # --- stage 1: entity linking ------------------------------------------
    def link_entities(self, query_entities: List[str]) -> List[dict]:
        """Map each free-text query entity to graph entity nodes by embedding
        cosine. Returns [{query_entity, node_id, name, similarity}] above
        threshold, top-k per query entity."""
        self._build()
        if not query_entities or self._entity_emb is None:
            return []
        q = self.embedder.encode(query_entities)                 # [E, dim], normalized
        sims = q @ self._entity_emb.T                            # cosine (both normalized)
        thr = self.cfg.kg.entity_link_threshold
        topk = self.cfg.kg.entity_link_top_k
        links: List[dict] = []
        for qi, qe in enumerate(query_entities):
            order = np.argsort(-sims[qi])[:topk]
            for ni in order:
                score = float(sims[qi, ni])
                if score < thr:
                    break                                        # sorted: rest are lower
                links.append({
                    "query_entity": qe,
                    "node_id": self._entity_ids[ni],
                    "name": self._entity_names[ni],
                    "similarity": score,
                })
        return links

    # --- stage 2: traversal + scoring -------------------------------------
    def retrieve(self, query_entities: List[str]) -> KGResult:
        self._build()
        links = self.link_entities(query_entities)
        result = KGResult(linked_entities=links)
        if not links:
            return result

        decay = self.cfg.kg.hop_decay
        max_hops = self.cfg.kg.max_hops

        # --- Phase A: BFS to find the BEST reach-weight for each entity node ---
        # weight(node) = max over all paths of  seed_similarity * decay**hop.
        # Scoring is deferred to Phase B so a node reachable by several paths
        # contributes exactly once (no double counting). Triples encountered on
        # traversal edges are collected as evidence en route.
        reach: Dict[str, float] = {}
        frontier: deque = deque()
        for lk in links:
            nid, sim = lk["node_id"], lk["similarity"]
            if sim > reach.get(nid, -1.0):
                reach[nid] = sim               # hop 0: weight == similarity
                frontier.append((nid, 0, sim))

        chunk_triples: Dict[str, List[dict]] = defaultdict(list)
        seen_triples: set = set()
        while frontier:
            node, hop, seed_sim = frontier.popleft()
            if hop >= max_hops:
                continue
            for nbr, triple in self._rel_adj.get(node, []):
                tkey = (triple["head"], triple["relation"], triple["tail"],
                        triple["evidence_chunk_id"])
                if tkey not in seen_triples:
                    seen_triples.add(tkey)
                    result.triples.append(triple)
                    ev = triple.get("evidence_chunk_id")
                    if ev:
                        chunk_triples[ev].append(triple)
                w = seed_sim * (decay ** (hop + 1))
                if w > reach.get(nbr, -1.0):    # found a stronger path -> relax
                    reach[nbr] = w
                    frontier.append((nbr, hop + 1, seed_sim))

        # --- Phase B: score chunks from the entities that mention them ---------
        # Each reached entity adds its best weight ONCE to every chunk that
        # mentions it; multiple distinct query-relevant entities on one chunk
        # legitimately accumulate. IDF-weighting (default) scales each entity's
        # contribution by ln(1 + N/df) so a hub like "site" (mentioned by most
        # chunks) adds ~0 and a discriminative entity dominates — the fix for
        # generic overview articles outranking the specific answer.
        use_idf = self.cfg.kg.idf_weighting
        chunk_scores: Dict[str, float] = defaultdict(float)
        for node, weight in reach.items():
            w = weight * self._idf.get(node, 1.0) if use_idf else weight
            for cid in self._mentions.get(node, []):
                chunk_scores[cid] += w

        # Cap the surfaced set: a linked hub can mention thousands of chunks, but
        # only the highest-scoring KG chunks should join the rerank pool.
        cap = self.cfg.kg.max_candidates
        if cap and len(chunk_scores) > cap:
            top = sorted(chunk_scores.items(), key=lambda kv: kv[1], reverse=True)[:cap]
            chunk_scores = dict(top)

        result.chunk_scores = dict(chunk_scores)
        result.chunk_triples = dict(chunk_triples)
        return result
