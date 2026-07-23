"""Typed access to the Phase 2 retrieval configuration.

One place turns ``enterprise/configs/phase2.yaml`` into a small object graph so the
rest of the retrieval package reads ``cfg.fusion.alpha`` instead of digging
through nested dicts (and typos fail loudly). Mirrors the Phase 1 convention of
config-driven code — nothing downstream hard-codes a knob.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from ..kb.io_utils import load_config


@dataclass
class RetrievalParams:
    top_n: int
    final_k: int
    embed_model_fallback: str
    query_prefix_fallback: str


@dataclass
class QueryParams:
    extract_entities: bool
    entity_model: str
    entity_max_new_tokens: int
    entity_load_in_4bit: bool


@dataclass
class KGParams:
    entity_link_threshold: float
    entity_link_top_k: int
    max_hops: int
    hop_decay: float
    idf_weighting: bool           # discount hub entities by inverse mention-frequency
    max_candidates: int           # cap KG-surfaced chunks added to the rerank pool


@dataclass
class DedupParams:
    enabled: bool
    cosine_threshold: float


@dataclass
class RerankParams:
    enabled: bool
    model_name: str
    batch_size: int


@dataclass
class FusionParams:
    alpha: float
    beta: float
    gamma: float
    meta_reliability: Dict[str, float]
    meta_default: float
    pool_size: int      # only the top-N by rerank enter fusion/normalization
    kg_gate: bool       # KG term only adds (never subtracts) — a pure boost
    mode: str           # "banded" (tie-break) | "additive" (legacy weighted sum)
    tie_band: float     # banded: rerank prob gap within which chunks are "tied"


@dataclass
class EvalParams:
    qa_sets: Dict[str, str]
    k_values: List[int]


@dataclass
class RetrievalConfig:
    """Fully-parsed phase2.yaml. Build with ``RetrievalConfig.load(path)``."""
    retrieval: RetrievalParams
    query: QueryParams
    kg: KGParams
    dedup: DedupParams
    rerank: RerankParams
    fusion: FusionParams
    eval: EvalParams
    seed: int

    @classmethod
    def load(cls, path: str | Path = "enterprise/configs/phase2.yaml") -> "RetrievalConfig":
        c = load_config(path)
        return cls(
            retrieval=RetrievalParams(**c["retrieval"]),
            query=QueryParams(**c["query"]),
            kg=KGParams(**c["kg"]),
            dedup=DedupParams(**c["dedup"]),
            rerank=RerankParams(**c["rerank"]),
            fusion=FusionParams(**c["fusion"]),
            eval=EvalParams(**c["eval"]),
            seed=c.get("seed", 42),
        )
