"""Typed access to the Phase 3 context configuration.

Turns ``enterprise/configs/phase3.yaml`` into a small object graph so the
assembler reads ``cfg.context.token_budget`` instead of digging through nested
dicts (and typos fail loudly). Mirrors the Phase 1/2 config-driven convention —
nothing downstream hard-codes a knob.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..kb.io_utils import load_config


@dataclass
class KGContextParams:
    include: bool
    max_facts: int


@dataclass
class ContextParams:
    candidate_pool: int
    max_evidence: int
    token_budget: int
    reserve_answer: int
    per_chunk_overhead: int
    count_with_generator_tokenizer: bool
    generator_model: str
    ordering: str                 # "rank" | "article_grouped"
    kg: KGContextParams


@dataclass
class ContextConfig:
    """Fully-parsed phase3.yaml. Build with ``ContextConfig.load(path)``."""
    context: ContextParams

    @classmethod
    def load(cls, path: str | Path = "enterprise/configs/phase3.yaml") -> "ContextConfig":
        c = load_config(path)
        ctx = dict(c["context"])
        ctx["kg"] = KGContextParams(**ctx["kg"])
        return cls(context=ContextParams(**ctx))
