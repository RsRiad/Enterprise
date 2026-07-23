"""Typed access to the Phase 5 abstention configuration.

Turns ``enterprise/configs/phase5.yaml`` into a small object graph so the agent
reads ``cfg.abstention.min_valid_citations`` instead of digging through dicts.
Mirrors the Phase 1-4 config-driven convention — no threshold is hard-coded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from ..kb.io_utils import load_config


@dataclass
class AbstentionParams:
    require_valid_draft: bool
    respect_generator_flag: bool
    min_valid_citations: int
    min_top_rerank_score: Optional[float]
    low_coverage_ratio: float
    abstain_message: str


@dataclass
class AbstentionConfig:
    """Fully-parsed phase5.yaml. Build with ``AbstentionConfig.load(path)``."""
    abstention: AbstentionParams

    @classmethod
    def load(cls, path: str | Path = "enterprise/configs/phase5.yaml") -> "AbstentionConfig":
        c = load_config(path)
        return cls(abstention=AbstentionParams(**c["abstention"]))
