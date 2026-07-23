"""Typed access to the Phase 6 decomposer configuration.

Turns ``enterprise/configs/phase6.yaml`` into a small object graph so the
decomposer reads ``cfg.decomposer.mode`` instead of digging through nested dicts
(and typos fail loudly). Mirrors the Phase 1-5 config-driven convention —
nothing downstream hard-codes a knob.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..kb.io_utils import load_config


@dataclass
class DecomposerParams:
    mode: str                     # "deterministic" | "llm_refine"
    min_claim_chars: int
    keep_uncited: bool
    model_name: str
    load_in_4bit: bool
    refine_max_new_tokens: int


@dataclass
class DecomposerConfig:
    """Fully-parsed phase6.yaml. Build with ``DecomposerConfig.load(path)``."""
    decomposer: DecomposerParams

    @classmethod
    def load(cls, path: str | Path = "enterprise/configs/phase6.yaml") -> "DecomposerConfig":
        c = load_config(path)
        return cls(decomposer=DecomposerParams(**c["decomposer"]))
