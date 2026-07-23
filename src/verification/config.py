"""Typed access to the Phase 7 verifier configuration.

Turns ``enterprise/configs/phase7.yaml`` into a small object graph so the agent
reads ``cfg.verifier.entail_threshold`` instead of digging through dicts (and a
typo fails loudly at load). Mirrors the Phase 1-6 config-driven convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..kb.io_utils import load_config


@dataclass
class VerifierParams:
    nli_model_name: str
    entail_threshold: float
    contradict_threshold: float
    uec_fallback: bool
    min_faithful: float
    secondary_llm_judge: bool
    llm_model_name: str
    llm_load_in_4bit: bool
    llm_max_new_tokens: int


@dataclass
class VerifierConfig:
    """Fully-parsed phase7.yaml. Build with ``VerifierConfig.load(path)``."""
    verifier: VerifierParams

    @classmethod
    def load(cls, path: str | Path = "enterprise/configs/phase7.yaml") -> "VerifierConfig":
        c = load_config(path)
        return cls(verifier=VerifierParams(**c["verifier"]))
