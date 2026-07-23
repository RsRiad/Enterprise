"""Typed access to the Phase 4 generator configuration.

Turns ``enterprise/configs/phase4.yaml`` into a small object graph so the
generator reads ``cfg.generator.max_new_tokens`` instead of digging through
nested dicts (and typos fail loudly). Mirrors the Phase 1/2/3 config-driven
convention — nothing downstream hard-codes a knob.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..kb.io_utils import load_config


@dataclass
class GeneratorParams:
    model_name: str
    load_in_4bit: bool
    max_new_tokens: int
    min_answer_chars: int
    max_repeat_ratio: float
    insufficient_marker: str


@dataclass
class GeneratorConfig:
    """Fully-parsed phase4.yaml. Build with ``GeneratorConfig.load(path)``."""
    generator: GeneratorParams

    @classmethod
    def load(cls, path: str | Path = "enterprise/configs/phase4.yaml") -> "GeneratorConfig":
        c = load_config(path)
        return cls(generator=GeneratorParams(**c["generator"]))
