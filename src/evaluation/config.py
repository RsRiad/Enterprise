"""Typed access to the Phase 8 evaluation configuration.

Turns ``enterprise/configs/phase8.yaml`` into a small object graph so the
evaluator reads ``cfg.evaluation.qa_set`` instead of digging through dicts.
Mirrors the Phase 1-7 config-driven convention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from ..kb.io_utils import load_config


@dataclass
class EvaluationParams:
    qa_set: str
    answerable_only: bool
    limit: Optional[int]
    do_retrieval: bool
    do_quality: bool
    do_faithfulness: bool
    do_bertscore: bool
    bertscore_model: str
    checkpoint_path: str
    summary_path: str
    report_md_path: str
    k_values: List[int]


@dataclass
class EvaluationConfig:
    """Fully-parsed phase8.yaml. Build with ``EvaluationConfig.load(path)``."""
    evaluation: EvaluationParams

    @classmethod
    def load(cls, path: str | Path = "enterprise/configs/phase8.yaml") -> "EvaluationConfig":
        c = load_config(path)
        return cls(evaluation=EvaluationParams(**c["evaluation"]))
