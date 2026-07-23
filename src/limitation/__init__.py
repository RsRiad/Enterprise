"""Phase 5 — Limitation / Abstention Agent.

A stateless, deterministic gate ``(DraftAnswer, UEC) -> FinalResponse``. It reads
Phase 4's draft + Phase 3's UEC, computes support signals (citation count,
coverage, retrieval strength, generator flags), and decides answer-vs-abstain
with a confidence level and honest limitations. NO LLM call — every threshold is
a config-driven ablation knob. Truth-checking is Phase 6, not here.
"""

from .config import AbstentionConfig
from .signals import SupportSignals, compute_signals
from .decision import AbstentionDecision, decide
from .abstention_agent import AbstentionAgent, FinalResponse

__all__ = [
    "AbstentionConfig",
    "SupportSignals",
    "compute_signals",
    "AbstentionDecision",
    "decide",
    "AbstentionAgent",
    "FinalResponse",
]
