"""Phase 7 — Verifier Agent.

Checks each atomic claim (from Phase 6) against the actual evidence text and
emits a 3-way verdict (SUPPORTED / NOT_SUPPORTED / CONTRADICTED). Uses a separate
NLI judge (no self-verification) and a two-stage scope (cited chunk -> UEC
fallback) to separate correctly-cited, mis-cited, and hallucinated claims. The
core hallucination-measurement stage; produces the Faithfulness metrics.
"""

from .config import VerifierConfig
from .judges import (Judge, JudgeResult, NLIJudge, LLMJudge,
                     SUPPORTED, NOT_SUPPORTED, CONTRADICTED)
from .verifier import ClaimVerdict, VerificationReport, aggregate, cohens_kappa
from .verifier_agent import VerifierAgent

__all__ = [
    "VerifierConfig", "Judge", "JudgeResult", "NLIJudge", "LLMJudge",
    "SUPPORTED", "NOT_SUPPORTED", "CONTRADICTED",
    "ClaimVerdict", "VerificationReport", "aggregate", "cohens_kappa",
    "VerifierAgent",
]
