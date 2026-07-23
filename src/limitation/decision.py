"""Phase 5 decision contract + policy.

Applies the config thresholds to the measured SupportSignals and produces the
AbstentionDecision. Split from signals.py so measurement (what is true about the
draft) stays separate from policy (what we do about it) — the thresholds here are
all ablation knobs, the signals are not.

Two tiers, deliberately:
  * HARD gates -> abstain. Any one firing means the draft is not answerable
    (mechanically broken, ungrounded, or the generator itself flagged
    insufficient evidence).
  * SOFT signals -> keep the answer but step confidence down and record a
    limitation. These surface honest caveats without refusing outright.

Truth is NOT judged here (Phase 6). This is a coverage/support gate only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .config import AbstentionParams
from .signals import SupportSignals

_CONFIDENCE_LADDER = ["high", "medium", "low"]


@dataclass
class AbstentionDecision:
    decision: str                  # "answer" | "abstain"
    confidence: str                # "high" | "medium" | "low"
    reasons: List[str] = field(default_factory=list)       # why abstained (hard gates)
    limitations: List[str] = field(default_factory=list)   # caveats (soft signals)

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "reasons": self.reasons,
            "limitations": self.limitations,
        }


def _downgrade(confidence: str) -> str:
    i = _CONFIDENCE_LADDER.index(confidence)
    return _CONFIDENCE_LADDER[min(i + 1, len(_CONFIDENCE_LADDER) - 1)]


def decide(signals: SupportSignals, cfg: AbstentionParams) -> AbstentionDecision:
    """Turn signals + thresholds into an abstain/answer decision."""
    reasons: List[str] = []

    # --- HARD gates: any -> abstain ------------------------------------------
    if cfg.require_valid_draft and not signals.draft_valid:
        reasons.append("draft_mechanically_invalid")
    if cfg.respect_generator_flag and signals.generator_insufficient:
        reasons.append("generator_flagged_insufficient")
    if signals.n_valid_citations < cfg.min_valid_citations:
        reasons.append("too_few_valid_citations")
    if (cfg.min_top_rerank_score is not None
            and signals.top_rerank_score is not None
            and signals.top_rerank_score < cfg.min_top_rerank_score):
        reasons.append("weak_top_evidence")

    if reasons:
        return AbstentionDecision(decision="abstain", confidence="low", reasons=reasons)

    # --- SOFT signals: keep answer, step confidence down + note limitation ---
    confidence = "high"
    limitations: List[str] = []

    if signals.n_evidence and signals.coverage_ratio < cfg.low_coverage_ratio:
        confidence = _downgrade(confidence)
        limitations.append(
            f"Answer draws on {signals.n_valid_citations} of "
            f"{signals.n_evidence} available sources; coverage is limited.")
    if signals.has_bad_citations:
        confidence = _downgrade(confidence)
        limitations.append(
            "The draft referenced evidence that was not provided; those "
            "references were removed.")

    return AbstentionDecision(decision="answer", confidence=confidence,
                              reasons=[], limitations=limitations)
