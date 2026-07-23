"""Module — Limitation / Abstention Agent (Phase 5 orchestrator).

A stateless, deterministic gate: (DraftAnswer, UEC) -> final response. NO LLM.

    draft + UEC
      -> compute_signals    (coverage, citation count, retrieval strength, flags)
      -> decide             (hard gates -> abstain; soft signals -> confidence)
      -> package            (final_answer = draft, or the abstain message)

Why deterministic (Option A): reproducible, GPU-free, and every threshold is an
ablation knob whose contribution shows up cleanly in the Phase 7 eval. The only
LLM judgement in the pipeline is Phase 6's claim verifier, so this stage never
competes with it.

The original draft is ALWAYS preserved (even on abstain) so Phase 6/7 can still
analyse what the generator produced; only the user-facing ``final_answer`` swaps
to the abstention message when we abstain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from .config import AbstentionConfig
from .signals import compute_signals
from .decision import decide, AbstentionDecision


@dataclass
class FinalResponse:
    query: str
    decision: str                  # "answer" | "abstain"
    confidence: str                # "high" | "medium" | "low"
    final_answer: str              # user-facing text (draft, or abstain message)
    draft_answer: str              # original Phase 4 draft, always preserved
    citations: List[dict] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "decision": self.decision,
            "confidence": self.confidence,
            "final_answer": self.final_answer,
            "draft_answer": self.draft_answer,
            "citations": self.citations,
            "reasons": self.reasons,
            "limitations": self.limitations,
        }


class AbstentionAgent:
    def __init__(self, cfg: AbstentionConfig):
        self.cfg = cfg

    def review(self, draft: dict, uec: dict) -> FinalResponse:
        """Gate a Phase 4 draft against its Phase 3 UEC."""
        a = self.cfg.abstention
        signals = compute_signals(draft, uec)
        decision: AbstentionDecision = decide(signals, a)

        query = draft.get("query", uec.get("query", ""))
        draft_text = draft.get("draft_answer", "")

        if decision.decision == "abstain":
            final_answer = a.abstain_message
            # drop citations on abstain — we're not standing behind the draft
            citations: List[dict] = []
        else:
            final_answer = draft_text
            citations = draft.get("citations", [])

        return FinalResponse(
            query=query,
            decision=decision.decision,
            confidence=decision.confidence,
            final_answer=final_answer,
            draft_answer=draft_text,
            citations=citations,
            reasons=decision.reasons,
            limitations=decision.limitations,
        )
