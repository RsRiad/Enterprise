"""Phase 5 support signals — pure, deterministic functions over (draft, UEC).

Each function extracts ONE observable fact about how well the draft is backed by
the evidence. No thresholds and no policy live here — signals only measure; the
agent (decision.py) applies the config thresholds. Keeping measurement separate
from policy means every signal is independently testable and every threshold is
an ablation knob.

None of this judges TRUTH (is the claim correct?) — that is Phase 6. These are
COVERAGE / SUPPORT signals: is the draft grounded in enough distinct evidence to
be worth showing?
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class SupportSignals:
    n_valid_citations: int         # distinct valid [E#] the draft cites
    n_evidence: int                # evidence chunks available in the UEC
    coverage_ratio: float          # distinct cited chunks / available evidence
    top_rerank_score: Optional[float]   # best rerank score in the UEC (retrieval strength)
    draft_valid: bool              # Phase 4 mechanical validity
    generator_insufficient: bool   # Phase 4 raised insufficient_evidence
    has_bad_citations: bool        # draft cited markers not in evidence (hallucinated)


def compute_signals(draft: dict, uec: dict) -> SupportSignals:
    """Compute all support signals from a Phase 4 DraftAnswer dict + Phase 3 UEC
    dict. Reads only fields both contracts already expose."""
    evidence = uec.get("evidence", [])
    n_evidence = len(evidence)

    # Distinct chunks actually cited by valid markers (used_chunks is already
    # marker-validated + resolved in Phase 4).
    used = draft.get("used_chunks", [])
    n_valid_citations = len(set(used))

    coverage_ratio = (n_valid_citations / n_evidence) if n_evidence else 0.0

    # Retrieval strength: the best rerank score among the UEC evidence. Evidence
    # is rank-ordered, so the first item is the top — but we max() to be safe.
    scores = [e.get("rerank_score") for e in evidence if e.get("rerank_score") is not None]
    top_rerank_score = max(scores) if scores else None

    warnings = draft.get("warnings", [])
    has_bad_citations = any("not in evidence" in w for w in warnings)

    return SupportSignals(
        n_valid_citations=n_valid_citations,
        n_evidence=n_evidence,
        coverage_ratio=coverage_ratio,
        top_rerank_score=top_rerank_score,
        draft_valid=bool(draft.get("valid", True)),
        generator_insufficient=bool(draft.get("insufficient_evidence", False)),
        has_bad_citations=has_bad_citations,
    )
