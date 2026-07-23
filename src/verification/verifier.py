"""Phase 7 output contract + aggregation.

Holds the per-claim verdict record (ClaimVerdict), the answer-level report
(VerificationReport), and the pure functions that turn claim verdicts into the
faithfulness metrics. No model lives here — the orchestrator (verifier_agent.py)
runs the judges and hands verdicts to ``aggregate``.

The metric split that makes this defensible (see phase7.yaml):
  * scope: "cited"  -> claim supported by the chunk it actually cited (best)
  * scope: "uec"    -> supported only by OTHER retrieved evidence (mis-cited)
  * scope: "none"   -> supported by nothing retrieved (hallucination)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .judges import SUPPORTED, NOT_SUPPORTED, CONTRADICTED


@dataclass
class ClaimVerdict:
    claim_id: str
    text: str
    verdict: str                       # SUPPORTED | NOT_SUPPORTED | CONTRADICTED
    scope: str                         # "cited" | "uec" | "none"
    cited_markers: List[str] = field(default_factory=list)
    support_chunk_ids: List[str] = field(default_factory=list)  # what actually supported it
    reason: str = ""
    scores: Optional[dict] = None      # primary judge raw scores (audit)
    secondary_verdict: Optional[str] = None   # LLM judge verdict, if run

    def to_dict(self) -> dict:
        d = {
            "claim_id": self.claim_id, "text": self.text, "verdict": self.verdict,
            "scope": self.scope, "cited_markers": self.cited_markers,
            "support_chunk_ids": self.support_chunk_ids, "reason": self.reason,
            "scores": self.scores,
        }
        if self.secondary_verdict is not None:
            d["secondary_verdict"] = self.secondary_verdict
        return d


@dataclass
class VerificationReport:
    query: str
    claim_verdicts: List[ClaimVerdict]
    faithfulness: float                # supported / total
    citation_faithfulness: float       # supported-by-CITED / total
    contradiction_rate: float          # contradicted / total
    answer_verdict: str                # faithful | partially_faithful | unfaithful
    n_claims: int
    n_supported: int
    n_supported_cited: int
    n_mis_cited: int                   # grounded but cited the wrong chunk
    n_unsupported: int
    n_contradicted: int
    judge_agreement: Optional[float] = None   # Cohen's kappa vs secondary judge

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "faithfulness": round(self.faithfulness, 4),
            "citation_faithfulness": round(self.citation_faithfulness, 4),
            "contradiction_rate": round(self.contradiction_rate, 4),
            "answer_verdict": self.answer_verdict,
            "n_claims": self.n_claims,
            "n_supported": self.n_supported,
            "n_supported_cited": self.n_supported_cited,
            "n_mis_cited": self.n_mis_cited,
            "n_unsupported": self.n_unsupported,
            "n_contradicted": self.n_contradicted,
            "judge_agreement": (round(self.judge_agreement, 4)
                                if self.judge_agreement is not None else None),
            "claim_verdicts": [c.to_dict() for c in self.claim_verdicts],
        }


def cohens_kappa(a: List[str], b: List[str]) -> Optional[float]:
    """Cohen's kappa between two judges' label sequences. None if undefined."""
    if not a or len(a) != len(b):
        return None
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = 0.0
    for l in labels:
        pe += (a.count(l) / n) * (b.count(l) / n)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)


def aggregate(query: str, verdicts: List[ClaimVerdict],
              min_faithful: float) -> VerificationReport:
    """Turn per-claim verdicts into the answer-level faithfulness report."""
    n = len(verdicts)
    n_supported = sum(1 for v in verdicts if v.verdict == SUPPORTED)
    n_supported_cited = sum(1 for v in verdicts
                            if v.verdict == SUPPORTED and v.scope == "cited")
    n_mis_cited = sum(1 for v in verdicts
                      if v.verdict == SUPPORTED and v.scope == "uec")
    n_contradicted = sum(1 for v in verdicts if v.verdict == CONTRADICTED)
    n_unsupported = sum(1 for v in verdicts if v.verdict == NOT_SUPPORTED)

    faithfulness = (n_supported / n) if n else 0.0
    citation_faithfulness = (n_supported_cited / n) if n else 0.0
    contradiction_rate = (n_contradicted / n) if n else 0.0

    if n == 0:
        answer_verdict = "unfaithful"
    elif n_contradicted > 0 or faithfulness < min_faithful:
        answer_verdict = "unfaithful" if (n_contradicted > 0 or n_supported == 0) \
            else "partially_faithful"
    else:
        answer_verdict = "faithful"

    # secondary-judge agreement (only meaningful if secondary verdicts exist)
    prim = [v.verdict for v in verdicts if v.secondary_verdict is not None]
    sec = [v.secondary_verdict for v in verdicts if v.secondary_verdict is not None]
    agreement = cohens_kappa(prim, sec) if prim else None

    return VerificationReport(
        query=query, claim_verdicts=verdicts,
        faithfulness=faithfulness, citation_faithfulness=citation_faithfulness,
        contradiction_rate=contradiction_rate, answer_verdict=answer_verdict,
        n_claims=n, n_supported=n_supported, n_supported_cited=n_supported_cited,
        n_mis_cited=n_mis_cited, n_unsupported=n_unsupported,
        n_contradicted=n_contradicted, judge_agreement=agreement)
