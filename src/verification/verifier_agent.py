"""Module — Verifier Agent (Phase 7 orchestrator).

`verify(decomposition, uec) -> VerificationReport`. For each atomic claim from
Phase 6 it decides SUPPORTED / NOT_SUPPORTED / CONTRADICTED, using:

  * a SEPARATE judge (NLI model) — not the generator, so no self-verification;
  * a TWO-STAGE scope — check the claim against its CITED chunk(s) first; only if
    that fails, retry against the rest of the UEC. This tells apart a correctly
    cited claim (scope="cited"), a grounded-but-mis-cited claim (scope="uec"),
    and a hallucination (scope="none").

Uncited claims (Phase 6 uncited=true) are NOT_SUPPORTED by definition — strict
grounding, no judge call spent. An optional secondary LLM judge runs in parallel
purely to report inter-judge agreement (kappa), never as the headline metric.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..kb.llm import LLMBackend, get_qwen_backend
from .config import VerifierConfig
from .judges import (Judge, NLIJudge, LLMJudge,
                     SUPPORTED, NOT_SUPPORTED, CONTRADICTED)
from .verifier import ClaimVerdict, VerificationReport, aggregate


class VerifierAgent:
    def __init__(self, cfg: VerifierConfig,
                 judge: Optional[Judge] = None,
                 secondary_judge: Optional[Judge] = None,
                 llm: Optional[LLMBackend] = None):
        self.cfg = cfg
        self._judge = judge                    # primary (injectable for tests)
        self._secondary = secondary_judge
        self._llm = llm

    # --- lazy judges -------------------------------------------------------
    def _primary(self) -> Judge:
        if self._judge is None:
            v = self.cfg.verifier
            self._judge = NLIJudge(v.nli_model_name, v.entail_threshold,
                                   v.contradict_threshold)
        return self._judge

    def _secondary_judge(self) -> Optional[Judge]:
        v = self.cfg.verifier
        if not v.secondary_llm_judge:
            return None
        if self._secondary is None:
            llm = self._llm or get_qwen_backend(
                v.llm_model_name, max_new_tokens=v.llm_max_new_tokens,
                load_in_4bit=v.llm_load_in_4bit)
            self._secondary = LLMJudge(llm, max_new_tokens=v.llm_max_new_tokens)
        return self._secondary

    # --- main --------------------------------------------------------------
    def verify(self, decomposition: dict, uec: dict) -> VerificationReport:
        v = self.cfg.verifier
        chunk_text = {e["chunk_id"]: e.get("text", "") for e in uec.get("evidence", [])}
        all_chunk_ids = list(chunk_text.keys())
        primary = self._primary()
        secondary = self._secondary_judge()

        verdicts: List[ClaimVerdict] = []
        for c in decomposition.get("claims", []):
            verdict = self._verify_claim(c, chunk_text, all_chunk_ids, primary)
            if secondary is not None and not c.get("uncited"):
                ev = self._join_text([chunk_text.get(cid, "")
                                      for cid in c.get("cited_chunk_ids", [])])
                verdict.secondary_verdict = secondary.judge(ev, c["text"]).verdict
            verdicts.append(verdict)

        return aggregate(decomposition.get("query", ""), verdicts, v.min_faithful)

    # --- per-claim ---------------------------------------------------------
    def _verify_claim(self, c: dict, chunk_text: Dict[str, str],
                      all_chunk_ids: List[str], judge: Judge) -> ClaimVerdict:
        cited = c.get("cited_chunk_ids", [])

        # strict grounding: no citation -> unsupported, no judge call
        if c.get("uncited") or not cited:
            return ClaimVerdict(
                claim_id=c["id"], text=c["text"], verdict=NOT_SUPPORTED,
                scope="none", cited_markers=c.get("cited_markers", []),
                reason="claim cites no evidence")

        # stage 1: against the CITED chunk(s)
        cited_ev = self._join_text([chunk_text.get(cid, "") for cid in cited])
        r = judge.judge(cited_ev, c["text"])
        if r.verdict == SUPPORTED:
            return ClaimVerdict(
                claim_id=c["id"], text=c["text"], verdict=SUPPORTED, scope="cited",
                cited_markers=c.get("cited_markers", []), support_chunk_ids=cited,
                reason=r.reason, scores=r.to_dict())
        # a contradiction by the cited evidence is the most serious signal — keep it
        if r.verdict == CONTRADICTED:
            return ClaimVerdict(
                claim_id=c["id"], text=c["text"], verdict=CONTRADICTED, scope="cited",
                cited_markers=c.get("cited_markers", []), support_chunk_ids=cited,
                reason=r.reason, scores=r.to_dict())

        # stage 2: fallback against the REST of the UEC (grounded but mis-cited?)
        if self.cfg.verifier.uec_fallback:
            others = [cid for cid in all_chunk_ids if cid not in cited]
            for cid in others:
                r2 = judge.judge(chunk_text.get(cid, ""), c["text"])
                if r2.verdict == SUPPORTED:
                    return ClaimVerdict(
                        claim_id=c["id"], text=c["text"], verdict=SUPPORTED,
                        scope="uec", cited_markers=c.get("cited_markers", []),
                        support_chunk_ids=[cid], reason=r2.reason, scores=r2.to_dict())

        # supported by nothing retrieved -> hallucination
        return ClaimVerdict(
            claim_id=c["id"], text=c["text"], verdict=NOT_SUPPORTED, scope="none",
            cited_markers=c.get("cited_markers", []), reason=r.reason,
            scores=r.to_dict())

    @staticmethod
    def _join_text(texts: List[str]) -> str:
        return "\n\n".join(t.strip() for t in texts if t and t.strip())
