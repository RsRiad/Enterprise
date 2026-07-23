"""Phase 7 validation — real UEC/claims, deterministic stub judge, no GPU.

No fake/dummy data: the UEC is built from REAL chunk records via the real Phase 3
assembler, and claims are derived from those REAL chunk texts so the two-stage
scope logic (cited -> uec fallback -> none) is driven by real content. The judge
is stubbed with a deterministic substring rule so we test the AGENT's routing +
aggregation math with no model download; the real NLI judge runs via run_verify
on Kaggle.

    python -m enterprise.tests.validate_verification
    python -m enterprise.tests.validate_verification --kb-dir /kaggle/input/wixqa-kb-1k

Skips (returns True) if the KB can't be located, rather than inventing data.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler
from enterprise.src.verification.config import VerifierConfig
from enterprise.src.verification.verifier_agent import VerifierAgent
from enterprise.src.verification.judges import (JudgeResult, SUPPORTED,
                                                NOT_SUPPORTED, CONTRADICTED)
from enterprise.src.verification.verifier import cohens_kappa


def _check(name: str, cond: bool) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


class StubJudge:
    """Deterministic entailment by substring: the claim is SUPPORTED if its text
    occurs in the evidence, CONTRADICTED if the evidence contains the claim text
    prefixed with 'NOT '. Lets us drive cited/uec/none routing from real chunk
    text without a model."""

    def __init__(self):
        self.calls = 0

    def judge(self, evidence_text: str, claim: str) -> JudgeResult:
        self.calls += 1
        ev = evidence_text.lower()
        cl = claim.lower().strip()
        if f"not {cl}" in ev:
            return JudgeResult(CONTRADICTED, contradict=0.9)
        if cl and cl in ev:
            return JudgeResult(SUPPORTED, entail=0.9)
        return JudgeResult(NOT_SUPPORTED, neutral=0.9)


def _real_uec(kb: KnowledgeBase, n: int) -> dict:
    evidence = []
    for i, cid in enumerate(kb.chunk_ids[:n]):
        ch = kb.get_chunk(cid) or {}
        md = kb.get_metadata(cid) or {}
        evidence.append({
            "chunk_id": cid, "text": ch.get("text", ""),
            "token_count": ch.get("token_count"),
            "final_score": float(n - i),
            "scores": {"rerank": float(n - i), "kg": 0.0, "meta": 0.0},
            "source": {"article_id": md.get("article_id"), "url": md.get("url"),
                       "title": md.get("title"), "section": md.get("section"),
                       "article_type": md.get("article_type")},
            "kg_support": [],
        })
    bundle = {"query": "How does this work?", "evidence": evidence, "diagnostics": {}}
    return ContextAssembler(ContextConfig.load()).assemble(bundle).to_dict()


def _snippet(text: str, words: int = 8) -> str:
    """A short verbatim snippet of a chunk — guaranteed to be a substring of it."""
    return " ".join((text or "").split()[:words])


def real_data_checks(kb_dir: Optional[str]) -> bool:
    try:
        kb = KnowledgeBase.open(kb_dir)
        _ = kb.chunk_ids
    except Exception as e:
        print(f"\n== real-data checks SKIPPED (no KB: {e}) ==")
        return True

    print("\n== real-data checks (real UEC/claims, stub judge, no GPU) ==")
    ok = True
    vcfg = VerifierConfig.load()

    uec = _real_uec(kb, ContextConfig.load().context.candidate_pool)
    ev = uec["evidence"]
    ok &= _check("UEC has >=2 evidence chunks", len(ev) >= 2)
    if len(ev) < 2:
        return ok
    e0, e1 = ev[0], ev[1]
    snip0, snip1 = _snippet(e0["text"]), _snippet(e1["text"])
    ok &= _check("real chunk snippets are non-empty", bool(snip0) and bool(snip1))
    if not (snip0 and snip1):
        return ok

    # Claims constructed from REAL chunk text to drive each scope:
    #  c1 supported by its cited chunk        -> SUPPORTED / cited
    #  c2 cites e0 but is only in e1's text    -> SUPPORTED / uec (mis-cited)
    #  c3 pure invention                       -> NOT_SUPPORTED / none (hallucination)
    #  c4 uncited                              -> NOT_SUPPORTED / none, no judge call
    decomp = {"query": uec["query"], "claims": [
        {"id": "c1", "text": snip0, "cited_markers": [e0["marker"]],
         "cited_chunk_ids": [e0["chunk_id"]], "uncited": False},
        {"id": "c2", "text": snip1, "cited_markers": [e0["marker"]],
         "cited_chunk_ids": [e0["chunk_id"]], "uncited": False},
        {"id": "c3", "text": "wixzzz teleporter quantum widget 9000", "cited_markers": [e0["marker"]],
         "cited_chunk_ids": [e0["chunk_id"]], "uncited": False},
        {"id": "c4", "text": "this claim has no citation at all", "cited_markers": [],
         "cited_chunk_ids": [], "uncited": True},
    ]}

    stub = StubJudge()
    rep = VerifierAgent(vcfg, judge=stub).verify(decomp, uec)
    by_id = {c.claim_id: c for c in rep.claim_verdicts}

    ok &= _check("c1 supported by cited chunk (scope=cited)",
                 by_id["c1"].verdict == SUPPORTED and by_id["c1"].scope == "cited")
    ok &= _check("c2 grounded but mis-cited (scope=uec)",
                 by_id["c2"].verdict == SUPPORTED and by_id["c2"].scope == "uec")
    ok &= _check("c2 records the real supporting chunk",
                 by_id["c2"].support_chunk_ids == [e1["chunk_id"]])
    ok &= _check("c3 hallucination -> NOT_SUPPORTED/none",
                 by_id["c3"].verdict == NOT_SUPPORTED and by_id["c3"].scope == "none")
    ok &= _check("c4 uncited -> NOT_SUPPORTED/none",
                 by_id["c4"].verdict == NOT_SUPPORTED and by_id["c4"].scope == "none")

    # uncited claim must NOT cost a judge call (strict grounding shortcut)
    calls_with_uncited = stub.calls
    stub2 = StubJudge()
    VerifierAgent(vcfg, judge=stub2).verify(
        {"query": "q", "claims": [decomp["claims"][3]]}, uec)
    ok &= _check("uncited claim spends no judge call", stub2.calls == 0)

    # --- aggregation math ----------------------------------------------------
    ok &= _check("faithfulness = 2/4", abs(rep.faithfulness - 0.5) < 1e-9)
    ok &= _check("citation_faithfulness = 1/4 (only c1 correctly cited)",
                 abs(rep.citation_faithfulness - 0.25) < 1e-9)
    ok &= _check("n_mis_cited counts c2", rep.n_mis_cited == 1)
    ok &= _check("answer verdict partially_faithful (no contradiction, <min)",
                 rep.answer_verdict == "partially_faithful")

    # --- contradiction path drives 'unfaithful' -----------------------------
    contra_claim = {"id": "x1", "text": snip0, "cited_markers": [e0["marker"]],
                    "cited_chunk_ids": [e0["chunk_id"]], "uncited": False}
    contra_uec = {"query": uec["query"], "evidence": [
        {**e0, "text": "NOT " + snip0}]}   # evidence explicitly negates the claim
    crep = VerifierAgent(vcfg, judge=StubJudge()).verify(
        {"query": "q", "claims": [contra_claim]}, contra_uec)
    ok &= _check("contradiction detected", crep.n_contradicted == 1)
    ok &= _check("any contradiction -> unfaithful", crep.answer_verdict == "unfaithful")
    ok &= _check("contradiction_rate = 1.0", abs(crep.contradiction_rate - 1.0) < 1e-9)

    # --- all-supported -> faithful -------------------------------------------
    good = {"query": "q", "claims": [
        {"id": "g1", "text": snip0, "cited_markers": [e0["marker"]],
         "cited_chunk_ids": [e0["chunk_id"]], "uncited": False}]}
    grep = VerifierAgent(vcfg, judge=StubJudge()).verify(good, uec)
    ok &= _check("all-supported -> faithful", grep.answer_verdict == "faithful")

    # --- Cohen's kappa helper ------------------------------------------------
    ok &= _check("kappa identical = 1.0",
                 abs(cohens_kappa(["A", "B", "A"], ["A", "B", "A"]) - 1.0) < 1e-9)
    ok &= _check("kappa length-mismatch = None",
                 cohens_kappa(["A"], ["A", "B"]) is None)

    print("\n  --- sample verdicts (real UEC, stub judge) ---")
    for c in rep.claim_verdicts:
        print(f"  {c.claim_id} [{c.verdict}/{c.scope}]: {c.text[:55]}")
    return ok


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Validate Phase 7 verifier logic on real UEC data")
    ap.add_argument("--kb-dir", default=None)
    args = ap.parse_args()
    ok = real_data_checks(args.kb_dir)
    print(f"\n{'ALL PASS' if ok else 'FAILURES ABOVE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _cli()
