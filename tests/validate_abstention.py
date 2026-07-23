"""Phase 5 validation — real UEC data, deterministic checks, no GPU.

No fake/dummy data: the UEC is built from REAL chunk records (real text, real
source) via kb_loader + the real Phase 3 assembler, and the draft dicts fed to
the gate cite the REAL [E#] markers / chunk_ids of that UEC. Phase 5 is pure
logic over the (draft, UEC) contracts, so no model is needed here at all — real
end-to-end (real Qwen draft -> gate) is what `pipelines/run_answer.py` exercises
on Kaggle.

    python -m enterprise.tests.validate_abstention
    python -m enterprise.tests.validate_abstention --kb-dir /kaggle/input/wixqa-kb-1k

Skips (returns True) if the KB can't be located, rather than inventing data.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler
from enterprise.src.limitation.config import AbstentionConfig
from enterprise.src.limitation.abstention_agent import AbstentionAgent


def _check(name: str, cond: bool) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


def _real_bundle(kb: KnowledgeBase, n: int) -> dict:
    """First `n` real chunks as a Phase 2 retrieval bundle (descending rerank)."""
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
    return {"query": "How does this work?", "evidence": evidence,
            "diagnostics": {"source": "validate_abstention"}}


def _draft(uec: dict, markers: List[str], *, valid=True, insufficient=False,
           warnings=None) -> dict:
    """Build a Phase-4-shaped draft dict citing REAL markers of the UEC."""
    m2c = {e["marker"]: e["chunk_id"] for e in uec["evidence"]}
    used = [m2c[m] for m in markers if m in m2c]
    return {
        "query": uec["query"],
        "draft_answer": " ".join(f"Sentence [{m}]." for m in markers) or "",
        "citations": [{"marker": m, "chunk_id": m2c[m]} for m in markers if m in m2c],
        "used_chunks": used,
        "insufficient_evidence": insufficient,
        "warnings": warnings or [],
        "valid": valid,
    }


def real_data_checks(kb_dir: Optional[str]) -> bool:
    try:
        kb = KnowledgeBase.open(kb_dir)
        _ = kb.chunk_ids
    except Exception as e:
        print(f"\n== real-data checks SKIPPED (no KB: {e}) ==")
        return True

    print("\n== real-data checks (real UEC, deterministic gate, no GPU) ==")
    ok = True
    acfg = AbstentionConfig.load()
    agent = AbstentionAgent(acfg)

    ccfg = ContextConfig.load()
    uec = ContextAssembler(ccfg).assemble(_real_bundle(kb, ccfg.context.candidate_pool)).to_dict()
    markers = [e["marker"] for e in uec["evidence"]]
    ok &= _check("UEC has evidence", len(markers) > 0)
    if not markers:
        return ok
    all_m = markers                    # cite everything -> full coverage
    one_m = markers[:1]                # cite one -> low coverage

    # --- ANSWER path: well-grounded draft citing all evidence ----------------
    r = agent.review(_draft(uec, all_m), uec)
    ok &= _check("well-grounded draft -> answer", r.decision == "answer")
    ok &= _check("full coverage -> high confidence", r.confidence == "high")
    ok &= _check("answer keeps the draft as final_answer",
                 r.final_answer == r.draft_answer and r.final_answer != acfg.abstention.abstain_message)
    ok &= _check("answer keeps citations", len(r.citations) == len(all_m))

    # --- ABSTAIN: generator flagged insufficient -----------------------------
    r2 = agent.review(_draft(uec, one_m, insufficient=True), uec)
    ok &= _check("generator insufficient -> abstain", r2.decision == "abstain")
    ok &= _check("abstain reason recorded",
                 "generator_flagged_insufficient" in r2.reasons)
    ok &= _check("abstain swaps in the abstain message",
                 r2.final_answer == acfg.abstention.abstain_message)
    ok &= _check("abstain preserves the original draft for analysis",
                 r2.draft_answer and r2.draft_answer != acfg.abstention.abstain_message)
    ok &= _check("abstain drops citations", r2.citations == [])

    # --- ABSTAIN: zero valid citations ---------------------------------------
    r3 = agent.review(_draft(uec, []), uec)
    ok &= _check("zero citations -> abstain", r3.decision == "abstain")
    ok &= _check("too-few-citations reason", "too_few_valid_citations" in r3.reasons)

    # --- ABSTAIN: mechanically invalid draft ---------------------------------
    r4 = agent.review(_draft(uec, all_m, valid=False), uec)
    ok &= _check("invalid draft -> abstain", r4.decision == "abstain")
    ok &= _check("invalid-draft reason", "draft_mechanically_invalid" in r4.reasons)

    # --- SOFT signal: low coverage downgrades but still answers ---------------
    if len(markers) >= 4:   # need enough evidence for one citation to be < ratio
        r5 = agent.review(_draft(uec, one_m), uec)
        ok &= _check("low coverage still answers", r5.decision == "answer")
        ok &= _check("low coverage downgrades confidence", r5.confidence != "high")
        ok &= _check("low coverage records a limitation", len(r5.limitations) > 0)

    # --- SOFT signal: hallucinated-citation warning downgrades ---------------
    r6 = agent.review(_draft(uec, all_m, warnings=["cited markers not in evidence: ['E99']"]), uec)
    ok &= _check("hallucinated-citation warning still answers", r6.decision == "answer")
    ok &= _check("hallucinated-citation warning downgrades confidence",
                 r6.confidence != "high")

    print("\n  --- sample decisions (real UEC) ---")
    print(f"  full-coverage: {r.decision}/{r.confidence}")
    print(f"  insufficient : {r2.decision}/{r2.confidence}  reasons={r2.reasons}")
    return ok


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Validate Phase 5 abstention logic on real UEC data")
    ap.add_argument("--kb-dir", default=None)
    args = ap.parse_args()
    ok = real_data_checks(args.kb_dir)
    print(f"\n{'ALL PASS' if ok else 'FAILURES ABOVE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _cli()
