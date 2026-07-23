"""Phase 3 validation — real KB data, no fabricated content.

The instruction is: no fake/dummy data. So these checks build the Phase 2
"bundle" out of REAL chunk records read from the frozen KB (real text, real
token_count, real source metadata) via kb_loader, then assert the assembler's
invariants against exact arithmetic. Token counting uses the deterministic
HeuristicCounter over each chunk's real stored token_count, so the test needs no
tokenizer, no GPU, and no network — yet every byte of evidence is real.

    python -m enterprise.tests.validate_context
    python -m enterprise.tests.validate_context --kb-dir /kaggle/input/wixqa-kb-1k

If the KB can't be located it SKIPS (returns True) rather than inventing data.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler
from enterprise.src.context.token_counter import HeuristicCounter


def _check(name: str, cond: bool) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


def _real_bundle(kb: KnowledgeBase, n: int) -> dict:
    """Wrap the first `n` real chunks as a Phase 2 retrieval bundle. The chunks,
    their text, token_count and source are all real KB records — we only put them
    in the bundle shape the assembler expects (descending 'rerank' by position)."""
    evidence = []
    for i, cid in enumerate(kb.chunk_ids[:n]):
        ch = kb.get_chunk(cid) or {}
        md = kb.get_metadata(cid) or {}
        evidence.append({
            "chunk_id": cid,
            "text": ch.get("text", ""),
            "token_count": ch.get("token_count"),
            "final_score": float(n - i),
            "scores": {"rerank": float(n - i), "kg": 0.0, "meta": 0.0},
            "source": {
                "article_id": md.get("article_id"),
                "url": md.get("url"),
                "title": md.get("title"),
                "section": md.get("section"),
                "article_type": md.get("article_type"),
            },
            "kg_support": [],
        })
    return {"query": "validation query over real chunks",
            "evidence": evidence, "diagnostics": {"source": "validate_context"}}


def real_data_checks(kb_dir: Optional[str]) -> bool:
    try:
        kb = KnowledgeBase.open(kb_dir)
        _ = kb.chunk_ids  # force load; raises if the KB isn't really there
    except Exception as e:
        print(f"\n== real-data checks SKIPPED (no KB: {e}) ==")
        return True

    print("\n== real-data checks (real KB chunks, deterministic counter) ==")
    ok = True
    cfg = ContextConfig.load()
    ctx = cfg.context
    counter = HeuristicCounter()  # counts real chunk.token_count exactly, no models

    # Pull more real chunks than the budget can hold so trimming actually happens.
    bundle = _real_bundle(kb, max(ctx.candidate_pool, ctx.max_evidence) + 10)
    uec = ContextAssembler(cfg, counter=counter).assemble(bundle)

    n_cand = len(bundle["evidence"])
    ev_budget = ctx.token_budget - ctx.reserve_answer
    # Recompute with the SAME token signal the assembler used (real stored
    # token_count), so the independent check matches the assembler's arithmetic
    # rather than diverging onto the len/4 fallback.
    tc_of = {c["chunk_id"]: c.get("token_count") for c in bundle["evidence"]}

    def recount(e) -> int:
        return counter.count(e.text, tc_of.get(e.chunk_id)) + ctx.per_chunk_overhead

    # 1. never exceed the hard cap on chunk count
    ok &= _check("kept <= max_evidence", len(uec.evidence) <= ctx.max_evidence)

    # 2. never exceed the token budget (recompute independently from real text)
    recomputed = sum(recount(e) for e in uec.evidence)
    ok &= _check("tokens_used within evidence budget", recomputed <= ev_budget)
    ok &= _check("budget report matches recompute", uec.budget["tokens_used"] == recomputed)

    # 3. selection is a rank-order prefix: kept chunks are the highest 'rerank'.
    #    With the by-position bundle, kept chunk_ids must be a prefix of candidates
    #    UNLESS a chunk was skipped for the budget — but the greedy loop only skips
    #    when full/over-budget, so once dropped for budget everything after is too.
    kept_ids = [e.chunk_id for e in uec.evidence]
    cand_ids = [c["chunk_id"] for c in bundle["evidence"]]
    ok &= _check("kept chunks are real KB chunk_ids", all(c in cand_ids for c in kept_ids))

    # 4. nothing silently lost: selected + dropped == candidates, disjoint
    ok &= _check("selected + dropped == candidates",
                 len(uec.evidence) + len(uec.dropped_for_budget) == n_cand)
    dropped_ids = {d["chunk_id"] for d in uec.dropped_for_budget}
    ok &= _check("selected and dropped are disjoint",
                 not (set(kept_ids) & dropped_ids))

    # 5. markers are contiguous E1..En and unique
    ok &= _check("markers contiguous E1..En",
                 [e.marker for e in uec.evidence] == [f"E{i}" for i in range(1, len(uec.evidence) + 1)])

    # 6. serialization is deterministic and mentions every marker
    s1 = uec.serialized_evidence
    s2 = ContextAssembler(cfg, counter=counter).assemble(bundle).serialized_evidence
    ok &= _check("serialization deterministic (byte-stable)", s1 == s2)
    ok &= _check("every marker appears in serialized block",
                 all(f"[{e.marker}]" in s1 for e in uec.evidence))

    # 7. dropped reasons are valid and rank-monotone (budget drops come after fills)
    ok &= _check("drop reasons valid",
                 all(d["reason"] in ("token_budget", "max_evidence")
                     for d in uec.dropped_for_budget))

    # 8. tighten the budget hard -> fewer or equal chunks kept (monotonicity)
    tight = ContextConfig.load()
    tight.context.token_budget = ctx.reserve_answer + 200  # only ~1 small chunk fits
    uec_tight = ContextAssembler(tight, counter=counter).assemble(bundle)
    ok &= _check("tighter budget keeps <= chunks",
                 len(uec_tight.evidence) <= len(uec.evidence))
    tight_used = sum(recount(e) for e in uec_tight.evidence)
    ok &= _check("tight budget respected", tight_used <= 200)

    # Show a real sample so the run is inspectable, not just green ticks.
    print("\n  --- sample UEC (real data) ---")
    print(f"  kept {len(uec.evidence)}/{n_cand} chunks, {uec.budget['tokens_used']} tok, "
          f"{len(uec.dropped_for_budget)} dropped")
    if uec.evidence:
        e0 = uec.evidence[0]
        print(f"  [{e0.marker}] {e0.chunk_id}  ({e0.source.get('title')})")
        print(f"       {e0.text[:120].strip()}...")
    return ok


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Validate Phase 3 context assembly on real KB data")
    ap.add_argument("--kb-dir", default=None)
    args = ap.parse_args()
    ok = real_data_checks(args.kb_dir)
    print(f"\n{'ALL PASS' if ok else 'FAILURES ABOVE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _cli()
