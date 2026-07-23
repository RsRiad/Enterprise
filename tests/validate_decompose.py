"""Phase 6 validation — real UEC data, deterministic decomposition, no GPU.

No fake/dummy data: the UEC is built from REAL chunk records via the real Phase 3
assembler, and the "draft" cites the REAL [E#] markers of that UEC. The
deterministic decomposer is checked with exact assertions (sentence count, marker
binding, uncited flagging, min-length drop). The llm_refine path is exercised with
a StubBackend so marker INHERITANCE is verified with no model download.

    python -m enterprise.tests.validate_decompose
    python -m enterprise.tests.validate_decompose --kb-dir /kaggle/input/wixqa-kb-1k

If the KB can't be located it SKIPS (returns True) rather than inventing data.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler
from enterprise.src.decomposition.config import DecomposerConfig
from enterprise.src.decomposition.decomposer import (decompose_deterministic,
                                                     strip_markers, split_sentences)
from enterprise.src.decomposition.decomposer_agent import DecomposerAgent


def _check(name: str, cond: bool) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


class StubBackend:
    """Splits a sentence into two atomic sub-claims deterministically (no model).
    Used to verify llm_refine marker inheritance without a GPU."""

    def generate(self, prompt: str, system: str = "", max_new_tokens=None) -> str:
        return '{"claims": ["first atomic sub claim here", "second atomic sub claim here"]}'


def _real_uec(kb: KnowledgeBase, n: int) -> dict:
    """Build a real UEC from the first n real chunks via the real assembler."""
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


def _draft(uec: dict, answer: str) -> dict:
    """A Phase 4 draft dict carrying citations for the markers it uses."""
    m2c = {e["marker"]: e["chunk_id"] for e in uec["evidence"]}
    used = [m for m in m2c if f"[{m}]" in answer]
    return {
        "query": uec["query"], "draft_answer": answer,
        "citations": [{"marker": m, "chunk_id": m2c[m]} for m in used],
        "used_chunks": [m2c[m] for m in used],
    }


def real_data_checks(kb_dir: Optional[str]) -> bool:
    try:
        kb = KnowledgeBase.open(kb_dir)
        _ = kb.chunk_ids
    except Exception as e:
        print(f"\n== real-data checks SKIPPED (no KB: {e}) ==")
        return True

    print("\n== real-data checks (real UEC, deterministic decompose, no GPU) ==")
    ok = True
    dcfg = DecomposerConfig.load()
    d = dcfg.decomposer

    uec = _real_uec(kb, ContextConfig.load().context.candidate_pool)
    markers = [e["marker"] for e in uec["evidence"]]
    ok &= _check("UEC has markers", len(markers) >= 2)
    if len(markers) < 2:
        return ok
    m1, m2 = markers[0], markers[1]
    m2c = {e["marker"]: e["chunk_id"] for e in uec["evidence"]}

    # --- deterministic: one claim per sentence, markers bind to real chunks ----
    answer = (f"Connecting a domain requires upgrading to a plan [{m1}][{m2}]. "
              f"You then update the DNS records [{m1}]. "
              f"It also improves your SEO overall.")   # 3rd sentence UNCITED
    draft = _draft(uec, answer)
    decomp = DecomposerAgent(dcfg).decompose(draft, uec)

    ok &= _check("mode is deterministic", decomp.decompose_mode == "deterministic")
    ok &= _check("three claims from three sentences", decomp.n_claims == 3)

    c1 = decomp.claims[0]
    ok &= _check("markers stripped from claim text", "[" not in c1.text)
    ok &= _check("claim binds cited markers", c1.cited_markers == [m1, m2])
    ok &= _check("claim binds real chunk_ids",
                 c1.cited_chunk_ids == [m2c[m1], m2c[m2]])

    ok &= _check("uncited sentence flagged uncited",
                 decomp.claims[2].uncited and decomp.claims[2].cited_markers == [])
    ok &= _check("n_uncited counts it", decomp.n_uncited == 1)

    # --- a citation to a marker NOT in the UEC must not bind ------------------
    bad = f"E{len(markers) + 999}"
    draft_bad = {"query": uec["query"],
                 "draft_answer": f"A claim citing a fake marker [{bad}] here.",
                 "citations": [], "used_chunks": []}
    dbad = DecomposerAgent(dcfg).decompose(draft_bad, uec)
    ok &= _check("fake marker does not bind (claim is uncited)",
                 dbad.n_claims == 1 and dbad.claims[0].uncited)

    # --- min_claim_chars drops fragments -------------------------------------
    draft_frag = _draft(uec, f"Yes. Connecting a domain requires a plan [{m1}].")
    dfrag = DecomposerAgent(dcfg).decompose(draft_frag, uec)
    ok &= _check("short fragment dropped", dfrag.n_claims == 1)

    # --- keep_uncited=false drops uncited claims ------------------------------
    import copy
    dcfg2 = copy.deepcopy(dcfg)
    dcfg2.decomposer.keep_uncited = False
    d2 = DecomposerAgent(dcfg2).decompose(draft, uec)
    ok &= _check("keep_uncited=false drops the uncited claim", d2.n_claims == 2)

    # --- llm_refine: sub-claims INHERIT the parent's markers (stub LLM) -------
    dcfg3 = copy.deepcopy(dcfg)
    dcfg3.decomposer.mode = "llm_refine"
    d3 = DecomposerAgent(dcfg3, llm=StubBackend()).decompose(draft, uec)
    ok &= _check("llm_refine mode tagged", d3.decompose_mode == "llm_refine")
    ok &= _check("llm_refine splits into more claims", d3.n_claims > decomp.n_claims)
    refined_c1 = d3.claims[0]
    ok &= _check("refined sub-claim inherits parent markers",
                 refined_c1.cited_markers == [m1, m2]
                 and refined_c1.cited_chunk_ids == [m2c[m1], m2c[m2]])

    # --- pure-logic helpers ---------------------------------------------------
    ok &= _check("strip_markers removes [E#]",
                 strip_markers(f"text [{m1}] more [{m2}]") == "text more")
    ok &= _check("split_sentences keeps terminators",
                 split_sentences("One. Two! Three?") == ["One.", "Two!", "Three?"])

    print("\n  --- sample claims (real UEC) ---")
    for c in decomp.claims:
        tag = " [UNCITED]" if c.uncited else ""
        print(f"  {c.id}: {c.text[:70]}... {c.cited_markers}{tag}")
    return ok


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Validate Phase 6 decomposition on real UEC data")
    ap.add_argument("--kb-dir", default=None)
    args = ap.parse_args()
    ok = real_data_checks(args.kb_dir)
    print(f"\n{'ALL PASS' if ok else 'FAILURES ABOVE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _cli()
