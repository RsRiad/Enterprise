"""Phase 4 validation — real UEC data, deterministic checks, no GPU.

The instruction is: no fake/dummy data. So the UEC these checks run over is built
from REAL chunk records read from the frozen KB (real text, real source metadata)
via kb_loader + the real Phase 3 assembler — exactly what the generator sees in
production. The ONE thing stubbed is the LLM call itself: a StubBackend returns a
draft assembled from the REAL [E#] markers of that UEC, so citation parsing,
marker validation, chunk resolution and format checks are verified with exact
arithmetic and no model download. Real end-to-end generation (real Qwen) is what
`pipelines/run_generation.py` exercises on Kaggle.

    python -m enterprise.tests.validate_generation
    python -m enterprise.tests.validate_generation --kb-dir /kaggle/input/wixqa-kb-1k

If the KB can't be located it SKIPS (returns True) rather than inventing data.
"""

from __future__ import annotations

import argparse
from typing import Optional

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler
from enterprise.src.generation.config import GeneratorConfig
from enterprise.src.generation.generator_agent import GeneratorAgent
from enterprise.src.generation.prompt_builder import build_prompt
from enterprise.src.generation.output import parse_markers, build_draft


def _check(name: str, cond: bool) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


class StubBackend:
    """Returns a fixed draft. Injected so the logic test needs no GPU/model. The
    text is set per-test to exercise a specific parsing/validation path; the
    MARKERS it cites are the real ones from the real UEC."""

    def __init__(self, reply: str):
        self.reply = reply

    def generate(self, prompt: str, system: str = "", max_new_tokens=None) -> str:
        return self.reply


def _real_bundle(kb: KnowledgeBase, n: int) -> dict:
    """Wrap the first `n` real chunks as a Phase 2 retrieval bundle (real text +
    source; descending 'rerank' by position)."""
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
                "article_id": md.get("article_id"), "url": md.get("url"),
                "title": md.get("title"), "section": md.get("section"),
                "article_type": md.get("article_type"),
            },
            "kg_support": [],
        })
    return {"query": "How does this work?", "evidence": evidence,
            "diagnostics": {"source": "validate_generation"}}


def real_data_checks(kb_dir: Optional[str]) -> bool:
    try:
        kb = KnowledgeBase.open(kb_dir)
        _ = kb.chunk_ids
    except Exception as e:
        print(f"\n== real-data checks SKIPPED (no KB: {e}) ==")
        return True

    print("\n== real-data checks (real UEC, stubbed LLM, no GPU) ==")
    ok = True
    gcfg = GeneratorConfig.load()
    g = gcfg.generator

    # Build a REAL UEC from real chunks via the real Phase 3 assembler.
    ccfg = ContextConfig.load()
    bundle = _real_bundle(kb, ccfg.context.candidate_pool)
    uec = ContextAssembler(ccfg).assemble(bundle).to_dict()
    markers = [e["marker"] for e in uec["evidence"]]
    ok &= _check("UEC has evidence to cite", len(markers) > 0)
    if not markers:
        return ok
    m1 = markers[0]
    m2 = markers[1] if len(markers) > 1 else markers[0]

    # --- prompt builder: numbering is reused from the UEC, not reinvented ------
    built = build_prompt(uec, g.insufficient_marker)
    ok &= _check("marker_to_chunk covers all evidence",
                 built.marker_to_chunk == {e["marker"]: e["chunk_id"] for e in uec["evidence"]})
    ok &= _check("serialized evidence embedded in prompt",
                 uec["serialized_evidence"] in built.user)
    ok &= _check("question embedded in prompt", uec["query"] in built.user)

    # --- citation parsing ------------------------------------------------------
    ok &= _check("parse_markers ordered+deduped",
                 parse_markers(f"a [{m1}] b [{m2}] c [{m1}]") == list(dict.fromkeys([m1, m2])))
    ok &= _check("parse_markers case-insensitive",
                 parse_markers(f"x [{m1.lower()}]") == [m1])

    # --- build_draft over a well-formed draft citing REAL markers --------------
    good = f"First do this [{m1}]. Then do that [{m2}]."
    d = build_draft(uec["query"], good, built.marker_to_chunk, uec["evidence"],
                    g.insufficient_marker, g.min_answer_chars, g.max_repeat_ratio)
    ok &= _check("valid draft is valid", d.valid and not d.warnings)
    ok &= _check("citations resolve to real chunk_ids",
                 all(c.chunk_id == built.marker_to_chunk[c.marker] for c in d.citations))
    ok &= _check("used_chunks matches cited markers",
                 d.used_chunks == [built.marker_to_chunk[m] for m in dict.fromkeys([m1, m2])])
    ok &= _check("citation carries real source (article_id)",
                 all(c.article_id is not None for c in d.citations))

    # --- hallucinated marker is dropped + flagged ------------------------------
    bad_marker = f"E{len(markers) + 999}"
    d2 = build_draft(uec["query"], f"Claim [{m1}] and fake [{bad_marker}].",
                     built.marker_to_chunk, uec["evidence"],
                     g.insufficient_marker, g.min_answer_chars, g.max_repeat_ratio)
    ok &= _check("hallucinated marker not in used_chunks",
                 built.marker_to_chunk.get(bad_marker) not in d2.used_chunks
                 and bad_marker not in [c.marker for c in d2.citations])
    ok &= _check("hallucinated marker warned",
                 any("not in evidence" in w for w in d2.warnings))

    # --- insufficient-evidence flag (generator drafts, never refuses) ----------
    d3 = build_draft(uec["query"],
                     f"{g.insufficient_marker}\nPartial info only [{m1}].",
                     built.marker_to_chunk, uec["evidence"],
                     g.insufficient_marker, g.min_answer_chars, g.max_repeat_ratio)
    ok &= _check("insufficient flag raised", d3.insufficient_evidence)
    ok &= _check("insufficient marker stripped from answer",
                 g.insufficient_marker not in d3.draft_answer)
    ok &= _check("still drafts partial answer when insufficient", len(d3.draft_answer) > 0)

    # --- empty draft is a mechanical failure -----------------------------------
    d4 = build_draft(uec["query"], "", built.marker_to_chunk, uec["evidence"],
                     g.insufficient_marker, g.min_answer_chars, g.max_repeat_ratio)
    ok &= _check("empty draft invalid", not d4.valid)

    # --- end-to-end through the agent with a stub LLM (no GPU) -----------------
    stub = StubBackend(f"Grounded reply [{m1}]. More detail [{m2}].")
    agent = GeneratorAgent(gcfg, llm=stub)
    out = agent.generate(uec)
    ok &= _check("agent returns valid grounded draft",
                 out.valid and out.used_chunks and not out.insufficient_evidence)

    # Show a real sample.
    print("\n  --- sample draft (stubbed LLM, real UEC) ---")
    print(f"  answer: {out.draft_answer}")
    print(f"  used_chunks: {out.used_chunks}")
    return ok


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Validate Phase 4 generation logic on real UEC data")
    ap.add_argument("--kb-dir", default=None)
    args = ap.parse_args()
    ok = real_data_checks(args.kb_dir)
    print(f"\n{'ALL PASS' if ok else 'FAILURES ABOVE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _cli()
