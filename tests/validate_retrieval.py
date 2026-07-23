"""Phase 2 smoke test.

Two layers, so useful signal exists even where models/KB aren't present:

  * Pure-logic checks (always run, no KB, no models): fusion normalization,
    ranking metrics, article collapsing, cosine dedup on synthetic vectors.
    These are what we can verify locally.
  * End-to-end checks (only if a KB with a vector store is mounted, e.g. the
    mini-20 dataset on Kaggle): run a few queries through the ablation stages and
    assert the UEC shape / invariants hold.

    python -m enterprise.tests.validate_retrieval
    python -m enterprise.tests.validate_retrieval --kb-dir /kaggle/input/wixqa-kb-1k
"""

from __future__ import annotations

import argparse

import numpy as np

from enterprise.src.retrieval.fusion import _minmax, _minmax_positive, Fusion
from enterprise.pipelines.evaluate_retrieval import _metrics, _ranked_articles, STAGES


def _check(name: str, cond: bool) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


def pure_logic_checks() -> bool:
    print("\n== pure-logic checks (no KB, no models) ==")
    ok = True

    # min-max: constant input -> all zeros; else scaled to [0,1]
    ok &= _check("minmax constant -> 0", set(_minmax({"a": 5, "b": 5}).values()) == {0.0})
    mm = _minmax({"a": 0.0, "b": 1.0, "c": 0.5})
    ok &= _check("minmax endpoints", mm["a"] == 0.0 and mm["b"] == 1.0 and abs(mm["c"] - 0.5) < 1e-9)
    ok &= _check("minmax empty", _minmax({}) == {})

    # metrics: perfect ranking
    m = _metrics(["A", "B", "C"], ["A", "B"], [1, 3])
    ok &= _check("recall@3 all found", abs(m["recall@3"] - 1.0) < 1e-9)
    ok &= _check("recall@1 half", abs(m["recall@1"] - 0.5) < 1e-9)
    ok &= _check("mrr first hit", abs(m["mrr"] - 1.0) < 1e-9)
    # miss then hit at rank 2 -> mrr 0.5, ndcg@1 = 0
    m2 = _metrics(["X", "A"], ["A"], [1, 2])
    ok &= _check("mrr rank2", abs(m2["mrr"] - 0.5) < 1e-9)
    ok &= _check("ndcg@1 miss", abs(m2["ndcg@1"] - 0.0) < 1e-9)

    # article collapse: dedupe by article, order preserved, fall back to chunk_id
    uec = {"evidence": [
        {"chunk_id": "a1::0", "source": {"article_id": "a1"}},
        {"chunk_id": "a1::3", "source": {"article_id": "a1"}},
        {"chunk_id": "a2::1", "source": {"article_id": None}},
    ]}
    ok &= _check("article collapse", _ranked_articles(uec) == ["a1", "a2"])

    ok &= _check("ladder is cumulative", STAGES["dense"].use_rerank is False
                 and STAGES["fusion"].use_fusion is True)

    # min-max-positive: divide by max, weakest supported stays > 0
    mp = _minmax_positive({"a": 1.0, "b": 4.0})
    ok &= _check("minmax_positive top->1", abs(mp["b"] - 1.0) < 1e-9 and abs(mp["a"] - 0.25) < 1e-9)
    ok &= _check("minmax_positive empty", _minmax_positive({}) == {})

    ok &= _fusion_invariants()
    return ok


def _fp(**kw):
    """FusionParams with test defaults; override per case."""
    from enterprise.src.retrieval.config import FusionParams
    base = dict(alpha=0.80, beta=0.15, gamma=0.05,
                meta_reliability={"article": 1.0}, meta_default=0.5,
                pool_size=30, kg_gate=True, mode="banded", tie_band=0.05)
    base.update(kw)
    return FusionParams(**base)


def _fusion_invariants() -> bool:
    """Fusion must never demote a chunk the reranker clearly preferred.

    BANDED mode (default): rerank is authoritative; KG/meta only reorder chunks
    whose rerank probabilities are within tie_band. ADDITIVE mode (legacy): the
    weighted sum, kept for ablation.
    """
    from enterprise.src.retrieval.config import RetrievalConfig

    class _KB:  # meta lookup only; every chunk is a plain 'article'
        def get_metadata(self, cid): return {"article_type": "article"}

    cfg = RetrievalConfig.load()
    kb = _KB()
    # logits far apart -> distinct bands; e,f near-tied at the top.
    rerank = {"a": 4.0, "b": 1.0, "c": -1.0, "d": -3.0}
    tied = {"e": 3.00, "f": 2.99}   # sigmoid gap ~0.0002 << tie_band

    # --- banded: a clear rerank leader is never overtaken by KG -------------
    cfg.fusion = _fp(mode="banded")
    fused = Fusion(kb, cfg).fuse(rerank, {"c": 9.0, "d": 9.0}, top_k=4)
    order = [f.chunk_id for f in fused]
    ok = _check("banded: strong KG on weak chunks can't beat rerank leader",
                order == ["a", "b", "c", "d"])

    # --- banded: within a genuine tie, KG decides ---------------------------
    cfg.fusion = _fp(mode="banded", tie_band=0.05)
    fused = Fusion(kb, cfg).fuse(tied, {"f": 5.0}, top_k=2)  # f slightly lower but KG-backed
    ok &= _check("banded: KG breaks a true tie (f over e)",
                 [f.chunk_id for f in fused] == ["f", "e"])

    # --- banded: no KG => exact rerank order --------------------------------
    cfg.fusion = _fp(mode="banded")
    order = [f.chunk_id for f in Fusion(kb, cfg).fuse(rerank, {}, top_k=4)]
    ok &= _check("banded: no KG -> rerank order", order == ["a", "b", "c", "d"])

    # --- additive (legacy) still works & respears the gate ------------------
    cfg.fusion = _fp(mode="additive", beta=0.0, gamma=0.0)
    order = [f.chunk_id for f in Fusion(kb, cfg).fuse(rerank, {}, top_k=4)]
    ok &= _check("additive: beta=gamma=0 -> rerank order", order == ["a", "b", "c", "d"])
    return ok


def _synthetic_dedup_check() -> bool:
    """Dedup logic on hand-built normalized vectors (no KB needed)."""
    print("\n== dedup logic (synthetic vectors) ==")
    from enterprise.src.retrieval.config import RetrievalConfig
    from enterprise.src.retrieval.deduplicator import Deduplicator

    cfg = RetrievalConfig.load()

    # Fake KB just for the two artifacts dedup touches.
    class _FakeKB:
        def __init__(self, emb, ids):
            self._emb, self._ids = emb, ids
        def load_embeddings(self):
            return self._emb
        def load_faiss(self):
            return None, self._ids

    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    w = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    emb = np.stack([v, v.copy(), w])           # rows 0,1 identical; 2 orthogonal
    dd = Deduplicator(_FakeKB(emb, ["c0", "c1", "c2"]), cfg)
    res = dd.deduplicate(["c0", "c1", "c2"])
    ok = _check("keeps c0,c2; drops c1->c0",
                res.kept == ["c0", "c2"] and res.dropped == {"c1": "c0"})
    return ok


def end_to_end_checks(kb_dir: str | None) -> bool:
    from enterprise.src.kb.kb_loader import KnowledgeBase
    from enterprise.src.retrieval.config import RetrievalConfig
    from enterprise.src.retrieval.retrieval_agent import RetrievalAgent, RetrievalFlags

    try:
        kb = KnowledgeBase.open(kb_dir)
        summary = kb.summary()
    except FileNotFoundError as e:
        print(f"\n== end-to-end checks SKIPPED (no KB): {e} ==")
        return True   # not a failure: nothing to test here

    if not summary.get("has_vectorstore"):
        print("\n== end-to-end checks SKIPPED (KB has no vector store yet) ==")
        return True

    print(f"\n== end-to-end checks (KB={summary['kb_dir']}) ==")
    cfg = RetrievalConfig.load()
    agent = RetrievalAgent(kb, cfg)
    q = "How do I connect a custom domain?"
    ok = True

    dense = agent.retrieve(q, RetrievalFlags(use_kg=False, use_dedup=False,
                                             use_rerank=False, use_fusion=False))
    ok &= _check("dense returns evidence", len(dense["evidence"]) > 0)
    ok &= _check("evidence has chunk_id+text",
                 all(e["chunk_id"] and "text" in e for e in dense["evidence"]))

    # Default (Option A): rerank ranks, KG rides along as evidence, not scoring.
    full = agent.retrieve(q, RetrievalFlags())
    ok &= _check("default returns <= final_k",
                 len(full["evidence"]) <= cfg.retrieval.final_k)
    ok &= _check("scores present", all("scores" in e for e in full["evidence"]))
    ok &= _check("default ranks by rerank (descending)",
                 all(full["evidence"][i]["scores"]["rerank"]
                     >= full["evidence"][i + 1]["scores"]["rerank"]
                     for i in range(len(full["evidence"]) - 1)))
    # KG evidence should still ride along in the UEC (triples attached / listed).
    has_kg_evidence = bool(full.get("kg_facts")) or any(
        e.get("kg_support") for e in full["evidence"])
    ok &= _check("KG evidence present in UEC (not used for ranking)", has_kg_evidence)
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 smoke test")
    ap.add_argument("--kb-dir", default=None)
    args = ap.parse_args()

    ok = pure_logic_checks()
    ok &= _synthetic_dedup_check()
    ok &= end_to_end_checks(args.kb_dir)

    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
