"""Phase 2 smoke test.

Two layers, so useful signal exists even where models/KB aren't present:

  * Pure-logic checks (always run, no KB, no models): fusion normalization,
    ranking metrics, article collapsing, cosine dedup on synthetic vectors.
    These are what we can verify locally.
  * End-to-end checks (only if a KB with a vector store is mounted, e.g. the
    mini-20 dataset on Kaggle): run a few queries through the ablation stages and
    assert the UEC shape / invariants hold.

    python -m code.tests.validate_retrieval
    python -m code.tests.validate_retrieval --kb-dir /kaggle/input/wixqa-kb-mini20
"""

from __future__ import annotations

import argparse

import numpy as np

from code.src.retrieval.fusion import _minmax
from code.pipelines.evaluate_retrieval import _metrics, _ranked_articles, STAGES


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
    return ok


def _synthetic_dedup_check() -> bool:
    """Dedup logic on hand-built normalized vectors (no KB needed)."""
    print("\n== dedup logic (synthetic vectors) ==")
    from code.src.retrieval.config import RetrievalConfig
    from code.src.retrieval.deduplicator import Deduplicator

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
    from code.src.kb.kb_loader import KnowledgeBase
    from code.src.retrieval.config import RetrievalConfig
    from code.src.retrieval.retrieval_agent import RetrievalAgent, RetrievalFlags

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

    full = agent.retrieve(q, RetrievalFlags())
    ok &= _check("full pipeline returns <= final_k",
                 len(full["evidence"]) <= cfg.retrieval.final_k)
    ok &= _check("scores present", all("scores" in e for e in full["evidence"]))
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
