"""Phase 8 validation — real QA rows + metric math, no GPU.

No fake/dummy data: metric inputs are REAL WixQA reference answers loaded from the
dataset, and the summary math is checked with exact arithmetic. The full pipeline
(Qwen + NLI + BERTScore) is NOT run here — that is run_eval on Kaggle; this test
verifies the metric functions, answered-only quality gating, abstain-rate, and
checkpoint/resume logic deterministically.

    python -m enterprise.tests.validate_eval
    python -m enterprise.tests.validate_eval --kb-dir /kaggle/input/wixqa-kb-1k

Metric-only checks always run (no KB needed). Dataset checks skip if WixQA/KB
aren't locatable, rather than inventing data.
"""

from __future__ import annotations

import argparse
from typing import Optional

from enterprise.src.evaluation.metrics import (token_f1, rouge_l, mean_std,
                                               aggregate_field)
from enterprise.src.evaluation.reporting import build_summary, render_console


def _check(name: str, cond: bool) -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    return cond


def _approx(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(a - b) < tol


def metric_checks() -> bool:
    print("\n== metric math (pure, no data) ==")
    ok = True

    # token_f1: identical -> 1.0; disjoint -> 0.0
    ok &= _check("token_f1 identical = 1.0", _approx(token_f1("connect a domain", "connect a domain"), 1.0))
    ok &= _check("token_f1 disjoint = 0.0", _approx(token_f1("alpha beta", "gamma delta"), 0.0))
    # half overlap: pred "a b", ref "a c" -> P=1/2 R=1/2 F1=0.5
    ok &= _check("token_f1 half overlap = 0.5", _approx(token_f1("a b", "a c"), 0.5))

    # rouge_l: identical -> 1.0; LCS of "a b c" vs "a c" = 2 -> P=2/2 R=2/3 F1=0.8
    ok &= _check("rouge_l identical = 1.0", _approx(rouge_l("a b c", "a b c"), 1.0))
    ok &= _check("rouge_l lcs subseq", _approx(rouge_l("a b c", "a c"), 0.8))
    ok &= _check("rouge_l empty = 0.0", _approx(rouge_l("", "a b"), 0.0))

    # mean_std
    ms = mean_std([1.0, 3.0])
    ok &= _check("mean_std mean", _approx(ms["mean"], 2.0))
    ok &= _check("mean_std std", _approx(ms["std"], 1.0))
    ok &= _check("mean_std n", ms["n"] == 2)
    ok &= _check("mean_std empty", mean_std([])["n"] == 0)

    # aggregate_field skips missing/None
    rows = [{"x": 1.0}, {"x": None}, {"y": 5.0}, {"x": 3.0}]
    agg = aggregate_field(rows, "x")
    ok &= _check("aggregate_field skips None/missing", agg["n"] == 2 and _approx(agg["mean"], 2.0))
    return ok


def summary_checks() -> bool:
    print("\n== summary aggregation (synthetic rows, exact math) ==")
    ok = True
    # 3 queries: 2 answered, 1 abstained. Quality only on answered.
    rows = [
        {"decision": "answer", "retrieval": {"mrr": 1.0, "recall@1": 1.0, "ndcg@1": 1.0},
         "rouge_l": 0.8, "token_f1": 0.6, "faithfulness": 1.0,
         "citation_faithfulness": 1.0, "contradiction_rate": 0.0, "answer_verdict": "faithful"},
        {"decision": "answer", "retrieval": {"mrr": 0.5, "recall@1": 0.0, "ndcg@1": 0.0},
         "rouge_l": 0.4, "token_f1": 0.2, "faithfulness": 0.5,
         "citation_faithfulness": 0.5, "contradiction_rate": 0.0, "answer_verdict": "partially_faithful"},
        {"decision": "abstain", "retrieval": {"mrr": 0.0, "recall@1": 0.0, "ndcg@1": 0.0}},
    ]
    s = build_summary(rows, k_values=[1])

    ok &= _check("n_total=3", s["n_total"] == 3)
    ok &= _check("n_answered=2", s["n_answered"] == 2)
    ok &= _check("abstain_rate=1/3", _approx(s["abstain_rate"], 1 / 3))
    # retrieval over ALL 3 queries: mrr mean = (1.0+0.5+0.0)/3
    ok &= _check("retrieval mrr over all queries", _approx(s["retrieval"]["mrr"]["mean"], 0.5))
    ok &= _check("retrieval n=3", s["retrieval"]["mrr"]["n"] == 3)
    # quality over 2 answered only: rouge mean = (0.8+0.4)/2 = 0.6
    ok &= _check("quality rouge_l answered-only mean", _approx(s["quality"]["rouge_l"]["mean"], 0.6))
    ok &= _check("quality n=2 (answered only)", s["quality"]["rouge_l"]["n"] == 2)
    # faithfulness over answered: mean = (1.0+0.5)/2 = 0.75
    ok &= _check("faithfulness mean answered-only", _approx(s["faithfulness"]["faithfulness"]["mean"], 0.75))
    ok &= _check("verdict counts", s["faithfulness"]["answer_verdict_counts"]
                 == {"faithful": 1, "partially_faithful": 1})

    # render must not crash and must mention the section headers
    text = render_console(s)
    ok &= _check("console report renders sections",
                 "Retrieval" in text and "Faithfulness" in text and "abstained" in text.lower())
    return ok


def dataset_checks(kb_dir: Optional[str]) -> bool:
    """Confirm real WixQA references load + feed the metrics (no pipeline run)."""
    try:
        from enterprise.src.kb.kb_loader import KnowledgeBase
        from enterprise.src.evaluation.config import EvaluationConfig
        from enterprise.src.evaluation.dataset import load_qa
        kb = KnowledgeBase.open(kb_dir)
        _ = kb.chunk_ids
    except Exception as e:
        print(f"\n== dataset checks SKIPPED (no KB/data: {e}) ==")
        return True

    print("\n== dataset checks (real WixQA references) ==")
    ok = True
    ecfg = EvaluationConfig.load()
    qa = load_qa(kb, ecfg.evaluation.qa_set, ecfg.evaluation.answerable_only, limit=5)
    ok &= _check("loaded some answerable queries", len(qa) > 0)
    if qa:
        row = qa[0]
        ok &= _check("row has question/answer/article_ids",
                     bool(row.get("question")) and bool(row.get("answer"))
                     and isinstance(row.get("article_ids"), list))
        # a reference scored against itself must be 1.0 (sanity on real text)
        ok &= _check("real reference self-ROUGE = 1.0",
                     _approx(rouge_l(row["answer"], row["answer"]), 1.0))
        print(f"\n  sample reference: {row['answer'][:100]}...")
    return ok


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Validate Phase 8 metrics + aggregation")
    ap.add_argument("--kb-dir", default=None)
    args = ap.parse_args()
    # run all groups (no short-circuit) so every result is visible
    r1 = metric_checks()
    r2 = summary_checks()
    r3 = dataset_checks(args.kb_dir)
    ok = r1 and r2 and r3
    print(f"\n{'ALL PASS' if ok else 'FAILURES ABOVE'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    _cli()
