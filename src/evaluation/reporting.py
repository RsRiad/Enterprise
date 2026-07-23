"""Phase 8 reporting — paper-ready aggregation + export.

Takes the per-query rows from the evaluator and produces three artifacts, all
built so the numbers drop straight into a paper:

  * a machine-readable SUMMARY dict (every metric: mean, std, n)
  * a printed CONSOLE table, grouped by metric family
  * a MARKDOWN table file (paste into the paper / appendix)

The metric families mirror the four the framework targets — Retrieval, Quality,
Faithfulness, Abstention — and every quality/faithfulness figure states its N
(answered queries only), so the reader always knows the denominator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .metrics import mean_std, aggregate_field


def build_summary(rows: List[dict], k_values: List[int]) -> dict:
    """Aggregate per-query rows into the summary dict (mean/std/n per metric)."""
    n_total = len(rows)
    answered = [r for r in rows if r.get("decision") == "answer"]
    abstained = [r for r in rows if r.get("decision") == "abstain"]

    summary: Dict[str, object] = {
        "n_total": n_total,
        "n_answered": len(answered),
        "n_abstained": len(abstained),
        "abstain_rate": (len(abstained) / n_total) if n_total else 0.0,
        "answered_rate": (len(answered) / n_total) if n_total else 0.0,
    }

    # Retrieval (over ALL queries — independent of abstention)
    retrieval_rows = [r["retrieval"] for r in rows if "retrieval" in r]
    if retrieval_rows:
        ret: Dict[str, dict] = {"mrr": mean_std([m["mrr"] for m in retrieval_rows])}
        for k in k_values:
            ret[f"recall@{k}"] = mean_std([m[f"recall@{k}"] for m in retrieval_rows])
            ret[f"ndcg@{k}"] = mean_std([m[f"ndcg@{k}"] for m in retrieval_rows])
        summary["retrieval"] = ret

    # Quality (answered queries only)
    quality = {}
    for key in ("rouge_l", "token_f1", "bertscore_f1"):
        agg = aggregate_field(answered, key)
        if agg["n"] > 0:
            quality[key] = agg
    if quality:
        summary["quality"] = quality

    # Faithfulness (answered queries only)
    faith = {}
    for key in ("faithfulness", "citation_faithfulness", "contradiction_rate"):
        agg = aggregate_field(answered, key)
        if agg["n"] > 0:
            faith[key] = agg
    if faith:
        # verdict distribution
        verdicts = [r.get("answer_verdict") for r in answered if r.get("answer_verdict")]
        faith["answer_verdict_counts"] = {
            v: verdicts.count(v) for v in sorted(set(verdicts))} if verdicts else {}
        summary["faithfulness"] = faith

    return summary


def _fmt(agg: dict) -> str:
    return f"{agg['mean']:.4f} ± {agg['std']:.4f} (n={agg['n']})"


def render_console(summary: dict) -> str:
    """Human-readable, grouped table for the notebook/log."""
    L: List[str] = []
    L.append("=" * 66)
    L.append("EVALUATION SUMMARY")
    L.append("=" * 66)
    L.append(f"Queries: {summary['n_total']} total | "
             f"{summary['n_answered']} answered | {summary['n_abstained']} abstained")
    L.append(f"Abstain rate: {summary['abstain_rate']:.4f}   "
             f"Answered rate: {summary['answered_rate']:.4f}")

    if "retrieval" in summary:
        L.append("\n-- Retrieval (all queries, vs gold article_ids) --")
        for k, v in summary["retrieval"].items():
            L.append(f"  {k:<12} {_fmt(v)}")

    if "quality" in summary:
        L.append("\n-- Answer Quality (answered queries only, vs reference) --")
        for k, v in summary["quality"].items():
            L.append(f"  {k:<14} {_fmt(v)}")

    if "faithfulness" in summary:
        L.append("\n-- Faithfulness (answered queries only) --")
        for k, v in summary["faithfulness"].items():
            if k == "answer_verdict_counts":
                L.append(f"  verdicts     {v}")
            else:
                L.append(f"  {k:<20} {_fmt(v)}")

    L.append("=" * 66)
    return "\n".join(L)


def render_markdown(summary: dict) -> str:
    """Markdown tables for pasting into the paper."""
    L: List[str] = []
    L.append(f"# Evaluation Results\n")
    L.append(f"**Queries:** {summary['n_total']} total, "
             f"{summary['n_answered']} answered, {summary['n_abstained']} abstained  ")
    L.append(f"**Abstain rate:** {summary['abstain_rate']:.4f}\n")

    def table(title: str, block: dict):
        L.append(f"\n## {title}\n")
        L.append("| Metric | Mean | Std | N |")
        L.append("|---|---|---|---|")
        for k, v in block.items():
            if isinstance(v, dict) and "mean" in v:
                L.append(f"| {k} | {v['mean']:.4f} | {v['std']:.4f} | {v['n']} |")

    if "retrieval" in summary:
        table("Retrieval", summary["retrieval"])
    if "quality" in summary:
        table("Answer Quality (answered only)", summary["quality"])
    if "faithfulness" in summary:
        fa = {k: v for k, v in summary["faithfulness"].items()
              if k != "answer_verdict_counts"}
        table("Faithfulness (answered only)", fa)
        vc = summary["faithfulness"].get("answer_verdict_counts")
        if vc:
            L.append(f"\n**Answer verdicts:** {vc}\n")
    return "\n".join(L)


def write_report(summary: dict, summary_path: str, report_md_path: str) -> None:
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    Path(summary_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path(report_md_path).write_text(render_markdown(summary), encoding="utf-8")
    print(f"[eval] wrote summary -> {summary_path}")
    print(f"[eval] wrote markdown report -> {report_md_path}")
