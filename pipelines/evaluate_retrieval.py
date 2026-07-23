"""Retrieval evaluation harness — the deliverable that makes Phase 2 a result.

WixQA ships ``article_ids`` as retrieval ground truth, so we can measure the
retriever on its own, before any generator exists. We retrieve chunks, collapse
them to a ranked list of unique ARTICLES (first occurrence wins), and score that
ranking against the gold article_ids with:

    Recall@k   fraction of gold articles present in the top-k
    MRR        1 / rank of the first relevant article
    nDCG@k     rank-discounted gain (binary relevance)

The ABLATION LADDER runs the same RetrievalAgent with progressively richer
flags, so each reported number comes from the production pipeline, not a
parallel reimplementation:

    dense        use_kg=F use_dedup=F use_rerank=F use_fusion=F
    +rerank      use_rerank=T
    +kg          use_kg=T                 <- PRODUCTION config (Option A):
                                             rerank ranks; KG adds evidence only
    +fusion      use_fusion=T             <- NEGATIVE ablation: letting KG/meta
                                             reorder via weighted sum REGRESSES
                                             below rerank (KG proximity too noisy
                                             a ranking signal on this corpus), so
                                             fusion is reported, not shipped.

Examples:
    # full ladder on the expertwritten set (Kaggle, GPU)
    python -m enterprise.pipelines.evaluate_retrieval --qa-set expertwritten

    # dense-only baseline, quick 20-query slice
    python -m enterprise.pipelines.evaluate_retrieval --qa-set expertwritten \
        --stages dense --limit 20
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional

from enterprise.src.kb.io_utils import read_jsonl
from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.kb.paths import resolve_input_dir
from enterprise.src.retrieval.config import RetrievalConfig
from enterprise.src.retrieval.retrieval_agent import RetrievalAgent, RetrievalFlags


# --- ablation ladder: cumulative flags ------------------------------------
STAGES: Dict[str, RetrievalFlags] = {
    "dense":   RetrievalFlags(use_kg=False, use_dedup=False, use_rerank=False, use_fusion=False),
    "rerank":  RetrievalFlags(use_kg=False, use_dedup=True,  use_rerank=True,  use_fusion=False),
    "kg":      RetrievalFlags(use_kg=True,  use_dedup=True,  use_rerank=True,  use_fusion=False),
    "fusion":  RetrievalFlags(use_kg=True,  use_dedup=True,  use_rerank=True,  use_fusion=True),
}


# --- metrics ---------------------------------------------------------------
def _ranked_articles(uec: dict) -> List[str]:
    """Collapse UEC evidence chunks to a ranked list of unique article_ids."""
    seen, order = set(), []
    for ev in uec["evidence"]:
        aid = (ev.get("source") or {}).get("article_id")
        if aid is None:
            aid = ev["chunk_id"].split("::", 1)[0]   # chunk_id encodes article_id
        if aid not in seen:
            seen.add(aid)
            order.append(aid)
    return order


def _metrics(ranked: List[str], gold: List[str], k_values: List[int]) -> Dict[str, float]:
    gold_set = set(gold)
    out: Dict[str, float] = {}
    # MRR over the full ranking
    mrr = 0.0
    for i, aid in enumerate(ranked):
        if aid in gold_set:
            mrr = 1.0 / (i + 1)
            break
    out["mrr"] = mrr
    for k in k_values:
        topk = ranked[:k]
        hits = sum(1 for a in topk if a in gold_set)
        out[f"recall@{k}"] = hits / len(gold_set) if gold_set else 0.0
        # nDCG@k with binary relevance
        dcg = sum(1.0 / math.log2(i + 2) for i, a in enumerate(topk) if a in gold_set)
        ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(gold_set), k)))
        out[f"ndcg@{k}"] = dcg / ideal if ideal > 0 else 0.0
    return out


def _mean(dicts: List[Dict[str, float]]) -> Dict[str, float]:
    if not dicts:
        return {}
    keys = dicts[0].keys()
    return {key: sum(d[key] for d in dicts) / len(dicts) for key in keys}


# --- run one stage over a QA set ------------------------------------------
def evaluate_stage(agent: RetrievalAgent, qa: List[dict], flags: RetrievalFlags,
                   k_values: List[int]) -> Dict[str, float]:
    # Rank the full candidate pool (top_n), not just the production final_k, so
    # collapsing chunks->unique articles yields enough articles to score
    # recall@max(k) honestly (adjacent chunks often share an article).
    depth = agent.cfg.retrieval.top_n
    per_query = []
    for row in qa:
        uec = agent.retrieve(row["question"], flags=flags, top_k=depth)
        ranked = _ranked_articles(uec)
        per_query.append(_metrics(ranked, row.get("article_ids", []), k_values))
    return _mean(per_query)


def _kb_article_ids(kb: KnowledgeBase) -> set:
    """Article ids present in the KB (derived from chunk_ids: '{article}::{i}')."""
    return {cid.split("::", 1)[0] for cid in kb.chunk_ids}


def run(qa_set: str, stages: List[str], limit: Optional[int],
        config_path: str, kb_dir: Optional[str], dataset_dir: Optional[str],
        out_path: Optional[str], restrict_to_kb: bool = False) -> dict:
    cfg = RetrievalConfig.load(config_path)
    kb = KnowledgeBase.open(kb_dir)
    print(f"[eval] KB: {kb.summary()}")

    qa_path = resolve_input_dir(dataset_dir) / cfg.eval.qa_sets[qa_set]
    qa = list(read_jsonl(qa_path))

    # A partial KB (e.g. the mini-20) can't contain most gold articles, so raw
    # recall against the full QA set is meaningless. --restrict-to-kb keeps only
    # rows whose gold is actually retrievable here, answering "when the evidence
    # IS in the KB, do we retrieve it?" — the right question for a mini KB.
    if restrict_to_kb:
        present = _kb_article_ids(kb)
        before = len(qa)
        qa = [r for r in qa if set(r.get("article_ids", [])) & present]
        print(f"[eval] restrict-to-kb: kept {len(qa)}/{before} queries whose gold "
              f"articles are in this KB ({len(present)} articles present)")

    if limit is not None:
        qa = qa[:limit]
    print(f"[eval] {len(qa)} queries from {qa_set} ({qa_path})")

    # Build the agent once; models are shared and loaded lazily on first use.
    agent = RetrievalAgent(kb, cfg)

    results: Dict[str, Dict[str, float]] = {}
    for stage in stages:
        flags = STAGES[stage]
        print(f"\n[eval] stage='{stage}' flags={flags.__dict__}")
        m = evaluate_stage(agent, qa, flags, cfg.eval.k_values)
        results[stage] = m
        print("  " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))

    report = {
        "qa_set": qa_set, "n_queries": len(qa), "restrict_to_kb": restrict_to_kb,
        "kb_dir": str(kb.dir), "stages": results,
        "config": {"fusion": cfg.fusion.__dict__, "top_n": cfg.retrieval.top_n},
    }
    if out_path:
        Path(out_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\n[eval] wrote report -> {out_path}")
    return report


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Evaluate retrieval on WixQA ground truth")
    ap.add_argument("--qa-set", default="expertwritten",
                    choices=["expertwritten", "simulated", "synthetic"])
    ap.add_argument("--stages", nargs="+", default=list(STAGES.keys()),
                    choices=list(STAGES.keys()),
                    help="ablation stages to run (default: full ladder)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--out", default=None, help="write JSON report here")
    ap.add_argument("--restrict-to-kb", action="store_true",
                    help="keep only QA rows whose gold articles exist in the KB "
                         "(use for a partial/mini KB so recall is interpretable)")
    args = ap.parse_args()
    run(args.qa_set, args.stages, args.limit, args.config,
        args.kb_dir, args.dataset_dir, args.out, args.restrict_to_kb)


if __name__ == "__main__":
    _cli()
