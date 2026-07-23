"""Per-query fusion diagnostic — see WHERE the gold article lands, not just the
aggregate metric.

The ablation ladder tells us fusion helps or hurts on average; it doesn't tell us
*why*. This does: for each query it runs the rerank-only stage and the full-fusion
stage through the same agent, then prints the rank of the gold article under each,
plus whether the KG branch actually pointed at the gold. That turns "fusion
regressed" into "on query 7 the gold was rank 1 after rerank, rank 4 after fusion,
and KG never linked to it" — which is what you tune on.

    python -m enterprise.pipelines.diagnose_fusion --qa-set expertwritten --limit 10
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional

from enterprise.src.kb.io_utils import read_jsonl
from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.kb.paths import resolve_input_dir
from enterprise.src.retrieval.config import RetrievalConfig
from enterprise.src.retrieval.retrieval_agent import RetrievalAgent, RetrievalFlags


def _ranked_articles(uec: dict) -> List[str]:
    seen, order = set(), []
    for ev in uec["evidence"]:
        aid = (ev.get("source") or {}).get("article_id") or ev["chunk_id"].split("::", 1)[0]
        if aid not in seen:
            seen.add(aid)
            order.append(aid)
    return order


def _gold_rank(ranked: List[str], gold: set) -> Optional[int]:
    """1-based rank of the first gold article, or None if absent."""
    for i, aid in enumerate(ranked):
        if aid in gold:
            return i + 1
    return None


def _fmt(rank: Optional[int]) -> str:
    return f"#{rank}" if rank else "MISS"


def run(qa_set: str, limit: Optional[int], config_path: str,
        kb_dir: Optional[str], dataset_dir: Optional[str]) -> None:
    cfg = RetrievalConfig.load(config_path)
    kb = KnowledgeBase.open(kb_dir)
    agent = RetrievalAgent(kb, cfg)
    qa_path = resolve_input_dir(dataset_dir) / cfg.eval.qa_sets[qa_set]
    qa = list(read_jsonl(qa_path))
    if limit:
        qa = qa[:limit]

    rr_flags = RetrievalFlags(use_kg=True, use_dedup=True, use_rerank=True, use_fusion=False)
    fu_flags = RetrievalFlags(use_kg=True, use_dedup=True, use_rerank=True, use_fusion=True)
    depth = cfg.retrieval.top_n

    print(f"[diag] fusion.mode={cfg.fusion.mode} tie_band={cfg.fusion.tie_band} "
          f"beta={cfg.fusion.beta} gamma={cfg.fusion.gamma}")
    print(f"[diag] {len(qa)} queries from {qa_set}\n")
    print(f"{'#':>2}  {'rerank':>6}  {'fusion':>6}  {'KG->gold?':>9}  delta  question")

    better = worse = same = 0
    for i, row in enumerate(qa):
        gold = set(row.get("article_ids", []))
        rr = _ranked_articles(agent.retrieve(row["question"], flags=rr_flags, top_k=depth))
        uec = agent.retrieve(row["question"], flags=fu_flags, top_k=depth)
        fu = _ranked_articles(uec)
        rr_rank, fu_rank = _gold_rank(rr, gold), _gold_rank(fu, gold)

        # did the KG branch surface any chunk from a gold article?
        kg_hits_gold = any(
            (c.split("::", 1)[0] in gold)
            for c in (uec.get("diagnostics", {}).get("kg_chunk_ids") or [])
        )
        # delta in reciprocal rank (positive = fusion improved)
        rr_rr = 1.0 / rr_rank if rr_rank else 0.0
        fu_rr = 1.0 / fu_rank if fu_rank else 0.0
        tag = "  =="
        if fu_rr > rr_rr + 1e-9:
            better += 1; tag = " ++"
        elif fu_rr < rr_rr - 1e-9:
            worse += 1; tag = " --"
        else:
            same += 1

        q = row["question"][:60].replace("\n", " ")
        print(f"{i:>2}  {_fmt(rr_rank):>6}  {_fmt(fu_rank):>6}  "
              f"{('yes' if kg_hits_gold else 'no'):>9}  {tag}  {q}")

    print(f"\n[diag] fusion vs rerank on gold rank:  better={better}  worse={worse}  same={same}")
    if worse:
        print("[diag] any 'worse' row is a fusion regression — inspect its KG->gold column.")


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Per-query fusion diagnostic")
    ap.add_argument("--qa-set", default="expertwritten",
                    choices=["expertwritten", "simulated", "synthetic"])
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--dataset-dir", default=None)
    args = ap.parse_args()
    run(args.qa_set, args.limit, args.config, args.kb_dir, args.dataset_dir)


if __name__ == "__main__":
    _cli()
