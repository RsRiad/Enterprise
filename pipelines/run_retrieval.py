"""Single-query retrieval runner — inspect a UEC by hand.

Useful for eyeballing what the retriever returns for one question (the evidence
chunks, their fused scores, the linked entities and KG triples) before trusting
the aggregate eval numbers.

    python -m enterprise.pipelines.run_retrieval "How do I connect a custom domain?"
    python -m enterprise.pipelines.run_retrieval "..." --no-kg --json
"""

from __future__ import annotations

import argparse
import json

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.retrieval.config import RetrievalConfig
from enterprise.src.retrieval.retrieval_agent import RetrievalAgent, RetrievalFlags


def _print_human(uec: dict) -> None:
    print(f"\nQuery: {uec['query']}")
    diag = uec.get("diagnostics", {})
    if diag.get("entities"):
        print(f"Entities: {diag['entities']}")
    if diag.get("linked_entities"):
        links = [f"{l['query_entity']}->{l['name']}({l['similarity']:.2f})"
                 for l in diag["linked_entities"]]
        print(f"Linked:   {links}")
    print(f"Candidates: dense={diag.get('n_dense_candidates')} "
          f"after_dedup={diag.get('n_after_dedup')} "
          f"dropped_dupes={len(diag.get('dropped_duplicates', {}))}")

    print("\nEvidence (ranked):")
    for i, ev in enumerate(uec["evidence"], 1):
        src = ev["source"]
        print(f"  {i}. {ev['chunk_id']}  final={ev['final_score']:.4f} "
              f"{ev['scores']}")
        print(f"     [{src.get('article_type')}] {src.get('title')}"
              f" / {src.get('section')}")
        print(f"     {ev['text'][:160].strip()}...")
        for t in ev.get("kg_support", []):
            print(f"     KG: ({t['head']}) -[{t['relation']}]-> ({t['tail']})")


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Run retrieval for one query")
    ap.add_argument("query")
    ap.add_argument("--config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--no-kg", action="store_true")
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--no-fusion", action="store_true")
    ap.add_argument("--json", action="store_true", help="dump raw UEC json")
    args = ap.parse_args()

    cfg = RetrievalConfig.load(args.config)
    kb = KnowledgeBase.open(args.kb_dir)
    agent = RetrievalAgent(kb, cfg)
    flags = RetrievalFlags(
        use_kg=not args.no_kg, use_rerank=not args.no_rerank,
        use_fusion=not args.no_fusion,
    )
    uec = agent.retrieve(args.query, flags=flags)
    if args.json:
        print(json.dumps(uec, indent=2, ensure_ascii=False))
    else:
        _print_human(uec)


if __name__ == "__main__":
    _cli()
