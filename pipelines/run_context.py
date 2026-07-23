"""Single-query context runner — inspect a UEC by hand.

Chains the REAL pipeline: Phase 2 retrieval (top_k = context.candidate_pool) ->
Phase 3 assembly -> the token-budgeted, [E#]-numbered UEC that Phase 4 will
consume. Use it to eyeball what the generator will actually see for one question,
including what got dropped for the budget and the serialized evidence block.

    python -m enterprise.pipelines.run_context "How do I connect a custom domain?"
    python -m enterprise.pipelines.run_context "..." --kb-dir /kaggle/input/wixqa-kb-1k --json
"""

from __future__ import annotations

import argparse
import json

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.retrieval.config import RetrievalConfig
from enterprise.src.retrieval.retrieval_agent import RetrievalAgent, RetrievalFlags
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler


def _print_human(uec: dict) -> None:
    b = uec["budget"]
    print(f"\nQuery: {uec['query']}")
    print(f"Budget: used={b['tokens_used']}/{b['evidence_budget']} tok "
          f"(window {b['token_budget']} - reserve {b['reserve_answer']})  "
          f"counter={b['counter']}")
    print(f"Evidence: kept={b['n_selected']}/{b['n_candidates']}  "
          f"dropped={b['n_dropped']}")

    print("\nKept evidence:")
    for e in uec["evidence"]:
        src = e["source"]
        print(f"  [{e['marker']}] {e['chunk_id']}  rerank={e['rerank_score']:.4f}")
        print(f"        [{src.get('article_type')}] {src.get('title')} / {src.get('section')}")

    if uec["dropped_for_budget"]:
        print("\nDropped for budget:")
        for d in uec["dropped_for_budget"]:
            print(f"  rank {d['rank']:>2}  {d['chunk_id']}  "
                  f"{d['tokens']} tok  ({d['reason']})")

    if uec["kg_facts"]:
        print(f"\nKG facts ({len(uec['kg_facts'])}):")
        for f in uec["kg_facts"]:
            print(f"  ({f.get('marker')}) {f['head']} -[{f['relation']}]-> {f['tail']}")

    print("\n--- serialized_evidence (prompt block) ---")
    print(uec["serialized_evidence"])


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Run Phase 2 retrieval + Phase 3 assembly for one query")
    ap.add_argument("query")
    ap.add_argument("--retrieval-config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--context-config", default="enterprise/configs/phase3.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--json", action="store_true", help="dump raw UEC json")
    args = ap.parse_args()

    rcfg = RetrievalConfig.load(args.retrieval_config)
    ccfg = ContextConfig.load(args.context_config)
    kb = KnowledgeBase.open(args.kb_dir)

    agent = RetrievalAgent(kb, rcfg)
    # Ask Phase 2 for a deeper list so Phase 3 has something to trim.
    bundle = agent.retrieve(args.query, flags=RetrievalFlags(),
                            top_k=ccfg.context.candidate_pool)

    uec = ContextAssembler(ccfg).assemble(bundle).to_dict()
    if args.json:
        print(json.dumps(uec, indent=2, ensure_ascii=False))
    else:
        _print_human(uec)


if __name__ == "__main__":
    _cli()
