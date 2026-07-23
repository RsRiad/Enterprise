"""Single-query generation runner — inspect a grounded draft answer by hand.

Chains the REAL end-to-end pipeline for one question:

    Phase 2 retrieve (top_k = context.candidate_pool)
      -> Phase 3 assemble (token-budgeted, [E#]-numbered UEC)
      -> Phase 4 generate (grounded draft answer, inline [E#] citations)

Critical on a single T4: ONE Qwen backend is built here and shared between the
retriever's query-entity extraction and the generator, so the 4-bit model loads
exactly once.

    python -m enterprise.pipelines.run_generation "How do I connect a custom domain?"
    python -m enterprise.pipelines.run_generation "..." --kb-dir /kaggle/input/wixqa-kb-1k --json
"""

from __future__ import annotations

import argparse
import json

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.kb.llm import get_qwen_backend
from enterprise.src.retrieval.config import RetrievalConfig
from enterprise.src.retrieval.retrieval_agent import RetrievalAgent, RetrievalFlags
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler
from enterprise.src.generation.config import GeneratorConfig
from enterprise.src.generation.generator_agent import GeneratorAgent


def _print_human(uec: dict, draft: dict) -> None:
    b = uec["budget"]
    print(f"\nQuery: {uec['query']}")
    print(f"Evidence in UEC: kept={b['n_selected']}/{b['n_candidates']}  "
          f"({b['tokens_used']} tok, counter={b['counter']})")

    print("\n--- draft answer ---")
    print(draft["draft_answer"])

    print(f"\ninsufficient_evidence: {draft['insufficient_evidence']}")
    print(f"valid: {draft['valid']}")
    if draft["warnings"]:
        print(f"warnings: {draft['warnings']}")

    print(f"\nCitations ({len(draft['citations'])}):")
    for c in draft["citations"]:
        print(f"  [{c['marker']}] {c['chunk_id']}  "
              f"{c.get('title')} / {c.get('section')}")
    print(f"used_chunks: {draft['used_chunks']}")


def _cli() -> None:
    ap = argparse.ArgumentParser(
        description="Run Phase 2 retrieval + Phase 3 assembly + Phase 4 generation for one query")
    ap.add_argument("query")
    ap.add_argument("--retrieval-config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--context-config", default="enterprise/configs/phase3.yaml")
    ap.add_argument("--generator-config", default="enterprise/configs/phase4.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--json", action="store_true", help="dump raw draft json")
    args = ap.parse_args()

    rcfg = RetrievalConfig.load(args.retrieval_config)
    ccfg = ContextConfig.load(args.context_config)
    gcfg = GeneratorConfig.load(args.generator_config)
    kb = KnowledgeBase.open(args.kb_dir)

    # ONE Qwen backend, shared between retrieval entity-extraction and generation
    # so the 4-bit model loads exactly once on a single T4.
    g = gcfg.generator
    qwen = get_qwen_backend(g.model_name, max_new_tokens=g.max_new_tokens,
                            load_in_4bit=g.load_in_4bit)

    agent = RetrievalAgent(kb, rcfg, query_llm=qwen)
    bundle = agent.retrieve(args.query, top_k=ccfg.context.candidate_pool)

    uec = ContextAssembler(ccfg).assemble(bundle).to_dict()

    generator = GeneratorAgent(gcfg, llm=qwen)
    draft = generator.generate(uec).to_dict()

    if args.json:
        print(json.dumps(draft, indent=2, ensure_ascii=False))
    else:
        _print_human(uec, draft)


if __name__ == "__main__":
    _cli()
