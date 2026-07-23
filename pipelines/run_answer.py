"""Single-query end-to-end runner — the full answer pipeline by hand.

Chains every stage for one question:

    Phase 2 retrieve -> Phase 3 assemble -> Phase 4 generate -> Phase 5 gate

Phase 5 (deterministic, no LLM) decides whether to stand behind the draft or
abstain, with a confidence level and limitations. ONE Qwen backend is shared by
retrieval + generation so the 4-bit model loads exactly once on a T4.

    python -m enterprise.pipelines.run_answer "How do I connect a custom domain?"
    python -m enterprise.pipelines.run_answer "..." --kb-dir /kaggle/input/wixqa-kb-1k --json
"""

from __future__ import annotations

import argparse
import json

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.kb.llm import get_qwen_backend
from enterprise.src.retrieval.config import RetrievalConfig
from enterprise.src.retrieval.retrieval_agent import RetrievalAgent
from enterprise.src.context.config import ContextConfig
from enterprise.src.context.assembler import ContextAssembler
from enterprise.src.generation.config import GeneratorConfig
from enterprise.src.generation.generator_agent import GeneratorAgent
from enterprise.src.limitation.config import AbstentionConfig
from enterprise.src.limitation.abstention_agent import AbstentionAgent


def _print_human(resp: dict) -> None:
    print(f"\nQuery: {resp['query']}")
    print(f"Decision: {resp['decision'].upper()}   confidence: {resp['confidence']}")
    if resp["reasons"]:
        print(f"Abstain reasons: {resp['reasons']}")
    if resp["limitations"]:
        print("Limitations:")
        for l in resp["limitations"]:
            print(f"  - {l}")

    print("\n--- final answer (user-facing) ---")
    print(resp["final_answer"])

    if resp["decision"] == "abstain":
        print("\n--- suppressed draft (preserved for analysis) ---")
        print(resp["draft_answer"])

    if resp["citations"]:
        print(f"\nCitations ({len(resp['citations'])}):")
        for c in resp["citations"]:
            print(f"  [{c['marker']}] {c['chunk_id']}  {c.get('title')} / {c.get('section')}")


def _cli() -> None:
    ap = argparse.ArgumentParser(
        description="Run the full answer pipeline (retrieval + assembly + generation + abstention) for one query")
    ap.add_argument("query")
    ap.add_argument("--retrieval-config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--context-config", default="enterprise/configs/phase3.yaml")
    ap.add_argument("--generator-config", default="enterprise/configs/phase4.yaml")
    ap.add_argument("--abstention-config", default="enterprise/configs/phase5.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--json", action="store_true", help="dump raw response json")
    args = ap.parse_args()

    rcfg = RetrievalConfig.load(args.retrieval_config)
    ccfg = ContextConfig.load(args.context_config)
    gcfg = GeneratorConfig.load(args.generator_config)
    acfg = AbstentionConfig.load(args.abstention_config)
    kb = KnowledgeBase.open(args.kb_dir)

    # ONE Qwen backend shared across retrieval entity-extraction + generation.
    g = gcfg.generator
    qwen = get_qwen_backend(g.model_name, max_new_tokens=g.max_new_tokens,
                            load_in_4bit=g.load_in_4bit)

    bundle = RetrievalAgent(kb, rcfg, query_llm=qwen).retrieve(
        args.query, top_k=ccfg.context.candidate_pool)
    uec = ContextAssembler(ccfg).assemble(bundle).to_dict()
    draft = GeneratorAgent(gcfg, llm=qwen).generate(uec).to_dict()
    resp = AbstentionAgent(acfg).review(draft, uec).to_dict()

    if args.json:
        print(json.dumps(resp, indent=2, ensure_ascii=False))
    else:
        _print_human(resp)


if __name__ == "__main__":
    _cli()
