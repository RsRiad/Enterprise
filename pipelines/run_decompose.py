"""Single-query decomposition runner — inspect the claim breakdown by hand.

Chains the REAL pipeline for one question:

    Phase 2 retrieve -> Phase 3 assemble -> Phase 4 generate -> Phase 6 decompose

The decomposer takes the Phase 4 draft (and the UEC for the marker->chunk map)
and splits it into atomic claims, each bound to the [E#] markers it cites. Use it
to see exactly what the later Verifier will check, and which claims are uncited.

On a single T4 ONE Qwen backend is built here and shared across retrieval
entity-extraction, generation, and (in llm_refine mode) decomposition.

    python -m enterprise.pipelines.run_decompose "How do I connect a custom domain?"
    python -m enterprise.pipelines.run_decompose "..." --kb-dir /kaggle/input/wixqa-kb-1k --json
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
from enterprise.src.decomposition.config import DecomposerConfig
from enterprise.src.decomposition.decomposer_agent import DecomposerAgent


def _print_human(decomp: dict) -> None:
    print(f"\nQuery: {decomp['query']}")
    print(f"Mode: {decomp['decompose_mode']}   "
          f"claims={decomp['n_claims']}  uncited={decomp['n_uncited']}")

    print("\n--- draft answer ---")
    print(decomp["draft_answer"])

    print("\n--- claims ---")
    for c in decomp["claims"]:
        tag = "  [UNCITED]" if c["uncited"] else ""
        markers = "".join(f"[{m}]" for m in c["cited_markers"])
        print(f"  {c['id']}: {c['text']} {markers}{tag}")
        if c["cited_chunk_ids"]:
            print(f"       -> {c['cited_chunk_ids']}")


def _cli() -> None:
    ap = argparse.ArgumentParser(
        description="Run Phase 2+3+4 then Phase 6 decomposition for one query")
    ap.add_argument("query")
    ap.add_argument("--retrieval-config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--context-config", default="enterprise/configs/phase3.yaml")
    ap.add_argument("--generator-config", default="enterprise/configs/phase4.yaml")
    ap.add_argument("--decomposer-config", default="enterprise/configs/phase6.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--json", action="store_true", help="dump raw decomposition json")
    args = ap.parse_args()

    rcfg = RetrievalConfig.load(args.retrieval_config)
    ccfg = ContextConfig.load(args.context_config)
    gcfg = GeneratorConfig.load(args.generator_config)
    dcfg = DecomposerConfig.load(args.decomposer_config)
    kb = KnowledgeBase.open(args.kb_dir)

    # ONE Qwen backend, shared across all LLM-using stages (single 4-bit load).
    g = gcfg.generator
    qwen = get_qwen_backend(g.model_name, max_new_tokens=g.max_new_tokens,
                            load_in_4bit=g.load_in_4bit)

    agent = RetrievalAgent(kb, rcfg, query_llm=qwen)
    bundle = agent.retrieve(args.query, top_k=ccfg.context.candidate_pool)
    uec = ContextAssembler(ccfg).assemble(bundle).to_dict()
    draft = GeneratorAgent(gcfg, llm=qwen).generate(uec).to_dict()

    decomp = DecomposerAgent(dcfg, llm=qwen).decompose(draft, uec).to_dict()

    if args.json:
        print(json.dumps(decomp, indent=2, ensure_ascii=False))
    else:
        _print_human(decomp)


if __name__ == "__main__":
    _cli()
