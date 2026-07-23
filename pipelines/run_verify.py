"""Single-query verification runner — the whole faithfulness pipeline by hand.

    Phase 2 retrieve -> 3 assemble -> 4 generate -> 6 decompose -> 7 verify

Prints, per claim, the 3-way verdict and its scope (cited / uec / none), then the
answer-level faithfulness, citation-faithfulness, and contradiction rate. This is
the number that backs the hallucination-mitigation claim.

The generator uses the shared 4-bit Qwen; the verifier's PRIMARY judge is a
separate NLI model (no self-verification). Both fit on one T4.

    python -m enterprise.pipelines.run_verify "How do I connect a custom domain?"
    python -m enterprise.pipelines.run_verify "..." --kb-dir /kaggle/input/wixqa-kb-1k --json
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
from enterprise.src.verification.config import VerifierConfig
from enterprise.src.verification.verifier_agent import VerifierAgent


def _print_human(rep: dict) -> None:
    print(f"\nQuery: {rep['query']}")
    print(f"\nAnswer verdict: {rep['answer_verdict'].upper()}")
    print(f"  faithfulness          = {rep['faithfulness']}  "
          f"({rep['n_supported']}/{rep['n_claims']} claims supported)")
    print(f"  citation_faithfulness = {rep['citation_faithfulness']}  "
          f"({rep['n_supported_cited']} correctly cited, {rep['n_mis_cited']} mis-cited)")
    print(f"  contradiction_rate    = {rep['contradiction_rate']}  "
          f"({rep['n_contradicted']} contradicted, {rep['n_unsupported']} unsupported)")
    if rep.get("judge_agreement") is not None:
        print(f"  judge_agreement (kappa) = {rep['judge_agreement']}")

    print("\n--- per-claim verdicts ---")
    for c in rep["claim_verdicts"]:
        sec = f"  (2nd:{c['secondary_verdict']})" if c.get("secondary_verdict") else ""
        print(f"  {c['claim_id']} [{c['verdict']}/{c['scope']}]{sec}: {c['text'][:80]}")
        if c.get("reason"):
            print(f"       reason: {c['reason'][:100]}")


def _cli() -> None:
    ap = argparse.ArgumentParser(
        description="Run the full pipeline through Phase 7 verification for one query")
    ap.add_argument("query")
    ap.add_argument("--retrieval-config", default="enterprise/configs/phase2.yaml")
    ap.add_argument("--context-config", default="enterprise/configs/phase3.yaml")
    ap.add_argument("--generator-config", default="enterprise/configs/phase4.yaml")
    ap.add_argument("--decomposer-config", default="enterprise/configs/phase6.yaml")
    ap.add_argument("--verifier-config", default="enterprise/configs/phase7.yaml")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rcfg = RetrievalConfig.load(args.retrieval_config)
    ccfg = ContextConfig.load(args.context_config)
    gcfg = GeneratorConfig.load(args.generator_config)
    dcfg = DecomposerConfig.load(args.decomposer_config)
    vcfg = VerifierConfig.load(args.verifier_config)
    kb = KnowledgeBase.open(args.kb_dir)

    g = gcfg.generator
    qwen = get_qwen_backend(g.model_name, max_new_tokens=g.max_new_tokens,
                            load_in_4bit=g.load_in_4bit)

    bundle = RetrievalAgent(kb, rcfg, query_llm=qwen).retrieve(
        args.query, top_k=ccfg.context.candidate_pool)
    uec = ContextAssembler(ccfg).assemble(bundle).to_dict()
    draft = GeneratorAgent(gcfg, llm=qwen).generate(uec).to_dict()
    decomp = DecomposerAgent(dcfg, llm=qwen).decompose(draft, uec).to_dict()

    # primary judge = separate NLI model; secondary (if enabled) reuses qwen
    rep = VerifierAgent(vcfg, llm=qwen).verify(decomp, uec).to_dict()

    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        _print_human(rep)


if __name__ == "__main__":
    _cli()
