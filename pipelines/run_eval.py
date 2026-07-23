"""Phase 8 evaluation CLI — the paper's results run.

Runs the full pipeline over a WixQA QA set (default: expertwritten, answerable
subset, 10-query dev slice) and writes three artifacts:
  * a per-query JSONL trace (checkpoint + appendix/error-analysis material)
  * a summary JSON (machine-readable, every metric mean/std/n)
  * a markdown report (paste into the paper)

    # 10-query dev run on Kaggle (GPU: shared Qwen + NLI judge + BERTScore)
    python -m enterprise.pipelines.run_eval --kb-dir "$KB_DIR"

    # full answerable set, no download for a quick check
    python -m enterprise.pipelines.run_eval --kb-dir "$KB_DIR" --limit 200 --no-bertscore

Config lives in enterprise/configs/phase8.yaml; CLI flags override the common knobs.
"""

from __future__ import annotations

import argparse

from enterprise.src.kb.kb_loader import KnowledgeBase
from enterprise.src.retrieval.config import RetrievalConfig
from enterprise.src.context.config import ContextConfig
from enterprise.src.generation.config import GeneratorConfig
from enterprise.src.limitation.config import AbstentionConfig
from enterprise.src.decomposition.config import DecomposerConfig
from enterprise.src.verification.config import VerifierConfig
from enterprise.src.evaluation.config import EvaluationConfig
from enterprise.src.evaluation.evaluator import Evaluator
from enterprise.src.evaluation.reporting import build_summary, render_console, write_report


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Phase 8 — full-pipeline evaluation on WixQA")
    ap.add_argument("--kb-dir", default=None)
    ap.add_argument("--config", default="enterprise/configs/phase8.yaml")
    ap.add_argument("--qa-set", default=None, choices=["expertwritten", "simulated", "synthetic"])
    ap.add_argument("--limit", type=int, default=None, help="override query cap (dev slice)")
    ap.add_argument("--no-bertscore", action="store_true", help="skip BERTScore (no download)")
    ap.add_argument("--checkpoint", default=None, help="override checkpoint JSONL path")
    args = ap.parse_args()

    ecfg = EvaluationConfig.load(args.config)
    # CLI overrides
    if args.qa_set:
        ecfg.evaluation.qa_set = args.qa_set
    if args.limit is not None:
        ecfg.evaluation.limit = args.limit
    if args.no_bertscore:
        ecfg.evaluation.do_bertscore = False
    if args.checkpoint:
        ecfg.evaluation.checkpoint_path = args.checkpoint

    kb = KnowledgeBase.open(args.kb_dir)
    print(f"[eval] KB: {kb.summary()}")

    evaluator = Evaluator(
        ecfg, kb,
        RetrievalConfig.load(), ContextConfig.load(), GeneratorConfig.load(),
        AbstentionConfig.load(), DecomposerConfig.load(), VerifierConfig.load(),
    )
    rows = evaluator.run()

    summary = build_summary(rows, ecfg.evaluation.k_values)
    print("\n" + render_console(summary))
    write_report(summary, ecfg.evaluation.summary_path, ecfg.evaluation.report_md_path)


if __name__ == "__main__":
    _cli()
