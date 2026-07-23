"""Phase 8 — Evaluation.

Runs the full pipeline over a WixQA QA set and aggregates paper-ready metrics in
four families — Retrieval, Answer Quality, Faithfulness, Abstention — with
mean±std and explicit N. Answerable-subset filtering, answered-only quality, and
checkpoint/resume are built in.
"""

from .config import EvaluationConfig
from .evaluator import Evaluator
from .metrics import token_f1, rouge_l, BERTScorer, mean_std, aggregate_field
from .reporting import build_summary, render_console, render_markdown, write_report

__all__ = [
    "EvaluationConfig", "Evaluator",
    "token_f1", "rouge_l", "BERTScorer", "mean_std", "aggregate_field",
    "build_summary", "render_console", "render_markdown", "write_report",
]
