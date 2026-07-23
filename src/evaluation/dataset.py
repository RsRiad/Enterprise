"""Phase 8 dataset loading — WixQA QA set + answerable-subset filter.

WixQA QA rows are ``{question, answer, article_ids}``: the reference answer for
quality metrics, and the gold article_ids for retrieval metrics. On the 1k KB
most of the full corpus is absent, so we filter to the ANSWERABLE SUBSET —
queries whose gold article_ids are actually present in this KB — and report N so
the paper is honest about what was evaluated.
"""

from __future__ import annotations

from typing import List, Optional

from ..kb.io_utils import read_jsonl
from ..kb.kb_loader import KnowledgeBase
from ..kb.paths import resolve_input_dir


# QA-set relative paths (mirror phase2.yaml eval.qa_sets so both agree).
QA_SETS = {
    "expertwritten": "wixqa_expertwritten/test.jsonl",
    "simulated": "wixqa_simulated/test.jsonl",
    "synthetic": "wixqa_synthetic/test.jsonl",
}


def kb_article_ids(kb: KnowledgeBase) -> set:
    """Article ids present in the KB (chunk_id encodes '{article}::{i}')."""
    return {cid.split("::", 1)[0] for cid in kb.chunk_ids}


def load_qa(kb: KnowledgeBase, qa_set: str, answerable_only: bool,
            limit: Optional[int], dataset_dir: Optional[str] = None) -> List[dict]:
    """Load a QA set, optionally restricting to the answerable subset, then slice
    to ``limit``. Returns rows with question / answer / article_ids intact."""
    qa_path = resolve_input_dir(dataset_dir) / QA_SETS[qa_set]
    qa = list(read_jsonl(qa_path))
    before = len(qa)

    if answerable_only:
        present = kb_article_ids(kb)
        qa = [r for r in qa if set(r.get("article_ids", [])) & present]
        print(f"[eval] answerable subset: {len(qa)}/{before} queries have gold "
              f"articles in this KB ({len(present)} articles present)")

    if limit is not None:
        qa = qa[:limit]
    print(f"[eval] evaluating {len(qa)} queries from '{qa_set}'")
    return qa
