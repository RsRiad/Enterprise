"""Build a QA-anchored subset of the WixQA corpus for a smaller, buildable KB.

The full corpus is 6,221 articles; building its KB (Qwen entity+relation
extraction per chunk) is many GPU-hours. For development, tuning, and honest
evaluation on a T4, we build a ~1,000-article subset — but NOT a random one.

Random subsets are useless for evaluation: the QA sets' gold ``article_ids``
point into the full corpus, so a random slice leaves most questions with no
retrievable answer. Instead we take:

    (all gold articles referenced by the chosen QA sets)  +  random distractors

This guarantees 100% eval coverage (every anchored question is fully answerable)
while the distractors keep retrieval a real needle-in-haystack task that actually
exercises rerank / KG / fusion.

The output is written in the RAW corpus format (id, url, contents, article_type)
at ``<out_dir>/wix_kb_corpus/wix_kb_corpus.jsonl`` so Phase 1 consumes it with
NO code change — just point at it:

    python -m enterprise.pipelines.build_subset_corpus \
        --wixqa-dir /kaggle/input/<wixqa> --out-dir /kaggle/working/wixqa_subset \
        --qa-sets expertwritten simulated --target 1000

    # then build the KB on the subset, NO --limit (that flag is what corrupted
    # the mini KB: it means 'articles' in the chunker but 'chunks' in embed):
    python -m enterprise.pipelines.run_phase1 --dataset-dir /kaggle/working/wixqa_subset

IMPORTANT: never use run_phase1 --limit to size a real KB. Slice the corpus here
(all steps then process the SAME complete set -> chunks == vectors == graph).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Set

from enterprise.src.kb.io_utils import read_jsonl
from enterprise.src.kb.schemas import FIELD_ID
from enterprise.src.kb.paths import resolve_input_dir


# QA-set locations relative to the WixQA root (mirror phase2.yaml eval.qa_sets).
QA_SETS = {
    "expertwritten": "wixqa_expertwritten/test.jsonl",
    "simulated": "wixqa_simulated/test.jsonl",
    "synthetic": "wixqa_synthetic/test.jsonl",
}
CORPUS_RELPATH = "wix_kb_corpus/wix_kb_corpus.jsonl"


def collect_gold_ids(wixqa_dir: Path, qa_sets: List[str]) -> Set[str]:
    """Union of gold article_ids referenced by the chosen QA sets."""
    gold: Set[str] = set()
    for name in qa_sets:
        path = wixqa_dir / QA_SETS[name]
        n_before = len(gold)
        for row in read_jsonl(path):
            gold.update(row.get("article_ids", []))
        print(f"[subset] {name}: +{len(gold) - n_before} new gold ids "
              f"(cumulative {len(gold)})")
    return gold


def select_ids(corpus_ids: List[str], gold: Set[str], target: int,
               seed: int) -> tuple[Set[str], dict]:
    """Choose the subset: all present gold + seeded random distractors to target.

    Gold is never dropped — if gold already exceeds target, we keep all of it and
    add no distractors (the subset is simply larger than requested)."""
    corpus_set = set(corpus_ids)
    gold_present = gold & corpus_set
    gold_missing = gold - corpus_set        # gold not in the corpus (data issue)

    chosen = set(gold_present)
    distractor_pool = [i for i in corpus_ids if i not in chosen]
    n_distractors = max(0, target - len(chosen))
    n_distractors = min(n_distractors, len(distractor_pool))

    rng = random.Random(seed)               # seeded -> reproducible subset
    chosen.update(rng.sample(distractor_pool, n_distractors))

    stats = {
        "gold_referenced": len(gold),
        "gold_present_in_corpus": len(gold_present),
        "gold_missing_from_corpus": len(gold_missing),
        "distractors_added": n_distractors,
        "subset_total": len(chosen),
        "target": target,
    }
    return chosen, stats


def run(wixqa_dir: str | None, out_dir: str, qa_sets: List[str],
        target: int, seed: int) -> dict:
    src_dir = resolve_input_dir(wixqa_dir)
    corpus_path = src_dir / CORPUS_RELPATH
    if not corpus_path.exists():
        raise FileNotFoundError(f"corpus not found at {corpus_path}")

    gold = collect_gold_ids(src_dir, qa_sets)

    # Index the corpus once (id -> raw record), preserving original fields.
    records: Dict[str, dict] = {}
    for rec in read_jsonl(corpus_path):
        rid = str(rec.get(FIELD_ID, "")).strip()
        if rid:
            records[rid] = rec
    corpus_ids = list(records.keys())
    print(f"[subset] corpus has {len(corpus_ids)} articles")

    chosen, stats = select_ids(corpus_ids, gold, target, seed)
    print(f"[subset] stats: {json.dumps(stats, indent=2)}")
    if stats["gold_missing_from_corpus"]:
        print(f"[subset] NOTE: {stats['gold_missing_from_corpus']} gold ids are "
              "absent from the corpus itself (upstream data gap; unreachable by "
              "any KB). Eval recall is capped accordingly for those questions.")

    # Write the subset in raw corpus format so parse_articles reads it unchanged.
    out_corpus = Path(out_dir) / CORPUS_RELPATH
    out_corpus.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_corpus, "w", encoding="utf-8") as f:
        # Deterministic order: gold first (stable), then the rest sorted.
        for rid in sorted(chosen):
            f.write(json.dumps(records[rid], ensure_ascii=False) + "\n")
            n += 1
    print(f"[subset] wrote {n} articles -> {out_corpus}")
    print(f"[subset] build the KB with:\n"
          f"    python -m enterprise.pipelines.run_phase1 --dataset-dir {out_dir}")

    manifest = {"source": str(corpus_path), "out": str(out_corpus),
                "qa_sets": qa_sets, "seed": seed, **stats}
    (Path(out_dir) / "subset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Build a QA-anchored corpus subset")
    ap.add_argument("--wixqa-dir", default=None,
                    help="WixQA root (else WIXQA_DIR / Kaggle scan / repo)")
    ap.add_argument("--out-dir", default="/kaggle/working/wixqa_subset")
    ap.add_argument("--qa-sets", nargs="+", default=["expertwritten", "simulated"],
                    choices=list(QA_SETS.keys()))
    ap.add_argument("--target", type=int, default=1000,
                    help="target article count (gold is always kept, even if more)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run(args.wixqa_dir, args.out_dir, args.qa_sets, args.target, args.seed)


if __name__ == "__main__":
    _cli()
