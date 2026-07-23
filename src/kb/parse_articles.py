"""Step 1 - Article Parser.

Read the raw Wix KB corpus (JSONL) and normalize each record into our internal
``RawArticle`` schema. This is deliberately thin: no cleaning happens here, we
only validate structure and rename ``contents`` -> ``raw_text`` so downstream
steps have stable field names.

Why separate from cleaning? Parsing is a schema/validation concern; cleaning is
a text-quality concern. Keeping them apart means we can re-run cleaning with new
rules without re-reading the source, and any parse errors are caught early.

Run as a script:
    python -m enterprise.src.kb.parse_articles --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterator

from .schemas import (
    RawArticle,
    FIELD_ID,
    FIELD_URL,
    FIELD_CONTENTS,
    FIELD_ARTICLE_TYPE,
)
from .io_utils import load_config, read_jsonl, write_jsonl, update_manifest, utc_now
from .paths import Paths


def parse_records(kb_corpus_path: str | Path, expected_types: list[str]) -> Iterator[dict]:
    """Yield validated RawArticle dicts. Bad rows are skipped with a warning."""
    seen_ids: set[str] = set()
    for i, rec in enumerate(read_jsonl(kb_corpus_path)):
        # --- required fields ---
        missing = [k for k in (FIELD_ID, FIELD_CONTENTS) if k not in rec]
        if missing:
            print(f"[parse] WARN line {i}: missing {missing}, skipping")
            continue

        art_id = str(rec[FIELD_ID]).strip()
        if not art_id:
            print(f"[parse] WARN line {i}: empty id, skipping")
            continue

        # --- de-duplicate by id (id must stay the ground-truth join key) ---
        if art_id in seen_ids:
            print(f"[parse] WARN line {i}: duplicate id {art_id[:12]}..., skipping")
            continue
        seen_ids.add(art_id)

        art_type = str(rec.get(FIELD_ARTICLE_TYPE, "article")).strip() or "article"
        if art_type not in expected_types:
            print(f"[parse] WARN line {i}: unexpected article_type '{art_type}'")

        yield RawArticle(
            id=art_id,
            url=str(rec.get(FIELD_URL, "")).strip(),
            article_type=art_type,
            raw_text=str(rec[FIELD_CONTENTS]),
        ).to_dict()


def run(config_path: str, dataset_dir: str | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()

    if not paths.kb_corpus.exists():
        raise FileNotFoundError(
            f"KB corpus not found at {paths.kb_corpus}. "
            f"On Kaggle, set WIXQA_DIR or pass --dataset-dir."
        )

    print(f"[parse] reading {paths.kb_corpus}")
    n = write_jsonl(
        paths.articles_raw,
        parse_records(paths.kb_corpus, config["input"]["expected_article_types"]),
    )
    print(f"[parse] wrote {n} articles -> {paths.articles_raw}")

    info = {
        "output": str(paths.articles_raw),
        "n_articles": n,
        "source": str(paths.kb_corpus),
        "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step1_parse", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 1 - parse raw KB corpus")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None, help="override WixQA location")
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir)


if __name__ == "__main__":
    _cli()
