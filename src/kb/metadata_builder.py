"""Step 4 - Metadata Builder.

Join every chunk (Step 3) with its parent article's metadata (Step 2) into the
master table that both stores reference:

    vector store rows  --chunk_id-->  chunks_metadata  <--chunk_id--  graph nodes

Output row (schema = ChunkMetadata):
    {chunk_id, article_id, article_type, url, title, section, chunk_index,
     token_count}

``section`` is a best-effort label for the chunk's local heading. The corpus has
no explicit section markers, so we infer it: if the chunk's first line looks
like a heading (short, no terminal punctuation), use it; else fall back to the
article title. This is advisory metadata (useful for citations/filtering), never
a join key -- the join key is always chunk_id.

Run:  python -m enterprise.src.kb.metadata_builder --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
from typing import Dict, Iterator

from .schemas import ChunkMetadata
from .io_utils import (
    load_config, read_jsonl, write_jsonl, update_manifest, utc_now,
)
from .paths import Paths


def _looks_like_heading(line: str) -> bool:
    """Heuristic: a heading is short, has no sentence-ending punctuation, and is
    more than one word or title-cased."""
    line = line.strip()
    if not line or len(line) > 80:
        return False
    if line[-1] in ".!?:,;":
        return False
    words = line.split()
    return 1 <= len(words) <= 10


def infer_section(chunk_text: str, article_title: str) -> str:
    """Pick a section label for a chunk from its first line, else article title."""
    first_line = chunk_text.split("\n", 1)[0].strip()
    # chunks join sentences with spaces, so also try the first sentence-ish span
    candidate = first_line.split(". ")[0].strip()
    if _looks_like_heading(candidate) and candidate.lower() != article_title.lower():
        return candidate
    return article_title


def build_metadata(chunks: Iterator[dict], article_meta: Dict[str, dict]) -> Iterator[dict]:
    missing = 0
    for ch in chunks:
        art = article_meta.get(ch["article_id"])
        if art is None:
            missing += 1
            # should never happen if steps ran in order; skip defensively
            print(f"[meta] WARN chunk {ch['chunk_id']} has no parent article, skipping")
            continue
        yield ChunkMetadata(
            chunk_id=ch["chunk_id"],
            article_id=ch["article_id"],
            article_type=art["article_type"],
            url=art.get("url", ""),
            title=art.get("title", ""),
            section=infer_section(ch["text"], art.get("title", "")),
            chunk_index=ch["chunk_index"],
            token_count=ch["token_count"],
        ).to_dict()
    if missing:
        print(f"[meta] WARN {missing} chunks had no parent article")


def run(config_path: str, dataset_dir: str | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()

    if not paths.chunks.exists():
        raise FileNotFoundError(f"{paths.chunks} not found. Run Step 3 (chunker) first.")
    if not paths.clean_articles.exists():
        raise FileNotFoundError(f"{paths.clean_articles} not found. Run Step 2 first.")

    # load article metadata into a dict (6,221 small records -> fine in memory)
    article_meta = {a["id"]: a for a in read_jsonl(paths.clean_articles)}
    print(f"[meta] loaded metadata for {len(article_meta)} articles")

    n = write_jsonl(
        paths.chunks_metadata,
        build_metadata(read_jsonl(paths.chunks), article_meta),
    )
    print(f"[meta] wrote {n} chunk-metadata rows -> {paths.chunks_metadata}")

    info = {
        "output": str(paths.chunks_metadata),
        "n_rows": n,
        "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step4_metadata", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 4 - build chunk metadata")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir)


if __name__ == "__main__":
    _cli()
