"""Step 2 - Cleaning.

Turn ``raw_text`` into readable ``clean_text`` plus a separated ``title``.

The Wix corpus is HTML-stripped but still messy: non-breaking spaces
(``\\u00a0``), headers glued onto the following sentence (``events.Tips:``),
inline UI navigation (``Show me how``), and collapsed whitespace.

Cleaning is intentionally *conservative*. We do NOT aggressively split
CamelCase glued words (e.g. ``PageSite``) because that risks corrupting real
tokens (``eCommerce``, ``WixQA``); the semantic chunker (Step 3) handles
boundary detection. We only fix things that are unambiguously safe.

Each rule is a small function so rules are trivial to add, remove, or reorder.

Run as a script:
    python -m enterprise.src.kb.clean_articles --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
import html
import re
import unicodedata
from typing import Iterator, List

from .schemas import CleanArticle
from .io_utils import load_config, read_jsonl, write_jsonl, update_manifest, utc_now
from .paths import Paths


# --- individual cleaning rules ---------------------------------------------
def rule_unescape_html(text: str) -> str:
    """Decode HTML entities like &amp; &nbsp; that survive HTML stripping."""
    return html.unescape(text)


def rule_normalize_unicode(text: str) -> str:
    """NFKC fold + turn non-breaking / zero-width spaces into plain spaces."""
    text = text.replace(" ", " ").replace("​", "").replace("﻿", "")
    return unicodedata.normalize("NFKC", text)


def rule_split_glued_sentences(text: str) -> str:
    """Insert a space after sentence punctuation directly followed by an
    uppercase letter (``events.Tips`` -> ``events. Tips``). Safe because it only
    fires across ``. : ! ?`` boundaries, never inside words."""
    return re.sub(r"([.:!?])([A-Z])", r"\1 \2", text)


def rule_strip_boilerplate(text: str, markers: List[str]) -> str:
    """Remove inline navigation/UI phrases (case-insensitive, whole phrase)."""
    for m in markers:
        text = re.sub(re.escape(m), " ", text, flags=re.IGNORECASE)
    return text


def rule_collapse_whitespace(text: str) -> str:
    """Trim trailing spaces per line, collapse runs of spaces/tabs, and reduce
    3+ blank lines to a single blank line."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_title(text: str) -> tuple[str, str]:
    """First non-empty line is the article title; the rest is the body.

    The corpus consistently puts the article title on line 1 followed by a
    newline, so this is reliable. If there is only one line, title == body head.
    """
    parts = text.split("\n", 1)
    title = parts[0].strip()
    body = parts[1].strip() if len(parts) > 1 else ""
    return title, body


# --- pipeline over one article ---------------------------------------------
def clean_text(raw_text: str, markers: List[str]) -> str:
    text = rule_unescape_html(raw_text)
    text = rule_normalize_unicode(text)
    text = rule_strip_boilerplate(text, markers)
    text = rule_split_glued_sentences(text)
    text = rule_collapse_whitespace(text)
    return text


def clean_records(articles: Iterator[dict], markers: List[str], min_chars: int) -> Iterator[dict]:
    short_count = 0
    for rec in articles:
        cleaned = clean_text(rec["raw_text"], markers)
        title, body = split_title(cleaned)
        # keep full cleaned text as clean_text (title + body); title also stored
        full = cleaned
        if len(full) < min_chars:
            short_count += 1
            print(f"[clean] WARN short article ({len(full)} chars): {rec['id'][:12]}...")
        yield CleanArticle(
            id=rec["id"],
            url=rec.get("url", ""),
            article_type=rec.get("article_type", "article"),
            title=title,
            clean_text=full,
        ).to_dict()
    if short_count:
        print(f"[clean] {short_count} short articles flagged (< {min_chars} chars)")


def run(config_path: str, dataset_dir: str | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()

    if not paths.articles_raw.exists():
        raise FileNotFoundError(
            f"{paths.articles_raw} not found. Run Step 1 (parse_articles) first."
        )

    cfg_clean = config["cleaning"]
    print(f"[clean] reading {paths.articles_raw}")
    n = write_jsonl(
        paths.clean_articles,
        clean_records(
            read_jsonl(paths.articles_raw),
            cfg_clean["boilerplate_markers"],
            cfg_clean["min_clean_chars"],
        ),
    )
    print(f"[clean] wrote {n} clean articles -> {paths.clean_articles}")

    info = {
        "output": str(paths.clean_articles),
        "n_articles": n,
        "rules": [
            "unescape_html", "normalize_unicode", "strip_boilerplate",
            "split_glued_sentences", "collapse_whitespace", "split_title",
        ],
        "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step2_clean", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 2 - clean parsed articles")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir)


if __name__ == "__main__":
    _cli()
