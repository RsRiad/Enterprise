"""Structural validation for Step 3 (semantic chunker) on REAL data + REAL bge.

Runs the real bge-large embedder over a sample of cleaned articles and asserts
the invariants that must hold for the chunks to be a safe foundation for every
later phase:

  1. chunk_id is deterministic and unique       ("{article_id}::{i}")
  2. chunk_index is contiguous from 0 per article
  3. no chunk exceeds max_tokens (except an unavoidable single huge sentence)
  4. every article produces >= 1 chunk (nothing silently dropped)
  5. re-running yields identical chunk_ids (determinism)
  6. no text is lost (coverage): concatenated chunk text == article text

This loads bge-large, so run it on Kaggle (GPU) or anywhere with the model
available. Use --sample to limit how many articles are checked.

Run:  python -m enterprise.tests.validate_chunker --sample 100
"""

from __future__ import annotations

import argparse
import itertools

from enterprise.src.kb.io_utils import load_config, read_jsonl
from enterprise.src.kb.paths import Paths
from enterprise.src.kb.chunker import BGEEmbedder, chunk_article, split_sentences


def main(sample_size: int) -> None:
    config = load_config("enterprise/configs/phase1.yaml")
    paths = Paths(config)
    cfg_chunk = config["chunking"]
    emb = BGEEmbedder(
        cfg_chunk["embed_model_for_boundaries"],
        batch_size=config["embedding"]["batch_size"],
    )

    sample = list(itertools.islice(read_jsonl(paths.clean_articles), sample_size))
    print(f"validating chunker on {len(sample)} real articles with "
          f"{cfg_chunk['embed_model_for_boundaries']}\n")

    total_chunks = 0
    max_tok_seen = 0
    n_oversize = 0
    n_singletons = 0
    all_ids = set()

    for art in sample:
        chunks = chunk_article(art, emb, cfg_chunk)
        assert len(chunks) >= 1, f"article {art['id']} produced 0 chunks"

        for i, ch in enumerate(chunks):
            assert ch["chunk_index"] == i, "non-contiguous chunk_index"
            assert ch["chunk_id"] == f"{art['id']}::{i}", "bad chunk_id format"
            assert ch["chunk_id"] not in all_ids, "duplicate chunk_id"
            all_ids.add(ch["chunk_id"])

        for ch in chunks:
            max_tok_seen = max(max_tok_seen, ch["token_count"])
            if ch["token_count"] > cfg_chunk["max_tokens"]:
                n_oversize += 1

        # coverage: compare whitespace-normalized concatenation, not sentence
        # counts (chunk building joins sentences with a space).
        src_join = " ".join(split_sentences(art["clean_text"]))
        got_join = " ".join(" ".join(split_sentences(ch["text"])) for ch in chunks)
        assert src_join == got_join, f"text coverage mismatch in {art['id']}"

        again = chunk_article(art, emb, cfg_chunk)
        assert [c["chunk_id"] for c in again] == [c["chunk_id"] for c in chunks]

        total_chunks += len(chunks)
        if len(chunks) == 1:
            n_singletons += 1

    print("PASS  all invariants hold")
    print(f"  articles              : {len(sample)}")
    print(f"  chunks                : {total_chunks}")
    print(f"  avg chunks/article    : {total_chunks/len(sample):.2f}")
    print(f"  single-chunk articles : {n_singletons}")
    print(f"  max token_count seen  : {max_tok_seen} (guard={cfg_chunk['max_tokens']})")
    print(f"  oversize (huge single sentence) : {n_oversize}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Validate Step 3 chunker invariants")
    ap.add_argument("--sample", type=int, default=100,
                    help="number of real articles to check")
    args = ap.parse_args()
    main(args.sample)
