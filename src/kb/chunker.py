"""Step 3 - Semantic Chunking.

Split each cleaned article into semantically coherent chunks. The pipeline is:

    sentences -> sentence embeddings -> adjacent-similarity drops ->
    semantic boundaries -> merge undersized -> split oversized -> chunks

Chunks are the atomic citation unit for the WHOLE project, so ``chunk_id`` is
deterministic ("{article_id}::{chunk_index}") and never changes across re-runs.

Boundaries are detected with the real bge-large-en-v1.5 embedder
(``BGEEmbedder``), the same model family used for the vector store, so chunk
boundaries and retrieval share one notion of similarity.

Run as a script:
    python -m enterprise.src.kb.chunker --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
import re
from typing import List, Protocol, Sequence

import numpy as np

from .schemas import Chunk
from .io_utils import (
    load_config, read_jsonl, load_processed_ids, append_jsonl,
    update_manifest, utc_now, count_lines,
)
from .paths import Paths


# --- sentence splitting ----------------------------------------------------
# Split on sentence-final punctuation followed by whitespace, and on newlines
# (the corpus uses newlines to separate headers/list items). Lightweight on
# purpose: no spaCy/nltk download just to segment sentences.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    parts = [s.strip() for s in _SENT_SPLIT.split(text)]
    return [s for s in parts if s]


# --- embedder abstraction --------------------------------------------------
class Embedder(Protocol):
    def encode(self, sentences: Sequence[str]) -> np.ndarray: ...
    def count_tokens(self, text: str) -> int: ...


class BGEEmbedder:
    """Real embedder used on Kaggle. Lazy-loads the model on first use so
    importing this module never triggers a 1.3GB download."""

    def __init__(self, model_name: str, device: str | None = None, batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._device = device
        self._model = None

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        model = self._ensure()
        return model.encode(
            list(sentences),
            batch_size=self.batch_size,
            normalize_embeddings=True,       # cosine == dot product
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def count_tokens(self, text: str) -> int:
        model = self._ensure()
        return len(model.tokenizer.encode(text, add_special_tokens=False))


# --- core chunking logic (embedder-agnostic) -------------------------------
def adjacent_similarities(embs: np.ndarray) -> np.ndarray:
    """Cosine similarity between consecutive rows. Embeddings are L2-normalized
    so this is just the row-wise dot product. Length = n_sentences - 1."""
    if len(embs) < 2:
        return np.zeros(0, dtype=np.float32)
    return np.sum(embs[:-1] * embs[1:], axis=1)


def semantic_boundaries(sims: np.ndarray, percentile: float) -> List[int]:
    """Return sentence indices AFTER which a boundary is placed.

    A boundary goes where adjacent similarity is unusually LOW (a topic shift).
    ``percentile`` is the breakpoint on the *distance* (1 - sim): the top
    (100 - p)% largest drops become boundaries.
    """
    if len(sims) == 0:
        return []
    distances = 1.0 - sims
    threshold = np.percentile(distances, percentile)
    return [i for i, d in enumerate(distances) if d >= threshold and d > 0]


def _segment_tokens(seg: List[int], tok_counts: List[int]) -> int:
    return sum(tok_counts[i] for i in seg)


def boundaries_to_segments(n_sentences: int, boundaries: List[int]) -> List[List[int]]:
    """Turn boundary positions into contiguous lists of sentence indices."""
    segments, cur = [], []
    bset = set(boundaries)
    for i in range(n_sentences):
        cur.append(i)
        if i in bset:
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)
    return segments


def merge_small(segments: List[List[int]], sims: np.ndarray,
                tok_counts: List[int], min_tokens: int) -> List[List[int]]:
    """Merge any segment under ``min_tokens`` into its more-similar neighbor."""
    segments = [list(s) for s in segments]
    changed = True
    while changed and len(segments) > 1:
        changed = False
        for i, seg in enumerate(segments):
            if _segment_tokens(seg, tok_counts) >= min_tokens:
                continue
            if i == 0:
                target = 1
            elif i == len(segments) - 1:
                target = i - 1
            else:
                # boundary sim to prev = sims[seg[0]-1], to next = sims[seg[-1]]
                left_sim = sims[seg[0] - 1] if seg[0] - 1 < len(sims) else -1.0
                right_sim = sims[seg[-1]] if seg[-1] < len(sims) else -1.0
                target = i - 1 if left_sim >= right_sim else i + 1
            a, b = sorted((i, target))
            segments[a:b + 1] = [segments[a] + segments[b]]
            changed = True
            break
    return segments


def split_large(seg: List[int], sims: np.ndarray,
                tok_counts: List[int], max_tokens: int) -> List[List[int]]:
    """Recursively split a segment over ``max_tokens`` at its weakest internal
    similarity boundary. A single over-long sentence is returned as-is."""
    if _segment_tokens(seg, tok_counts) <= max_tokens or len(seg) == 1:
        return [seg]
    # internal boundaries are between seg[k] and seg[k+1] -> sims[seg[k]]
    cand = [(sims[seg[k]] if seg[k] < len(sims) else 1.0, k) for k in range(len(seg) - 1)]
    _, k = min(cand, key=lambda x: x[0])   # weakest link
    left, right = seg[:k + 1], seg[k + 1:]
    return (split_large(left, sims, tok_counts, max_tokens)
            + split_large(right, sims, tok_counts, max_tokens))


def chunk_article(article: dict, embedder: Embedder, cfg_chunk: dict) -> List[dict]:
    """Produce chunk dicts for one clean article."""
    art_id = article["id"]
    text = article["clean_text"]
    sentences = split_sentences(text)

    # trivial cases: 0/1 sentence -> single chunk (covers body-less stubs)
    if len(sentences) <= 1:
        body = sentences[0] if sentences else text.strip()
        if not body:
            return []
        return [Chunk(
            chunk_id=f"{art_id}::0", article_id=art_id, chunk_index=0,
            text=body, token_count=embedder.count_tokens(body),
        ).to_dict()]

    tok_counts = [embedder.count_tokens(s) for s in sentences]
    embs = embedder.encode(sentences)
    sims = adjacent_similarities(embs)

    boundaries = semantic_boundaries(sims, cfg_chunk["breakpoint_percentile"])
    segments = boundaries_to_segments(len(sentences), boundaries)
    segments = merge_small(segments, sims, tok_counts, cfg_chunk["min_tokens"])

    final: List[List[int]] = []
    for seg in segments:
        final.extend(split_large(seg, sims, tok_counts, cfg_chunk["max_tokens"]))

    chunks = []
    for idx, seg in enumerate(final):
        chunk_text = " ".join(sentences[i] for i in seg)
        chunks.append(Chunk(
            chunk_id=f"{art_id}::{idx}", article_id=art_id, chunk_index=idx,
            text=chunk_text, token_count=_segment_tokens(seg, tok_counts),
        ).to_dict())
    return chunks


# --- orchestration (resumable) ---------------------------------------------
def run(config_path: str, dataset_dir: str | None = None,
        embedder: Embedder | None = None, limit: int | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()
    cfg_chunk = config["chunking"]

    if not paths.clean_articles.exists():
        raise FileNotFoundError(
            f"{paths.clean_articles} not found. Run Step 2 (clean_articles) first."
        )

    if embedder is None:
        embedder = BGEEmbedder(
            cfg_chunk["embed_model_for_boundaries"],
            batch_size=config["embedding"]["batch_size"],
        )

    # resume: skip articles already present in chunks.jsonl
    done = load_processed_ids(paths.chunks, key="article_id")
    if done:
        print(f"[chunk] resuming - {len(done)} articles already chunked")

    n_articles, n_chunks = 0, 0
    for i, art in enumerate(read_jsonl(paths.clean_articles)):
        if limit is not None and n_articles >= limit:
            break
        if art["id"] in done:
            continue
        chunks = chunk_article(art, embedder, cfg_chunk)
        append_jsonl(paths.chunks, chunks)
        n_articles += 1
        n_chunks += len(chunks)
        if n_articles % 200 == 0:
            print(f"[chunk] {n_articles} articles -> {n_chunks} new chunks")

    total_chunks = count_lines(paths.chunks)
    print(f"[chunk] done. {n_articles} new articles this run, "
          f"{total_chunks} chunks total -> {paths.chunks}")

    info = {
        "output": str(paths.chunks),
        "n_chunks_total": total_chunks,
        "min_tokens": cfg_chunk["min_tokens"],
        "max_tokens": cfg_chunk["max_tokens"],
        "breakpoint_percentile": cfg_chunk["breakpoint_percentile"],
        "embed_model": cfg_chunk["embed_model_for_boundaries"],
        "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step3_chunk", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 3 - semantic chunking")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--limit", type=int, default=None, help="chunk only first N articles")
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir, limit=args.limit)


if __name__ == "__main__":
    _cli()
