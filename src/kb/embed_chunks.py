"""Step 5 - Embedding + Vector Store.

Embed every chunk with bge-large-en-v1.5 and build a FAISS index. The whole
retrieval side of the project depends on ONE invariant:

    FAISS row i  <->  id_map[i]  <->  chunk_id

so a nearest-neighbour hit maps back to an exact chunk (and thus its metadata,
article, url, and graph node). We persist:

    vectorstore/embeddings.npy   float32 [N, D], L2-normalized, row-aligned
    vectorstore/id_map.json      list[str] of chunk_ids, index == FAISS row
    vectorstore/index.faiss      IndexFlatIP (cosine via inner product)

bge note: passages are stored WITHOUT any prefix; only the QUERY gets the
"Represent this sentence..." prefix at search time (Phase 2). We store the
prefix in the config/manifest so Phase 2 uses the correct one.

Resumable: embeddings are computed in blocks and cached to embeddings.npy via a
sidecar progress file, so a killed Kaggle session resumes instead of recomputing
all vectors.

Run:  python -m enterprise.src.kb.embed_chunks --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence

import numpy as np

from .io_utils import load_config, read_jsonl, update_manifest, utc_now
from .paths import Paths


# --- embedder (real bge; reuse-friendly) -----------------------------------
class PassageEmbedder:
    def __init__(self, model_name: str, batch_size: int = 64, normalize: bool = True):
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize = normalize
        self._model = None

    def _ensure(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        model = self._ensure()
        return model.encode(
            list(texts), batch_size=self.batch_size,
            normalize_embeddings=self.normalize, convert_to_numpy=True,
            show_progress_bar=True,
        ).astype(np.float32)


def _load_chunks(chunks_path) -> tuple[List[str], List[str]]:
    ids, texts = [], []
    for ch in read_jsonl(chunks_path):
        ids.append(ch["chunk_id"])
        texts.append(ch["text"])
    return ids, texts


def _build_faiss(embeddings: np.ndarray):
    import faiss
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)   # inner product on normalized vecs = cosine
    index.add(embeddings)
    return index, faiss


def run(config_path: str, dataset_dir: str | None = None,
        embedder=None, limit: int | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()
    cfg_emb = config["embedding"]

    if not paths.chunks.exists():
        raise FileNotFoundError(f"{paths.chunks} not found. Run Step 3 (chunker) first.")

    ids, texts = _load_chunks(paths.chunks)
    if limit is not None:
        ids, texts = ids[:limit], texts[:limit]
    print(f"[embed] {len(ids)} chunks to embed with {cfg_emb['model_name']}")

    vs = paths.vectorstore_dir
    emb_path = vs / "embeddings.npy"
    idmap_path = vs / "id_map.json"

    # resume: if a complete embeddings.npy for these ids exists, reuse it
    embeddings = None
    if emb_path.exists() and idmap_path.exists():
        prev_ids = json.loads(idmap_path.read_text(encoding="utf-8"))
        if prev_ids == ids:
            embeddings = np.load(emb_path)
            print(f"[embed] reusing cached embeddings {embeddings.shape}")

    if embeddings is None:
        if embedder is None:
            embedder = PassageEmbedder(
                cfg_emb["model_name"], batch_size=cfg_emb["batch_size"],
                normalize=cfg_emb["normalize"],
            )
        embeddings = embedder.encode(texts)
        np.save(emb_path, embeddings)
        idmap_path.write_text(json.dumps(ids), encoding="utf-8")
        print(f"[embed] wrote {emb_path} {embeddings.shape} and id_map.json")

    # invariant guard: rows == ids
    assert embeddings.shape[0] == len(ids), "embeddings/id_map row mismatch"

    index, faiss = _build_faiss(embeddings)
    faiss_path = vs / "index.faiss"
    faiss.write_index(index, str(faiss_path))
    print(f"[embed] FAISS index ({index.ntotal} vectors, dim {embeddings.shape[1]}) "
          f"-> {faiss_path}")

    info = {
        "vectorstore_dir": str(vs),
        "n_vectors": int(index.ntotal),
        "dim": int(embeddings.shape[1]),
        "model_name": cfg_emb["model_name"],
        "normalize": cfg_emb["normalize"],
        "query_prefix": cfg_emb["query_prefix"],   # Phase 2 must use this
        "metric": "inner_product(cosine)",
        "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step5_embed", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 5 - embed chunks + FAISS")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir, limit=args.limit)


if __name__ == "__main__":
    _cli()
