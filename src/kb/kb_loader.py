"""kb_loader - the ONE way every later phase (2-7) opens the frozen KB.

Phase 1 is expensive and static. Once built, its outputs are a read-only bundle
that Phases 2-7 consume. This module hides "where is the KB and how do I read
it" behind a single ``KnowledgeBase`` object, so no downstream phase re-invents
that logic, and a path change is fixed in exactly one place.

Everything is keyed by ``chunk_id`` ("{article_id}::{index}"), the universal
join key linking the vector store, the graph, and the metadata.

Locating the KB (first hit wins):
    1. explicit kb_dir argument
    2. env var KB_DIR
    3. a mounted Kaggle dataset:  /kaggle/input/**/chunks.jsonl  -> its parent
    4. local build output:        <repo>/artifacts/phase1

Typical use in a later phase:
    from enterprise.src.kb.kb_loader import KnowledgeBase
    kb = KnowledgeBase.open()          # auto-locate
    ch = kb.get_chunk("abc::0")        # chunk dict
    md = kb.get_metadata("abc::0")     # metadata dict (url, title, section...)
    idx, id_map = kb.load_faiss()      # for retrieval in Phase 2
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional


def _find_kb_dir(kb_dir: Optional[str]) -> Path:
    if kb_dir:
        return Path(kb_dir)
    if os.environ.get("KB_DIR"):
        return Path(os.environ["KB_DIR"])
    # mounted Kaggle dataset: look for chunks.jsonl anywhere under /kaggle/input
    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for hit in kaggle_input.glob("**/chunks.jsonl"):
            return hit.parent
    # local build output
    repo = Path(__file__).resolve().parents[3]
    local = repo / "artifacts" / "phase1"
    if (local / "chunks.jsonl").exists():
        return local
    raise FileNotFoundError(
        "Could not locate the KB. Pass kb_dir=..., set KB_DIR, add the KB "
        "dataset as a Kaggle input, or build Phase 1 locally."
    )


class KnowledgeBase:
    """Read-only view over a frozen Phase 1 KB bundle. Lazy: heavy artifacts
    (FAISS, embeddings, graph) load only when first requested."""

    def __init__(self, kb_dir: Path):
        self.dir = kb_dir
        self.chunks_path = kb_dir / "chunks.jsonl"
        self.metadata_path = kb_dir / "chunks_metadata.jsonl"
        self.vectorstore_dir = kb_dir / "vectorstore"
        self.graph_dir = kb_dir / "graph"
        self._chunks: Optional[Dict[str, dict]] = None
        self._metadata: Optional[Dict[str, dict]] = None
        self._faiss = None
        self._id_map: Optional[List[str]] = None

    # --- construction ---
    @classmethod
    def open(cls, kb_dir: Optional[str] = None) -> "KnowledgeBase":
        return cls(_find_kb_dir(kb_dir))

    # --- chunk + metadata lookup (lazy, cached) ---
    def _load_chunks(self) -> Dict[str, dict]:
        if self._chunks is None:
            self._chunks = {}
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self._chunks[r["chunk_id"]] = r
        return self._chunks

    def _load_metadata(self) -> Dict[str, dict]:
        if self._metadata is None:
            self._metadata = {}
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        self._metadata[r["chunk_id"]] = r
        return self._metadata

    def get_chunk(self, chunk_id: str) -> Optional[dict]:
        return self._load_chunks().get(chunk_id)

    def get_metadata(self, chunk_id: str) -> Optional[dict]:
        return self._load_metadata().get(chunk_id)

    def get_text(self, chunk_id: str) -> Optional[str]:
        ch = self.get_chunk(chunk_id)
        return ch["text"] if ch else None

    @property
    def chunk_ids(self) -> List[str]:
        return list(self._load_chunks().keys())

    # --- vector store (for Phase 2 retrieval) ---
    def load_faiss(self):
        """Return (faiss_index, id_map). id_map[i] == chunk_id of FAISS row i."""
        if self._faiss is None:
            import faiss
            self._faiss = faiss.read_index(str(self.vectorstore_dir / "index.faiss"))
            self._id_map = json.loads(
                (self.vectorstore_dir / "id_map.json").read_text(encoding="utf-8"))
        return self._faiss, self._id_map

    def load_embeddings(self):
        import numpy as np
        return np.load(self.vectorstore_dir / "embeddings.npy")

    # --- graph (for Phases 5/6) ---
    def load_graph(self):
        """Return (nodes_df, edges_df) from the exported parquet."""
        import pandas as pd
        nodes = pd.read_parquet(self.graph_dir / "nodes.parquet")
        edges = pd.read_parquet(self.graph_dir / "edges.parquet")
        return nodes, edges

    # --- manifest (Phase 2+ reads build-time settings, e.g. bge query prefix) ---
    def manifest(self) -> dict:
        """The Phase 1 audit trail. Source of truth for how the KB was built
        (embedding model, query prefix, model names) so later phases encode
        queries exactly the way passages were encoded."""
        mpath = self.dir / "manifest.json"
        if mpath.exists():
            return json.loads(mpath.read_text(encoding="utf-8"))
        return {}

    # --- health ---
    def summary(self) -> dict:
        manifest = self.manifest()
        return {
            "kb_dir": str(self.dir),
            "n_chunks": len(self._load_chunks()),
            "n_metadata": len(self._load_metadata()),
            "has_vectorstore": (self.vectorstore_dir / "index.faiss").exists(),
            "has_graph": (self.graph_dir / "nodes.parquet").exists(),
            "manifest_steps": list(manifest.get("steps", {}).keys()),
        }
