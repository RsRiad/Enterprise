"""Phase 2 — Retrieval Engine.

Turns a user query into a Unified Evidence Context (UEC) by retrieving from the
frozen Phase 1 KB (FAISS vector store + parquet knowledge graph), fusing the two
signals confidence-aware, and packaging chunk-centric evidence for the Phase 3
generator.

Everything is keyed by ``chunk_id`` ("{article_id}::{index}") — the same
universal join key Phase 1 established.
"""
