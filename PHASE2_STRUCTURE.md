# Phase 2 — Retrieval Engine

Turns a user query into a **Unified Evidence Context (UEC)**: the ranked,
provenance-tagged evidence the Phase 3 generator consumes. It retrieves from
both Phase 1 stores and fuses them **confidence-aware**.

Consumes the frozen Phase 1 KB **read-only** via `kb_loader.KnowledgeBase`.
Everything stays keyed by the universal **`chunk_id`** = `"{article_id}::{chunk_index}"`.

---

## Design principle: retrieval is chunk-centric

The vector store proposes candidate chunks; the knowledge graph **re-weights
those same chunks** (never a separate object to merge) via the
`evidence_chunk_id` that Phase 1 stamped on every triple. Fusion then scores each
chunk on three signals. The UEC is a list of chunks, each carrying its source
metadata and the KG triples that support it.

---

## Folder structure

```
code/
├── configs/
│   └── phase2.yaml                 # top-N/k, thresholds, fusion weights, eval sets
│
├── src/retrieval/                  # the retrieval package
│   ├── __init__.py
│   ├── config.py                   # typed loader for phase2.yaml (RetrievalConfig)
│   ├── query_processor.py          # Mod 1 — clean, bge prefix (from manifest), entities (Qwen)
│   ├── vector_retriever.py         # Mod 2 — bge query embed + FAISS top-N (+ shared QueryEmbedder)
│   ├── kg_retriever.py             # Mod 3 — entity-link (embedding) + traverse parquet graph
│   ├── deduplicator.py             # Mod 4 — cosine dedup on stored embeddings.npy (pre-rerank)
│   ├── reranker.py                 # Mod 5 — cross-encoder (bge-reranker-large)
│   ├── fusion.py                   # Mod 6 — confidence-aware fusion (the contribution)
│   ├── unified_context.py          # Mod 7 — UEC builder (Phase 3 contract)
│   └── retrieval_agent.py          # Mod 8 — orchestrator + ablation flags
│
├── pipelines/
│   ├── run_retrieval.py            # single-query inspector
│   └── evaluate_retrieval.py       # Recall@k / MRR / nDCG + ablation ladder
│
└── tests/
    └── validate_retrieval.py       # pure-logic checks (always) + e2e smoke (if KB mounted)
```

---

## Pipeline order (note: dedup BEFORE rerank; fusion LAST)

```
query
  → QueryProcessor      embedding_query (bge prefix from KB manifest) + entities (Qwen)
  → VectorRetriever     FAISS top-N candidate chunks
  → KGRetriever         entity-link by embedding → traverse ≤2 hops → per-chunk boosts + triples
  → Deduplicator        drop near-duplicates (cosine ≥ 0.95 on stored embeddings)   [cheap, first]
  → Reranker            cross-encoder scores the survivors                          [expensive]
  → Fusion              final = α·rerank + β·kg + γ·meta   (per-query normalized)
  → build_uec           chunk-centric UEC
```

One bge model is **shared** across query encoding, vector search, and KG entity
linking (loaded once). Qwen loads **only** when the KG branch needs query
entities — the dense baseline never pays for it.

---

## Locked decisions (respect the frozen Phase 1 stack)

- **Vector store = FAISS** via `kb.load_faiss()` (not Qdrant). Query is embedded
  with the **same bge model** and **same query prefix** Phase 1 recorded in
  `manifest.json → step5_embed` — read from there, never hard-coded.
- **KG = in-memory over parquet** (`kb.load_graph()`), not Neo4j. 1–2 hop
  traversal with plain adjacency dicts; `load_neo4j.py` remains the optional
  off-Kaggle escape hatch.
- **Entity linking = embedding cosine**, not exact string match (free-text query
  entities rarely match extracted node names).
- **Confidence-aware fusion** combines cross-encoder relevance + KG proximity +
  source-type reliability. Weights are **tuned on a dev split and ablatable**,
  not shipped as guesses.

---

## How to run (Kaggle)

Setup: enable GPU T4×2, Internet ON; `pip install -r code/requirements.txt`;
Add Input → the `wixqa-kb` dataset (mini-20 for dev, full for real numbers) and
the WixQA QA sets. `KnowledgeBase.open()` and `resolve_input_dir()` auto-locate
both.

```bash
# smoke test (pure logic always; e2e if a vector store is mounted)
python -m enterprise.tests.validate_retrieval

# inspect one query's UEC
python -m enterprise.pipelines.run_retrieval "How do I connect a custom domain?"

# dense-only baseline, quick 20-query slice
python -m enterprise.pipelines.evaluate_retrieval --qa-set expertwritten --stages dense --limit 20

# full ablation ladder (dense → +rerank → +kg → +fusion), write a report
python -m enterprise.pipelines.evaluate_retrieval --qa-set expertwritten --out report.json
```

See `PHASE2_OUTPUTS.md` for the UEC shape and the evaluation report shape.
