# Phase 1 — Offline Knowledge Base

Builds the two stores the rest of the framework consumes, from the raw WixQA
knowledge-base corpus:

- **Unstructured Vector Store** (FAISS) — for dense retrieval (Phase 2).
- **Structured Knowledge Graph** (Neo4j-ready parquet) — for graph reasoning /
  verification (Phases 5–6).

Everything is keyed by a single universal join key: **`chunk_id`** =
`"{article_id}::{chunk_index}"`. It is deterministic, so the vector store, the
graph, and every later phase all address the exact same chunk unit.

---

## Folder structure

```
enterprise/
├── code/
│   ├── configs/
│   │   └── phase1.yaml              # ALL params: paths, model names, chunk sizes, quant
│   │
│   ├── src/kb/                      # the pipeline package (importable + runnable)
│   │   ├── __init__.py
│   │   ├── schemas.py              # data contracts for every step (dataclasses)
│   │   ├── paths.py                # Kaggle-vs-local path auto-resolution
│   │   ├── io_utils.py             # JSONL streaming, atomic writes, checkpoints, manifest
│   │   ├── llm.py                  # Qwen2.5-7B backend (4-bit) + shared singleton + JSON parse
│   │   ├── kb_loader.py            # READ-ONLY loader used by Phases 2–7 to open the frozen KB
│   │   │
│   │   ├── parse_articles.py       # Step 1  — parse raw corpus
│   │   ├── clean_articles.py       # Step 2  — clean text, split title
│   │   ├── chunker.py              # Step 3  — semantic chunking (bge, 128–512 tok)
│   │   ├── metadata_builder.py     # Step 4  — master chunk-metadata table
│   │   ├── embed_chunks.py         # Step 5  — bge embeddings + FAISS index
│   │   ├── entity_extractor.py     # Step 6  — per-chunk entities (Qwen)
│   │   ├── relation_extractor.py   # Step 7  — per-chunk triples (Qwen)
│   │   └── graph_builder.py        # Step 8  — assemble + export graph parquet
│   │
│   ├── pipelines/
│   │   ├── __init__.py
│   │   ├── run_phase1.py           # orchestrator: runs steps 1–8 (--from/--to/--limit)
│   │   ├── package_kb.py           # verify + zip the KB for publishing as a dataset
│   │   └── load_neo4j.py           # (off-Kaggle) load graph parquet into Neo4j
│   │
│   ├── tests/
│   │   ├── __init__.py
│   │   └── validate_chunker.py     # structural invariant checks for Step 3
│   │
│   ├── notebooks/
│   │   └── kaggle_phase1.ipynb     # thin Kaggle launcher (install → run)
│   │
│   ├── requirements.txt
│   ├── README.md                   # run instructions
│   └── PHASE1_OUTPUTS.md           # example output of every step
│
└── artifacts/phase1/               # OUTPUT bundle (the reusable KB) — gitignored
    ├── articles_raw.jsonl          # Step 1
    ├── clean_articles.jsonl        # Step 2
    ├── chunks.jsonl                # Step 3
    ├── chunks_metadata.jsonl       # Step 4
    ├── vectorstore/                # Step 5  (index.faiss, embeddings.npy, id_map.json)
    ├── graph/                      # Steps 6–8 (entities.jsonl, relations.jsonl,
    │                               #            nodes.parquet, edges.parquet)
    └── manifest.json               # audit trail: counts, models, timestamps per step
```

---

## What each file does

### Configuration
| File | Purpose |
|------|---------|
| `configs/phase1.yaml` | Single source of truth for every parameter — input/output paths, embedding & LLM model names, chunk token bounds (128–512), semantic breakpoint percentile, 4-bit quant toggle, checkpoint interval, seed. Code never hard-codes these. |

### Foundation (`src/kb/`)
| File | Purpose |
|------|---------|
| `schemas.py` | Dataclasses defining the exact JSON shape of the article-level steps (`RawArticle`, `CleanArticle`, `Chunk`, `ChunkMetadata`) plus the raw-corpus field-name constants. The graph steps (6–7) emit plain dicts documented in `PHASE1_OUTPUTS.md`. |
| `paths.py` | Detects Kaggle vs local and resolves all input/output paths automatically. `KB_OUTPUT_ROOT` / `WIXQA_DIR` env vars override when needed. |
| `io_utils.py` | JSONL streaming read/write, **atomic writes** (tmp→replace, so a killed session never leaves a half-written file), resumable **checkpoint** helpers, and the run **manifest**. |
| `llm.py` | `QwenBackend` — Qwen2.5-7B-Instruct via transformers, **4-bit NF4** so it fits one T4. `get_qwen_backend()` — a **shared singleton** so Steps 6 & 7 reuse ONE resident model (prevents the double-load OOM). Plus robust JSON extraction from model output. |
| `kb_loader.py` | The one way Phases 2–7 open the finished KB. `KnowledgeBase.open()` auto-locates the KB (Kaggle input or local), lazily loads FAISS / metadata / graph, and exposes lookup-by-`chunk_id`. |

### Pipeline steps (`src/kb/`)
| Step | File | Input → Output |
|------|------|----------------|
| 1 | `parse_articles.py` | `wix_kb_corpus.jsonl` → `articles_raw.jsonl` (validate, rename, de-dupe) |
| 2 | `clean_articles.py` | `articles_raw.jsonl` → `clean_articles.jsonl` (entities, boilerplate, title split) |
| 3 | `chunker.py` | `clean_articles.jsonl` → `chunks.jsonl` (semantic boundaries + token guard) |
| 4 | `metadata_builder.py` | chunks + clean → `chunks_metadata.jsonl` (master join table) |
| 5 | `embed_chunks.py` | `chunks.jsonl` → `vectorstore/` (bge embeddings + FAISS) |
| 6 | `entity_extractor.py` | `chunks.jsonl` → `graph/entities.jsonl` (Qwen, checkpointed) |
| 7 | `relation_extractor.py` | chunks + entities → `graph/relations.jsonl` (triples w/ evidence) |
| 8 | `graph_builder.py` | metadata + entities + relations → `graph/nodes.parquet`, `edges.parquet` |

### Orchestration & tooling (`pipelines/`, `tests/`, `notebooks/`)
| File | Purpose |
|------|---------|
| `pipelines/run_phase1.py` | Runs steps 1–8 in order. `--from/--to` for sub-ranges, `--limit N` for a small real slice. |
| `pipelines/package_kb.py` | Verifies the KB is internally consistent (FAISS↔chunks↔metadata↔graph), then zips it to publish as a versioned Kaggle Dataset. |
| `pipelines/load_neo4j.py` | Loads the graph parquet into a Neo4j Aura/Desktop instance (run off-Kaggle). Idempotent `MERGE`. |
| `tests/validate_chunker.py` | Asserts Step 3 invariants: deterministic/unique `chunk_id`, contiguous indices, token guard, full text coverage, determinism. |
| `notebooks/kaggle_phase1.ipynb` | Thin Kaggle launcher — installs deps and calls `run_phase1`; keeps logic in version-controlled `.py`, not cells. |

---

## Reusing the KB across phases (build once, freeze, consume)

Phase 1 is expensive and **static**. Build it **once**, publish the output bundle
as a versioned Kaggle Dataset (e.g. `wixqa-kb-v1`), then every later phase adds
it as a **read-only input** and opens it via `kb_loader.KnowledgeBase.open()`.
No rebuilding, and Phase 2–7 code is identical whether the KB has 20 articles
(dev) or all 6,221 (final results).

See `README.md` for run commands and `PHASE1_OUTPUTS.md` for the example output
of every step.
