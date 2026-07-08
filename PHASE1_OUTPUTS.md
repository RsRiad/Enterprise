# Phase 1 — Output of Every Step

Each step reads a file and writes a file. Below is the output shape of every
step, with a representative record. Steps 1–2 shown here are **real** output
from the corpus; Steps 3–8 run on Kaggle GPU — the shapes match exactly what the
code emits (verify against your built KB).

To pretty-print any output file:
```python
import json
for i, line in enumerate(open("chunks.jsonl", encoding="utf-8")):
    print(json.dumps(json.loads(line), indent=2))
    if i >= 1: break
```

---

## Step 1 — `parse_articles.py` → `articles_raw.jsonl`
Normalizes the raw corpus (`contents` → `raw_text`), validates required fields,
de-duplicates by `id`.
```json
{
  "id": "860475a2cbc65c226ecf08729d0430584e46f35f23a3e10bb5500c2c4ad09168",
  "url": "https://support.wix.com/en/article/wix-events-about-the-event-details-and-registration-form-pages",
  "article_type": "article",
  "raw_text": "Wix Events: About the Event Details and Registration Form Pages\nGuests visiting your site... Tips:\nCustomizations... Show me how When you disable..."
}
```

## Step 2 — `clean_articles.py` → `clean_articles.jsonl`
Decodes HTML entities, removes non-breaking spaces and UI boilerplate
("Show me how"), splits glued sentences (`events.Tips:` → `events. Tips:`), and
separates `title` from body. ("learn more" is deliberately preserved.)
```json
{
  "id": "860475a2cbc65c226ecf08729d0430584e46f35f23a3e10bb5500c2c4ad09168",
  "url": "https://support.wix.com/en/article/...",
  "article_type": "article",
  "title": "Wix Events: About the Event Details and Registration Form Pages",
  "clean_text": "Wix Events: About the Event Details and Registration Form Pages\nGuests visiting your site view the events you offer on the Events List page. From there they can learn more on the Events Details page..."
}
```

## Step 3 — `chunker.py` → `chunks.jsonl`
Semantic chunks (bge boundary detection) with a 128–512 token guard.
`chunk_id` is deterministic.
```json
{
  "chunk_id": "860475a2cbc65c226ecf08729d0430584e46f35f23a3e10bb5500c2c4ad09168::0",
  "article_id": "860475a2cbc65c226ecf08729d0430584e46f35f23a3e10bb5500c2c4ad09168",
  "chunk_index": 0,
  "text": "Wix Events: About the Event Details and Registration Form Pages Guests visiting your site view the events you offer on the Events List page...",
  "token_count": 312
}
```

## Step 4 — `metadata_builder.py` → `chunks_metadata.jsonl`
Master join table: chunk + parent-article metadata + inferred `section`. This is
what both stores and all later phases reference.
```json
{
  "chunk_id": "860475...::0",
  "article_id": "860475...",
  "article_type": "article",
  "url": "https://support.wix.com/en/article/...",
  "title": "Wix Events: About the Event Details and Registration Form Pages",
  "section": "Events Details Page",
  "chunk_index": 0,
  "token_count": 312
}
```

## Step 5 — `embed_chunks.py` → `vectorstore/`
bge-large embeddings + FAISS index. **Invariant:** FAISS row `i` ↔ `id_map[i]` ↔
`chunk_id`.
```
vectorstore/
├── index.faiss        # FAISS IndexFlatIP (cosine), N vectors × 1024 dim
├── embeddings.npy     # float32 [N, 1024], L2-normalized
└── id_map.json        # ["860475...::0", "860475...::1", ...] (row-aligned to FAISS)
```

## Step 6 — `entity_extractor.py` → `graph/entities.jsonl`
Per-chunk salient entities (Qwen2.5-7B). Checkpointed / resumable.
```json
{
  "chunk_id": "860475...::0",
  "entities": [
    {"name": "Event Details Page", "type": "feature"},
    {"name": "Registration Form Page", "type": "feature"},
    {"name": "Wix Events", "type": "product"}
  ]
}
```

## Step 7 — `relation_extractor.py` → `graph/relations.jsonl`
Subject–relation–object triples, each tagged with `evidence_chunk_id` (enables
Phase 6 claim verification).
```json
{
  "chunk_id": "860475...::0",
  "triples": [
    {"head": "Event Details Page", "relation": "is_part_of", "tail": "Wix Events",
     "evidence_chunk_id": "860475...::0"},
    {"head": "Registration Form Page", "relation": "collects", "tail": "guest email",
     "evidence_chunk_id": "860475...::0"}
  ]
}
```

## Step 8 — `graph_builder.py` → `graph/nodes.parquet` + `graph/edges.parquet`
Assembled graph, portable parquet (loads into Neo4j later).

**nodes.parquet** — one row per node:
| node_id | label | name | type | url | title | article_type | section | ... |
|---------|-------|------|------|-----|-------|--------------|---------|-----|
| `860475...` | Article | | | https://... | Wix Events: About... | article | | |
| `860475...::0` | Chunk | | | | | | Events Details Page | |
| `wix events` | Entity | Wix Events | product | | | | | |

**edges.parquet** — one row per edge:
| src | dst | type | relation | evidence_chunk_id |
|-----|-----|------|----------|-------------------|
| `860475...` | `860475...::0` | HAS_CHUNK | | |
| `860475...::0` | `wix events` | MENTIONS | | `860475...::0` |
| `event details page` | `wix events` | REL | is_part_of | `860475...::0` |

---

## `manifest.json` — audit trail (every step appends)
```json
{
  "steps": {
    "step1_parse":     {"output": "...", "n_articles": 20, "source": "...", "timestamp": "..."},
    "step2_clean":     {"output": "...", "n_articles": 20, "rules": [...], "timestamp": "..."},
    "step3_chunk":     {"output": "...", "n_chunks_total": 80, "min_tokens": 128, "max_tokens": 512, ...},
    "step4_metadata":  {"output": "...", "n_rows": 80, "timestamp": "..."},
    "step5_embed":     {"n_vectors": 80, "dim": 1024, "model_name": "BAAI/bge-large-en-v1.5", "query_prefix": "...", ...},
    "step6_entities":  {"output": "...", "n_chunks": 80, "model_name": "Qwen/Qwen2.5-7B-Instruct", ...},
    "step7_relations": {"output": "...", "n_chunks": 80, "model_name": "Qwen/Qwen2.5-7B-Instruct", ...},
    "step8_graph":     {"n_nodes_total": ..., "n_edges_total": ..., "n_entity_nodes": ..., ...}
  }
}
```
