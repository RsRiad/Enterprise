# Phase 1 — Offline Knowledge Base

Builds the two stores the rest of the framework consumes:
**Unstructured Vector Store** (FAISS) + **Structured Knowledge Graph** (Neo4j-ready parquet).

## Pipeline (8 steps)

| Step | Module | Input | Output |
|------|--------|-------|--------|
| 1 | `parse_articles.py` | `wix_kb_corpus.jsonl` | `articles_raw.jsonl` |
| 2 | `clean_articles.py` | `articles_raw.jsonl` | `clean_articles.jsonl` |
| 3 | `chunker.py` (GPU) | `clean_articles.jsonl` | `chunks.jsonl` |
| 4 | `metadata_builder.py` | chunks + clean | `chunks_metadata.jsonl` |
| 5 | `embed_chunks.py` (GPU) | `chunks.jsonl` | `vectorstore/{index.faiss,embeddings.npy,id_map.json}` |
| 6 | `entity_extractor.py` (GPU) | `chunks.jsonl` | `graph/entities.jsonl` |
| 7 | `relation_extractor.py` (GPU) | chunks + entities | `graph/relations.jsonl` |
| 8 | `graph_builder.py` | metadata + entities + relations | `graph/{nodes,edges}.parquet` |

**Universal join key:** every store references `chunk_id = "{article_id}::{chunk_index}"`.

## Run it

Everything uses the **real data** and the **real models** (bge-large + Qwen2.5-7B).
There are no mock/fake backends.

### Quick check on a small real slice (GPU)
```bash
python -m enterprise.pipelines.run_phase1 --limit 20
```
Runs all 8 steps on 20 real articles with the real models — fast sanity pass
before committing to the full corpus.

### Chunker invariant check (GPU; loads bge)
```bash
python -m enterprise.tests.validate_chunker --sample 100
```
Expect `PASS  all invariants hold`.

### Full run on Kaggle (real models, T4×2)
Use `enterprise/notebooks/kaggle_phase1.ipynb`, or:
```bash
python -m enterprise.pipelines.run_phase1 --config enterprise/configs/phase1.yaml
```
Steps 5–7 are **resumable** — re-run after a disconnect and they continue from
the last checkpoint.

### Run a sub-range
```bash
python -m enterprise.pipelines.run_phase1 --from 3 --to 4
```

### Load the graph into Neo4j (off-Kaggle, after Phase 1)
```bash
python -m enterprise.pipelines.load_neo4j --graph-dir artifacts/phase1/graph \
    --uri neo4j+s://<id>.databases.neo4j.io --user neo4j --password '<pw>'
```

## Verification status
- **Steps 1–2:** executed on the real 6,221-article corpus. ✅
- **Steps 3–8:** run on Kaggle with the real models. Use `--limit 20` for a fast
  first pass and `validate_chunker.py --sample 100` to confirm chunk invariants.

## bge query prefix (Phase 2 note)
Stored passages have **no** prefix. Queries must be prefixed with
`"Represent this sentence for searching relevant passages: "`
(recorded in `manifest.json → step5_embed.query_prefix`).
