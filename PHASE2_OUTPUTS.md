# Phase 2 — Outputs

Phase 2 produces two artifacts: the **Unified Evidence Context (UEC)** per query
(the Phase 3 input) and an **evaluation report** (the retrieval result).

---

## Unified Evidence Context (UEC)

Returned by `RetrievalAgent.retrieve(query)`. Chunk-centric: each evidence item
is a chunk with its provenance and the KG triples that support it.

```json
{
  "query": "How do I connect a custom domain?",
  "evidence": [
    {
      "chunk_id": "abc123::2",
      "text": "To connect your custom domain, go to your site's dashboard...",
      "final_score": 0.9412,
      "scores": { "rerank": 1.0, "kg": 0.63, "meta": 1.0 },
      "source": {
        "article_id": "abc123",
        "url": "https://support.wix.com/en/article/...",
        "title": "Connecting a Domain to Your Wix Site",
        "section": "Setup",
        "article_type": "article"
      },
      "kg_support": [
        {"head": "Custom Domain", "relation": "requires",
         "tail": "DNS Verification", "evidence_chunk_id": "abc123::2"}
      ]
    }
  ],
  "kg_facts": [
    {"head": "Custom Domain", "relation": "requires",
     "tail": "DNS Verification", "evidence_chunk_id": "abc123::2"}
  ],
  "diagnostics": {
    "linked_entities": [
      {"query_entity": "custom domain", "node_id": "custom domain",
       "name": "Custom Domain", "similarity": 0.91}
    ],
    "n_dense_candidates": 50,
    "n_after_dedup": 41,
    "dropped_duplicates": {"abc123::3": "abc123::2"},
    "entities": ["custom domain", "DNS"],
    "flags": {"use_kg": true, "use_dedup": true, "use_rerank": true, "use_fusion": true}
  }
}
```

Field notes:
- **`scores`** are the per-query **normalized** components fed to fusion
  (`rerank`, `kg`, `meta` each in `[0,1]`); `final_score = α·rerank + β·kg + γ·meta`.
- **`kg_support`** is the subset of triples whose `evidence_chunk_id` == this
  chunk — direct, traceable support for the generator/verifier.
- **`kg_facts`** is the deduped union of all supporting triples for the query.
- **`diagnostics.dropped_duplicates`** maps each dropped chunk → the
  representative kept, so nothing is silently truncated.

---

## Evaluation report

Written by `evaluate_retrieval.py --out report.json`. Metrics are means over the
QA set; each stage is a rung of the ablation ladder run through the **same**
production agent.

```json
{
  "qa_set": "expertwritten",
  "n_queries": 200,
  "kb_dir": "/kaggle/input/wixqa-kb/artifacts/phase1",
  "stages": {
    "dense":  {"mrr": 0.51, "recall@1": 0.38, "recall@3": 0.62, "recall@5": 0.71, "recall@10": 0.80,
               "ndcg@1": 0.38, "ndcg@3": 0.55, "ndcg@5": 0.60, "ndcg@10": 0.65},
    "rerank": { "...": "..." },
    "kg":     { "...": "..." },
    "fusion": { "...": "..." }
  },
  "config": {"fusion": {"alpha": 0.6, "beta": 0.25, "gamma": 0.15, "...": "..."}, "top_n": 50}
}
```

(The numbers above are illustrative placeholders — real values come from a
Kaggle run on the built KB.)

**Metrics** (gold = WixQA `article_ids`; retrieved chunks collapsed to unique
articles, first occurrence wins):
- **Recall@k** — fraction of gold articles in the top-k.
- **MRR** — reciprocal rank of the first relevant article.
- **nDCG@k** — rank-discounted gain, binary relevance.

**Ablation ladder** (each rung adds one component, same code path):
`dense` → `+rerank` → `+kg` → `+fusion`. A component that doesn't move the metric
is dropped **with evidence**; the α/β/γ that maximize the dev split are frozen
before reporting on the held-out set. This is what turns confidence-aware fusion
from a design claim into a measured result.
