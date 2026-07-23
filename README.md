<<<<<<< HEAD
# Enterprise RAG — Citation-Grounded, Verifiable Retrieval-Augmented Generation

An end-to-end, **hallucination-mitigating** RAG framework evaluated on the
**WixQA** benchmark (Wix help-center Q&A). Every answer is grounded in retrieved
evidence, cites that evidence inline with `[E#]` markers, and each claim is
independently verified against the exact chunk it cites — so faithfulness is
*measured*, not assumed.

The whole system runs on a single commodity GPU (Kaggle T4) with a shared 4-bit
Qwen2.5-7B backend, and every stage is config-driven, reproducible, and tested on
**real data only** (no mock/fake backends).

## Target

Reduce and *quantify* hallucination in enterprise question answering. The
research contribution is not a single model but a **verifiable pipeline**: a
chunk-centric evidence contract that lets a separate judge trace every generated
claim back to its source, cleanly separating three failure modes —
**faithful**, **grounded-but-mis-cited**, and **hallucinated**.

## Architecture (8 phases)

```
Query
  │
  ▼
Phase 1  Offline Knowledge Base        articles → chunks → FAISS vectors + parquet KG
  │
  ▼
Phase 2  Retrieval Engine              dense (FAISS) + KG evidence → cross-encoder rerank → retrieval bundle
  │
  ▼
Phase 3  Unified Evidence Context      token-budget the bundle → [E#]-numbered, serialized UEC
  │
  ▼
Phase 4  Generator Agent               Qwen → grounded draft with inline [E#] citations
  │
  ▼
Phase 5  Limitation / Abstention       deterministic support gate → answer or abstain (+ confidence)
  │
  ▼
Phase 6  Decomposer Agent              draft → atomic claims, each bound to its [E#]/chunk
  │
  ▼
Phase 7  Verifier Agent                claim × cited chunk → SUPPORTED / NOT_SUPPORTED / CONTRADICTED (NLI judge)
  │
  ▼
Phase 8  Evaluation                    Retrieval · Quality · Faithfulness · Abstention → paper-ready report
```

**Universal join key:** every store and every phase references
`chunk_id = "{article_id}::{chunk_index}"`.

## Phase-by-phase

| Phase | Module | Role | Key decision |
|------|--------|------|--------------|
| 1 | `src/kb` | Build FAISS vector store + parquet knowledge graph | bge-large embeddings + 4-bit Qwen; frozen, read-only KB |
| 2 | `src/retrieval` | Retrieve + rank evidence | Cross-encoder rerank is the ranker; KG is **evidence-only** (fusion was a negative result, kept as an ablation) |
| 3 | `src/context` | Assemble the Unified Evidence Context | Token-budgeted (counted with the **generator's** tokenizer), whole-chunk, `[E#]`-numbered, drop-logged |
| 4 | `src/generation` | Generate the grounded answer | Stateless `(query, UEC) → draft`; **inline `[E#]` citations**; never refuses (flags `insufficient_evidence`) |
| 5 | `src/limitation` | Decide answer vs abstain | **Deterministic** support gate (no LLM); hard gates → abstain, soft signals → confidence downgrade |
| 6 | `src/decomposition` | Break the draft into atomic claims | Each claim keeps its `[E#]`/chunk binding; deterministic default + optional LLM-refine ablation |
| 7 | `src/verification` | Verify each claim vs its evidence | **Separate NLI judge** (no self-verification); two-stage scope (cited → UEC fallback) separates faithful / mis-cited / hallucinated |
| 8 | `src/evaluation` | Aggregate paper-ready metrics | Answerable-subset, answered-only quality, checkpoint/resume |

## Metrics (Phase 8)

Four families, each reported as **mean ± std with explicit N**:

- **Retrieval** — Recall@k, MRR, nDCG@k vs gold `article_ids`
- **Answer Quality** — ROUGE-L, token-F1, BERTScore-F1 vs the reference answer
- **Faithfulness** ⭐ — faithfulness, citation-faithfulness, contradiction-rate
- **Abstention** — abstain-rate, answered-rate

Outputs: a per-query **JSONL trace** (error analysis / appendix), a machine-readable
**summary JSON**, and a **markdown report** ready to paste into the paper.

## Dataset & hardware

| | |
|---|---|
| Corpus | WixQA `wix_kb_corpus` — 6,221 articles (4,109 article / 2,049 feature_request / 63 known_issue) |
| KB used | `wixqa-kb-1k` — 1,000 articles, 2,625 chunks (full-corpus KB deferred to larger hardware) |
| QA sets | expertwritten (200, human) · simulated (200) · synthetic (6,221); `article_ids` = retrieval ground truth |
| Hardware | Kaggle T4; single shared 4-bit Qwen2.5-7B across all LLM stages (no double-load OOM) |

## Repository layout

```
enterprise/
├── configs/            # phase1.yaml … phase8.yaml — every knob, no hard-coded value
├── pipelines/          # run_* entry points (retrieval, context, generation, answer, decompose, verify, eval)
├── src/
│   ├── kb/             # KB loader, FAISS, parquet KG, shared Qwen backend
│   ├── retrieval/      # query processor, vector + KG retrieval, rerank, fusion (ablation)
│   ├── context/        # UEC assembler, token counter
│   ├── generation/     # prompt builder, generator agent, DraftAnswer contract
│   ├── limitation/     # abstention signals + decision
│   ├── decomposition/  # claim decomposer
│   ├── verification/   # NLI/LLM judges, verifier agent, faithfulness aggregation
│   └── evaluation/     # metrics, evaluator, reporting
└── tests/              # validate_*.py per phase — real data, GPU-free where possible
```

## Running (Kaggle)

Attach the `wixqa-kb-1k` KB and the code dataset, then:

```python
# Setup
!pip install -q -r /kaggle/working/enterprise/requirements.txt
import os, glob
os.environ["KB_DIR"] = os.path.dirname(
    glob.glob("/kaggle/input/**/chunks.jsonl", recursive=True)[0])
```

```bash
# Phase 1 — build the KB (or reuse the published wixqa-kb-1k)
python -m enterprise.pipelines.run_phase1 --limit 20        # fast real-slice sanity pass

# Phase 2 — retrieval evaluation (ablation ladder)
python -m enterprise.pipelines.evaluate_retrieval --qa-set expertwritten --limit 10 --kb-dir "$KB_DIR"

# Phases 3-7 — inspect one query end to end
python -m enterprise.pipelines.run_verify "How do I connect a custom domain?" --kb-dir "$KB_DIR"

# Phase 8 — full-pipeline evaluation (10-query dev slice → then --limit 200)
python -m enterprise.pipelines.run_eval --kb-dir "$KB_DIR"
python -m enterprise.pipelines.run_eval --kb-dir "$KB_DIR" --limit 200
```

Per-phase logic tests (no GPU where possible):

```bash
python -m enterprise.tests.validate_context        # Phase 3
python -m enterprise.tests.validate_generation     # Phase 4
python -m enterprise.tests.validate_abstention     # Phase 5
python -m enterprise.tests.validate_decompose      # Phase 6
python -m enterprise.tests.validate_verification   # Phase 7
python -m enterprise.tests.validate_eval           # Phase 8
```

Long runs (retrieval embedding, Phase 8) are **resumable** — re-run after a
Kaggle disconnect and they continue from the last checkpoint.

## Status

| Phase | Description | Status |
|------|-------------|--------|
| 1 | Offline Knowledge Base | ✅ Kaggle-verified |
| 2 | Retrieval Engine | ✅ Kaggle-verified (rerank MRR .783 / R@10 .95 on 1k KB) |
| 3 | Unified Evidence Context | ✅ Kaggle-verified |
| 4 | Generator Agent | ✅ Kaggle-verified |
| 5 | Limitation / Abstention | ✅ Kaggle-verified |
| 6 | Decomposer Agent | ✅ Kaggle-verified |
| 7 | Verifier Agent | 🔄 code complete, run pending |
| 8 | Evaluation | 🔄 code complete, run pending |

## Design principles

- **Real data, real models only** — no mock/fake backends anywhere.
- **Config-driven** — every threshold lives in `configs/*.yaml`; nothing hard-coded.
- **Chunk-centric provenance** — a claim always resolves to `[E#] → chunk_id → article/url`.
- **Separation of concerns** — retrieval ranks, the generator writes, abstention gates, the verifier judges; no phase does another's job.
- **No self-verification** — the judge is a different model from the generator, so faithfulness numbers are defensible.

## bge query prefix (Phase 2 note)

Stored passages have **no** prefix. Queries must be prefixed with
`"Represent this sentence for searching relevant passages: "`
(recorded in `manifest.json → step5_embed.query_prefix`).
=======

>>>>>>> 271a733106a59555c9da0ece297d98bcdaadd092
