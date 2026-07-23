```markdown
# Enterprise RAG Pipeline

An end-to-end, citation-grounded Retrieval-Augmented Generation (RAG) framework built on a Wix QA knowledge base, designed for research-grade evaluation on commodity GPU hardware (Kaggle T4).

## Project Goal

Build a modular, verifiable RAG system that:
- Retrieves relevant knowledge chunks for a natural-language query
- Assembles a token-budgeted evidence context
- Generates grounded answers with inline `[E#]` citations
- Verifies factual consistency of each claim
- Evaluates end-to-end quality with paper-ready metrics

## Dataset

| Resource | Details |
|---|---|
| Knowledge Base | `wixqa-kb-1k` — 1,000 articles, 2,625 chunks |
| Full Corpus | 6,221 articles (deferred to supercomputer) |
| QA Set | Expert-written queries; answerable-subset filtered |

## Architecture — 8 Phases

```
Query
  │
  ▼
Phase 1 ── KB Builder          chunk + embed articles → FAISS index
  │
  ▼
Phase 2 ── Retrieval Agent     entity extraction → BM25 + dense hybrid → retrieval bundle
  │
  ▼
Phase 3 ── UEC Assembler       token-budget packing (3072 + 512 reserve) → Unified Evidence Context
  │
  ▼
Phase 4 ── Generator Agent     Qwen LLM → DraftAnswer with [E#] citations
  │
  ▼
Phase 5 ── Reranker            cross-encoder reranking of retrieved chunks
  │
  ▼
Phase 6 ── Answer Refiner      post-generation cleanup + abstain detection
  │
  ▼
Phase 7 ── Verifier            NLI-based claim decomposition → SUPPORTED / REFUTED / NEI per citation
  │
  ▼
Phase 8 ── Evaluator           ROUGE-L · Token-F1 · BERTScore-F1 → paper-ready report
```

## Key Design Decisions

- **Shared Qwen backend** across retrieval (entity extraction) and generation — prevents double-load OOM on T4
- **Retrieval bundle / UEC boundary** — Phase 2 output is a retrieval bundle; Phase 3 output is a UEC (Unified Evidence Context)
- **Token counting** via Qwen tokenizer (not `len/4` heuristic)
- **Answerable-subset evaluation** — abstained queries excluded from quality metrics but included in retrieval metrics
- **Checkpoint/resume** — per-query JSONL append; Kaggle timeout-safe

## Output Artifacts

| Artifact | Format | Use |
|---|---|---|
| Per-query results | JSONL | Error analysis / appendix |
| Summary statistics | JSON | Machine-readable metrics |
| Evaluation report | Markdown | Paper table (paste-ready) |

## Repository Structure

```
enterprise/
├── configs/          # phase1.yaml … phase8.yaml
├── pipelines/        # run_*.py entry points
├── src/
│   ├── kb/           # KB builder, FAISS index, LLM backend
│   ├── retrieval/    # QueryProcessor, BM25+dense hybrid
│   ├── context/      # UEC assembler, token counter
│   ├── generation/   # prompt builder, GeneratorAgent, DraftAnswer
│   ├── reranking/    # cross-encoder reranker
│   ├── refinement/   # answer refiner, abstain detector
│   ├── verification/ # claim decomposer, NLI verifier
│   └── evaluation/   # metrics, evaluator, reporting
└── tests/            # validate_*.py per phase (GPU-free where possible)
```

## Running on Kaggle

```python
# Setup (Cell 0)
import os, subprocess
subprocess.run(["pip", "install", "-r", "enterprise/requirements.txt"])
KB_DIR = "/kaggle/input/<your-dataset>/wixqa-kb-1k"
os.environ["KB_DIR"] = KB_DIR

# Phase 3 — context assembly (Cell 4)
!cd /kaggle/working && python -m enterprise.tests.validate_context --kb-dir "$KB_DIR"

# Phase 8 — evaluation, 10-query dev slice (Cell 15)
!cd /kaggle/working && python -m enterprise.pipelines.run_eval --kb-dir "$KB_DIR"

# Phase 8 — full answerable set (Cell 16)
!cd /kaggle/working && python -m enterprise.pipelines.run_eval --kb-dir "$KB_DIR" --limit 200
```

## Status

| Phase | Description | Status |
|---|---|---|
| 1 | KB Builder | ✅ Kaggle-verified |
| 2 | Retrieval Agent | ✅ Kaggle-verified |
| 3 | UEC Assembler | ✅ Kaggle-verified |
| 4 | Generator Agent | ✅ Kaggle-verified |
| 5 | Reranker | ✅ Kaggle-verified |
| 6 | Answer Refiner | ✅ Kaggle-verified |
| 7 | Verifier | 🔄 Code written, pending run |
| 8 | Evaluator | 🔄 Code written, pending run |

## Requirements

- Python 3.10+
- CUDA GPU (T4 or better recommended)
- See `enterprise/requirements.txt`

## License

MIT
```
