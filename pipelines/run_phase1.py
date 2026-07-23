"""Phase 1 orchestrator.

Runs Steps 1-8 in order on the REAL data with the REAL models
(bge-large-en-v1.5 for chunking/embeddings, Qwen2.5-7B-Instruct for
entity/relation extraction). No mock/fake backends exist anywhere.

Examples:
    # full pipeline (Kaggle, GPU)
    python -m enterprise.pipelines.run_phase1 --config enterprise/configs/phase1.yaml

    # only chunking through metadata
    python -m enterprise.pipelines.run_phase1 --from 3 --to 4

    # quick end-to-end check on 20 REAL articles (still real models, small slice)
    python -m enterprise.pipelines.run_phase1 --limit 20
"""

from __future__ import annotations

import argparse

from enterprise.src.kb import (
    parse_articles, clean_articles, chunker, metadata_builder,
    embed_chunks, entity_extractor, relation_extractor, graph_builder,
)


def run(config: str, dataset_dir: str | None, start: int, end: int,
        limit: int | None) -> None:
    steps = {
        1: ("parse", lambda: parse_articles.run(config, dataset_dir)),
        2: ("clean", lambda: clean_articles.run(config, dataset_dir)),
        3: ("chunk", lambda: chunker.run(config, dataset_dir, limit=limit)),
        4: ("metadata", lambda: metadata_builder.run(config, dataset_dir)),
        5: ("embed", lambda: embed_chunks.run(config, dataset_dir, limit=limit)),
        6: ("entities", lambda: entity_extractor.run(config, dataset_dir, limit=limit)),
        7: ("relations", lambda: relation_extractor.run(config, dataset_dir, limit=limit)),
        8: ("graph", lambda: graph_builder.run(config, dataset_dir)),
    }
    for i in range(start, end + 1):
        name, fn = steps[i]
        print(f"\n{'='*60}\n[phase1] STEP {i} - {name}\n{'='*60}")
        fn()
    print("\n[phase1] done.")


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Run Phase 1 pipeline (real data + real models)")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--from", dest="start", type=int, default=1)
    ap.add_argument("--to", dest="end", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None,
                    help="cap articles/chunks for a quick check on a small real slice")
    args = ap.parse_args()
    run(args.config, args.dataset_dir, args.start, args.end, args.limit)


if __name__ == "__main__":
    _cli()
