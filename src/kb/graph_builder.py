"""Step 8 - Knowledge Graph Builder.

Assemble the offline knowledge graph from the extraction outputs and export it
as two portable parquet files that load cleanly into Neo4j later (no live DB
needed on Kaggle).

Node types:
    Article   (article_id, url, title, article_type)
    Chunk     (chunk_id, article_id, section, token_count)
    Entity    (entity_id, name, type)          entity_id = normalized name

Edge types:
    (Article)-[:HAS_CHUNK]->(Chunk)
    (Chunk)-[:MENTIONS]->(Entity)
    (Entity)-[:REL {relation, evidence_chunk_id}]->(Entity)

Outputs:
    graph/nodes.parquet   columns: node_id, label, <properties...>
    graph/edges.parquet   columns: src, dst, type, <properties...>

The Entity-REL-Entity edges carry ``evidence_chunk_id`` so Phase 6 can trace any
graph fact back to the exact chunk that supports it.

Run:  python -m enterprise.src.kb.graph_builder --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
import re
from typing import Dict, List

from .io_utils import load_config, read_jsonl, update_manifest, utc_now
from .paths import Paths


def _entity_id(name: str) -> str:
    """Canonical entity id: lowercased, whitespace-collapsed surface form."""
    return re.sub(r"\s+", " ", name.strip().lower())


def build_graph(paths: Paths) -> tuple[list, list, dict]:
    meta_path = paths.chunks_metadata
    entities_path = paths.graph_dir / "entities.jsonl"
    relations_path = paths.graph_dir / "relations.jsonl"

    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found. Run Step 4 first.")

    nodes: List[dict] = []
    edges: List[dict] = []
    articles_seen: Dict[str, dict] = {}
    entities_seen: Dict[str, dict] = {}

    # --- Chunk nodes + Article nodes + HAS_CHUNK edges (from metadata) ---
    n_chunks = 0
    for m in read_jsonl(meta_path):
        n_chunks += 1
        nodes.append({
            "node_id": m["chunk_id"], "label": "Chunk",
            "article_id": m["article_id"], "section": m.get("section", ""),
            "token_count": m.get("token_count", 0),
            "name": "", "type": "", "url": "", "title": "", "article_type": "",
        })
        aid = m["article_id"]
        if aid not in articles_seen:
            articles_seen[aid] = {
                "node_id": aid, "label": "Article",
                "url": m.get("url", ""), "title": m.get("title", ""),
                "article_type": m.get("article_type", ""),
                "article_id": "", "section": "", "token_count": 0,
                "name": "", "type": "",
            }
        edges.append({
            "src": aid, "dst": m["chunk_id"], "type": "HAS_CHUNK",
            "relation": "", "evidence_chunk_id": "",
        })
    nodes.extend(articles_seen.values())

    # --- Entity nodes + MENTIONS edges (from Step 6) ---
    n_mentions = 0
    if entities_path.exists():
        for rec in read_jsonl(entities_path):
            cid = rec["chunk_id"]
            for e in rec.get("entities", []):
                eid = _entity_id(e["name"])
                if not eid:
                    continue
                if eid not in entities_seen:
                    entities_seen[eid] = {
                        "node_id": eid, "label": "Entity",
                        "name": e["name"], "type": e.get("type", "concept"),
                        "article_id": "", "section": "", "token_count": 0,
                        "url": "", "title": "", "article_type": "",
                    }
                edges.append({
                    "src": cid, "dst": eid, "type": "MENTIONS",
                    "relation": "", "evidence_chunk_id": cid,
                })
                n_mentions += 1

    # --- Entity-REL-Entity edges (from Step 7) ---
    n_rel = 0
    if relations_path.exists():
        for rec in read_jsonl(relations_path):
            for t in rec.get("triples", []):
                h, tl = _entity_id(t["head"]), _entity_id(t["tail"])
                if not h or not tl:
                    continue
                # ensure endpoints exist as nodes even if not seen in Step 6
                for eid, surface in ((h, t["head"]), (tl, t["tail"])):
                    if eid not in entities_seen:
                        entities_seen[eid] = {
                            "node_id": eid, "label": "Entity",
                            "name": surface, "type": "concept",
                            "article_id": "", "section": "", "token_count": 0,
                            "url": "", "title": "", "article_type": "",
                        }
                edges.append({
                    "src": h, "dst": tl, "type": "REL",
                    "relation": t["relation"],
                    "evidence_chunk_id": t.get("evidence_chunk_id", ""),
                })
                n_rel += 1
    # add any entity nodes discovered only in relations
    existing_ids = {n["node_id"] for n in nodes}
    nodes.extend(v for k, v in entities_seen.items() if k not in existing_ids)

    stats = {
        "n_chunk_nodes": n_chunks,
        "n_article_nodes": len(articles_seen),
        "n_entity_nodes": len(entities_seen),
        "n_has_chunk_edges": n_chunks,
        "n_mentions_edges": n_mentions,
        "n_rel_edges": n_rel,
        "n_nodes_total": len(nodes),
        "n_edges_total": len(edges),
    }
    return nodes, edges, stats


def run(config_path: str, dataset_dir: str | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()

    nodes, edges, stats = build_graph(paths)

    import pandas as pd
    nodes_path = paths.graph_dir / "nodes.parquet"
    edges_path = paths.graph_dir / "edges.parquet"
    pd.DataFrame(nodes).to_parquet(nodes_path, index=False)
    pd.DataFrame(edges).to_parquet(edges_path, index=False)
    print(f"[graph] nodes -> {nodes_path} ({stats['n_nodes_total']})")
    print(f"[graph] edges -> {edges_path} ({stats['n_edges_total']})")
    print(f"[graph] stats: {stats}")

    info = {
        "nodes_parquet": str(nodes_path), "edges_parquet": str(edges_path),
        **stats, "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step8_graph", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 8 - build + export graph")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir)


if __name__ == "__main__":
    _cli()
