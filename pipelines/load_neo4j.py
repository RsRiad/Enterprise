"""Load the exported knowledge graph (nodes.parquet + edges.parquet) into Neo4j.

Run this OUTSIDE Kaggle, against a Neo4j Aura (cloud) or Desktop instance, once
Phase 1 has produced graph/nodes.parquet and graph/edges.parquet. Kaggle does
not host a persistent Neo4j server, which is why Phase 1 only *exports*.

Usage:
    pip install neo4j pandas pyarrow
    python -m enterprise.pipelines.load_neo4j \
        --graph-dir artifacts/phase1/graph \
        --uri neo4j+s://<id>.databases.neo4j.io \
        --user neo4j --password '<password>'

Idempotent: uses MERGE, so re-running does not duplicate nodes/edges.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def load(graph_dir: str, uri: str, user: str, password: str, batch: int = 1000) -> None:
    import pandas as pd
    from neo4j import GraphDatabase

    gdir = Path(graph_dir)
    nodes = pd.read_parquet(gdir / "nodes.parquet").to_dict("records")
    edges = pd.read_parquet(gdir / "edges.parquet").to_dict("records")

    driver = GraphDatabase.driver(uri, auth=(user, password))

    def _chunks(seq, n):
        for i in range(0, len(seq), n):
            yield seq[i:i + n]

    with driver.session() as sess:
        # constraints (one uniqueness per label on node_id)
        for label in ("Article", "Chunk", "Entity"):
            sess.run(
                f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
                f"FOR (n:{label}) REQUIRE n.node_id IS UNIQUE")

        # nodes, grouped by label so we set the right :Label
        for label in ("Article", "Chunk", "Entity"):
            rows = [n for n in nodes if n["label"] == label]
            for part in _chunks(rows, batch):
                sess.run(
                    f"UNWIND $rows AS r MERGE (n:{label} {{node_id: r.node_id}}) "
                    f"SET n += r", rows=part)
            print(f"[neo4j] merged {len(rows)} {label} nodes")

        # edges, grouped by type
        for etype in ("HAS_CHUNK", "MENTIONS", "REL"):
            rows = [e for e in edges if e["type"] == etype]
            for part in _chunks(rows, batch):
                sess.run(
                    "UNWIND $rows AS r "
                    "MATCH (a {node_id: r.src}) MATCH (b {node_id: r.dst}) "
                    f"MERGE (a)-[x:{etype}]->(b) "
                    "SET x.relation = r.relation, "
                    "    x.evidence_chunk_id = r.evidence_chunk_id",
                    rows=part)
            print(f"[neo4j] merged {len(rows)} {etype} edges")

    driver.close()
    print("[neo4j] import complete.")


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Load Phase 1 graph into Neo4j")
    ap.add_argument("--graph-dir", default="artifacts/phase1/graph")
    ap.add_argument("--uri", default=None, help="or set NEO4J_URI")
    ap.add_argument("--user", default=None, help="or set NEO4J_USER (default neo4j)")
    ap.add_argument("--password", default=None, help="or set NEO4J_PASSWORD")
    args = ap.parse_args()

    # Credentials from flags OR environment (env avoids hard-coding secrets).
    uri = args.uri or os.environ.get("NEO4J_URI")
    user = args.user or os.environ.get("NEO4J_USER", "neo4j")
    password = args.password or os.environ.get("NEO4J_PASSWORD")
    if not uri or not password:
        raise SystemExit(
            "Missing credentials. Pass --uri/--password or set "
            "NEO4J_URI / NEO4J_PASSWORD (and optionally NEO4J_USER)."
        )
    load(args.graph_dir, uri, user, password)


if __name__ == "__main__":
    _cli()
