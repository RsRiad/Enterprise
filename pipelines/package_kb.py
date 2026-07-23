"""package_kb - verify a freshly built Phase 1 KB, then zip it for publishing.

Run this after Phase 1 completes (Step 8). It:
  1. checks the bundle is internally consistent (every FAISS row maps to a real
     chunk_id, metadata covers all chunks, graph endpoints resolve), and
  2. zips artifacts/phase1 into a single file you can turn into a Kaggle Dataset
     (Add Data -> New Dataset) or download for offline backup.

Publishing that zip as a versioned dataset (e.g. wixqa-kb-v1) is what makes the
KB permanent and reusable: Phases 2-7 just add it as a read-only input.

Usage (Kaggle cell or CLI):
    python -m enterprise.pipelines.package_kb --kb-dir /kaggle/working/artifacts/phase1 \
        --out /kaggle/working/wixqa_kb_v1.zip
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path


def verify(kb_dir: Path) -> dict:
    problems: list[str] = []

    def _ids(path, key):
        s = set()
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        s.add(json.loads(line)[key])
        return s

    chunk_ids = _ids(kb_dir / "chunks.jsonl", "chunk_id")
    meta_ids = _ids(kb_dir / "chunks_metadata.jsonl", "chunk_id")

    if not chunk_ids:
        problems.append("chunks.jsonl is empty or missing")
    # metadata should cover every chunk
    missing_meta = chunk_ids - meta_ids
    if missing_meta:
        problems.append(f"{len(missing_meta)} chunks have no metadata row")

    # vector store: id_map entries must be real chunk_ids, count must match
    # index, AND every chunk must actually have a vector. The last check is the
    # one that matters most: without it a KB embedded on a subset of chunks
    # (e.g. built with run_phase1 --limit, which means 'chunks' in embed but
    # 'articles' in the chunker) passes silently while half the corpus is
    # unretrievable. That exact bug shipped in the mini KB (20 vecs / 42 chunks).
    vs = kb_dir / "vectorstore"
    id_map_path = vs / "id_map.json"
    if id_map_path.exists():
        id_map = json.loads(id_map_path.read_text(encoding="utf-8"))
        unknown = set(id_map) - chunk_ids
        if unknown:
            problems.append(f"{len(unknown)} id_map entries are not real chunk_ids")
        unembedded = chunk_ids - set(id_map)
        if unembedded:
            problems.append(
                f"{len(unembedded)} chunks have NO vector "
                f"({len(id_map)} vectors for {len(chunk_ids)} chunks) — "
                "vector store is incomplete; re-run Step 5 with no --limit")
        emb_path = vs / "embeddings.npy"
        if emb_path.exists():
            try:
                import numpy as np
                n_emb = np.load(emb_path, mmap_mode="r").shape[0]
                if n_emb != len(id_map):
                    problems.append(
                        f"embeddings.npy rows {n_emb} != id_map len {len(id_map)}")
            except Exception as e:
                problems.append(f"(info) could not read embeddings.npy: {e}")
        try:
            import faiss
            idx = faiss.read_index(str(vs / "index.faiss"))
            if idx.ntotal != len(id_map):
                problems.append(
                    f"FAISS ntotal {idx.ntotal} != id_map len {len(id_map)}")
        except Exception as e:  # faiss missing locally is fine; note it
            problems.append(f"(info) could not open FAISS to check: {e}")
    else:
        problems.append("vectorstore/id_map.json missing")

    # graph: REL/MENTIONS evidence chunk_ids should be real chunks
    rel_path = kb_dir / "graph" / "relations.jsonl"
    if rel_path.exists():
        bad_ev = 0
        with open(rel_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                for t in json.loads(line).get("triples", []):
                    if t.get("evidence_chunk_id") and t["evidence_chunk_id"] not in chunk_ids:
                        bad_ev += 1
        if bad_ev:
            problems.append(f"{bad_ev} triples reference a non-existent evidence chunk")

    return {
        "kb_dir": str(kb_dir),
        "n_chunks": len(chunk_ids),
        "n_metadata": len(meta_ids),
        "ok": len([p for p in problems if not p.startswith("(info)")]) == 0,
        "problems": problems,
    }


def zip_kb(kb_dir: Path, out_zip: Path) -> Path:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(kb_dir.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(kb_dir.parent))
    return out_zip


def run(kb_dir: str, out: str) -> dict:
    kb = Path(kb_dir)
    report = verify(kb)
    print("[package] verification:")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        print("[package] WARNING: KB has consistency problems (see above). "
              "Packaging anyway so you can inspect, but do NOT publish a broken KB.")
    z = zip_kb(kb, Path(out))
    size_mb = z.stat().st_size / 1e6
    print(f"[package] wrote {z} ({size_mb:.1f} MB)")
    print("[package] Next: Kaggle -> Add Data -> New Dataset -> upload this zip "
          "-> name it e.g. 'wixqa-kb-v1'. Phases 2-7 add it as a read-only input.")
    return {"zip": str(z), "size_mb": size_mb, **report}


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Verify + package the Phase 1 KB")
    ap.add_argument("--kb-dir", default="/kaggle/working/artifacts/phase1")
    ap.add_argument("--out", default="/kaggle/working/wixqa_kb_v1.zip")
    args = ap.parse_args()
    run(args.kb_dir, args.out)


if __name__ == "__main__":
    _cli()
