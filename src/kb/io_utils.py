"""I/O helpers: JSONL streaming, config loading, manifest, checkpoints.

Design goals:
- Stream JSONL (never load 6,221 records into memory when we can iterate).
- Atomic-ish writes (write to .tmp then replace) so a killed Kaggle session
  never leaves a half-written artifact that looks complete.
- A manifest that records counts / models / timestamps for every step, so you
  can audit a run and later phases can sanity-check their inputs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator

import yaml


# --- config ----------------------------------------------------------------
def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# --- jsonl -----------------------------------------------------------------
def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Stream records from a JSONL file, skipping blank lines."""
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    """Write records to JSONL atomically. Returns count written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def count_lines(path: str | Path) -> int:
    if not Path(path).exists():
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


# --- checkpoint (for resumable steps 5-7) ----------------------------------
def load_processed_ids(path: str | Path, key: str) -> set:
    """Read an existing partial JSONL output and return the set of already-done
    ids, so an interrupted step resumes instead of restarting."""
    done = set()
    if Path(path).exists():
        for rec in read_jsonl(path):
            if key in rec:
                done.add(rec[key])
    return done


def append_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    """Append records (used by checkpointed steps)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    return n


# --- manifest --------------------------------------------------------------
def update_manifest(manifest_path: str | Path, step: str, info: Dict[str, Any]) -> dict:
    """Record what a step produced. Merges into any existing manifest."""
    manifest_path = Path(manifest_path)
    manifest: Dict[str, Any] = {}
    if manifest_path.exists():
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    manifest.setdefault("steps", {})
    manifest["steps"][step] = info
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    os.replace(tmp, manifest_path)
    return manifest


def utc_now() -> str:
    """Timestamp without importing datetime.now everywhere; UTC ISO string."""
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).isoformat()
