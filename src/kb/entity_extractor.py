"""Step 6 - Entity Extraction.

For each chunk, ask Qwen2.5-7B-Instruct to list the salient domain entities
(product names, plans, features, settings, actions). Output:

    {"chunk_id": "...::0", "entities": [{"name": "...", "type": "..."}]}

Design:
  * checkpointed + resumable: entities.jsonl is appended per chunk, and a re-run
    skips chunk_ids already present (Kaggle sessions die at 12h).
  * uses Qwen2.5-7B-Instruct via the shared LLMBackend (QwenBackend).
  * strict-ish parsing via llm.extract_json; a chunk that fails to parse is
    written with an empty entity list (never silently dropped) so downstream
    counts stay consistent.

Run:  python -m enterprise.src.kb.entity_extractor --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
from typing import List

from .io_utils import (
    load_config, read_jsonl, load_processed_ids, append_jsonl,
    update_manifest, utc_now, count_lines,
)
from .llm import LLMBackend, get_qwen_backend, extract_json
from .paths import Paths


SYSTEM = (
    "You are an information-extraction engine for a Wix help-center knowledge "
    "base. Extract only salient, reusable domain entities. Respond with strict "
    "JSON and nothing else."
)

PROMPT_TEMPLATE = """Extract the key entities from the passage below.

Return JSON of exactly this shape:
{{"entities": [{{"name": "<entity>", "type": "<product|plan|feature|setting|action|concept>"}}]}}

Rules:
- Only entities meaningful in the Wix product domain.
- Deduplicate. Use the canonical surface form.
- No commentary, JSON only.

Passage:
\"\"\"{chunk_text}\"\"\"
"""


def _normalize_entities(parsed) -> List[dict]:
    """Coerce model output into a clean list of {name, type} dicts."""
    if not isinstance(parsed, dict):
        return []
    items = parsed.get("entities", [])
    out, seen = [], set()
    for it in items:
        if isinstance(it, dict):
            name = str(it.get("name", "")).strip()
            typ = str(it.get("type", "concept")).strip() or "concept"
        elif isinstance(it, str):
            name, typ = it.strip(), "concept"
        else:
            continue
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            out.append({"name": name, "type": typ})
    return out


def extract_for_chunk(chunk: dict, llm: LLMBackend) -> dict:
    prompt = PROMPT_TEMPLATE.format(chunk_text=chunk["text"][:6000])
    raw = llm.generate(prompt, system=SYSTEM)
    entities = _normalize_entities(extract_json(raw))
    return {"chunk_id": chunk["chunk_id"], "entities": entities}


def run(config_path: str, dataset_dir: str | None = None,
        llm: LLMBackend | None = None, limit: int | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()
    cfg_ext = config["extraction"]
    out_path = paths.graph_dir / "entities.jsonl"

    if not paths.chunks.exists():
        raise FileNotFoundError(f"{paths.chunks} not found. Run Step 3 first.")

    if llm is None:
        llm = get_qwen_backend(
            cfg_ext["model_name"],
            max_new_tokens=cfg_ext["max_new_tokens"],
            load_in_4bit=cfg_ext.get("load_in_4bit", True),
        )

    done = load_processed_ids(out_path, key="chunk_id")
    if done:
        print(f"[entity] resuming - {len(done)} chunks already done")

    buf: List[dict] = []
    n_new = 0
    for i, ch in enumerate(read_jsonl(paths.chunks)):
        if limit is not None and n_new >= limit:
            break
        if ch["chunk_id"] in done:
            continue
        buf.append(extract_for_chunk(ch, llm))
        n_new += 1
        if len(buf) >= cfg_ext["checkpoint_every"]:
            append_jsonl(out_path, buf)
            print(f"[entity] checkpoint: +{len(buf)} (total new {n_new})")
            buf = []
    if buf:
        append_jsonl(out_path, buf)

    total = count_lines(out_path)
    print(f"[entity] done. {n_new} new this run, {total} chunks total -> {out_path}")

    info = {
        "output": str(out_path), "n_chunks": total,
        "model_name": cfg_ext["model_name"], "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step6_entities", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 6 - entity extraction")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir, limit=args.limit)


if __name__ == "__main__":
    _cli()
