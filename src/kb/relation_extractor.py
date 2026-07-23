"""Step 7 - Relation Extraction.

For each chunk, extract subject-relation-object triples, each tagged with the
``evidence_chunk_id`` it came from. That evidence tag is what makes Phase 6
(Decomposer + Verifier) able to check a claim against its source chunk, so it is
mandatory on every triple.

    {"chunk_id": "...::0", "triples": [
        {"head": "...", "relation": "...", "tail": "...",
         "evidence_chunk_id": "...::0"}]}

Optionally conditions on the entities found in Step 6 (if entities.jsonl exists)
to keep heads/tails consistent with the entity vocabulary. Same resumable,
model-agnostic design as Step 6.

Run:  python -m enterprise.src.kb.relation_extractor --config enterprise/configs/phase1.yaml
"""

from __future__ import annotations

import argparse
from typing import Dict, List

from .io_utils import (
    load_config, read_jsonl, load_processed_ids, append_jsonl,
    update_manifest, utc_now, count_lines,
)
from .llm import LLMBackend, get_qwen_backend, extract_json
from .paths import Paths


SYSTEM = (
    "You are a knowledge-graph extraction engine for a Wix help-center KB. "
    "Extract factual relations as subject-relation-object triples. Respond with "
    "strict JSON and nothing else."
)

PROMPT_TEMPLATE = """Extract factual relation triples from the passage.

Return JSON of exactly this shape:
{{"triples": [{{"head": "<subject>", "relation": "<verb_phrase>", "tail": "<object>"}}]}}

Rules:
- Relations must be explicitly supported by the passage (no inference).
- Prefer concise canonical relation labels (e.g. "requires", "is_part_of",
  "enables", "located_in", "supports").
- Use entity surface forms from this list when applicable: {entity_hint}
- No commentary, JSON only.

Passage:
\"\"\"{chunk_text}\"\"\"
"""


def _load_entity_hints(entities_path) -> Dict[str, List[str]]:
    """Map chunk_id -> list of entity names, if Step 6 output exists."""
    hints: Dict[str, List[str]] = {}
    if entities_path.exists():
        for rec in read_jsonl(entities_path):
            hints[rec["chunk_id"]] = [e["name"] for e in rec.get("entities", [])]
    return hints


def _normalize_triples(parsed, evidence_chunk_id: str) -> List[dict]:
    if not isinstance(parsed, dict):
        return []
    out, seen = [], set()
    for t in parsed.get("triples", []):
        if not isinstance(t, dict):
            continue
        head = str(t.get("head", "")).strip()
        rel = str(t.get("relation", "")).strip()
        tail = str(t.get("tail", "")).strip()
        if not (head and rel and tail):
            continue
        key = (head.lower(), rel.lower(), tail.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "head": head, "relation": rel, "tail": tail,
            "evidence_chunk_id": evidence_chunk_id,
        })
    return out


def extract_for_chunk(chunk: dict, llm: LLMBackend, entity_hint: List[str]) -> dict:
    hint = ", ".join(entity_hint[:20]) if entity_hint else "(none provided)"
    prompt = PROMPT_TEMPLATE.format(chunk_text=chunk["text"][:6000], entity_hint=hint)
    raw = llm.generate(prompt, system=SYSTEM)
    triples = _normalize_triples(extract_json(raw), chunk["chunk_id"])
    return {"chunk_id": chunk["chunk_id"], "triples": triples}


def run(config_path: str, dataset_dir: str | None = None,
        llm: LLMBackend | None = None, limit: int | None = None) -> dict:
    config = load_config(config_path)
    paths = Paths(config, dataset_dir=dataset_dir)
    paths.ensure_dirs()
    cfg_ext = config["extraction"]
    out_path = paths.graph_dir / "relations.jsonl"
    entities_path = paths.graph_dir / "entities.jsonl"

    if not paths.chunks.exists():
        raise FileNotFoundError(f"{paths.chunks} not found. Run Step 3 first.")

    if llm is None:
        llm = get_qwen_backend(
            cfg_ext["model_name"],
            max_new_tokens=cfg_ext["max_new_tokens"],
            load_in_4bit=cfg_ext.get("load_in_4bit", True),
        )

    entity_hints = _load_entity_hints(entities_path)
    done = load_processed_ids(out_path, key="chunk_id")
    if done:
        print(f"[relation] resuming - {len(done)} chunks already done")

    buf: List[dict] = []
    n_new = 0
    for ch in read_jsonl(paths.chunks):
        if limit is not None and n_new >= limit:
            break
        if ch["chunk_id"] in done:
            continue
        buf.append(extract_for_chunk(ch, llm, entity_hints.get(ch["chunk_id"], [])))
        n_new += 1
        if len(buf) >= cfg_ext["checkpoint_every"]:
            append_jsonl(out_path, buf)
            print(f"[relation] checkpoint: +{len(buf)} (total new {n_new})")
            buf = []
    if buf:
        append_jsonl(out_path, buf)

    total = count_lines(out_path)
    print(f"[relation] done. {n_new} new this run, {total} chunks total -> {out_path}")

    info = {
        "output": str(out_path), "n_chunks": total,
        "model_name": cfg_ext["model_name"], "timestamp": utc_now(),
    }
    update_manifest(paths.manifest, "step7_relations", info)
    return info


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Step 7 - relation extraction")
    ap.add_argument("--config", default="enterprise/configs/phase1.yaml")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.config, dataset_dir=args.dataset_dir, limit=args.limit)


if __name__ == "__main__":
    _cli()
