"""Module 1 — Query Processor.

Turns a raw user query into everything the two retrieval branches need:

    {
      "original_query":  "How can I connect a custom domain?",
      "embedding_query": "Represent this sentence...: How can I connect...",
      "entities":        ["custom domain", "DNS"]
    }

Two correctness rules, both learned from Phase 1:

  * The bge query prefix and embedding model are read from the KB *manifest*
    (what Phase 1 actually used), NOT hard-coded here. Passages were stored with
    NO prefix; only the query gets the "Represent this sentence..." prefix. Using
    the wrong prefix silently degrades recall, so we take it from the source of
    truth and only fall back to config if the manifest is silent.
  * Entity extraction reuses Phase 1's Qwen backend and prompt, so query
    entities share the graph's vocabulary — essential for entity linking in the
    KG retriever. Qwen is loaded lazily: the dense-only baseline never pays for
    it.

The keyword field from the original sketch is intentionally omitted — nothing
consumes keywords without a BM25 arm (deferred), so it would be dead weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..kb.kb_loader import KnowledgeBase
from ..kb.llm import LLMBackend, get_qwen_backend, extract_json
from ..kb.entity_extractor import SYSTEM as ENTITY_SYSTEM, PROMPT_TEMPLATE as ENTITY_PROMPT
from .config import RetrievalConfig


@dataclass
class ProcessedQuery:
    original_query: str
    embedding_query: str
    entities: List[str] = field(default_factory=list)


def _clean(query: str) -> str:
    """Light normalization: collapse whitespace, strip. We deliberately do NOT
    lowercase or strip punctuation — bge is cased and trained on natural text."""
    return " ".join(query.split()).strip()


def resolve_query_prefix(kb: KnowledgeBase, cfg: RetrievalConfig) -> str:
    """bge query prefix from the KB manifest (source of truth), else config."""
    step5 = kb.manifest().get("steps", {}).get("step5_embed", {})
    return step5.get("query_prefix", cfg.retrieval.query_prefix_fallback)


def resolve_embed_model(kb: KnowledgeBase, cfg: RetrievalConfig) -> str:
    """bge model name from the KB manifest (source of truth), else config."""
    step5 = kb.manifest().get("steps", {}).get("step5_embed", {})
    return step5.get("model_name", cfg.retrieval.embed_model_fallback)


class QueryProcessor:
    """Prepares a query for retrieval. Entity extraction is optional and lazy."""

    def __init__(self, kb: KnowledgeBase, cfg: RetrievalConfig,
                 llm: Optional[LLMBackend] = None):
        self.kb = kb
        self.cfg = cfg
        self.query_prefix = resolve_query_prefix(kb, cfg)
        self._llm = llm   # may be injected; else lazily built on first use

    def _entity_backend(self) -> LLMBackend:
        if self._llm is None:
            qc = self.cfg.query
            self._llm = get_qwen_backend(
                qc.entity_model,
                max_new_tokens=qc.entity_max_new_tokens,
                load_in_4bit=qc.entity_load_in_4bit,
            )
        return self._llm

    def extract_entities(self, query: str) -> List[str]:
        """Salient entities as plain strings, using the Phase 1 extractor prompt
        so surface forms match graph nodes. Failure -> empty list (query still
        retrievable via the dense branch)."""
        prompt = ENTITY_PROMPT.format(chunk_text=query)
        raw = self._entity_backend().generate(prompt, system=ENTITY_SYSTEM)
        parsed = extract_json(raw)
        if not isinstance(parsed, dict):
            return []
        names, seen = [], set()
        for it in parsed.get("entities", []):
            name = (it.get("name") if isinstance(it, dict) else it) or ""
            name = str(name).strip()
            key = name.lower()
            if name and key not in seen:
                seen.add(key)
                names.append(name)
        return names

    def process(self, query: str, with_entities: Optional[bool] = None) -> ProcessedQuery:
        """Build a ProcessedQuery. ``with_entities`` overrides the config default
        (the dense baseline calls process(q, with_entities=False) to skip Qwen)."""
        clean = _clean(query)
        use_entities = (self.cfg.query.extract_entities
                        if with_entities is None else with_entities)
        entities = self.extract_entities(clean) if use_entities else []
        return ProcessedQuery(
            original_query=clean,
            embedding_query=self.query_prefix + clean,
            entities=entities,
        )
