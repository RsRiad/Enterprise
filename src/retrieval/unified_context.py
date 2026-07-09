"""Module 7 — Unified Evidence Context (UEC) builder.

The UEC is Phase 2's single output and Phase 3's single input, so its shape is a
contract: chunk-centric, every piece of evidence carrying its provenance and the
KG triples that support it. Keeping it chunk-centric (triples attached to the
chunk they came from, via evidence_chunk_id) means the generator can cite an
exact chunk_id -> article/url, and the Phase 6 verifier can trace any claim back
to evidence.

Shape:
    {
      "query": "...",
      "evidence": [
        {
          "chunk_id": "abc::2",
          "text": "...",
          "final_score": 0.94,
          "scores": {"rerank": .., "kg": .., "meta": ..},   # normalized parts
          "source": {"article_id", "url", "title", "section", "article_type"},
          "kg_support": [{"head","relation","tail","evidence_chunk_id"}]
        }, ...
      ],
      "kg_facts": [ ...deduped union of supporting triples... ],
      "diagnostics": { linked_entities, n_candidates, n_deduped, dropped_duplicates }
    }
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..kb.kb_loader import KnowledgeBase
from .fusion import FusedCandidate


def build_uec(kb: KnowledgeBase,
              query: str,
              fused: List[FusedCandidate],
              chunk_triples: Optional[Dict[str, List[dict]]] = None,
              all_triples: Optional[List[dict]] = None,
              diagnostics: Optional[dict] = None) -> dict:
    """Assemble the UEC from fused candidates and KG evidence."""
    chunk_triples = chunk_triples or {}
    evidence: List[dict] = []
    for c in fused:
        md = kb.get_metadata(c.chunk_id) or {}
        evidence.append({
            "chunk_id": c.chunk_id,
            "text": kb.get_text(c.chunk_id) or "",
            "final_score": round(c.final_score, 6),
            "scores": {k: round(v, 6) for k, v in c.components.items()},
            "source": {
                "article_id": md.get("article_id"),
                "url": md.get("url"),
                "title": md.get("title"),
                "section": md.get("section"),
                "article_type": md.get("article_type"),
            },
            "kg_support": chunk_triples.get(c.chunk_id, []),
        })

    uec = {
        "query": query,
        "evidence": evidence,
        "kg_facts": all_triples or [],
    }
    if diagnostics is not None:
        uec["diagnostics"] = diagnostics
    return uec
