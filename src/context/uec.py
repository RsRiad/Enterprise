"""Phase 3 output contract — the Unified Evidence Context (UEC).

The UEC is what Phase 4 (generator) consumes and what Phase 6 (verifier) traces
claims against. It is the Phase 2 retrieval bundle after Phase 3 has (a) trimmed
it to a token budget, (b) numbered each surviving chunk ``[E1]..[En]``, and
(c) serialized it into a single prompt-ready block.

Design choices baked into the shape:
  * chunk-centric — each evidence item keeps its ``chunk_id`` and ``source`` so a
    citation maps to an exact article/url and the verifier can trace any claim.
  * ``marker`` on every evidence item AND every KG fact — the generator cites
    ``[E#]`` inline, the verifier resolves ``[E#] -> chunk_id -> article``.
  * ``dropped_for_budget`` — nothing is silently truncated; what was cut (and
    why) is auditable.
  * ``serialized_evidence`` — the deterministic text the prompt_builder drops in
    verbatim, so generation is reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Evidence:
    """One budgeted, numbered evidence chunk."""
    marker: str                       # "E1", "E2", ...
    chunk_id: str
    text: str
    source: Dict[str, Optional[str]]  # article_id, url, title, section, article_type
    rerank_score: float
    kg_support: List[dict] = field(default_factory=list)


@dataclass
class UEC:
    query: str
    evidence: List[Evidence]
    kg_facts: List[dict]              # deduped supporting triples, each tagged with a marker
    serialized_evidence: str          # prompt-ready block
    budget: Dict[str, object]         # token_budget, tokens_used, n_selected, n_dropped, counter
    dropped_for_budget: List[dict]    # [{chunk_id, rank, tokens}]
    diagnostics: Dict[str, object] = field(default_factory=dict)  # pass-through from Phase 2

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "evidence": [
                {
                    "marker": e.marker,
                    "chunk_id": e.chunk_id,
                    "text": e.text,
                    "source": e.source,
                    "rerank_score": e.rerank_score,
                    "kg_support": e.kg_support,
                }
                for e in self.evidence
            ],
            "kg_facts": self.kg_facts,
            "serialized_evidence": self.serialized_evidence,
            "budget": self.budget,
            "dropped_for_budget": self.dropped_for_budget,
            "diagnostics": self.diagnostics,
        }


def serialize_for_prompt(evidence: List[Evidence], kg_facts: List[dict]) -> str:
    """Render evidence + KG facts into the deterministic block the generator
    prompt embeds verbatim. Format is stable (byte-for-byte) so runs reproduce:

        [E1] (Title — Section)
        <chunk text>

        [E2] (Title — Section)
        <chunk text>

        KG FACTS
        - Head —relation→ Tail   (E1)
    """
    blocks: List[str] = []
    for e in evidence:
        title = (e.source.get("title") or "").strip()
        section = (e.source.get("section") or "").strip()
        # Avoid a redundant "Title — Title" header (Phase 1 sets section=title
        # for single-section articles).
        if section and section != title:
            head = f"[{e.marker}] ({title} — {section})"
        elif title:
            head = f"[{e.marker}] ({title})"
        else:
            head = f"[{e.marker}]"
        blocks.append(f"{head}\n{e.text.strip()}")

    body = "\n\n".join(blocks)

    if kg_facts:
        lines = ["KG FACTS"]
        for f in kg_facts:
            marker = f.get("marker", "")
            tag = f"   ({marker})" if marker else ""
            lines.append(f"- {f['head']} —{f['relation']}→ {f['tail']}{tag}")
        body = f"{body}\n\n" + "\n".join(lines)

    return body
