"""Phase 6 output contract + deterministic decomposition.

Turns a Phase 4 draft answer into ATOMIC claims, each bound to the [E#] markers
(and resolved chunk_ids) it cites. This module holds the contract (Claim /
Decomposition) and the deterministic backbone; the optional LLM refinement lives
in the orchestrator so this stays GPU-free and importable anywhere.

The one invariant that matters: a claim NEVER loses its evidence binding. A
sentence's inline [E#] markers ARE its evidence; when llm_refine splits a
sentence into finer sub-claims, each inherits that sentence's markers. Break the
binding and the later Verifier can't know which chunk to check a claim against.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..generation.output import parse_markers

# Split on sentence terminators while keeping the terminator. Mirrors the splitter
# in generation/output.py so "one claim per sentence" means the same sentence the
# generator's repeat-check saw.
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")
_MARKER_RE = re.compile(r"\[E\d+\]", re.IGNORECASE)


@dataclass
class Claim:
    id: str
    text: str                          # claim text with [E#] markers stripped out
    cited_markers: List[str] = field(default_factory=list)
    cited_chunk_ids: List[str] = field(default_factory=list)
    uncited: bool = False              # no [E#] in the source sentence
    source_sentence: str = ""          # the sentence this claim came from (audit)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "text": self.text,
            "cited_markers": self.cited_markers,
            "cited_chunk_ids": self.cited_chunk_ids,
            "uncited": self.uncited,
            "source_sentence": self.source_sentence,
        }


@dataclass
class Decomposition:
    query: str
    draft_answer: str
    claims: List[Claim]
    decompose_mode: str

    @property
    def n_claims(self) -> int:
        return len(self.claims)

    @property
    def n_uncited(self) -> int:
        return sum(1 for c in self.claims if c.uncited)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "draft_answer": self.draft_answer,
            "claims": [c.to_dict() for c in self.claims],
            "n_claims": self.n_claims,
            "n_uncited": self.n_uncited,
            "decompose_mode": self.decompose_mode,
        }


def strip_markers(text: str) -> str:
    """Remove inline [E#] markers and tidy whitespace, leaving the claim prose.
    Also closes the space a stripped marker leaves before punctuation
    ("a plan ." -> "a plan.") so claim text reads cleanly for the verifier."""
    cleaned = " ".join(_MARKER_RE.sub("", text).split()).strip()
    return re.sub(r"\s+([.,;:!?])", r"\1", cleaned)


def split_sentences(text: str) -> List[str]:
    """Split a draft into sentences, keeping terminators, dropping blanks."""
    return [s.strip() for s in _SENTENCE_RE.findall(text or "") if s.strip()]


def decompose_deterministic(query: str,
                            draft_answer: str,
                            marker_to_chunk: Dict[str, str],
                            min_claim_chars: int,
                            keep_uncited: bool) -> Decomposition:
    """One claim per sentence; the sentence's inline [E#] markers are its evidence.

    - markers are validated against ``marker_to_chunk`` (from the UEC/draft), so a
      claim only ever binds to real evidence chunks.
    - a sentence with no valid marker becomes an ``uncited`` claim (kept if
      ``keep_uncited``, else dropped).
    - a claim whose prose is shorter than ``min_claim_chars`` is dropped as a
      non-substantive fragment.
    """
    claims: List[Claim] = []
    n = 0
    for sent in split_sentences(draft_answer):
        prose = strip_markers(sent)
        if len(prose) < min_claim_chars:
            continue
        markers = [m for m in parse_markers(sent) if m in marker_to_chunk]
        uncited = not markers
        if uncited and not keep_uncited:
            continue
        n += 1
        claims.append(Claim(
            id=f"c{n}",
            text=prose,
            cited_markers=markers,
            cited_chunk_ids=[marker_to_chunk[m] for m in markers],
            uncited=uncited,
            source_sentence=sent.strip(),
        ))
    return Decomposition(query=query, draft_answer=draft_answer,
                         claims=claims, decompose_mode="deterministic")
