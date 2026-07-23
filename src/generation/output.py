"""Phase 4 output contract + citation parsing + format validation.

Kept in one small module (the plan's "output.py") because the three concerns are
tiny and tightly coupled: the DraftAnswer is the contract, citations are parsed
out of the raw draft against the prompt's marker map, and validation is a shape
check over the result.

Nothing here judges TRUTH — that is Phase 6 (verifier). The validator only flags
mechanically-broken drafts (empty, truncated-looking, repetitive, citing a marker
that wasn't in the evidence).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# Matches inline citations like [E1] or [E12]. Case-insensitive on the E so a
# model that writes [e1] is still parsed (we normalize to upper).
_MARKER_RE = re.compile(r"\[(E\d+)\]", re.IGNORECASE)
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]?")


@dataclass
class Citation:
    marker: str
    chunk_id: str
    article_id: Optional[str] = None
    title: Optional[str] = None
    section: Optional[str] = None
    url: Optional[str] = None


@dataclass
class DraftAnswer:
    query: str
    draft_answer: str                 # the raw text, [E#] markers kept inline
    citations: List[Citation] = field(default_factory=list)
    used_chunks: List[str] = field(default_factory=list)
    insufficient_evidence: bool = False
    warnings: List[str] = field(default_factory=list)  # format issues, not truth
    valid: bool = True                # False only on mechanical failure (empty draft)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "draft_answer": self.draft_answer,
            "citations": [
                {
                    "marker": c.marker,
                    "chunk_id": c.chunk_id,
                    "article_id": c.article_id,
                    "title": c.title,
                    "section": c.section,
                    "url": c.url,
                }
                for c in self.citations
            ],
            "used_chunks": self.used_chunks,
            "insufficient_evidence": self.insufficient_evidence,
            "warnings": self.warnings,
            "valid": self.valid,
        }


def parse_markers(text: str) -> List[str]:
    """Ordered, de-duplicated [E#] markers cited in the draft (normalized upper)."""
    seen, out = set(), []
    for m in _MARKER_RE.findall(text or ""):
        mu = m.upper()
        if mu not in seen:
            seen.add(mu)
            out.append(mu)
    return out


def _repeat_ratio(text: str) -> float:
    """Fraction of sentences that are exact duplicates — a cheap degeneration
    signal (a looping model repeats the same sentence)."""
    sents = [s.strip().lower() for s in _SENTENCE_RE.findall(text or "") if s.strip()]
    if len(sents) <= 1:
        return 0.0
    unique = len(set(sents))
    return 1.0 - (unique / len(sents))


def build_draft(query: str,
                raw: str,
                marker_to_chunk: Dict[str, str],
                uec_evidence: List[dict],
                insufficient_marker: str,
                min_answer_chars: int,
                max_repeat_ratio: float) -> DraftAnswer:
    """Turn a raw LLM string into the validated DraftAnswer contract.

    - detects + strips the leading INSUFFICIENT marker (raising the flag)
    - parses inline [E#] citations, dropping any that aren't valid markers
      (a citation is only valid if it was in the prompt's evidence)
    - resolves cited markers -> chunk_id + source for the citation records and
      used_chunks (what the Phase 6 verifier needs)
    - runs format-only checks -> warnings / valid
    """
    raw = (raw or "").strip()
    warnings: List[str] = []

    # 1. abstention flag: model emits the marker (usually on its own first line).
    insufficient = False
    if insufficient_marker and insufficient_marker in raw:
        insufficient = True
        raw = raw.replace(insufficient_marker, "").strip()

    # 2. citations: parse markers, split valid vs hallucinated.
    cited = parse_markers(raw)
    valid_cited = [m for m in cited if m in marker_to_chunk]
    bad_cited = [m for m in cited if m not in marker_to_chunk]
    if bad_cited:
        warnings.append(f"cited markers not in evidence: {bad_cited}")

    # 3. resolve valid markers -> source metadata for the citation records.
    src_of = {e["marker"]: e.get("source", {}) for e in uec_evidence}
    citations: List[Citation] = []
    used_chunks: List[str] = []
    for m in valid_cited:
        chunk_id = marker_to_chunk[m]
        src = src_of.get(m, {})
        citations.append(Citation(
            marker=m,
            chunk_id=chunk_id,
            article_id=src.get("article_id"),
            title=src.get("title"),
            section=src.get("section"),
            url=src.get("url"),
        ))
        used_chunks.append(chunk_id)

    # 4. format-only validation (NOT verification).
    valid = True
    if len(raw) < min_answer_chars:
        # An empty/near-empty draft is a mechanical failure — unless the model
        # legitimately abstained (insufficient flag), in which case a short reply
        # is acceptable and Phase 5 will handle it.
        if not insufficient:
            warnings.append(f"draft shorter than {min_answer_chars} chars")
            valid = False
    if not valid_cited and not insufficient:
        warnings.append("no valid citations in draft")
    rr = _repeat_ratio(raw)
    if rr > max_repeat_ratio:
        warnings.append(f"high sentence-repeat ratio {rr:.2f}")

    return DraftAnswer(
        query=query,
        draft_answer=raw,
        citations=citations,
        used_chunks=used_chunks,
        insufficient_evidence=insufficient,
        warnings=warnings,
        valid=valid,
    )
