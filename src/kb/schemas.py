"""Data contracts for Phase 1.

Every step reads and writes one of these shapes. Later phases import these
schemas instead of guessing at JSON structure. Keeping them as dataclasses
gives us one authoritative definition plus cheap validation.

The golden rule of the whole pipeline:
    ``chunk_id`` is the universal join key linking vector store <-> graph <->
    later phases. It is deterministic ("{article_id}::{chunk_index}") so it is
    stable across re-runs and machines.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional


# --- Step 1 : parse --------------------------------------------------------
@dataclass
class RawArticle:
    """One row of the raw KB corpus, normalized to our internal names."""
    id: str
    url: str
    article_type: str
    raw_text: str

    def to_dict(self) -> dict:
        return asdict(self)


# --- Step 2 : clean --------------------------------------------------------
@dataclass
class CleanArticle:
    """Cleaned article: HTML entities gone, title split from body."""
    id: str
    url: str
    article_type: str
    title: str
    clean_text: str

    def to_dict(self) -> dict:
        return asdict(self)


# --- Step 3 : chunk (schema defined now so downstream can rely on it) ------
@dataclass
class Chunk:
    chunk_id: str            # "{article_id}::{chunk_index}"
    article_id: str
    chunk_index: int
    text: str
    token_count: int

    def to_dict(self) -> dict:
        return asdict(self)


# --- Step 4 : metadata (the master table every store references) -----------
@dataclass
class ChunkMetadata:
    chunk_id: str
    article_id: str
    article_type: str
    url: str
    title: str
    section: Optional[str]
    chunk_index: int
    token_count: int

    def to_dict(self) -> dict:
        return asdict(self)


# --- Steps 6-7 : graph payloads ---------------------------------------------
# The entity/relation extractors emit plain dicts directly (see
# PHASE1_OUTPUTS.md for the exact JSON shapes), so no dataclass is needed here.


# Field-name constants for the RAW corpus keys, so parsing never disagrees on a
# key spelling. (Internal outputs use the dataclass field names above.)
FIELD_ID = "id"
FIELD_URL = "url"
FIELD_CONTENTS = "contents"
FIELD_ARTICLE_TYPE = "article_type"
