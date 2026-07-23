"""Phase 4 — Generator Agent.

A stateless function ``(query, UEC) -> grounded draft answer``. It reads ONLY the
Phase 3 UEC's [E#]-numbered evidence and writes an answer that cites [E#] inline;
it never retrieves, reranks, or verifies. Every cited marker resolves back to a
chunk_id (for Phase 6 verification) and hallucinated markers are dropped.
"""

from .config import GeneratorConfig
from .generator_agent import GeneratorAgent
from .output import DraftAnswer, Citation, build_draft, parse_markers
from .prompt_builder import build_prompt, BuiltPrompt

__all__ = [
    "GeneratorConfig",
    "GeneratorAgent",
    "DraftAnswer",
    "Citation",
    "build_draft",
    "parse_markers",
    "build_prompt",
    "BuiltPrompt",
]
