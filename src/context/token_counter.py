"""Token counting for the budget — matched to the GENERATOR's tokenizer.

The budget exists to stop the prompt overflowing the generator's context
window, so it must count tokens the way the GENERATOR does. Chunks carry a
``token_count`` from Phase 1, but that was produced by the bge tokenizer at build
time and runs ~10-20% off Qwen — using it would make the budget wrong. So the
default counter loads the generator's tokenizer (a few MB, no GPU, weights never
touched) and counts with it.

Fallbacks, in order, so the assembler works even off-GPU / offline:
  1. the generator tokenizer (accurate)
  2. the chunk's stored ``token_count`` (bge, approximate)
  3. len(text) / 4  (a rough English chars-per-token heuristic)

The counter is a small object so the assembler can be handed a fake in tests and
never touch transformers.
"""

from __future__ import annotations

from typing import Optional


class TokenCounter:
    """Counts tokens with the generator's tokenizer, lazily loaded."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._tok = None
        self._tried = False

    def _ensure(self):
        # Load once. If transformers/the tokenizer isn't available we remember
        # the failure and fall back — we never retry the (slow) load per chunk.
        if self._tok is None and not self._tried:
            self._tried = True
            try:
                from transformers import AutoTokenizer
                self._tok = AutoTokenizer.from_pretrained(self.model_name)
            except Exception:
                self._tok = None
        return self._tok

    def count(self, text: str, fallback_token_count: Optional[int] = None) -> int:
        tok = self._ensure()
        if tok is not None:
            return len(tok.encode(text, add_special_tokens=False))
        if fallback_token_count is not None:
            return int(fallback_token_count)
        return max(1, len(text) // 4)

    @property
    def counter_name(self) -> str:
        """What actually did the counting — recorded in UEC.budget for audit."""
        return "generator-tokenizer" if self._ensure() is not None else "fallback-heuristic"


class HeuristicCounter:
    """Deterministic counter that never loads a tokenizer. Used when
    ``count_with_generator_tokenizer`` is off, and injectable in tests so they
    run with no models and no network (real chunk text, exact arithmetic)."""

    def count(self, text: str, fallback_token_count: Optional[int] = None) -> int:
        if fallback_token_count is not None:
            return int(fallback_token_count)
        return max(1, len(text) // 4)

    @property
    def counter_name(self) -> str:
        return "chunk-token-count"
