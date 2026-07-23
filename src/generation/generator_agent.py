"""Module — Generator Agent (Phase 4 orchestrator).

A STATELESS function: (query, UEC) -> grounded DraftAnswer. It owns no memory, no
cache, no retrieval tools. Its whole job:

    UEC
      -> build_prompt          ([E#]-numbered evidence + grounding rules)
      -> llm.generate          (greedy Qwen, evidence-only answer)
      -> build_draft           (parse inline [E#] citations, resolve chunks)
      -> (format validation happens inside build_draft)
      -> DraftAnswer

Grounding is enforced two ways that don't rely on trusting the model: the prompt
supplies ONLY the UEC evidence (never the KB), and any [E#] the model cites that
wasn't in the evidence is dropped as invalid. Truth-checking is deliberately NOT
here — that is Phase 6 (verifier). Abstention is NOT here either — the generator
only raises insufficient_evidence; Phase 5 owns the abstain decision.

The LLM backend is injectable so the pipeline can share ONE resident Qwen between
query-entity extraction (Phase 2) and generation (Phase 4) — critical on a single
T4 where loading Qwen twice OOMs.
"""

from __future__ import annotations

from typing import Optional

from ..kb.llm import LLMBackend, get_qwen_backend
from .config import GeneratorConfig
from .prompt_builder import build_prompt
from .output import build_draft, DraftAnswer


class GeneratorAgent:
    def __init__(self, cfg: GeneratorConfig, llm: Optional[LLMBackend] = None):
        self.cfg = cfg
        self._llm = llm   # inject to share Qwen with retrieval; else lazy-built

    def _backend(self) -> LLMBackend:
        if self._llm is None:
            g = self.cfg.generator
            self._llm = get_qwen_backend(
                g.model_name,
                max_new_tokens=g.max_new_tokens,
                load_in_4bit=g.load_in_4bit,
            )
        return self._llm

    def generate(self, uec: dict) -> DraftAnswer:
        """Generate a grounded draft answer from a Phase 3 UEC dict."""
        g = self.cfg.generator
        query = uec.get("query", "")

        built = build_prompt(uec, g.insufficient_marker)

        raw = self._backend().generate(
            built.user, system=built.system, max_new_tokens=g.max_new_tokens)

        return build_draft(
            query=query,
            raw=raw,
            marker_to_chunk=built.marker_to_chunk,
            uec_evidence=uec.get("evidence", []),
            insufficient_marker=g.insufficient_marker,
            min_answer_chars=g.min_answer_chars,
            max_repeat_ratio=g.max_repeat_ratio,
        )
