"""Module — Decomposer Agent (Phase 6 orchestrator).

`decompose(draft, uec) -> Decomposition`. Backbone is the deterministic
one-claim-per-sentence split (decomposer.py). In ``llm_refine`` mode it then asks
Qwen to break each sentence into finer atomic sub-claims — but each sub-claim
INHERITS its source sentence's validated markers, so the claim<->evidence binding
the Verifier depends on is never invented by the model.

The LLM backend is injectable so the pipeline shares ONE resident Qwen across
Phase 2 entity-extraction, Phase 4 generation, and this refinement — a single
4-bit load on a T4.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from ..kb.llm import LLMBackend, get_qwen_backend, extract_json
from .config import DecomposerConfig
from .decomposer import (Claim, Decomposition, decompose_deterministic,
                         strip_markers)


_REFINE_SYSTEM = (
    "You split a sentence into the distinct atomic factual claims it makes. "
    "Return ONLY JSON: {\"claims\": [\"claim 1\", \"claim 2\"]}. Each claim must "
    "be a single, self-contained statement of fact. Do not add information that "
    "is not in the sentence. If the sentence makes only one claim, return it as "
    "a single-item list."
)
_REFINE_PROMPT = "Sentence:\n{sentence}\n\nReturn the atomic claims as JSON."


class DecomposerAgent:
    def __init__(self, cfg: DecomposerConfig, llm: Optional[LLMBackend] = None):
        self.cfg = cfg
        self._llm = llm

    def _backend(self) -> LLMBackend:
        if self._llm is None:
            d = self.cfg.decomposer
            self._llm = get_qwen_backend(
                d.model_name, max_new_tokens=d.refine_max_new_tokens,
                load_in_4bit=d.load_in_4bit)
        return self._llm

    def decompose(self, draft: dict, uec: dict) -> Decomposition:
        """Decompose a Phase 4 draft (dict) into claims. ``uec`` supplies the
        marker->chunk map so claims bind to real chunks; we prefer the draft's
        own citations but fall back to the UEC evidence."""
        d = self.cfg.decomposer
        query = draft.get("query", "") or uec.get("query", "")
        answer = draft.get("draft_answer", "")
        marker_to_chunk = self._marker_map(draft, uec)

        base = decompose_deterministic(
            query, answer, marker_to_chunk,
            min_claim_chars=d.min_claim_chars, keep_uncited=d.keep_uncited)

        if d.mode != "llm_refine":
            return base
        return self._refine(base, marker_to_chunk)

    # --- helpers -----------------------------------------------------------
    @staticmethod
    def _marker_map(draft: dict, uec: dict) -> Dict[str, str]:
        m: Dict[str, str] = {}
        for c in draft.get("citations", []):
            if c.get("marker") and c.get("chunk_id"):
                m[c["marker"]] = c["chunk_id"]
        for e in uec.get("evidence", []):
            if e.get("marker") and e.get("chunk_id"):
                m.setdefault(e["marker"], e["chunk_id"])
        return m

    def _refine(self, base: Decomposition,
                marker_to_chunk: Dict[str, str]) -> Decomposition:
        """Split each deterministic (sentence) claim into atomic sub-claims via
        the LLM, each inheriting the parent's markers/chunks. On any parse
        failure the parent claim is kept as-is (never lose a claim)."""
        refined: List[Claim] = []
        n = 0
        for parent in base.claims:
            subs = self._atomic_subclaims(parent.source_sentence)
            if not subs:
                subs = [parent.text]
            for s in subs:
                prose = strip_markers(s)
                if len(prose) < self.cfg.decomposer.min_claim_chars:
                    continue
                n += 1
                refined.append(Claim(
                    id=f"c{n}",
                    text=prose,
                    cited_markers=parent.cited_markers,      # inherited, not invented
                    cited_chunk_ids=parent.cited_chunk_ids,
                    uncited=parent.uncited,
                    source_sentence=parent.source_sentence,
                ))
        return Decomposition(query=base.query, draft_answer=base.draft_answer,
                             claims=refined, decompose_mode="llm_refine")

    def _atomic_subclaims(self, sentence: str) -> List[str]:
        try:
            raw = self._backend().generate(
                _REFINE_PROMPT.format(sentence=sentence), system=_REFINE_SYSTEM,
                max_new_tokens=self.cfg.decomposer.refine_max_new_tokens)
            parsed = extract_json(raw)
            if isinstance(parsed, dict):
                items = parsed.get("claims", [])
                return [str(x).strip() for x in items if str(x).strip()]
        except Exception:
            pass
        return []
