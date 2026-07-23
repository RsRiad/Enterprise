"""Module — Grounded prompt builder.

The single rule of grounded generation: the model may use ONLY the supplied
evidence, and every claim must cite the ``[E#]`` marker it came from. The UEC
already carries a deterministic, [E#]-numbered ``serialized_evidence`` block
(built in Phase 3), so the prompt builder does NOT re-serialize evidence — it
wraps that block in the system rules + the question + the task.

Why reuse the UEC's serialized block verbatim (instead of rebuilding it here):
the ``[E#] -> chunk_id`` map is fixed in Phase 3; if generation re-numbered the
evidence, a cited ``[E#]`` could no longer be resolved back to a chunk and the
Phase 6 verifier's trace would break. One numbering, one source of truth.

The builder returns both the prompt strings AND the ``marker -> chunk_id`` map,
so the agent can validate cited markers and fill ``used_chunks`` deterministically
without guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


# The system contract. Deliberately strict: use only the evidence, cite inline,
# and — crucially — the generator NEVER refuses. When the evidence can't answer
# the question it emits the INSUFFICIENT marker and still drafts what it can, so
# the Phase 5 abstention agent (not the generator) owns the refuse decision.
SYSTEM_TEMPLATE = """You are an enterprise support assistant. Answer the user's question using ONLY the evidence provided below. Follow these rules exactly:

1. Use ONLY facts stated in the evidence. Do NOT use outside knowledge or make assumptions.
2. After every sentence, cite the evidence you used with its marker in square brackets, e.g. "Verify your domain first [E1]." Cite multiple markers if needed: "[E1][E3]".
3. Cite ONLY markers that appear in the evidence. Never invent a marker.
4. Be concise and factual. Do not add a preamble or a summary.
5. If the evidence does not contain enough information to answer, begin your reply with the single token {insufficient_marker} on its own line, then answer with whatever partial information the evidence does support (still cited)."""


TASK_TEMPLATE = """Write a grounded answer to the question using only the evidence above. Cite [E#] markers inline after each sentence."""


@dataclass
class BuiltPrompt:
    system: str
    user: str
    marker_to_chunk: Dict[str, str]   # "E1" -> chunk_id, for validation + used_chunks
    valid_markers: List[str] = field(default_factory=list)


def build_prompt(uec: dict, insufficient_marker: str = "INSUFFICIENT_EVIDENCE") -> BuiltPrompt:
    """Assemble the grounded prompt from a Phase 3 UEC dict.

    Reuses ``uec['serialized_evidence']`` verbatim as the evidence block and
    derives the ``marker -> chunk_id`` map from ``uec['evidence']`` (both fixed
    in Phase 3), so numbering is never reinvented here.
    """
    evidence = uec.get("evidence", [])
    marker_to_chunk = {e["marker"]: e["chunk_id"] for e in evidence}
    valid_markers = [e["marker"] for e in evidence]

    system = SYSTEM_TEMPLATE.format(insufficient_marker=insufficient_marker)

    query = uec.get("query", "")
    serialized = uec.get("serialized_evidence", "") or "(no evidence retrieved)"

    user = (
        f"QUESTION\n{query}\n\n"
        f"EVIDENCE\n{serialized}\n\n"
        f"TASK\n{TASK_TEMPLATE}"
    )

    return BuiltPrompt(
        system=system,
        user=user,
        marker_to_chunk=marker_to_chunk,
        valid_markers=valid_markers,
    )
