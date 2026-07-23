"""Phase 3 — Unified Evidence Context (UEC).

Takes the Phase 2 retrieval bundle (rerank-ordered, chunk-centric evidence with
KG triples attached) and turns it into a generation-ready UEC: token-budgeted to
fit the generator's window, ``[E#]``-numbered so every claim can cite an exact
chunk, and serialized into the prompt-ready block Phase 4 embeds verbatim.

    from enterprise.src.context import ContextAssembler, ContextConfig
    asm = ContextAssembler(ContextConfig.load())
    uec = asm.assemble(retrieval_bundle)   # bundle == RetrievalAgent.retrieve(query)

Everything stays keyed by ``chunk_id`` — the universal join key from Phase 1.
"""

from .config import ContextConfig
from .assembler import ContextAssembler
from .uec import UEC, Evidence, serialize_for_prompt

__all__ = ["ContextConfig", "ContextAssembler", "UEC", "Evidence", "serialize_for_prompt"]
