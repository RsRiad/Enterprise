"""Phase 6 — Decomposer Agent.

Turns a Phase 4 draft answer into a list of atomic claims, each bound to the
[E#] markers (and resolved chunk_ids) it cites, so the later Verifier can check
each claim against its own evidence. Does NOT verify truth.
"""
