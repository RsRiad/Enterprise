"""Module — Context Assembler (Phase 3 orchestrator).

Turns the Phase 2 retrieval bundle (rerank-ordered, chunk-centric, KG triples
attached) into a generation-ready UEC. Its ONE job is selection + framing, never
retrieval or generation:

    bundle
      -> take candidates in rerank order
      -> greedily keep whole chunks that fit the token budget (<= max_evidence)
      -> number the survivors [E1]..[En]
      -> collect + cap their supporting KG triples, tagged with the marker
      -> serialize into the prompt-ready block
      -> package as a UEC (with a budget report + dropped-chunk log)

Why whole chunks (never split): Phase 1 cut chunks as semantic units (128-512
tokens on a percentile breakpoint). Splitting mid-chunk would break the
``chunk_id -> text`` provenance the Phase 6 verifier depends on. So budgeting is
at chunk granularity — a chunk is kept whole or dropped whole, and every drop is
logged in ``dropped_for_budget`` (no silent truncation).
"""

from __future__ import annotations

from typing import Dict, List, Optional

from .config import ContextConfig
from .token_counter import TokenCounter, HeuristicCounter
from .uec import UEC, Evidence, serialize_for_prompt


class ContextAssembler:
    def __init__(self, cfg: ContextConfig, counter=None):
        self.cfg = cfg
        # The counter is injectable so tests run on real chunk text with exact
        # arithmetic and no tokenizer download. Production picks the counter the
        # config asks for.
        if counter is not None:
            self.counter = counter
        elif cfg.context.count_with_generator_tokenizer:
            self.counter = TokenCounter(cfg.context.generator_model)
        else:
            self.counter = HeuristicCounter()

    def assemble(self, bundle: dict) -> UEC:
        """Assemble a UEC from a Phase 2 retrieval bundle (the dict returned by
        ``RetrievalAgent.retrieve``)."""
        ctx = self.cfg.context
        candidates = bundle.get("evidence", [])

        # 1. optional re-ordering (default keeps Phase 2's rerank order). Grouping
        #    is STABLE so within-article order still reflects rerank rank.
        if ctx.ordering == "article_grouped":
            candidates = self._group_by_article(candidates)

        # 2. greedy budget fit over whole chunks, in presentation order.
        budget = ctx.token_budget - ctx.reserve_answer
        selected: List[dict] = []
        dropped: List[dict] = []
        used = 0
        for rank, c in enumerate(candidates):
            text = c.get("text", "") or ""
            cost = self.counter.count(text, c.get("token_count")) + ctx.per_chunk_overhead
            fits_budget = used + cost <= budget
            has_room = len(selected) < ctx.max_evidence
            if has_room and fits_budget:
                c = dict(c)
                c["_tokens"] = cost
                selected.append(c)
                used += cost
            else:
                dropped.append({
                    "chunk_id": c.get("chunk_id"),
                    "rank": rank,
                    "tokens": cost,
                    "reason": "max_evidence" if not has_room else "token_budget",
                })

        # 3. number the survivors and build Evidence items.
        evidence: List[Evidence] = []
        marker_of: Dict[str, str] = {}
        for i, c in enumerate(selected, 1):
            marker = f"E{i}"
            marker_of[c["chunk_id"]] = marker
            evidence.append(Evidence(
                marker=marker,
                chunk_id=c["chunk_id"],
                text=c.get("text", "") or "",
                source=c.get("source", {}),
                rerank_score=self._rerank_score(c),
                kg_support=c.get("kg_support", []) or [],
            ))

        # 4. KG facts: dedupe the supporting triples of the KEPT chunks, tag each
        #    with its chunk's marker, cap to max_facts. Facts whose source chunk
        #    was dropped are excluded (their evidence isn't in the context).
        kg_facts = self._collect_kg_facts(evidence, marker_of) if ctx.kg.include else []

        # 5. serialize the prompt-ready block.
        serialized = serialize_for_prompt(evidence, kg_facts)

        return UEC(
            query=bundle.get("query", ""),
            evidence=evidence,
            kg_facts=kg_facts,
            serialized_evidence=serialized,
            budget={
                "token_budget": ctx.token_budget,
                "reserve_answer": ctx.reserve_answer,
                "evidence_budget": budget,
                "tokens_used": used,
                "n_candidates": len(candidates),
                "n_selected": len(selected),
                "n_dropped": len(dropped),
                "counter": self.counter.counter_name,
            },
            dropped_for_budget=dropped,
            diagnostics=bundle.get("diagnostics", {}),
        )

    # --- helpers -----------------------------------------------------------
    @staticmethod
    def _rerank_score(c: dict) -> float:
        """The reranker score lives in the bundle's `scores.rerank` (fusion off)
        or as `final_score`. Fall back to 0.0 if neither is present."""
        scores = c.get("scores") or {}
        if "rerank" in scores:
            return float(scores["rerank"])
        if "final_score" in c:
            return float(c["final_score"])
        return 0.0

    @staticmethod
    def _group_by_article(candidates: List[dict]) -> List[dict]:
        """Stable-group chunks from the same article. First appearance of an
        article fixes its position; later chunks of that article follow it.
        Rank order is otherwise preserved (ablation for whether grouping helps
        the generator stitch a multi-chunk answer)."""
        order: List[str] = []
        buckets: Dict[str, List[dict]] = {}
        for c in candidates:
            aid = (c.get("source") or {}).get("article_id") or c.get("chunk_id")
            if aid not in buckets:
                buckets[aid] = []
                order.append(aid)
            buckets[aid].append(c)
        grouped: List[dict] = []
        for aid in order:
            grouped.extend(buckets[aid])
        return grouped

    def _collect_kg_facts(self, evidence: List[Evidence],
                          marker_of: Dict[str, str]) -> List[dict]:
        facts: List[dict] = []
        seen = set()
        cap = self.cfg.context.kg.max_facts
        for e in evidence:
            for t in e.kg_support:
                key = (t.get("head"), t.get("relation"), t.get("tail"))
                if key in seen:
                    continue
                seen.add(key)
                # Tag with the marker of the chunk that supports it. Prefer the
                # triple's own evidence_chunk_id if that chunk is kept, else the
                # chunk we found it on.
                src_chunk = t.get("evidence_chunk_id")
                marker = marker_of.get(src_chunk, e.marker)
                fact = dict(t)
                fact["marker"] = marker
                facts.append(fact)
                if len(facts) >= cap:
                    return facts
        return facts
