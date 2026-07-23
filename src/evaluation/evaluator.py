"""Module — Evaluator (Phase 8 orchestrator).

Runs the FULL pipeline over a QA set and produces paper-ready metrics. Per query:

    retrieve -> assemble -> generate -> abstain-gate -> decompose -> verify
      -> record retrieval, quality, faithfulness, abstention signals

Design points that matter for a research result:
  * ONE shared 4-bit Qwen across retrieval/generation/decompose (+ optional LLM
    judge); the verifier's primary judge is the separate NLI model. Single load.
  * CHECKPOINT/RESUME: each finished query is appended to a JSONL immediately and
    skipped on re-run, so a Kaggle timeout never loses completed work.
  * ANSWERED-ONLY QUALITY: ROUGE/BERTScore are computed only for queries the
    abstention gate answered; abstain-rate is reported separately (scoring an
    abstention against a reference answer is meaningless).
  * BERTScore is batched ONCE at the end over all answered queries (the embedder
    load is the cost; per-query calls would reload/thrash).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

from ..kb.kb_loader import KnowledgeBase
from ..kb.llm import get_qwen_backend
from ..retrieval.config import RetrievalConfig
from ..retrieval.retrieval_agent import RetrievalAgent
from ..context.config import ContextConfig
from ..context.assembler import ContextAssembler
from ..generation.config import GeneratorConfig
from ..generation.generator_agent import GeneratorAgent
from ..limitation.config import AbstentionConfig
from ..limitation.abstention_agent import AbstentionAgent
from ..decomposition.config import DecomposerConfig
from ..decomposition.decomposer_agent import DecomposerAgent
from ..verification.config import VerifierConfig
from ..verification.verifier_agent import VerifierAgent

from .config import EvaluationConfig
from .dataset import load_qa
from .metrics import token_f1, rouge_l, BERTScorer
# retrieval metric helpers reused from the Phase 2 harness (single source of truth)
from enterprise.pipelines.evaluate_retrieval import _ranked_articles, _metrics


class Evaluator:
    def __init__(self, ecfg: EvaluationConfig, kb: KnowledgeBase,
                 rcfg: RetrievalConfig, ccfg: ContextConfig, gcfg: GeneratorConfig,
                 acfg: AbstentionConfig, dcfg: DecomposerConfig, vcfg: VerifierConfig,
                 shared_llm=None):
        self.e = ecfg.evaluation
        self.kb = kb
        # one shared Qwen for every LLM-using stage
        g = gcfg.generator
        self.qwen = shared_llm or get_qwen_backend(
            g.model_name, max_new_tokens=g.max_new_tokens, load_in_4bit=g.load_in_4bit)
        self.retriever = RetrievalAgent(kb, rcfg, query_llm=self.qwen)
        self.assembler = ContextAssembler(ccfg)
        self.generator = GeneratorAgent(gcfg, llm=self.qwen)
        self.abstainer = AbstentionAgent(acfg)
        self.decomposer = DecomposerAgent(dcfg, llm=self.qwen)
        self.verifier = VerifierAgent(vcfg, llm=self.qwen)
        self.candidate_pool = ccfg.context.candidate_pool
        self.k_values = self.e.k_values

    # --- per-query pipeline ------------------------------------------------
    def _run_query(self, row: dict) -> dict:
        q = row["question"]
        gold = row.get("article_ids", [])
        reference = row.get("answer", "")

        bundle = self.retriever.retrieve(q, top_k=self.candidate_pool)
        uec = self.assembler.assemble(bundle).to_dict()
        draft = self.generator.generate(uec).to_dict()
        final = self.abstainer.review(draft, uec).to_dict()

        rec = {
            "question": q, "reference": reference, "gold_article_ids": gold,
            "decision": final["decision"], "confidence": final["confidence"],
            "draft_answer": draft["draft_answer"],
            "final_answer": final["final_answer"],
        }

        # retrieval metrics (always — independent of abstention)
        if self.e.do_retrieval:
            rec["retrieval"] = _metrics(_ranked_articles(uec), gold, self.k_values)

        answered = final["decision"] == "answer"
        # quality metrics: answered queries only (text-overlap vs reference)
        if self.e.do_quality and answered:
            rec["rouge_l"] = rouge_l(draft["draft_answer"], reference)
            rec["token_f1"] = token_f1(draft["draft_answer"], reference)

        # faithfulness: verify the answered draft's claims
        if self.e.do_faithfulness and answered:
            decomp = self.decomposer.decompose(draft, uec).to_dict()
            report = self.verifier.verify(decomp, uec).to_dict()
            rec["faithfulness"] = report["faithfulness"]
            rec["citation_faithfulness"] = report["citation_faithfulness"]
            rec["contradiction_rate"] = report["contradiction_rate"]
            rec["answer_verdict"] = report["answer_verdict"]
            rec["n_claims"] = report["n_claims"]
        return rec

    # --- checkpointed run over the QA set ----------------------------------
    def run(self) -> List[dict]:
        qa = load_qa(self.kb, self.e.qa_set, self.e.answerable_only, self.e.limit)
        ckpt = Path(self.e.checkpoint_path)
        done: Dict[str, dict] = {}
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    done[r["question"]] = r
            print(f"[eval] resume: {len(done)} queries already in {ckpt}")

        ckpt.parent.mkdir(parents=True, exist_ok=True)
        rows: List[dict] = []
        with open(ckpt, "a", encoding="utf-8") as f:
            for i, row in enumerate(qa, 1):
                if row["question"] in done:
                    rows.append(done[row["question"]])
                    continue
                rec = self._run_query(row)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(rec)
                d = rec["decision"]
                fa = rec.get("faithfulness")
                print(f"[eval] {i}/{len(qa)} {d} "
                      f"faith={fa if fa is not None else '-'}  {row['question'][:60]}")

        # BERTScore in one batch over answered queries (embedder loads once)
        if self.e.do_quality and self.e.do_bertscore:
            answered = [r for r in rows if r["decision"] == "answer"]
            scorer = BERTScorer(self.e.bertscore_model)
            f1s = scorer.score([r["draft_answer"] for r in answered],
                               [r["reference"] for r in answered])
            if f1s is not None:
                for r, s in zip(answered, f1s):
                    r["bertscore_f1"] = s
                print(f"[eval] BERTScore computed for {len(answered)} answered queries")
            else:
                print("[eval] BERTScore unavailable (bert_score not installed) — skipped")
        return rows
