"""Entailment judges for the verifier — the thing that actually decides a verdict.

A judge answers ONE question: given evidence text (premise) and a claim
(hypothesis), is the claim SUPPORTED / NOT_SUPPORTED / CONTRADICTED?

Two implementations behind one ``Judge`` protocol so the agent is judge-agnostic
and we can run them side-by-side for agreement:

  * ``NLIJudge``  — primary. A DeBERTa MNLI/FEVER/ANLI cross-encoder. Purpose-
    built for entailment, deterministic, ~400M params, and — crucially — NOT the
    model that wrote the answer, so it can't rubber-stamp its own hallucinations.
  * ``LLMJudge``  — secondary/ablation. Prompts the shared Qwen for a labelled
    verdict. Used only to report inter-judge agreement, never as the headline.

Verdict labels are the module constants SUPPORTED / NOT_SUPPORTED / CONTRADICTED.
"""

from __future__ import annotations

from typing import List, Optional, Protocol

from ..kb.llm import LLMBackend, extract_json

SUPPORTED = "SUPPORTED"
NOT_SUPPORTED = "NOT_SUPPORTED"
CONTRADICTED = "CONTRADICTED"


class Judge(Protocol):
    def judge(self, evidence_text: str, claim: str) -> "JudgeResult": ...


class JudgeResult:
    """One judge's verdict on one (evidence, claim) pair, with the raw scores
    that produced it (kept for auditing / threshold tuning)."""

    def __init__(self, verdict: str, entail: float = 0.0,
                 contradict: float = 0.0, neutral: float = 0.0, reason: str = ""):
        self.verdict = verdict
        self.entail = entail
        self.contradict = contradict
        self.neutral = neutral
        self.reason = reason

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "entail": round(self.entail, 4),
                "contradict": round(self.contradict, 4),
                "neutral": round(self.neutral, 4), "reason": self.reason}


# --- primary: NLI cross-encoder -------------------------------------------
class NLIJudge:
    """DeBERTa MNLI/FEVER/ANLI entailment. Lazy-loaded so importing this module
    never triggers a download. Label order for these models is
    [entailment, neutral, contradiction] (id2label is read to be safe)."""

    def __init__(self, model_name: str, entail_threshold: float,
                 contradict_threshold: float):
        self.model_name = model_name
        self.entail_threshold = entail_threshold
        self.contradict_threshold = contradict_threshold
        self._tok = None
        self._model = None
        self._idx = None            # {"entailment": i, "neutral": j, "contradiction": k}

    def _ensure(self):
        if self._model is None:
            import torch
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name)
            self._model.eval()
            id2label = {i: l.lower() for i, l in self._model.config.id2label.items()}
            self._idx = {v: k for k, v in id2label.items()}
        return self._tok, self._model

    def judge(self, evidence_text: str, claim: str) -> JudgeResult:
        import torch
        tok, model = self._ensure()
        # premise = evidence, hypothesis = claim
        inputs = tok(evidence_text, claim, truncation=True, max_length=512,
                     return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).tolist()
        e = probs[self._idx["entailment"]]
        n = probs[self._idx.get("neutral", 1)]
        c = probs[self._idx["contradiction"]]

        if c >= self.contradict_threshold and c >= e:
            verdict = CONTRADICTED
        elif e >= self.entail_threshold:
            verdict = SUPPORTED
        else:
            verdict = NOT_SUPPORTED
        return JudgeResult(verdict, entail=e, contradict=c, neutral=n)


# --- secondary: LLM judge (ablation only) ---------------------------------
_LLM_SYSTEM = (
    "You are a strict fact-checker. Given EVIDENCE and a CLAIM, decide whether "
    "the evidence supports the claim. Answer ONLY with JSON: "
    "{\"verdict\": \"SUPPORTED|NOT_SUPPORTED|CONTRADICTED\", \"reason\": \"...\"}. "
    "SUPPORTED = the evidence states or clearly implies the claim. CONTRADICTED "
    "= the evidence states the opposite. NOT_SUPPORTED = the evidence does not "
    "address the claim. Judge ONLY from the evidence, never outside knowledge."
)
_LLM_PROMPT = "EVIDENCE:\n{evidence}\n\nCLAIM:\n{claim}\n\nReturn the JSON verdict."


class LLMJudge:
    def __init__(self, llm: LLMBackend, max_new_tokens: int = 256):
        self._llm = llm
        self.max_new_tokens = max_new_tokens

    def judge(self, evidence_text: str, claim: str) -> JudgeResult:
        raw = self._llm.generate(
            _LLM_PROMPT.format(evidence=evidence_text, claim=claim),
            system=_LLM_SYSTEM, max_new_tokens=self.max_new_tokens)
        parsed = extract_json(raw)
        verdict, reason = NOT_SUPPORTED, ""
        if isinstance(parsed, dict):
            v = str(parsed.get("verdict", "")).upper().strip()
            if v in (SUPPORTED, NOT_SUPPORTED, CONTRADICTED):
                verdict = v
            reason = str(parsed.get("reason", ""))
        return JudgeResult(verdict, reason=reason)
