"""Phase 8 metrics — answer-quality scoring + aggregation.

Pure-python where possible so most of this runs with no model and no network:
  * token_f1   — unigram overlap F1 (bag-of-words), the SQuAD-style quick signal
  * rouge_l    — longest-common-subsequence F1 (order-sensitive), standard for
                 summarization/QA overlap, no external dependency
  * BERTScore  — semantic similarity via a contextual embedder; loaded lazily
                 through a thin wrapper so importing this module is free and the
                 no-download path (do_bertscore=false) works offline.

Aggregation reports mean AND std (population) so the paper can show mean±std and
the reader can see spread, not just a point estimate.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def token_f1(pred: str, ref: str) -> float:
    """Unigram-overlap F1 (multiset), à la SQuAD. 0 when either side is empty."""
    p, r = _tokens(pred), _tokens(ref)
    if not p or not r:
        return 0.0
    from collections import Counter
    common = Counter(p) & Counter(r)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p)
    recall = overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def _lcs_len(a: List[str], b: List[str]) -> int:
    """Length of the longest common subsequence (O(len(a)*len(b)), rolling row)."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if x == y else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1: LCS-based precision/recall harmonic mean."""
    p, r = _tokens(pred), _tokens(ref)
    if not p or not r:
        return 0.0
    lcs = _lcs_len(p, r)
    if lcs == 0:
        return 0.0
    precision = lcs / len(p)
    recall = lcs / len(r)
    return 2 * precision * recall / (precision + recall)


class BERTScorer:
    """Lazy BERTScore wrapper. Loads the embedder on first use so the module
    imports free and do_bertscore=false never touches the network."""

    def __init__(self, model_name: str = "roberta-large"):
        self.model_name = model_name
        self._fn = None
        self._ok = None

    def _ensure(self):
        if self._ok is None:
            try:
                from bert_score import score as bert_score_fn
                self._fn = bert_score_fn
                self._ok = True
            except Exception:
                self._ok = False
        return self._ok

    def score(self, preds: List[str], refs: List[str]) -> Optional[List[float]]:
        """F1 per (pred, ref) pair, or None if bert_score isn't available."""
        if not preds or not self._ensure():
            return None
        _, _, f1 = self._fn(preds, refs, model_type=self.model_name,
                            lang="en", rescale_with_baseline=False, verbose=False)
        return [float(x) for x in f1]


# --- aggregation -----------------------------------------------------------
def mean_std(values: List[float]) -> Dict[str, float]:
    """mean, std (population), n for a list of numbers."""
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "n": 0}
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return {"mean": mean, "std": math.sqrt(var), "n": n}


def aggregate_field(rows: List[dict], key: str) -> Dict[str, float]:
    """mean_std over ``row[key]`` for rows where it is present and non-null."""
    return mean_std([r[key] for r in rows if r.get(key) is not None])
