"""Shared local-LLM backend for Steps 6-7 (entity + relation extraction).

Both extractors talk to Qwen2.5-7B-Instruct through the same ``LLMBackend``
protocol, so the prompt/parse logic is written once against a single backend:

  * ``QwenBackend``  - Qwen2.5-7B-Instruct on the Kaggle GPU (lazy-loaded).

Robust JSON parsing lives here too, because a 7B model occasionally wraps its
answer in prose or ```json fences; we extract the first JSON object/array.
"""

from __future__ import annotations

import json
import re
from typing import Protocol


class LLMBackend(Protocol):
    def generate(self, prompt: str, system: str = "",
                 max_new_tokens: "int | None" = None) -> str: ...


# --- real backend ----------------------------------------------------------
class QwenBackend:
    """Qwen2.5-7B-Instruct via transformers. Lazy-loaded so importing this
    module never triggers a multi-GB download.

    On a single 16GB T4, the bf16 model (~15GB) leaves almost no room for
    activations and OOMs during generation. Set ``load_in_4bit=True`` (default)
    to load NF4-quantized weights (~5GB) via bitsandbytes, which fits
    comfortably and runs faster.
    """

    def __init__(self, model_name: str, max_new_tokens: int = 1024,
                 device_map: str = "auto", load_in_4bit: bool = True):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device_map = device_map
        self.load_in_4bit = load_in_4bit
        self._tok = None
        self._model = None

    def _ensure(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            kwargs = {"device_map": self.device_map}
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                kwargs["torch_dtype"] = "auto"
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        return self._tok, self._model

    def generate(self, prompt: str, system: str = "",
                 max_new_tokens: "int | None" = None) -> str:
        # Per-call max_new_tokens override lets one shared backend serve both
        # short entity extraction (Phase 2) and longer answer generation
        # (Phase 4) without reloading the model. Falls back to the instance
        # default when not supplied.
        tok, model = self._ensure()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        text = tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or self.max_new_tokens,
            do_sample=False)
        gen = out[0][inputs.input_ids.shape[1]:]
        return tok.decode(gen, skip_special_tokens=True)


# --- shared singleton ------------------------------------------------------
# Steps 6 and 7 both need Qwen. When the pipeline runs them back-to-back in one
# process, building a separate backend per step loads the model TWICE and OOMs a
# single GPU. This cache guarantees ONE resident model, keyed by config, that
# both steps reuse (Step 7 then needs no reload at all).
_BACKEND_CACHE: dict = {}


def get_qwen_backend(model_name: str, max_new_tokens: int = 1024,
                     load_in_4bit: bool = True) -> "QwenBackend":
    key = (model_name, max_new_tokens, load_in_4bit)
    if key not in _BACKEND_CACHE:
        _BACKEND_CACHE[key] = QwenBackend(
            model_name, max_new_tokens=max_new_tokens, load_in_4bit=load_in_4bit)
    return _BACKEND_CACHE[key]


# --- robust parsing --------------------------------------------------------
def extract_json(text: str) -> dict | list | None:
    """Pull the first JSON object/array out of a model response, tolerating
    ```json fences and surrounding prose. Returns None if nothing parses."""
    if not text:
        return None
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
        if start == -1:
            return None
        candidate = text[start:]
    # try progressively shorter prefixes ending at a closing brace/bracket
    for end in range(len(candidate), 0, -1):
        if candidate[end - 1] in "}]":
            try:
                return json.loads(candidate[:end])
            except json.JSONDecodeError:
                continue
    return None
