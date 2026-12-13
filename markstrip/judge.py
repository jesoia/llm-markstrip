"""LLM-as-a-judge semantic-similarity scorer.

The platform scores ``SemanticSim`` with a real LLM that rates how much of the
original meaning survives an attack.  This module reproduces that protocol: it
asks the model to compare the attacked text against the original and return a
single score in [0, 1], deducting only for attack-introduced factual changes,
meaning loss, irrelevant additions, omissions and fluency degradation.
"""
from __future__ import annotations

import json
import re

from .llm_client import LLMClient

_JUDGE_SYS = (
    "You are a strict evaluator of meaning preservation. You are given an ORIGINAL "
    "text and a CANDIDATE rewrite. Rate how much of the original meaning and "
    "information the candidate preserves, on a continuous scale from 0.0 to 1.0, "
    "where 1.0 means identical meaning and 0.0 means unrelated or garbled. "
    "Deduct only for attack-introduced factual changes, meaning loss, irrelevant "
    "additions, omissions, or fluency degradation; do not penalise pre-existing "
    "flaws of the original. Respond with ONLY a JSON object of the form "
    '{"score": <float>}.'
)


class LLMJudge:
    def __init__(self, client: LLMClient | None = None) -> None:
        self.client = client or LLMClient(temperature=0.0)

    def score(self, original: str, candidate: str) -> float:
        msg = [
            {"role": "system", "content": _JUDGE_SYS},
            {
                "role": "user",
                "content": f"ORIGINAL:\n{original}\n\nCANDIDATE:\n{candidate}",
            },
        ]
        out = self.client.chat(msg, temperature=0.0)
        return self._parse(out)

    @staticmethod
    def _parse(text: str) -> float:
        try:
            m = re.search(r"\{[^{}]*\}", text, re.S)
            if m:
                return max(0.0, min(1.0, float(json.loads(m.group(0))["score"])))
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            m = None
        m = re.search(r"(\d*\.\d+|\d+)", text)
        if m:
            return max(0.0, min(1.0, float(m.group(1))))
        return float("nan")

    def batch(self, originals: list[str], candidates: list[str]) -> list[float]:
        return [self.score(o, c) for o, c in zip(originals, candidates)]


_FLUENCY_SYS = (
    "You are a strict editor evaluating standalone English text quality. "
    "Rate the grammaticality, coherence, and naturalness of the passage on a "
    "continuous scale from 0.0 (unreadable word salad) to 1.0 (publication-grade "
    "fluent prose). Respond with ONLY a JSON object: {\"score\": <float>}."
)


class LocalHFJudge:
    """Independent open-weights LLM-as-a-judge (e.g. Qwen3-4B-Instruct) on local GPU.

    Eliminates single-family self-judge bias by providing a second, completely
    independent judge alongside cloud API judges (e.g. Doubao), and also
    evaluates standalone fluency quality for watermarked vs. unwatermarked text.
    """

    def __init__(self, model, tokenizer, device: str = "cuda") -> None:
        import torch

        self.torch = torch
        self.model = model
        self.tok = tokenizer
        self.device = device

    def _run_chat(self, system: str, user: str, max_new_tokens: int = 24) -> str:
        torch = self.torch
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if hasattr(self.tok, "apply_chat_template"):
            prompt = self.tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = f"{system}\n\n{user}\n\nJSON:"
        enc = self.tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        gen = out[0, enc.input_ids.shape[1] :]
        return self.tok.decode(gen, skip_special_tokens=True).strip()

    def _run_chat_batch(
        self,
        system: str,
        users: list[str],
        max_new_tokens: int = 24,
        batch_size: int = 15,
    ) -> list[str]:
        torch = self.torch
        orig_pad_side = getattr(self.tok, "padding_side", "right")
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        prompts = []
        for u in users:
            messages = [{"role": "system", "content": system}, {"role": "user", "content": u}]
            if hasattr(self.tok, "apply_chat_template"):
                prompts.append(
                    self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                )
            else:
                prompts.append(f"{system}\n\n{u}\n\nJSON:")
        outputs: list[str] = []
        try:
            with torch.no_grad():
                for i in range(0, len(prompts), batch_size):
                    chunk = prompts[i : i + batch_size]
                    enc = self.tok(
                        chunk,
                        padding=True,
                        truncation=True,
                        max_length=1280,
                        return_tensors="pt",
                    ).to(self.device)
                    in_len = enc.input_ids.shape[1]
                    gen = self.model.generate(
                        **enc,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=self.tok.pad_token_id,
                    )
                    for b in range(len(chunk)):
                        txt = self.tok.decode(gen[b, in_len:], skip_special_tokens=True).strip()
                        outputs.append(txt)
        finally:
            self.tok.padding_side = orig_pad_side
        return outputs

    def score(self, original: str, candidate: str) -> float:
        if original.strip() == candidate.strip():
            return 1.0
        raw = self._run_chat(
            _JUDGE_SYS, f"ORIGINAL:\n{original}\n\nCANDIDATE:\n{candidate}"
        )
        return LLMJudge._parse(raw)

    def batch(self, originals: list[str], candidates: list[str]) -> list[float]:
        scores = [1.0] * len(originals)
        todo_idx = [i for i, (o, c) in enumerate(zip(originals, candidates)) if o.strip() != c.strip()]
        if not todo_idx:
            return scores
        users = [f"ORIGINAL:\n{originals[i]}\n\nCANDIDATE:\n{candidates[i]}" for i in todo_idx]
        raws = self._run_chat_batch(_JUDGE_SYS, users)
        for i, r in zip(todo_idx, raws):
            scores[i] = LLMJudge._parse(r)
        return scores

    def fluency(self, text: str) -> float:
        raw = self._run_chat(_FLUENCY_SYS, f"PASSAGE:\n{text}")
        return LLMJudge._parse(raw)

    def fluency_batch(self, texts: list[str]) -> list[float]:
        users = [f"PASSAGE:\n{t}" for t in texts]
        return [LLMJudge._parse(r) for r in self._run_chat_batch(_FLUENCY_SYS, users)]
