"""Thin wrapper around an OpenAI-compatible chat endpoint.

Works with any OpenAI-compatible server (OpenAI, vLLM, Ollama ``/v1``, LM Studio)
and, in particular, with Volcengine Ark / Doubao, which is what the experiments
in this repository use.  Configuration is read from environment variables so no
credential is ever stored in code:

    ARK_API_KEY / OPENAI_API_KEY / LLM_API_KEY   -- API key
    LLM_BASE_URL / OPENAI_BASE_URL               -- endpoint base url
    LLM_MODEL                                    -- model id / endpoint id

The client caches responses on disk keyed by (model, messages, params) so that a
paraphrase experiment is reproducible and cheap to re-run.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


def _getenv(*names: str, default: str | None = None) -> str | None:
    for n in names:
        v = os.environ.get(n)
        if v:
            return v
    return default


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        cache_dir: str | None = None,
        service_tier: str = "fast",
        disable_thinking: bool = True,
        temperature: float = 0.3,
        max_retries: int = 4,
    ) -> None:
        self.model = model or _getenv("LLM_MODEL", default="doubao-seed-2-0-mini-260428")
        self.base_url = base_url or _getenv(
            "LLM_BASE_URL", "OPENAI_BASE_URL",
            default="https://ark.cn-beijing.volces.com/api/v3",
        )
        self.api_key = api_key or _getenv(
            "ARK_API_KEY", "OPENAI_API_KEY", "LLM_API_KEY", default="sk-none"
        )
        self.service_tier = service_tier
        self.disable_thinking = disable_thinking
        self.temperature = temperature
        self.max_retries = max_retries
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None

    # ------------------------------------------------------------------ lazy
    def _ensure_client(self):
        if self._client is None:
            try:
                from volcenginesdkarkruntime import Ark

                self._client = ("ark", Ark(api_key=self.api_key, base_url=self.base_url))
            except Exception:
                from openai import OpenAI

                self._client = ("openai", OpenAI(api_key=self.api_key, base_url=self.base_url))
        return self._client

    # ----------------------------------------------------------------- cache
    def _cache_key(self, messages: list[dict], temperature: float) -> str:
        blob = json.dumps(
            {"m": self.model, "msg": messages, "t": temperature}, sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------- chat
    def chat(self, messages: list[dict], temperature: float | None = None) -> str:
        temperature = self.temperature if temperature is None else temperature
        if self.cache_dir:
            key = self._cache_key(messages, temperature)
            fp = self.cache_dir / f"{key}.json"
            if fp.exists():
                return json.loads(fp.read_text(encoding="utf-8"))["content"]
        kind, client = self._ensure_client()
        kwargs = dict(model=self.model, messages=messages, temperature=temperature)
        if kind == "ark":
            kwargs["service_tier"] = self.service_tier
            if self.disable_thinking:
                kwargs["thinking"] = {"type": "disabled"}
        elif self.disable_thinking and "volces.com" in (self.base_url or ""):
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = client.chat.completions.create(**kwargs)
                content = (resp.choices[0].message.content or "").strip()
                if self.cache_dir:
                    fp.write_text(
                        json.dumps({"content": content}, ensure_ascii=False),
                        encoding="utf-8",
                    )
                return content
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"LLM call failed after {self.max_retries} retries: {last_err}")
