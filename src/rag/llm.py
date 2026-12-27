"""Configurable LLM provider interface.

Supported providers: none (default), openai (or any OpenAI-compatible endpoint),
anthropic, ollama. Credentials come from environment variables only. When no
provider is configured or a call fails, `complete()` returns None and the
assistant falls back to its deterministic grounded answer - the platform never
depends on an LLM to produce numbers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import requests

from src.utils.config import settings
from src.utils.logging import get_logger

log = get_logger("rag.llm")


@dataclass
class LLMClient:
    provider: str = ""
    model: str = ""
    timeout: int = 30

    def __post_init__(self):
        self.provider = (self.provider or settings.llm_provider or "none").lower()
        self.model = self.model or settings.llm_model

    @property
    def available(self) -> bool:
        if self.provider == "none":
            return False
        if self.provider in ("openai", "openai_compatible"):
            return bool(settings.openai_api_key)
        if self.provider == "anthropic":
            return bool(settings.anthropic_api_key)
        if self.provider == "ollama":
            return True
        return False

    def complete(self, system: str, user: str, max_tokens: int = 700) -> str | None:
        if not self.available:
            return None
        try:
            if self.provider in ("openai", "openai_compatible"):
                r = requests.post(
                    f"{settings.openai_base_url.rstrip('/')}/chat/completions",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}",
                             "Content-Type": "application/json"},
                    json={"model": self.model, "max_tokens": max_tokens, "temperature": 0.1,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}]},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"].strip()
            if self.provider == "anthropic":
                r = requests.post(
                    "https://api.anthropic.com/v1/messages",
                    headers={"x-api-key": settings.anthropic_api_key,
                             "anthropic-version": "2023-06-01", "Content-Type": "application/json"},
                    json={"model": self.model, "max_tokens": max_tokens,
                          "system": system,
                          "messages": [{"role": "user", "content": user}]},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                return "".join(b.get("text", "") for b in r.json().get("content", [])).strip()
            if self.provider == "ollama":
                r = requests.post(
                    f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                    json={"model": self.model, "stream": False,
                          "messages": [{"role": "system", "content": system},
                                       {"role": "user", "content": user}]},
                    timeout=self.timeout,
                )
                r.raise_for_status()
                return r.json().get("message", {}).get("content", "").strip()
        except Exception as exc:  # pragma: no cover - network dependent
            log.warning("LLM call failed (%s): %s", self.provider, exc)
        return None
