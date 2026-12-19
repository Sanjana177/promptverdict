"""Ways to get an answer from a model."""

from __future__ import annotations

import asyncio
import hashlib
import os
import random
import re
from typing import Protocol

import httpx

from .config import ModelConfig


class ProviderError(RuntimeError):
    """The model could not be reached. This is never counted as a wrong answer."""


class Provider(Protocol):
    async def generate(self, prompt: str, user_input: str, sample: int) -> str: ...

    async def close(self) -> None: ...


class OpenAICompatibleProvider:
    """Works with Ollama, and with hosted APIs that use the same request format."""

    RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504}

    def __init__(
        self,
        config: ModelConfig,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = 4,
        backoff_seconds: float = 1.0,
    ) -> None:
        headers = {}
        if config.api_key_env:
            key = os.environ.get(config.api_key_env)
            if not key:
                raise ProviderError(f"environment variable {config.api_key_env} is not set")
            headers["Authorization"] = f"Bearer {key}"
        self.config = config
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/") + "/",
            headers=headers,
            timeout=config.timeout_seconds,
            transport=transport,
        )

    async def generate(self, prompt: str, user_input: str, sample: int) -> str:
        body = {
            "model": self.config.name,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": user_input},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        error = "unknown error"
        for attempt in range(self.max_attempts):
            if attempt:
                await asyncio.sleep(self.backoff_seconds * 2 ** (attempt - 1))
            try:
                response = await self.client.post("chat/completions", json=body)
            except httpx.TransportError as exc:
                error = f"{type(exc).__name__}: {exc}"
                continue
            if response.status_code in self.RETRY_STATUSES:
                error = f"HTTP {response.status_code}"
                continue
            if response.is_error:
                raise ProviderError(f"HTTP {response.status_code}: {response.text[:300]}")
            try:
                return response.json()["choices"][0]["message"]["content"] or ""
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise ProviderError("the API returned an unexpected response") from exc
        raise ProviderError(
            f"could not reach {self.config.base_url} after {self.max_attempts} attempts ({error})"
        )

    async def close(self) -> None:
        await self.client.aclose()


class MockProvider:
    """A fake model for trying the tool offline. It is NOT a language model.

    It returns the "- " line of the prompt that shares the most words with the
    question, and gives a useless answer a fixed share of the time. It ignores
    instructions, so results from it say nothing about real models.
    """

    NOISE = 0.05
    STOPWORDS = set(
        "a an and are at be by can do does for from how i if in is it long many me much my of "
        "on or the there to we what when which who will with you your".split()
    )

    def _words(self, text: str) -> set[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return {word.rstrip("s") for word in words if word not in self.STOPWORDS}

    async def generate(self, prompt: str, user_input: str, sample: int) -> str:
        seed = hashlib.sha256(f"{prompt}\0{user_input}\0{sample}".encode()).digest()
        if random.Random(seed).random() < self.NOISE:
            return "Sorry, I am not sure about that."
        question = self._words(user_input)
        facts = [line[2:] for line in prompt.splitlines() if line.startswith("- ")]
        best = max(facts, key=lambda fact: len(question & self._words(fact)), default="")
        if not question & self._words(best):
            return "Sorry, I am not sure about that."
        return best

    async def close(self) -> None:
        return None


def make_provider(config: ModelConfig) -> Provider:
    return MockProvider() if config.provider == "mock" else OpenAICompatibleProvider(config)
