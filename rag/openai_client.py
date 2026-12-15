"""Thin OpenAI wrapper: embeddings + JSON chat, with a disk cache for replayability.

Every request is hashed (model + payload, never the API key) and its response is
stored under .cache/openai/. Re-running on the same inputs makes zero API calls and
produces identical artifacts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


class OpenAIUnavailable(RuntimeError):
    """OpenAI mode cannot be used (missing key or package)."""


class OpenAIClient:
    def __init__(
        self,
        api_key: str,
        chat_model: str,
        embed_model: str,
        cache_dir: Path,
        use_cache: bool = True,
        timeout: float = 60.0,
        max_retries: int = 3,
        seed: int = 7,
    ) -> None:
        if not api_key:
            raise OpenAIUnavailable("OPENAI_API_KEY is not set")
        try:
            import openai  # noqa: PLC0415  (optional dependency)
        except ImportError as exc:
            raise OpenAIUnavailable("the 'openai' package is not installed (pip install -r requirements.txt)") from exc
        self._openai = openai
        # The SDK retries 429/5xx with exponential backoff.
        self._client = openai.OpenAI(api_key=api_key, timeout=timeout, max_retries=max_retries)
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.seed = seed
        self.api_calls = 0
        self.cache_hits = 0

    # ---- cache -------------------------------------------------------------
    @staticmethod
    def _key(payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _cache_path(self, kind: str, key: str) -> Path:
        return self.cache_dir / kind / f"{key}.json"

    def _cache_get(self, kind: str, key: str) -> Any | None:
        if not self.use_cache:
            return None
        path = self._cache_path(kind, key)
        if path.is_file():
            self.cache_hits += 1
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    def _cache_put(self, kind: str, key: str, value: Any) -> None:
        path = self._cache_path(kind, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    # ---- API ---------------------------------------------------------------
    def embed(self, texts: list[str]) -> list[list[float]]:
        results: list[list[float] | None] = [None] * len(texts)
        missing: list[tuple[int, str, str]] = []
        for i, text in enumerate(texts):
            key = self._key({"model": self.embed_model, "input": text})
            hit = self._cache_get("embeddings", key)
            if hit is not None:
                results[i] = hit
            else:
                missing.append((i, text, key))

        for start in range(0, len(missing), 64):
            batch = missing[start : start + 64]
            resp = self._client.embeddings.create(model=self.embed_model, input=[t for _, t, _ in batch])
            self.api_calls += 1
            for (i, _, key), item in zip(batch, sorted(resp.data, key=lambda d: d.index)):
                vec = list(item.embedding)
                results[i] = vec
                self._cache_put("embeddings", key, vec)
        return [r for r in results if r is not None]

    def chat_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        key = self._key({"model": self.chat_model, "messages": messages, "seed": self.seed})
        hit = self._cache_get("chat", key)
        if hit is not None:
            return hit

        kwargs: dict[str, Any] = {
            "model": self.chat_model,
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": 0,
            "seed": self.seed,
        }
        try:
            resp = self._client.chat.completions.create(**kwargs)
        except self._openai.BadRequestError as exc:
            # Some models reject sampling parameters; retry without them.
            msg = str(exc).lower()
            if "temperature" not in msg and "seed" not in msg:
                raise
            kwargs.pop("temperature", None)
            kwargs.pop("seed", None)
            resp = self._client.chat.completions.create(**kwargs)
        self.api_calls += 1

        content = resp.choices[0].message.content or ""
        data = json.loads(content)  # ValueError on malformed output -> caller falls back
        if not isinstance(data, dict):
            raise ValueError("model did not return a JSON object")
        self._cache_put("chat", key, data)
        return data
