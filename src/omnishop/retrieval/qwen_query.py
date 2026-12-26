"""Qwen3-Embedding-0.6B query encoder for the frozen 1024-d catalog vector index."""

from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
from threading import Lock

import numpy as np
import requests

INSTRUCTION = "Given a shopping query, retrieve product listings that match the requested product and requirements"
from omnishop.agent.execution import service_timeout
from omnishop.retrieval.catalog_vector_index import normalize_query
from omnishop.runtime.env import read_env_value


class EmbeddingUnavailable(OSError):
    """The embedding provider returned unusable data, not a bad shopper query."""


class EmbeddingQuotaExceeded(EmbeddingUnavailable):
    """The caller denied admission, rather than losing the embedding service."""


class QwenQueryEncoder:
    DEFAULT_REMOTE_BASE_URL = "https://api.siliconflow.cn/v1"
    DEFAULT_REMOTE_MODEL = "Qwen/Qwen3-Embedding-0.6B"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:12346",
        model: str = "omnishop-qwen06-catalog-v1",
        api_key: str | None = None,
        timeout: float = 180,
        cache_size: int = 0,
    ):
        clean_base = base_url.rstrip("/")
        if clean_base.endswith("/embeddings"):
            self.url = clean_base
        else:
            self.url = clean_base + "/v1/embeddings" if not clean_base.endswith("/v1") else clean_base + "/embeddings"
        self.model = model
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.timeout = timeout
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = Lock()

    @classmethod
    def from_env(cls, root: Path, *, timeout: float = 12.0, cache_size: int = 512) -> QwenQueryEncoder | None:
        """Load an OpenAI-compatible 1024-d Qwen3-Embedding-0.6B encoder from env/.env if configured."""
        env_file = Path(root) / ".env"
        disabled = os.environ.get("EMBEDDING_DISABLED") or read_env_value(env_file, "EMBEDDING_DISABLED")
        if str(disabled or "").strip().lower() in {"1", "true", "yes"}:
            return None

        explicit_url = os.environ.get("EMBEDDING_BASE_URL") or read_env_value(env_file, "EMBEDDING_BASE_URL")
        explicit_key = os.environ.get("EMBEDDING_API_KEY") or read_env_value(env_file, "EMBEDDING_API_KEY")
        explicit_model = os.environ.get("EMBEDDING_MODEL") or read_env_value(env_file, "EMBEDDING_MODEL")

        if explicit_url and not explicit_key:
            return cls(
                base_url=explicit_url,
                model=explicit_model or "omnishop-qwen06-catalog-v1",
                timeout=timeout,
                cache_size=cache_size,
            )

        api_key = explicit_key or os.environ.get("JUDGE_API_KEY") or read_env_value(env_file, "JUDGE_API_KEY")
        if not api_key or "your_" in api_key:
            return None
        return cls(
            base_url=explicit_url or cls.DEFAULT_REMOTE_BASE_URL,
            model=explicit_model or cls.DEFAULT_REMOTE_MODEL,
            api_key=api_key,
            timeout=timeout,
            cache_size=cache_size,
        )

    def encode(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        normalized_q = " ".join(query.split())
        if self.cache_size > 0:
            with self._lock:
                cached = self._cache.get(normalized_q)
                if cached is not None:
                    self._cache.move_to_end(normalized_q)
                    return cached.copy()

        req_kwargs: dict = {
            "json": {"model": self.model, "input": [f"Instruct: {INSTRUCTION}\nQuery: {query}"]},
            "timeout": service_timeout(self.timeout),
        }
        if self.api_key:
            req_kwargs["headers"] = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
        try:
            response = requests.post(self.url, **req_kwargs)
        except requests.Timeout:
            raise TimeoutError('Local embedding request timed out') from None
        except requests.ConnectionError:
            raise ConnectionError('Local embedding service unavailable') from None
        except requests.RequestException:
            raise EmbeddingUnavailable('Local embedding transport failed') from None
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            status = getattr(error.response, 'status_code', None)
            if status in {408, 429} or (type(status) is int and 500 <= status <= 599):
                raise EmbeddingUnavailable('Local embedding service could not serve the request') from None
            raise
        try:
            rows = response.json()['data']
            if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
                    or type(rows[0].get('index')) is not int or rows[0]['index'] != 0):
                raise ValueError('Unexpected embedding response row identity')
            vec = normalize_query(rows[0]['embedding'], 1024)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise EmbeddingUnavailable('Local embedding service returned an invalid query vector') from None

        if self.cache_size > 0:
            with self._lock:
                self._cache[normalized_q] = vec.copy()
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return vec
