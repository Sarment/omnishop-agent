"""Local Qwen query encoder for the frozen catalog vector index."""

from __future__ import annotations

import requests
import numpy as np

INSTRUCTION = "Given a shopping query, retrieve product listings that match the requested product and requirements"
from omnishop.retrieval.catalog_vector_index import normalize_query
from omnishop.agent.execution import service_timeout


class EmbeddingUnavailable(OSError):
    """The embedding provider returned unusable data, not a bad shopper query."""


class EmbeddingQuotaExceeded(EmbeddingUnavailable):
    """The caller denied admission, rather than losing the embedding service."""


class QwenQueryEncoder:
    def __init__(self, *, base_url="http://127.0.0.1:12346", model="omnishop-qwen06-catalog-v1",
                 timeout=180):
        self.url = base_url.rstrip("/") + "/v1/embeddings"
        self.model = model
        self.timeout = timeout

    def encode(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")
        try:
            response = requests.post(
                self.url,
                json={"model": self.model, "input": [f"Instruct: {INSTRUCTION}\nQuery: {query}"]},
                timeout=service_timeout(self.timeout),
            )
        except requests.Timeout:
            raise TimeoutError('Local embedding request timed out') from None
        except requests.ConnectionError:
            raise ConnectionError('Local embedding service unavailable') from None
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
            return normalize_query(rows[0]['embedding'], 1024)
        except (KeyError, TypeError, ValueError, OverflowError):
            raise EmbeddingUnavailable('Local embedding service returned an invalid query vector') from None
