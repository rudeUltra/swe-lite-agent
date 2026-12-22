"""Text -> vector. One protocol, a LiteLLM implementation, and a deterministic fake for tests."""

import hashlib
import math
import re
import time
from typing import Protocol

import litellm
from litellm.types.utils import EmbeddingResponse

from agent.llm import RETRYABLE_ERRORS, LLMUnavailable, retry_delay_s

MAX_INPUT_CHARS = 8_000  # embedding models take ~2k tokens; the start of an issue matters most


class Embedder(Protocol):
    model: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class LiteLLMEmbedder:
    def __init__(self, model: str, dim: int, api_key: str, *, retries: int = 5) -> None:
        self.model = model
        self.dim = dim
        self._api_key = api_key
        self._retries = retries
        self.cost_usd = 0.0

    def embed(self, texts: list[str]) -> list[list[float]]:
        inputs = [t[:MAX_INPUT_CHARS] for t in texts]
        attempt = 0
        while True:
            try:
                response = litellm.embedding(
                    model=self.model, input=inputs, dimensions=self.dim, api_key=self._api_key
                )
                assert isinstance(response, EmbeddingResponse)  # sync call, not a coroutine
                break
            except RETRYABLE_ERRORS as e:
                if attempt >= self._retries:
                    raise LLMUnavailable(f"{self.model} failed {attempt + 1} times: {e}") from e
                time.sleep(retry_delay_s(e, attempt))
                attempt += 1
        self.cost_usd += (getattr(response, "_hidden_params", {}) or {}).get("response_cost") or 0.0
        vectors = [list(item["embedding"]) for item in response.data]
        if any(len(v) != self.dim for v in vectors):
            raise ValueError(f"{self.model} returned vectors of the wrong size (want {self.dim})")
        return vectors


class HashingEmbedder:
    """Bag of words hashed into `dim` buckets, L2-normalised: texts sharing words are close.

    Deterministic and offline: tests use it instead of an embedding API.
    """

    def __init__(self, dim: int = 64) -> None:
        self.model = f"hashing-{dim}"
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int.from_bytes(hashlib.sha256(word.encode()).digest()[:4], "big") % self.dim
            vec[bucket] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]
