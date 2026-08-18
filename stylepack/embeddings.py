from __future__ import annotations

import math
from collections.abc import Iterable

import httpx

from .config import EmbeddingConfig


class VLLMEmbedder:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        if not config.model:
            raise ValueError("embeddings.enabled=true requires embeddings.model")

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict = {"model": self.config.model, "input": texts, "encoding_format": "float"}
        if self.config.dimensions is not None:
            payload["dimensions"] = self.config.dimensions
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        url = self.config.base_url.rstrip("/") + "/embeddings"
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        return [[float(v) for v in item["embedding"]] for item in ordered]

    def embed_batches(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = []
        size = max(1, self.config.batch_size)
        for start in range(0, len(texts), size):
            result.extend(self.embed_many(texts[start : start + size]))
        return result


def cosine_similarity(a: Iterable[float], b: Iterable[float]) -> float:
    av = list(a)
    bv = list(b)
    if len(av) != len(bv) or not av:
        return 0.0
    dot = sum(x * y for x, y in zip(av, bv, strict=True))
    na = math.sqrt(sum(x * x for x in av))
    nb = math.sqrt(sum(y * y for y in bv))
    if na == 0 or nb == 0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))
