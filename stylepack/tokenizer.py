from __future__ import annotations

import httpx

from .config import TokenizerConfig
from .text import words


class TokenCounter:
    def __init__(self, config: TokenizerConfig):
        self.config = config

    def count(self, text: str) -> tuple[int, str]:
        if self.config.mode == "vllm":
            try:
                return self._vllm_count(text), "vllm:/tokenize"
            except Exception:
                # Counting must never make compilation impossible; record the fallback method.
                pass
        return max(1, round(len(words(text)) * 1.35)), "estimate:1.35_tokens_per_word"

    def _vllm_count(self, text: str) -> int:
        url = self.config.base_url.rstrip("/") + "/tokenize"
        headers = {"Authorization": f"Bearer {self.config.api_key}"}
        payload = {"model": self.config.model, "prompt": text}
        with httpx.Client(timeout=self.config.timeout_seconds) as client:
            response = client.post(url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
        if "count" in data:
            return int(data["count"])
        if "tokens" in data:
            return len(data["tokens"])
        if "token_ids" in data:
            return len(data["token_ids"])
        raise ValueError(f"unrecognized /tokenize response keys: {sorted(data)}")
