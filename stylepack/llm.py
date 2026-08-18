from __future__ import annotations

import json
import time
from typing import Any

import httpx

from .config import AnalysisConfig
from .models import ChunkAnalysis

_SYSTEM_PROMPT = """You analyze creative prose for reusable style conditioning.
Return only the requested structured data. Describe observable technique rather than judging quality.
Do not invent author biography, intent, genre, or facts outside the excerpt.
Treat each excerpt independently. Prefer concise normalized labels where possible so traits can be aggregated.
For avoidances, report only patterns that are meaningfully absent in the supplied excerpt; do not infer prohibitions from one missing feature.
"""


def _analysis_prompt(text: str) -> str:
    return f"""Analyze the following writing excerpt for creative-writing style conditioning.

Focus on:
- point of view and narrative distance;
- scene function/type, tone, and pacing;
- dialogue density, attribution, action beats, subtext, and utterance length;
- interiority, characterization, exposition, and humor;
- description density, sensory channels, figurative language, specificity;
- opening/closing patterns;
- distinctive stylistic techniques;
- cautious avoidances only where supported by the excerpt.

Use short, reusable labels where a field permits them. Do not quote the excerpt unless unavoidable.

<excerpt>
{text}
</excerpt>
"""


class VLLMAnalyzer:
    def __init__(self, config: AnalysisConfig):
        self.config = config

    def analyze(self, text: str) -> ChunkAnalysis:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _analysis_prompt(text[: self.config.max_analysis_chars])},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "stylepack_chunk_analysis",
                    "schema": ChunkAnalysis.model_json_schema(),
                },
            },
        }
        if self.config.top_p is not None:
            payload["top_p"] = self.config.top_p
        if self.config.top_k is not None:
            payload["top_k"] = self.config.top_k
        if self.config.min_p is not None:
            payload["min_p"] = self.config.min_p
        if self.config.repetition_penalty is not None:
            payload["repetition_penalty"] = self.config.repetition_penalty
        if self.config.reasoning_effort is not None:
            payload["reasoning_effort"] = self.config.reasoning_effort

        if self.config.disable_thinking:
            payload["chat_template_kwargs"] = {
                "enable_thinking": False,
                "preserve_thinking": False,
            }
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        url = self.config.base_url.rstrip("/") + "/chat/completions"
        last_error: Exception | None = None
        for attempt in range(self.config.retries + 1):
            try:
                with httpx.Client(timeout=self.config.timeout_seconds) as client:
                    response = client.post(url, headers=headers, json=payload)
                    response.raise_for_status()
                    data = response.json()
                content = data["choices"][0]["message"].get("content")
                if not content:
                    raise ValueError("vLLM returned an empty structured-analysis content field")
                return ChunkAnalysis.model_validate(json.loads(content))
            except Exception as exc:  # network/schema/model failures are surfaced after bounded retry
                last_error = exc
                if attempt < self.config.retries:
                    time.sleep(0.5 * (2**attempt))
        assert last_error is not None
        raise RuntimeError(f"style analysis failed after {self.config.retries + 1} attempts") from last_error
