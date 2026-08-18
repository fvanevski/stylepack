import json

import httpx

from stylepack.config import AnalysisConfig, EmbeddingConfig
from stylepack.embeddings import VLLMEmbedder
from stylepack.llm import VLLMAnalyzer


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeClient:
    requests = []
    response_payload = {}

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def post(self, url, headers=None, json=None):
        self.__class__.requests.append((url, headers, json))
        return FakeResponse(self.__class__.response_payload)


def valid_analysis_payload():
    return {
        "pov": "close third",
        "narrative_distance": "close",
        "scene_types": ["dialogue"],
        "tones": ["restrained"],
        "pacing": "escalating",
        "interiority": "moderate",
        "characterization": "behavioral",
        "exposition": "embedded",
        "humor": "minimal",
        "opening_pattern": "action",
        "closing_pattern": "unresolved beat",
        "dialogue_style": {
            "density": "high",
            "attribution": "minimal",
            "action_beats": "frequent",
            "subtext": "strong",
            "utterance_length": "short",
        },
        "description_style": {
            "density": "selective",
            "sensory_channels": ["visual"],
            "figurative_language": "restrained",
            "specificity": "concrete",
        },
        "distinctive_features": ["silence as pressure"],
        "avoidances": [],
        "confidence": "high",
        "uncertainty_notes": [],
    }


def test_vllm_analyzer_uses_json_schema_and_disables_thinking(monkeypatch):
    FakeClient.requests = []
    FakeClient.response_payload = {
        "choices": [{"message": {"content": json.dumps(valid_analysis_payload())}}]
    }
    monkeypatch.setattr(httpx, "Client", FakeClient)
    result = VLLMAnalyzer(AnalysisConfig(retries=0)).analyze("A short excerpt.")
    assert result.pov == "close third"
    request = FakeClient.requests[0][2]
    assert request["response_format"]["type"] == "json_schema"
    assert request["chat_template_kwargs"]["enable_thinking"] is False


def test_embedder_preserves_server_index_order(monkeypatch):
    FakeClient.requests = []
    FakeClient.response_payload = {
        "data": [
            {"index": 1, "embedding": [0.0, 1.0]},
            {"index": 0, "embedding": [1.0, 0.0]},
        ]
    }
    monkeypatch.setattr(httpx, "Client", FakeClient)
    embedder = VLLMEmbedder(EmbeddingConfig(enabled=True, model="embed"))
    result = embedder.embed_many(["a", "b"])
    assert result == [[1.0, 0.0], [0.0, 1.0]]
