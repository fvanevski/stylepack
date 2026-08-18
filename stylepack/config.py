from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class ConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChunkingConfig(ConfigModel):
    min_words: int = 180
    target_words: int = 850
    max_words: int = 1400
    preserve_headings: bool = True
    max_chunks: str | int | None = None


class AnalysisConfig(ConfigModel):
    enabled: bool = True
    base_url: str = "http://127.0.0.1:8002/v1"
    api_key: str = "EMPTY"
    model: str = "chat-fast"
    temperature: float = 0.2
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    reasoning_effort: str | None = None
    max_tokens: int = 1400
    timeout_seconds: float = 180.0
    retries: int = 2
    disable_thinking: bool = True
    fail_on_error: bool = False
    max_analysis_chars: int = 18000
    max_analysis_chunks: str | int | None = None


class EmbeddingConfig(ConfigModel):
    enabled: bool = False
    base_url: str = "http://127.0.0.1:8005/v1"
    api_key: str = "EMPTY"
    model: str = ""
    dimensions: int | None = None
    timeout_seconds: float = 120.0
    batch_size: int = 16
    fail_on_error: bool = False


class TokenizerConfig(ConfigModel):
    mode: Literal["estimate", "vllm"] = "estimate"
    base_url: str = "http://127.0.0.1:8002"
    api_key: str = "EMPTY"
    model: str = "chat"
    timeout_seconds: float = 30.0


class RetrievalWeights(ConfigModel):
    semantic: float = 0.25
    scene_type: float = 0.20
    dialogue_density: float = 0.15
    pacing: float = 0.15
    pov: float = 0.10
    tone: float = 0.10
    diversity: float = 0.05

    def normalized(self) -> "RetrievalWeights":
        values = self.model_dump()
        total = sum(values.values())
        if total <= 0:
            raise ValueError("retrieval weights must sum to > 0")
        return RetrievalWeights(**{k: v / total for k, v in values.items()})


class PacketDepth(ConfigModel):
    style_contract_tokens: int
    exemplar_tokens: int
    continuity_tokens: int
    scene_tokens: int
    exemplar_count: int


class PacketConfig(ConfigModel):
    default_depth: str = "standard"
    compact: PacketDepth = PacketDepth(
        style_contract_tokens=800,
        exemplar_tokens=2000,
        continuity_tokens=1000,
        scene_tokens=500,
        exemplar_count=3,
    )
    standard: PacketDepth = PacketDepth(
        style_contract_tokens=1500,
        exemplar_tokens=6000,
        continuity_tokens=2000,
        scene_tokens=1000,
        exemplar_count=5,
    )
    deep: PacketDepth = PacketDepth(
        style_contract_tokens=2500,
        exemplar_tokens=15000,
        continuity_tokens=5000,
        scene_tokens=1500,
        exemplar_count=8,
    )

    def depth(self, name: str) -> PacketDepth:
        if name not in {"compact", "standard", "deep"}:
            raise ValueError(f"unknown packet depth: {name}")
        return getattr(self, name)


class StylePackConfig(BaseSettings):
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)
    embeddings: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
    retrieval: RetrievalWeights = Field(default_factory=RetrievalWeights)
    packets: PacketConfig = Field(default_factory=PacketConfig)
    include_extensions: list[str] = Field(default_factory=lambda: [".txt", ".md", ".markdown"])

    model_config = SettingsConfigDict(
        env_prefix="STYLEPACK_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="ignore",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment variables and .env file override config file values
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

    @classmethod
    def load_from_file(cls, path: Path | str | None = None) -> "StylePackConfig":
        """
        Load configuration, optionally from a specific file.
        If no file is provided, attempts to load from standard locations.
        Values are overridden by environment variables and .env file.
        """
        files_to_check = []
        if path:
            files_to_check.append(Path(path))
        else:
            files_to_check = [
                Path("stylepack.yaml"),
                Path("stylepack.yml"),
                Path("stylepack.json"),
                Path(".stylepack.yaml"),
                Path(".stylepack.json"),
            ]

        raw = {}
        for file_path in files_to_check:
            if file_path.is_file():
                content = file_path.read_text(encoding="utf-8")
                if file_path.suffix.lower() in {".yaml", ".yml"}:
                    raw = yaml.safe_load(content) or {}
                elif file_path.suffix.lower() == ".json":
                    raw = json.loads(content) or {}
                break

        # Map legacy environment variables if they exist
        legacy_mapping = {
            "STYLEPACK_ANALYSIS_BASE_URL": "STYLEPACK_ANALYSIS__BASE_URL",
            "STYLEPACK_ANALYSIS_API_KEY": "STYLEPACK_ANALYSIS__API_KEY",
            "STYLEPACK_ANALYSIS_MODEL": "STYLEPACK_ANALYSIS__MODEL",
            "STYLEPACK_EMBEDDING_BASE_URL": "STYLEPACK_EMBEDDINGS__BASE_URL",
            "STYLEPACK_EMBEDDING_API_KEY": "STYLEPACK_EMBEDDINGS__API_KEY",
            "STYLEPACK_EMBEDDING_MODEL": "STYLEPACK_EMBEDDINGS__MODEL",
            "STYLEPACK_TOKENIZER_BASE_URL": "STYLEPACK_TOKENIZER__BASE_URL",
            "STYLEPACK_TOKENIZER_API_KEY": "STYLEPACK_TOKENIZER__API_KEY",
            "STYLEPACK_TOKENIZER_MODEL": "STYLEPACK_TOKENIZER__MODEL",
        }
        for old_env, new_env in legacy_mapping.items():
            if old_env in os.environ and new_env not in os.environ:
                os.environ[new_env] = os.environ[old_env]

        return cls(**raw)

    def apply_env(self) -> "StylePackConfig":
        # Retained for backward compatibility
        return self


def load_config(path: Path | None = None) -> StylePackConfig:
    return StylePackConfig.load_from_file(path)


def dump_config(config: StylePackConfig) -> str:
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)
