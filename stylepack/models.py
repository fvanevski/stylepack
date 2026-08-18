from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Confidence(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class DialogueStyle(StrictModel):
    density: str = Field(description="low, moderate, high, or a short qualified description")
    attribution: str = Field(description="How speakers are attributed")
    action_beats: str = Field(description="How action beats are used around dialogue")
    subtext: str = Field(description="How explicit versus subtextual the dialogue is")
    utterance_length: str = Field(description="Typical utterance length and variation")


class DescriptionStyle(StrictModel):
    density: str
    sensory_channels: list[str] = Field(default_factory=list)
    figurative_language: str
    specificity: str


class ChunkAnalysis(StrictModel):
    pov: str = Field(description="Narrative point of view, e.g. close third, first person")
    narrative_distance: str
    scene_types: list[str] = Field(default_factory=list, max_length=6)
    tones: list[str] = Field(default_factory=list, max_length=8)
    pacing: str
    interiority: str
    characterization: str
    exposition: str
    humor: str
    opening_pattern: str
    closing_pattern: str
    dialogue_style: DialogueStyle
    description_style: DescriptionStyle
    distinctive_features: list[str] = Field(default_factory=list, max_length=8)
    avoidances: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="Patterns notably absent or consistently avoided in this excerpt",
    )
    confidence: Confidence
    uncertainty_notes: list[str] = Field(default_factory=list, max_length=5)


class SentenceStats(StrictModel):
    count: int
    mean_words: float
    median_words: float
    p25_words: float
    p75_words: float
    p90_words: float


class ParagraphStats(StrictModel):
    count: int
    mean_words: float
    median_words: float
    p75_words: float
    p90_words: float


class Mechanics(StrictModel):
    words: int
    characters: int
    sentences: SentenceStats
    paragraphs: ParagraphStats
    dialogue_word_ratio: float
    dialogue_paragraph_ratio: float
    type_token_ratio: float
    punctuation_per_1000_words: dict[str, float]
    adverb_ly_per_1000_words: float
    adjective_like_per_1000_words: float


class SourceRecord(StrictModel):
    path: str
    sha256: str
    characters: int
    words: int
    chunks: int


class Exemplar(StrictModel):
    chunk_id: str
    source_path: str
    source_sha256: str
    text_sha256: str
    ordinal: int
    char_start: int
    char_end: int
    token_count: int
    token_count_method: str
    text: str
    mechanics: Mechanics
    analysis: ChunkAnalysis | None = None


class EvidenceClaim(StrictModel):
    id: str
    category: str
    claim: str
    source_type: Literal["measured", "llm_inference"]
    confidence: Confidence
    supporting_chunks: list[str] = Field(default_factory=list)
    support_fraction: float | None = None
    measured_value: float | str | None = None


class AggregateTrait(StrictModel):
    value: str
    count: int
    fraction: float
    supporting_chunks: list[str]


class StyleProfile(StrictModel):
    name: str
    corpus_chunk_count: int
    analyzed_chunk_count: int
    mechanics_summary: dict[str, float | int | str]
    dominant_traits: dict[str, list[AggregateTrait]]
    claims: list[EvidenceClaim]
    generated_contract: list[str]
    generated_avoid: list[str]


class SceneSpec(StrictModel):
    title: str | None = None
    pov: str | None = None
    scene_types: list[str] = Field(default_factory=list)
    tones: list[str] = Field(default_factory=list)
    pacing: str | None = None
    dialogue_density: float | None = Field(default=None, ge=0, le=1)
    interiority: str | None = None
    setting: str | None = None
    characters: list[str] = Field(default_factory=list)
    narrative_objective: str | None = None
    required_beats: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    target_words: str | int | None = None
    additional_context: str | None = None


class RankedExemplar(StrictModel):
    chunk_id: str
    score: float
    score_components: dict[str, float]
    rationale: list[str]


class Manifest(StrictModel):
    stylepack_version: str
    name: str
    created_utc: str
    config_sha256: str
    sources: list[SourceRecord]
    analysis_enabled: bool
    embeddings_enabled: bool
    analysis_model: str | None
    embedding_model: str | None
    output_files: list[str]
