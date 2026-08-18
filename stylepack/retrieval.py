from __future__ import annotations

import re
from collections import Counter

from .config import RetrievalWeights
from .embeddings import cosine_similarity
from .models import Exemplar, RankedExemplar, SceneSpec
from .text import words


def _norm(value: str | None) -> str:
    return re.sub(r"\s+", " ", (value or "").strip().lower())


def _token_set(text: str) -> set[str]:
    return {w.lower() for w in words(text) if len(w) >= 3}


def lexical_similarity(query: str, text: str) -> float:
    a = _token_set(query)
    b = _token_set(text)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def scene_query(scene: SceneSpec) -> str:
    parts = [
        scene.title or "",
        scene.pov or "",
        " ".join(scene.scene_types),
        " ".join(scene.tones),
        scene.pacing or "",
        scene.interiority or "",
        scene.setting or "",
        " ".join(scene.characters),
        scene.narrative_objective or "",
        " ".join(scene.required_beats),
        " ".join(scene.constraints),
        scene.additional_context or "",
    ]
    return "\n".join(p for p in parts if p)


def _overlap(needles: list[str], haystack: list[str]) -> float:
    if not needles:
        return 0.5
    n = {_norm(v) for v in needles if v}
    h = {_norm(v) for v in haystack if v}
    return len(n & h) / max(len(n), 1)


def _fuzzy_equal(a: str | None, b: str | None) -> float:
    if not a:
        return 0.5
    aa = _norm(a)
    bb = _norm(b)
    if not bb:
        return 0.0
    if aa == bb:
        return 1.0
    if aa in bb or bb in aa:
        return 0.75
    return lexical_similarity(aa, bb)


def rank_exemplars(
    exemplars: list[Exemplar],
    scene: SceneSpec,
    *,
    weights: RetrievalWeights,
    embeddings: dict[str, list[float]] | None = None,
    query_embedding: list[float] | None = None,
    count: int = 5,
) -> list[RankedExemplar]:
    weights = weights.normalized()
    query = scene_query(scene)
    candidates: list[tuple[Exemplar, dict[str, float], float]] = []

    for exemplar in exemplars:
        analysis = exemplar.analysis
        if embeddings and query_embedding and exemplar.chunk_id in embeddings:
            semantic = (cosine_similarity(query_embedding, embeddings[exemplar.chunk_id]) + 1.0) / 2.0
        else:
            semantic = lexical_similarity(query, exemplar.text)
        scene_type = _overlap(scene.scene_types, analysis.scene_types if analysis else [])
        tone = _overlap(scene.tones, analysis.tones if analysis else [])
        pacing = _fuzzy_equal(scene.pacing, analysis.pacing if analysis else None)
        pov = _fuzzy_equal(scene.pov, analysis.pov if analysis else None)
        if scene.dialogue_density is None:
            dialogue = 0.5
        else:
            dialogue = 1.0 - min(
                1.0, abs(scene.dialogue_density - exemplar.mechanics.dialogue_word_ratio)
            )
        components = {
            "semantic": semantic,
            "scene_type": scene_type,
            "dialogue_density": dialogue,
            "pacing": pacing,
            "pov": pov,
            "tone": tone,
            "diversity": 0.0,
        }
        base = sum(components[k] * getattr(weights, k) for k in components)
        candidates.append((exemplar, components, base))

    selected: list[RankedExemplar] = []
    used_sources: Counter[str] = Counter()
    used_types: Counter[str] = Counter()
    remaining = candidates[:]
    while remaining and len(selected) < count:
        rescored: list[tuple[float, Exemplar, dict[str, float]]] = []
        for exemplar, components, base in remaining:
            analysis_types = exemplar.analysis.scene_types if exemplar.analysis else []
            source_bonus = 1.0 if used_sources[exemplar.source_path] == 0 else 0.0
            type_bonus = 1.0 if any(used_types[_norm(t)] == 0 for t in analysis_types) else 0.0
            diversity = 0.65 * source_bonus + 0.35 * type_bonus
            current = dict(components)
            current["diversity"] = diversity
            score = base + diversity * weights.diversity
            rescored.append((score, exemplar, current))
        score, exemplar, components = max(rescored, key=lambda item: (item[0], item[1].chunk_id))
        rationale = [
            f"semantic={components['semantic']:.3f}",
            f"scene_type={components['scene_type']:.3f}",
            f"dialogue={components['dialogue_density']:.3f}",
            f"pacing={components['pacing']:.3f}",
            f"pov={components['pov']:.3f}",
            f"tone={components['tone']:.3f}",
            f"diversity={components['diversity']:.3f}",
        ]
        selected.append(
            RankedExemplar(
                chunk_id=exemplar.chunk_id,
                score=round(score, 6),
                score_components={k: round(v, 6) for k, v in components.items()},
                rationale=rationale,
            )
        )
        used_sources[exemplar.source_path] += 1
        if exemplar.analysis:
            for t in exemplar.analysis.scene_types:
                used_types[_norm(t)] += 1
        remaining = [item for item in remaining if item[0].chunk_id != exemplar.chunk_id]
    return selected
