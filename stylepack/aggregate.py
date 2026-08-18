from __future__ import annotations

import re
from collections import defaultdict

from .metrics import corpus_mechanics
from .models import AggregateTrait, Confidence, EvidenceClaim, Exemplar, StyleProfile


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _display(value: str) -> str:
    return value.strip().rstrip(".")


def _confidence(fraction: float, count: int) -> Confidence:
    if count >= 4 and fraction >= 0.60:
        return Confidence.high
    if count >= 2 and fraction >= 0.35:
        return Confidence.medium
    return Confidence.low


def _aggregate_field(exemplars: list[Exemplar], getter) -> list[AggregateTrait]:
    values: dict[str, list[str]] = defaultdict(list)
    display: dict[str, str] = {}
    analyzed = [e for e in exemplars if e.analysis is not None]
    for exemplar in analyzed:
        raw = getter(exemplar.analysis)
        items = raw if isinstance(raw, list) else [raw]
        seen_in_chunk: set[str] = set()
        for item in items:
            if not item:
                continue
            key = _norm(str(item))
            if key in seen_in_chunk:
                continue
            seen_in_chunk.add(key)
            display.setdefault(key, _display(str(item)))
            values[key].append(exemplar.chunk_id)
    result = [
        AggregateTrait(
            value=display[key],
            count=len(ids),
            fraction=round(len(ids) / max(len(analyzed), 1), 4),
            supporting_chunks=ids,
        )
        for key, ids in values.items()
    ]
    return sorted(result, key=lambda t: (-t.count, t.value))


def _qualitative_claims(
    traits: dict[str, list[AggregateTrait]], analyzed_count: int
) -> list[EvidenceClaim]:
    claims: list[EvidenceClaim] = []
    n = 1
    category_phrases = {
        "pov": "Point of view tends toward",
        "narrative_distance": "Narrative distance tends toward",
        "pacing": "Pacing tends toward",
        "interiority": "Interiority tends toward",
        "characterization": "Characterization tends toward",
        "exposition": "Exposition tends toward",
        "humor": "Humor tends toward",
        "dialogue_attribution": "Dialogue attribution tends toward",
        "dialogue_action_beats": "Dialogue action-beat usage tends toward",
        "dialogue_subtext": "Dialogue subtext tends toward",
        "description_density": "Description density tends toward",
        "figurative_language": "Figurative-language usage tends toward",
        "specificity": "Descriptive specificity tends toward",
        "scene_types": "Recurring scene type",
        "tones": "Recurring tone",
        "distinctive_features": "Recurring distinctive feature",
    }
    for category, entries in traits.items():
        if not entries:
            continue
        cap = 4 if category in {"scene_types", "tones", "distinctive_features"} else 2
        for trait in entries[:cap]:
            if trait.count < 2 and analyzed_count >= 3:
                continue
            prefix = category_phrases.get(category, category.replace("_", " ").title())
            claims.append(
                EvidenceClaim(
                    id=f"STYLE-{n:04d}",
                    category=category,
                    claim=f"{prefix}: {trait.value}",
                    source_type="llm_inference",
                    confidence=_confidence(trait.fraction, trait.count),
                    supporting_chunks=trait.supporting_chunks,
                    support_fraction=trait.fraction,
                )
            )
            n += 1
    return claims


def _measured_claims(exemplars: list[Exemplar], start: int) -> list[EvidenceClaim]:
    summary = corpus_mechanics([e.mechanics for e in exemplars])
    mapping = [
        ("syntax", "Mean sentence length", "mean_sentence_words", " words"),
        ("structure", "Mean paragraph length", "mean_paragraph_words", " words"),
        ("dialogue", "Dialogue word ratio", "dialogue_word_ratio", ""),
        ("dialogue", "Dialogue paragraph ratio", "dialogue_paragraph_ratio", ""),
        ("lexical", "Adverb-like -ly terms per 1,000 words", "adverb_ly_per_1000_words", ""),
    ]
    all_ids = [e.chunk_id for e in exemplars]
    result: list[EvidenceClaim] = []
    for offset, (category, label, key, suffix) in enumerate(mapping):
        if key not in summary:
            continue
        value = summary[key]
        result.append(
            EvidenceClaim(
                id=f"STYLE-{start + offset:04d}",
                category=category,
                claim=f"{label}: {value}{suffix}",
                source_type="measured",
                confidence=Confidence.high,
                supporting_chunks=all_ids,
                support_fraction=1.0,
                measured_value=value,
            )
        )
    return result


def aggregate_style(name: str, exemplars: list[Exemplar]) -> StyleProfile:
    analyzed = [e for e in exemplars if e.analysis]
    traits = {
        "pov": _aggregate_field(exemplars, lambda a: a.pov),
        "narrative_distance": _aggregate_field(exemplars, lambda a: a.narrative_distance),
        "scene_types": _aggregate_field(exemplars, lambda a: a.scene_types),
        "tones": _aggregate_field(exemplars, lambda a: a.tones),
        "pacing": _aggregate_field(exemplars, lambda a: a.pacing),
        "interiority": _aggregate_field(exemplars, lambda a: a.interiority),
        "characterization": _aggregate_field(exemplars, lambda a: a.characterization),
        "exposition": _aggregate_field(exemplars, lambda a: a.exposition),
        "humor": _aggregate_field(exemplars, lambda a: a.humor),
        "dialogue_attribution": _aggregate_field(exemplars, lambda a: a.dialogue_style.attribution),
        "dialogue_action_beats": _aggregate_field(exemplars, lambda a: a.dialogue_style.action_beats),
        "dialogue_subtext": _aggregate_field(exemplars, lambda a: a.dialogue_style.subtext),
        "description_density": _aggregate_field(exemplars, lambda a: a.description_style.density),
        "figurative_language": _aggregate_field(exemplars, lambda a: a.description_style.figurative_language),
        "specificity": _aggregate_field(exemplars, lambda a: a.description_style.specificity),
        "distinctive_features": _aggregate_field(exemplars, lambda a: a.distinctive_features),
        "avoidances": _aggregate_field(exemplars, lambda a: a.avoidances),
    }
    qualitative = _qualitative_claims(
        {k: v for k, v in traits.items() if k != "avoidances"}, len(analyzed)
    )
    measured = _measured_claims(exemplars, len(qualitative) + 1)

    contract: list[str] = []
    for key in (
        "pov",
        "narrative_distance",
        "pacing",
        "interiority",
        "dialogue_attribution",
        "dialogue_action_beats",
        "dialogue_subtext",
        "description_density",
        "figurative_language",
        "specificity",
    ):
        if traits[key]:
            contract.append(f"{key.replace('_', ' ').title()}: {traits[key][0].value}.")
    for trait in traits["distinctive_features"][:4]:
        if trait.count >= 2 or len(analyzed) <= 2:
            contract.append(f"Recurring technique: {trait.value}.")

    avoid: list[str] = []
    for trait in traits["avoidances"][:6]:
        # Avoidance claims require stronger evidence than positive traits.
        if trait.count >= 3 and trait.fraction >= 0.45:
            avoid.append(trait.value)

    return StyleProfile(
        name=name,
        corpus_chunk_count=len(exemplars),
        analyzed_chunk_count=len(analyzed),
        mechanics_summary=corpus_mechanics([e.mechanics for e in exemplars]),
        dominant_traits=traits,
        claims=qualitative + measured,
        generated_contract=contract,
        generated_avoid=avoid,
    )
