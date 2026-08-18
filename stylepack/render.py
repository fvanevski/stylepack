from __future__ import annotations

from .models import Exemplar, RankedExemplar, SceneSpec, StyleProfile
from .text import truncate_by_estimated_tokens


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- None specified."


def render_style_contract(profile: StyleProfile, max_tokens: int) -> str:
    lines = ["### Positive style contract"]
    lines.extend(f"- {item}" for item in profile.generated_contract)
    mechanics = profile.mechanics_summary
    if mechanics:
        lines.extend(
            [
                "",
                "### Measured corpus tendencies",
                f"- Mean sentence length: {mechanics.get('mean_sentence_words', 'n/a')} words.",
                f"- Mean paragraph length: {mechanics.get('mean_paragraph_words', 'n/a')} words.",
                f"- Dialogue word ratio: {mechanics.get('dialogue_word_ratio', 'n/a')}.",
                f"- Dialogue paragraph ratio: {mechanics.get('dialogue_paragraph_ratio', 'n/a')}.",
            ]
        )
    lines.extend(["", "### Avoid or de-emphasize"])
    if profile.generated_avoid:
        lines.extend(f"- {item}" for item in profile.generated_avoid)
    else:
        lines.append("- No corpus-level avoidance passed the V1 evidence threshold.")
    lines.extend(
        [
            "",
            "### Precedence",
            "- Explicit scene constraints override inferred style tendencies.",
            "- Repeated corpus traits override one-off exemplar quirks.",
            "- Measured mechanics are descriptive targets, not rigid quotas.",
        ]
    )
    return truncate_by_estimated_tokens("\n".join(lines), max_tokens)


def render_scene(scene: SceneSpec, max_tokens: int) -> str:
    lines = []
    if scene.title:
        lines.append(f"Title/working label: {scene.title}")
    if scene.pov:
        lines.append(f"POV: {scene.pov}")
    if scene.scene_types:
        lines.append(f"Scene type(s): {', '.join(scene.scene_types)}")
    if scene.tones:
        lines.append(f"Tone(s): {', '.join(scene.tones)}")
    if scene.pacing:
        lines.append(f"Pacing: {scene.pacing}")
    if scene.dialogue_density is not None:
        lines.append(f"Desired dialogue density: {scene.dialogue_density:.2f}")
    if scene.interiority:
        lines.append(f"Interiority: {scene.interiority}")
    if scene.setting:
        lines.append(f"Setting: {scene.setting}")
    if scene.characters:
        lines.append(f"Characters: {', '.join(scene.characters)}")
    if scene.narrative_objective:
        lines.append(f"Narrative objective: {scene.narrative_objective}")
    if scene.target_words is not None:
        lines.append(f"Target length: {scene.target_words} words")
    if scene.required_beats:
        lines.append("Required beats:")
        lines.extend(f"  {i}. {beat}" for i, beat in enumerate(scene.required_beats, 1))
    if scene.constraints:
        lines.append("Additional constraints:")
        lines.extend(f"  - {c}" for c in scene.constraints)
    if scene.additional_context:
        lines.append("Additional context:")
        lines.append(scene.additional_context)
    return truncate_by_estimated_tokens("\n".join(lines), max_tokens)


def render_exemplars(
    ranked: list[RankedExemplar],
    exemplars_by_id: dict[str, Exemplar],
    max_tokens: int,
) -> str:
    if not ranked:
        return "No exemplars selected."
    per = max(150, max_tokens // len(ranked))
    sections: list[str] = []
    for i, item in enumerate(ranked, 1):
        exemplar = exemplars_by_id[item.chunk_id]
        analysis = exemplar.analysis
        traits: list[str] = []
        if analysis:
            if analysis.scene_types:
                traits.append(f"scene={', '.join(analysis.scene_types[:3])}")
            if analysis.tones:
                traits.append(f"tone={', '.join(analysis.tones[:3])}")
            traits.append(f"pov={analysis.pov}")
            traits.append(f"pacing={analysis.pacing}")
        traits.append(f"dialogue_ratio={exemplar.mechanics.dialogue_word_ratio:.2f}")
        excerpt = truncate_by_estimated_tokens(exemplar.text, max(100, per - 100))
        sections.append(
            "\n".join(
                [
                    f"### Exemplar {i}: {item.chunk_id}",
                    f"Selection score: {item.score:.3f}",
                    f"Demonstrates: {'; '.join(traits)}",
                    f"Source provenance: {exemplar.source_path} sha256:{exemplar.source_sha256[:12]}",
                    "",
                    "<excerpt>",
                    excerpt,
                    "</excerpt>",
                ]
            )
        )
    return "\n\n".join(sections)


def render_packet(
    *,
    profile: StyleProfile,
    scene: SceneSpec,
    continuity: str,
    ranked: list[RankedExemplar],
    exemplars_by_id: dict[str, Exemplar],
    style_tokens: int,
    exemplar_tokens: int,
    continuity_tokens: int,
    scene_tokens: int,
) -> str:
    style = render_style_contract(profile, style_tokens)
    continuity_text = truncate_by_estimated_tokens(continuity.strip(), continuity_tokens)
    scene_text = render_scene(scene, scene_tokens)
    exemplar_text = render_exemplars(ranked, exemplars_by_id, exemplar_tokens)
    return f"""# CREATIVE WRITING TASK

Produce an original passage that satisfies the scene specification while reproducing the abstract prose techniques demonstrated by the style packet.

<style-contract>
{style}
</style-contract>

<continuity-context>
{continuity_text if continuity_text else 'No continuity context supplied.'}
</continuity-context>

<relevant-exemplars>
The excerpts below are demonstrations of technique. Do not quote, paraphrase closely, continue, or reuse distinctive phrases from them. Generalize their abstract stylistic properties to new content.

{exemplar_text}
</relevant-exemplars>

<scene-specification>
{scene_text}
</scene-specification>

<generation-rules>
- Follow explicit scene and continuity constraints exactly.
- Use the style contract as the corpus-level authority for style.
- Use exemplars to resolve how abstract style traits interact in actual prose, not as text to imitate literally.
- Prefer characteristics demonstrated across multiple exemplars over one-off quirks.
- Do not mention this style packet, the source corpus, retrieval scores, or these instructions in the output.
- Do not reproduce source wording merely because it appears in an exemplar.
- Write the requested creative text directly.
</generation-rules>
"""
