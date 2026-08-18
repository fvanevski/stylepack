from stylepack.aggregate import aggregate_style
from stylepack.metrics import analyze_mechanics
from stylepack.models import ChunkAnalysis, Confidence, DescriptionStyle, DialogueStyle, Exemplar


def analysis(pov: str = "close third person", pacing: str = "escalating") -> ChunkAnalysis:
    return ChunkAnalysis(
        pov=pov,
        narrative_distance="close",
        scene_types=["dialogue", "confrontation"],
        tones=["restrained"],
        pacing=pacing,
        interiority="moderate and indirect",
        characterization="behavior and implication",
        exposition="embedded",
        humor="minimal",
        opening_pattern="concrete action",
        closing_pattern="unresolved beat",
        dialogue_style=DialogueStyle(
            density="high",
            attribution="minimal tags",
            action_beats="frequent",
            subtext="strong",
            utterance_length="short to medium",
        ),
        description_style=DescriptionStyle(
            density="selective",
            sensory_channels=["visual"],
            figurative_language="restrained",
            specificity="concrete",
        ),
        distinctive_features=["silence used as pressure"],
        avoidances=["explicit emotional labeling"],
        confidence=Confidence.high,
        uncertainty_notes=[],
    )


def exemplar(i: int) -> Exemplar:
    text = f'"Line {i}."\n\nShe waited quietly. The clock moved.'
    return Exemplar(
        chunk_id=f"c{i}",
        source_path=f"s{i}.txt",
        source_sha256="a" * 64,
        text_sha256=str(i) * 64,
        ordinal=i,
        char_start=0,
        char_end=len(text),
        token_count=20,
        token_count_method="test",
        text=text,
        mechanics=analyze_mechanics(text),
        analysis=analysis(),
    )


def test_aggregate_requires_repeated_avoidance_support():
    profile = aggregate_style("test", [exemplar(1), exemplar(2), exemplar(3)])
    assert profile.analyzed_chunk_count == 3
    assert any("Point of view" in claim.claim for claim in profile.claims)
    assert "explicit emotional labeling" in profile.generated_avoid
