from stylepack.config import RetrievalWeights
from stylepack.metrics import analyze_mechanics
from stylepack.models import ChunkAnalysis, Confidence, DescriptionStyle, DialogueStyle, Exemplar, SceneSpec
from stylepack.retrieval import rank_exemplars


def make_analysis(scene_type: str, tone: str, pacing: str) -> ChunkAnalysis:
    return ChunkAnalysis(
        pov="close third",
        narrative_distance="close",
        scene_types=[scene_type],
        tones=[tone],
        pacing=pacing,
        interiority="medium",
        characterization="behavioral",
        exposition="embedded",
        humor="minimal",
        opening_pattern="action",
        closing_pattern="beat",
        dialogue_style=DialogueStyle(
            density="high",
            attribution="minimal",
            action_beats="frequent",
            subtext="high",
            utterance_length="short",
        ),
        description_style=DescriptionStyle(
            density="low",
            sensory_channels=["visual"],
            figurative_language="low",
            specificity="concrete",
        ),
        distinctive_features=[],
        avoidances=[],
        confidence=Confidence.high,
        uncertainty_notes=[],
    )


def make_exemplar(cid: str, source: str, text: str, scene_type: str, tone: str, pacing: str) -> Exemplar:
    return Exemplar(
        chunk_id=cid,
        source_path=source,
        source_sha256="a" * 64,
        text_sha256="b" * 64,
        ordinal=1,
        char_start=0,
        char_end=len(text),
        token_count=100,
        token_count_method="test",
        text=text,
        mechanics=analyze_mechanics(text),
        analysis=make_analysis(scene_type, tone, pacing),
    )


def test_metadata_outweighs_incidental_semantics():
    exemplars = [
        make_exemplar("good", "a.txt", '"No." She waited. "Tell me again."', "confrontation", "restrained", "escalating"),
        make_exemplar("kitchen", "b.txt", "The kitchen had a table and a stove and bright kitchen tiles.", "description", "calm", "slow"),
    ]
    scene = SceneSpec(
        setting="kitchen",
        scene_types=["confrontation"],
        tones=["restrained"],
        pacing="escalating",
        pov="close third",
        dialogue_density=0.6,
    )
    ranked = rank_exemplars(exemplars, scene, weights=RetrievalWeights(), count=2)
    assert ranked[0].chunk_id == "good"
