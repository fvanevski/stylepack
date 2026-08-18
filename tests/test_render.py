from stylepack.aggregate import aggregate_style
from stylepack.metrics import analyze_mechanics
from stylepack.models import Exemplar, RankedExemplar, SceneSpec
from stylepack.render import render_packet


def test_render_packet_has_contract_and_antimimicry_rule():
    text = "She waited by the door. Nothing moved."
    exemplar = Exemplar(
        chunk_id="c1",
        source_path="sample.txt",
        source_sha256="a" * 64,
        text_sha256="b" * 64,
        ordinal=1,
        char_start=0,
        char_end=len(text),
        token_count=20,
        token_count_method="test",
        text=text,
        mechanics=analyze_mechanics(text),
        analysis=None,
    )
    profile = aggregate_style("test", [exemplar])
    scene = SceneSpec(scene_types=["dialogue"], narrative_objective="Reveal a contradiction")
    ranked = [RankedExemplar(chunk_id="c1", score=0.5, score_components={}, rationale=[])]
    packet = render_packet(
        profile=profile,
        scene=scene,
        continuity="Previous scene ended at midnight.",
        ranked=ranked,
        exemplars_by_id={"c1": exemplar},
        style_tokens=800,
        exemplar_tokens=1000,
        continuity_tokens=500,
        scene_tokens=500,
    )
    assert "<style-contract>" in packet
    assert "Do not quote, paraphrase closely" in packet
    assert "Reveal a contradiction" in packet
