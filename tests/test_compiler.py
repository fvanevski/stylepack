from pathlib import Path

from stylepack.compiler import compile_corpus
from stylepack.config import StylePackConfig
from stylepack.io import read_json, read_jsonl


def test_compiler_creates_provenance_backed_profile(tmp_path: Path):
    source = tmp_path / "source.md"
    source.write_text("# Scene\n\n" + ("She waited by the window. " * 80), encoding="utf-8")
    out = tmp_path / "profile"
    config = StylePackConfig()
    config.analysis.enabled = False
    config.embeddings.enabled = False
    manifest = compile_corpus(source_paths=[source], output_dir=out, name="test", config=config)
    assert manifest.sources[0].sha256
    exemplars = list(read_jsonl(out / "exemplars.jsonl"))
    assert exemplars
    assert exemplars[0]["source_sha256"] == manifest.sources[0].sha256
    profile = read_json(out / "style-profile.json")
    assert profile["mechanics_summary"]["words"] > 0
    assert (out / "manifest.json").exists()
