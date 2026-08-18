from __future__ import annotations

from pathlib import Path

import yaml

from .config import load_config
from .embeddings import VLLMEmbedder
from .io import read_json, read_jsonl
from .models import Exemplar, RankedExemplar, SceneSpec, StyleProfile
from .render import render_packet
from .retrieval import rank_exemplars, scene_query


def load_profile(profile_dir: Path) -> tuple[StyleProfile, list[Exemplar], dict[str, list[float]]]:
    profile = StyleProfile.model_validate(read_json(profile_dir / "style-profile.json"))
    exemplars = [Exemplar.model_validate(row) for row in read_jsonl(profile_dir / "exemplars.jsonl")]
    embeddings: dict[str, list[float]] = {}
    emb_path = profile_dir / "embeddings.jsonl"
    if emb_path.exists():
        for row in read_jsonl(emb_path):
            embeddings[row["chunk_id"]] = [float(v) for v in row["embedding"]]
    return profile, exemplars, embeddings


def load_scene(path: Path) -> SceneSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return SceneSpec.model_validate(raw)


def _rank_loaded(
    *,
    exemplars: list[Exemplar],
    embeddings: dict[str, list[float]],
    scene: SceneSpec,
    config,
    count: int,
) -> list[RankedExemplar]:
    query_embedding = None
    active_embeddings = embeddings or None
    if embeddings and config.embeddings.enabled and config.embeddings.model:
        try:
            query_embedding = VLLMEmbedder(config.embeddings).embed_many([scene_query(scene)])[0]
        except Exception:
            # Retrieval intentionally degrades to lexical similarity.
            active_embeddings = None
            query_embedding = None

    return rank_exemplars(
        exemplars,
        scene,
        weights=config.retrieval,
        embeddings=active_embeddings,
        query_embedding=query_embedding,
        count=count,
    )


def select_for_scene(
    *,
    profile_dir: Path,
    scene_path: Path,
    config_path: Path | None,
    count: int,
) -> list[RankedExemplar]:
    config = load_config(config_path or (profile_dir / "config.resolved.yaml"))
    _, exemplars, embeddings = load_profile(profile_dir)
    scene = load_scene(scene_path)
    return _rank_loaded(
        exemplars=exemplars,
        embeddings=embeddings,
        scene=scene,
        config=config,
        count=count,
    )


def build_prompt(
    *,
    profile_dir: Path,
    scene_path: Path,
    continuity_path: Path | None,
    config_path: Path | None,
    depth: str | None,
    exemplar_count: int | None = None,
) -> tuple[str, list[RankedExemplar]]:
    config = load_config(config_path or (profile_dir / "config.resolved.yaml"))
    profile, exemplars, embeddings = load_profile(profile_dir)
    scene = load_scene(scene_path)
    continuity = continuity_path.read_text(encoding="utf-8") if continuity_path else ""
    packet_name = depth or config.packets.default_depth
    packet = config.packets.depth(packet_name)
    count = exemplar_count or packet.exemplar_count

    ranked = _rank_loaded(
        exemplars=exemplars,
        embeddings=embeddings,
        scene=scene,
        config=config,
        count=count,
    )
    by_id = {e.chunk_id: e for e in exemplars}
    prompt = render_packet(
        profile=profile,
        scene=scene,
        continuity=continuity,
        ranked=ranked,
        exemplars_by_id=by_id,
        style_tokens=packet.style_contract_tokens,
        exemplar_tokens=packet.exemplar_tokens,
        continuity_tokens=packet.continuity_tokens,
        scene_tokens=packet.scene_tokens,
    )
    return prompt, ranked
