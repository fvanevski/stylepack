from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .compiler import compile_corpus
from .config import StylePackConfig, dump_config, load_config
from .io import read_json
from .models import StyleProfile
from .runtime import build_prompt, select_for_scene

app = typer.Typer(
    name="stylepack",
    help="Compile writing corpora into provenance-backed style prompt packets.",
    no_args_is_help=True,
)


def _write_or_stdout(text: str, output: Path | None) -> None:
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        typer.echo(f"wrote {output}", err=True)
    else:
        typer.echo(text)


@app.command("init")
def init_config(
    output: Annotated[Path, typer.Argument(help="Destination YAML file")] = Path("stylepack.yaml"),
) -> None:
    """Write a documented baseline configuration."""
    if output.exists():
        raise typer.BadParameter(f"refusing to overwrite existing file: {output}")
    output.write_text(dump_config(StylePackConfig()), encoding="utf-8")
    typer.echo(f"wrote {output}")


@app.command()
def compile(
    sources: Annotated[list[Path], typer.Argument(help="Source files/directories")],
    name: Annotated[str, typer.Option("--name", "-n", help="Style profile name")],
    output_dir: Annotated[
        Path, typer.Option("--output-dir", "-o", help="Compiled style profile directory")
    ] = Path("stylepack-out"),
    config_path: Annotated[
        Path | None, typer.Option("--config", "-c", help="Configuration YAML")
    ] = None,
    no_analysis: Annotated[
        bool, typer.Option("--no-analysis", help="Skip local-LLM qualitative analysis")
    ] = False,
    no_embeddings: Annotated[
        bool, typer.Option("--no-embeddings", help="Skip embedding generation")
    ] = False,
) -> None:
    """Compile source writing into exemplars, measurements, analysis, and a style profile."""
    config = load_config(config_path)
    if no_analysis:
        config.analysis.enabled = False
    if no_embeddings:
        config.embeddings.enabled = False
    manifest = compile_corpus(
        source_paths=sources,
        output_dir=output_dir,
        name=name,
        config=config,
    )
    typer.echo(
        f"compiled {sum(s.chunks for s in manifest.sources)} chunks from "
        f"{len(manifest.sources)} source files into {output_dir}"
    )
    if (output_dir / "analysis.errors.jsonl").exists():
        typer.echo(
            f"warning: one or more optional analysis stages failed; inspect "
            f"{output_dir / 'analysis.errors.jsonl'}",
            err=True,
        )


@app.command()
def report(
    profile_dir: Annotated[Path, typer.Argument(help="Compiled profile directory")],
) -> None:
    """Print a concise, provenance-aware corpus/style report."""
    profile = StyleProfile.model_validate(read_json(profile_dir / "style-profile.json"))
    manifest = read_json(profile_dir / "manifest.json")
    typer.echo(f"Style profile: {profile.name}")
    typer.echo(f"Sources: {len(manifest['sources'])}")
    typer.echo(f"Chunks: {profile.corpus_chunk_count}")
    typer.echo(f"LLM-analyzed chunks: {profile.analyzed_chunk_count}")
    typer.echo("\nMeasured mechanics:")
    for key, value in profile.mechanics_summary.items():
        typer.echo(f"  {key}: {value}")
    typer.echo("\nGenerated style contract:")
    for item in profile.generated_contract:
        typer.echo(f"  - {item}")
    typer.echo("\nEvidence-backed avoidances:")
    if profile.generated_avoid:
        for item in profile.generated_avoid:
            typer.echo(f"  - {item}")
    else:
        typer.echo("  - none passed the V1 corpus-level threshold")
    typer.echo("\nClaims:")
    for claim in profile.claims:
        typer.echo(
            f"  {claim.id} [{claim.confidence.value}/{claim.source_type}] "
            f"{claim.claim} (support={len(claim.supporting_chunks)})"
        )


@app.command()
def select(
    profile_dir: Annotated[Path, typer.Argument(help="Compiled profile directory")],
    scene_path: Annotated[Path, typer.Argument(help="Scene YAML")],
    config_path: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    count: Annotated[int, typer.Option("--count", min=1, max=20)] = 5,
) -> None:
    """Rank exemplars for a scene and print machine-readable scoring evidence."""
    ranked = select_for_scene(
        profile_dir=profile_dir,
        scene_path=scene_path,
        config_path=config_path,
        count=count,
    )
    typer.echo(json.dumps([r.model_dump(mode="json") for r in ranked], indent=2))


@app.command()
def prompt(
    profile_dir: Annotated[Path, typer.Argument(help="Compiled profile directory")],
    scene_path: Annotated[Path, typer.Argument(help="Scene YAML")],
    continuity: Annotated[
        Path | None, typer.Option("--continuity", help="Continuity/context text file")
    ] = None,
    depth: Annotated[
        str | None, typer.Option("--depth", help="compact, standard, or deep")
    ] = None,
    exemplars: Annotated[
        int | None, typer.Option("--exemplars", min=1, max=20, help="Override exemplar count")
    ] = None,
    config_path: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    output: Annotated[Path | None, typer.Option("--output", "-o")] = None,
    selection_output: Annotated[
        Path | None,
        typer.Option("--selection-output", help="Optional JSON file with exemplar scores"),
    ] = None,
) -> None:
    """Render a complete creative-writing conditioning prompt packet."""
    prompt_text, ranked = build_prompt(
        profile_dir=profile_dir,
        scene_path=scene_path,
        continuity_path=continuity,
        config_path=config_path,
        depth=depth,
        exemplar_count=exemplars,
    )
    if selection_output:
        selection_output.parent.mkdir(parents=True, exist_ok=True)
        selection_output.write_text(
            json.dumps([r.model_dump(mode="json") for r in ranked], indent=2) + "\n",
            encoding="utf-8",
        )
        typer.echo(f"wrote {selection_output}", err=True)
    _write_or_stdout(prompt_text, output)


@app.command()
def tui() -> None:
    """Launch the interactive terminal UI (TUI) for Stylepack."""
    from .tui import run_tui
    run_tui()


if __name__ == "__main__":
    app()
