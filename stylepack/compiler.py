from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .aggregate import aggregate_style
from .config import StylePackConfig, dump_config
from .embeddings import VLLMEmbedder
from .io import (
    append_jsonl,
    iter_input_files,
    normalize_text,
    sha256_text,
    write_json,
    write_jsonl,
)
from .llm import VLLMAnalyzer
from .metrics import analyze_mechanics
from .models import Exemplar, Manifest, SourceRecord
from .text import narrative_chunks, words
from .tokenizer import TokenCounter


def _slug(text: str) -> str:
    safe = "".join(c.lower() if c.isalnum() else "-" for c in text)
    return "-".join(part for part in safe.split("-") if part)[:48] or "source"


def _parse_limit(limit_val: str | int | None, total: int) -> int:
    if not limit_val:
        return total
    if isinstance(limit_val, str) and limit_val.strip().endswith("%"):
        pct = float(limit_val.strip()[:-1])
        return max(1, int(round(total * pct / 100.0)))
    return int(limit_val)


def compile_corpus(
    *,
    source_paths: list[Path],
    output_dir: Path,
    name: str,
    config: StylePackConfig,
) -> Manifest:
    output_dir.mkdir(parents=True, exist_ok=True)
    resolved = dump_config(config)
    (output_dir / "config.resolved.yaml").write_text(resolved, encoding="utf-8")
    errors_path = output_dir / "analysis.errors.jsonl"
    if errors_path.exists():
        errors_path.unlink()

    tokenizer = TokenCounter(config.tokenizer)
    analyzer = VLLMAnalyzer(config.analysis) if config.analysis.enabled else None
    exemplars: list[Exemplar] = []
    sources: list[SourceRecord] = []

    extensions = {ext.lower() for ext in config.include_extensions}
    files = list(iter_input_files(source_paths, extensions))
    if not files:
        raise ValueError("no supported input files found")

    all_chunks = []
    source_stats = {}

    for path in files:
        raw = path.read_text(encoding="utf-8")
        text = normalize_text(raw)
        source_sha = sha256_text(text)
        segments = narrative_chunks(
            text,
            min_words=config.chunking.min_words,
            target_words=config.chunking.target_words,
            max_words=config.chunking.max_words,
            preserve_headings=config.chunking.preserve_headings,
        )
        
        valid_segments = [s for s in segments if s.text.strip()]
        for ordinal, segment in enumerate(valid_segments, 1):
            all_chunks.append((path, source_sha, ordinal, segment))
            
        source_stats[path] = {
            "sha256": source_sha,
            "characters": len(text),
            "words": len(words(text)),
            "chunks": len(valid_segments),
        }

    # Intelligent sampling for stylepack chunks
    chunk_limit = _parse_limit(config.chunking.max_chunks, len(all_chunks))
    if chunk_limit < len(all_chunks):
        step = len(all_chunks) / chunk_limit
        sampled_chunks = [all_chunks[int(i * step)] for i in range(chunk_limit)]
    else:
        sampled_chunks = all_chunks

    # Intelligent sampling for analysis
    analysis_limit = _parse_limit(config.analysis.max_analysis_chunks, len(sampled_chunks))
    if analysis_limit < len(sampled_chunks):
        step = len(sampled_chunks) / analysis_limit
        analysis_indices = {int(i * step) for i in range(analysis_limit)}
    else:
        analysis_indices = set(range(len(sampled_chunks)))

    for i, (path, source_sha, ordinal, segment) in enumerate(sampled_chunks):
        token_count, token_method = tokenizer.count(segment.text)
        text_sha = sha256_text(segment.text)
        chunk_id = f"{_slug(path.stem)}-{ordinal:04d}-{text_sha[:8]}"
        analysis = None
        if analyzer is not None and i in analysis_indices:
            try:
                analysis = analyzer.analyze(segment.text)
            except Exception as exc:
                append_jsonl(
                    errors_path,
                    {
                        "chunk_id": chunk_id,
                        "source_path": str(path),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                if config.analysis.fail_on_error:
                    raise
        exemplar = Exemplar(
            chunk_id=chunk_id,
            source_path=str(path),
            source_sha256=source_sha,
            text_sha256=text_sha,
            ordinal=ordinal,
            char_start=segment.char_start,
            char_end=segment.char_end,
            token_count=token_count,
            token_count_method=token_method,
            text=segment.text,
            mechanics=analyze_mechanics(segment.text),
            analysis=analysis,
        )
        exemplars.append(exemplar)

    for path, stats in source_stats.items():
        sources.append(
            SourceRecord(
                path=str(path),
                sha256=stats["sha256"],
                characters=stats["characters"],
                words=stats["words"],
                chunks=stats["chunks"],
            )
        )

    write_jsonl(output_dir / "exemplars.jsonl", exemplars)
    profile = aggregate_style(name, exemplars)
    write_json(output_dir / "style-profile.json", profile)
    write_json(output_dir / "mechanics.json", profile.mechanics_summary)

    embeddings_enabled = False
    if config.embeddings.enabled:
        try:
            embedder = VLLMEmbedder(config.embeddings)
            vectors = embedder.embed_batches([e.text for e in exemplars])
            if len(vectors) != len(exemplars):
                raise RuntimeError("embedding response count does not match exemplar count")
            write_jsonl(
                output_dir / "embeddings.jsonl",
                (
                    {"chunk_id": exemplar.chunk_id, "embedding": vector}
                    for exemplar, vector in zip(exemplars, vectors, strict=True)
                ),
            )
            embeddings_enabled = True
        except Exception as exc:
            append_jsonl(
                errors_path,
                {"stage": "embeddings", "error_type": type(exc).__name__, "error": str(exc)},
            )
            if config.embeddings.fail_on_error:
                raise

    output_files = [
        "config.resolved.yaml",
        "exemplars.jsonl",
        "style-profile.json",
        "mechanics.json",
    ]
    if embeddings_enabled:
        output_files.append("embeddings.jsonl")
    if errors_path.exists():
        output_files.append("analysis.errors.jsonl")

    manifest = Manifest(
        stylepack_version=__version__,
        name=name,
        created_utc=datetime.now(timezone.utc).isoformat(),
        config_sha256=sha256_text(resolved),
        sources=sources,
        analysis_enabled=config.analysis.enabled,
        embeddings_enabled=embeddings_enabled,
        analysis_model=config.analysis.model if config.analysis.enabled else None,
        embedding_model=config.embeddings.model if embeddings_enabled else None,
        output_files=output_files + ["manifest.json"],
    )
    write_json(output_dir / "manifest.json", manifest)
    return manifest
