from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Iterator, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def normalize_text(text: str) -> str:
    text = text.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.splitlines()]
    out: list[str] = []
    blank = 0
    for line in lines:
        if not line.strip():
            blank += 1
            if blank <= 2:
                out.append("")
        else:
            blank = 0
            out.append(line)
    return "\n".join(out).strip() + "\n"


def iter_input_files(paths: Iterable[Path], extensions: set[str]) -> Iterator[Path]:
    seen: set[Path] = set()
    for root in paths:
        root = root.expanduser().resolve()
        if root.is_file():
            candidates = [root]
        elif root.is_dir():
            candidates = sorted(p for p in root.rglob("*") if p.is_file())
        else:
            raise FileNotFoundError(root)
        for path in candidates:
            if path.suffix.lower() not in extensions:
                continue
            if path in seen:
                continue
            seen.add(path)
            yield path


def write_json(path: Path, value: BaseModel | dict | list) -> None:
    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json")
    else:
        payload = value
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, values: Iterable[BaseModel | dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for value in values:
            if isinstance(value, BaseModel):
                payload = value.model_dump(mode="json")
            else:
                payload = value
            fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def append_jsonl(path: Path, value: BaseModel | dict) -> None:
    if isinstance(value, BaseModel):
        payload = value.model_dump(mode="json")
    else:
        payload = value
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl(path: Path) -> Iterator[dict]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)
