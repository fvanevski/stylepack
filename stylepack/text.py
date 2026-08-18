from __future__ import annotations

import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"\b[\w’'-]+\b", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])(?:[\"'”’)]*)\s+(?=[A-Z0-9“‘\"'])")
_SCENE_SEPARATOR_RE = re.compile(r"^\s*(?:\*\s*\*\s*\*|\*{3,}|-{3,}|_{3,})\s*$")
_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_QUOTE_RE = re.compile(r'[“\"](.+?)[”\"]', re.DOTALL)


@dataclass(frozen=True)
class TextSegment:
    text: str
    char_start: int
    char_end: int


def words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def sentences(text: str) -> list[str]:
    clean = " ".join(line.strip() for line in text.splitlines() if line.strip())
    if not clean:
        return []
    pieces = [p.strip() for p in _SENTENCE_RE.split(clean) if p.strip()]
    return pieces or [clean]


def paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def quoted_word_count(text: str) -> int:
    return sum(len(words(match.group(1))) for match in _QUOTE_RE.finditer(text))


def is_heading(paragraph: str) -> bool:
    first_line = paragraph.splitlines()[0] if paragraph else ""
    return bool(_HEADING_RE.match(first_line))


def structural_blocks(text: str, preserve_headings: bool = True) -> list[TextSegment]:
    """Split at explicit scene separators and optionally markdown headings.

    Offsets refer to the normalized input text.
    """
    lines = text.splitlines(keepends=True)
    boundaries = [0]
    cursor = 0
    for line in lines:
        stripped = line.strip()
        boundary = bool(_SCENE_SEPARATOR_RE.match(stripped))
        if preserve_headings and _HEADING_RE.match(stripped):
            boundary = True
        if boundary and cursor > boundaries[-1]:
            boundaries.append(cursor)
        cursor += len(line)
        if _SCENE_SEPARATOR_RE.match(stripped) and cursor > boundaries[-1]:
            boundaries.append(cursor)
    boundaries.append(len(text))
    boundaries = sorted(set(boundaries))
    result: list[TextSegment] = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        raw = text[start:end]
        if raw.strip() and not _SCENE_SEPARATOR_RE.fullmatch(raw.strip()):
            left = len(raw) - len(raw.lstrip())
            right = len(raw.rstrip())
            result.append(TextSegment(raw.strip(), start + left, start + right))
    return result


def chunk_segment(
    segment: TextSegment,
    *,
    min_words: int,
    target_words: int,
    max_words: int,
) -> list[TextSegment]:
    paras = paragraphs(segment.text)
    if not paras:
        return []
    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    def flush() -> None:
        nonlocal current, current_words
        if current:
            chunks.append("\n\n".join(current).strip())
            current = []
            current_words = 0

    for para in paras:
        n = len(words(para))
        if current and current_words + n > max_words:
            flush()
        current.append(para)
        current_words += n
        if current_words >= target_words:
            flush()
    flush()

    if len(chunks) > 1 and len(words(chunks[-1])) < min_words:
        chunks[-2] = chunks[-2].rstrip() + "\n\n" + chunks[-1].lstrip()
        chunks.pop()

    result: list[TextSegment] = []
    full_text = segment.text
    local_cursor = 0
    for chunk in chunks:
        local = full_text.find(chunk, local_cursor)
        if local < 0:
            local = local_cursor
        start = segment.char_start + local
        end = start + len(chunk)
        result.append(TextSegment(chunk, start, end))
        local_cursor = local + len(chunk)
    return result


def narrative_chunks(
    text: str,
    *,
    min_words: int,
    target_words: int,
    max_words: int,
    preserve_headings: bool = True,
) -> list[TextSegment]:
    result: list[TextSegment] = []
    for segment in structural_blocks(text, preserve_headings=preserve_headings):
        result.extend(
            chunk_segment(
                segment,
                min_words=min_words,
                target_words=target_words,
                max_words=max_words,
            )
        )
    return result


def truncate_by_estimated_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    max_words = max(1, int(max_tokens / 1.35))
    ws = text.split()
    if len(ws) <= max_words:
        return text
    return " ".join(ws[:max_words]) + " …"
