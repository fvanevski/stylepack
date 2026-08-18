from __future__ import annotations

import math
import statistics

from .models import Mechanics, ParagraphStats, SentenceStats
from .text import paragraphs, quoted_word_count, sentences, words


def _percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return float(ordered[low])
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _round(value: float) -> float:
    return round(float(value), 4)


def analyze_mechanics(text: str) -> Mechanics:
    ws = words(text)
    lowered = [w.lower() for w in ws]
    sentence_lengths = [len(words(s)) for s in sentences(text)]
    para_list = paragraphs(text)
    paragraph_lengths = [len(words(p)) for p in para_list]
    total_words = len(ws)

    dialogue_words = sum(min(len(words(p)), quoted_word_count(p)) for p in para_list)
    dialogue_paragraphs = sum(1 for p in para_list if quoted_word_count(p) / max(1, len(words(p))) >= 0.35)

    punct = {
        "semicolon": text.count(";"),
        "colon": text.count(":"),
        "em_dash": text.count("—"),
        "ellipsis": text.count("…") + text.count("..."),
        "question_mark": text.count("?"),
        "exclamation_mark": text.count("!"),
    }
    scale = 1000 / max(total_words, 1)
    punctuation_per_1000 = {k: _round(v * scale) for k, v in punct.items()}
    adverbs = sum(1 for w in lowered if len(w) > 4 and w.endswith("ly"))
    adjective_like = sum(
        1
        for w in lowered
        if len(w) > 5 and w.endswith(("ous", "ive", "ful", "less", "able", "ible", "al", "ic"))
    )

    return Mechanics(
        words=total_words,
        characters=len(text),
        sentences=SentenceStats(
            count=len(sentence_lengths),
            mean_words=_round(statistics.fmean(sentence_lengths)) if sentence_lengths else 0.0,
            median_words=_round(statistics.median(sentence_lengths)) if sentence_lengths else 0.0,
            p25_words=_round(_percentile(sentence_lengths, 0.25)),
            p75_words=_round(_percentile(sentence_lengths, 0.75)),
            p90_words=_round(_percentile(sentence_lengths, 0.90)),
        ),
        paragraphs=ParagraphStats(
            count=len(paragraph_lengths),
            mean_words=_round(statistics.fmean(paragraph_lengths)) if paragraph_lengths else 0.0,
            median_words=_round(statistics.median(paragraph_lengths)) if paragraph_lengths else 0.0,
            p75_words=_round(_percentile(paragraph_lengths, 0.75)),
            p90_words=_round(_percentile(paragraph_lengths, 0.90)),
        ),
        dialogue_word_ratio=_round(dialogue_words / max(total_words, 1)),
        dialogue_paragraph_ratio=_round(dialogue_paragraphs / max(len(para_list), 1)),
        type_token_ratio=_round(len(set(lowered)) / max(total_words, 1)),
        punctuation_per_1000_words=punctuation_per_1000,
        adverb_ly_per_1000_words=_round(adverbs * scale),
        adjective_like_per_1000_words=_round(adjective_like * scale),
    )


def corpus_mechanics(mechanics: list[Mechanics]) -> dict[str, float | int | str]:
    if not mechanics:
        return {}
    total_words = sum(m.words for m in mechanics)

    def weighted(path: str) -> float:
        parts = path.split(".")
        num = 0.0
        den = 0
        for m in mechanics:
            value = m
            for part in parts:
                value = getattr(value, part)
            num += float(value) * max(m.words, 1)
            den += max(m.words, 1)
        return round(num / max(den, 1), 4)

    return {
        "chunks": len(mechanics),
        "words": total_words,
        "mean_sentence_words": weighted("sentences.mean_words"),
        "median_sentence_words_mean": weighted("sentences.median_words"),
        "mean_paragraph_words": weighted("paragraphs.mean_words"),
        "dialogue_word_ratio": weighted("dialogue_word_ratio"),
        "dialogue_paragraph_ratio": weighted("dialogue_paragraph_ratio"),
        "type_token_ratio_mean": weighted("type_token_ratio"),
        "adverb_ly_per_1000_words": weighted("adverb_ly_per_1000_words"),
        "adjective_like_per_1000_words": weighted("adjective_like_per_1000_words"),
    }
