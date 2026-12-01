"""
Physical OCR lines -> logical sentences, keeping provenance.

Each logical sentence records which physical lines it came from, so the
pipeline can (a) give it the right OCR confidence and (b) point the user
back to the exact crop. Previously sentence i was paired with crop i,
which went wrong as soon as two lines were merged.

A physical line may also contain more than one sentence; those are split.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence


def normalize_ocr_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^[#*_]+", "", text).strip()       # leading OCR artefacts
    text = re.sub(r"\s+", " ", text)                  # whitespace
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)      # space before punct
    text = re.sub(r"[-–—]+$", "", text).strip()       # trailing dashes
    return text


_SENTENCE_END = re.compile(r"[.!?]$")
# Split after . ! ? followed by a space and an uppercase letter/digit.
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class LogicalSentence:
    text: str
    source_lines: list[int] = field(default_factory=list)


def merge_logical_lines_with_sources(
    lines: Sequence[str],
) -> list[LogicalSentence]:
    sentences: list[LogicalSentence] = []
    current = LogicalSentence("")

    for line_index, raw in enumerate(lines):
        line = normalize_ocr_text(raw)
        if not line:
            continue

        for piece in _SPLIT.split(line):
            piece = piece.strip()
            if not piece:
                continue

            if current.text:
                current.text += " " + piece
            else:
                current.text = piece

            if line_index not in current.source_lines:
                current.source_lines.append(line_index)

            if _SENTENCE_END.search(current.text):
                sentences.append(current)
                current = LogicalSentence("")

    if current.text:
        sentences.append(current)

    return sentences


def merge_logical_lines(lines: Sequence[str]) -> list[str]:
    """Backwards-compatible: returns only the sentence strings."""
    return [s.text for s in merge_logical_lines_with_sources(lines)]


def sentence_confidence(
    sentence: LogicalSentence,
    line_texts: Sequence[str],
    line_confidences: Sequence[float],
) -> float:
    """Character-length-weighted mean confidence of the source lines."""

    total, weight = 0.0, 0
    for i in sentence.source_lines:
        n = max(1, len(line_texts[i]))
        total += line_confidences[i] * n
        weight += n
    return total / weight if weight else 0.0
