"""
Physical OCR lines -> logical units (sentences / bullet points), keeping
provenance and the section heading each unit belongs to.

Real student notes rarely use full stops, so punctuation alone cannot
decide where a statement ends. The rules, in order:

  1. A bullet marker (-, *, •, 1., a) ...) always starts a new unit.
  2. A short line with no terminal punctuation that does not read like a
     statement (no verb such as is/are/has) and is followed by a new
     line/bullet is a HEADING: it becomes the section for following units
     and is not itself a statement. A line ending in ':' is always a heading.
  3. A line continues the previous unit when the previous unit has no
     terminal punctuation AND either the new line starts lowercase or the
     previous unit ends with a dangling word ("the", "of", "and", ",").
  4. Otherwise a new unit starts.
  5. A single line containing several "Sentence. Sentence." is split.

Each unit records which physical lines it came from so OCR confidence and
the source crop can be traced.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence


def normalize_ocr_text(text: str) -> str:
    text = text.strip()
    # TrOCR emits stray quotes/hashes when strokes touch the crop edge.
    text = re.sub(r"^[#_\"“”'‘’`]+", "", text).strip()
    text = re.sub(r"\s[\"“”‘’`]+(?=\s|$)", " ", text)  # free-standing quotes
    text = re.sub(r"[\"“”`]+$", "", text).strip()
    text = re.sub(r"\.{2,}", ".", text)               # "...." -> "."
    text = re.sub(r"\s+", " ", text)                  # whitespace
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)      # space before punct
    text = re.sub(r"[-–—]+$", "", text).strip()       # trailing dashes
    return text


_TERMINAL = re.compile(r"[.!?]$")
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
# Bullet markers; a dash may touch the word ("-cells", as TrOCR often reads it).
_BULLET = re.compile(r"^(?:[-–•*·▪►→>]+(?:\s+|(?=[A-Za-z]))|\(?\d{1,2}[.)]\s+|\(?[a-hA-H][)]\s+)")
_DANGLING = {
    "the", "a", "an", "of", "and", "or", "to", "from", "in", "on", "at",
    "by", "for", "with", "is", "are", "was", "were", "than", "that", "which",
    "its", "their", "into", "as",
}
_STATEMENT_VERBS = re.compile(
    r"\b(is|are|was|were|has|have|had|orbits?|revolves?|contains?|consists?|"
    r"produces?|causes?|includes?|requires?|converts?|means?|called|uses?|"
    r"makes?|gives?|forms?)\b",
    re.IGNORECASE,
)
_DEFINITION = re.compile(r"^[^:=–-]{1,40}\s*(?::|=|–|-|→)\s*\S")


@dataclass
class LogicalSentence:
    text: str
    source_lines: list[int] = field(default_factory=list)
    section: Optional[str] = None
    kind: str = "sentence"  # "sentence" | "bullet"


def strip_bullet(line: str) -> tuple[str, bool]:
    match = _BULLET.match(line)
    if match:
        return line[match.end():].strip(), True
    return line, False


def is_heading(line: str, next_line: Optional[str]) -> bool:
    if line.endswith(":") and len(line.split()) <= 8:
        return True
    # OCR sometimes adds a full stop to a one- or two-word heading.
    if line.endswith(".") and len(line.split()) <= 2:
        line = line.rstrip(".").strip()
    words = line.split()
    if not words or len(words) > 6:
        return False
    if re.search(r"[.!?,;]$", line):
        return False
    if _STATEMENT_VERBS.search(line) or _DEFINITION.match(line):
        return False
    if words[0].lower() in _DANGLING or words[-1].lower() in _DANGLING:
        return False                      # "the third", "planet from": a wrapped line
    # TrOCR often lowercases a lone word, so one- or two-word headings
    # ("photosynthesis", "cell") don't need a capital letter.
    if len(words) > 2 and not line[0].isupper() and not line[0].isdigit():
        return False
    if next_line is None:
        return False
    nxt, nxt_bullet = strip_bullet(next_line)
    if len(words) <= 2:
        # A lone verbless word or two after a finished statement is a heading
        # even if OCR lowercased the next line.
        return bool(nxt)
    return nxt_bullet or (bool(nxt) and nxt[0].isupper())


def _continues(previous: str, line: str) -> bool:
    if not previous or _TERMINAL.search(previous):
        return False
    if previous.endswith((",", "-", "–")):
        return True
    last = re.findall(r"[A-Za-z]+$", previous)
    if last and last[0].lower() in _DANGLING:
        return True
    return line[:1].islower()


def merge_logical_lines_with_sources(
    lines: Sequence[str],
) -> list[LogicalSentence]:
    cleaned = [normalize_ocr_text(l) for l in lines]
    units: list[LogicalSentence] = []
    current: Optional[LogicalSentence] = None
    section: Optional[str] = None

    def close():
        nonlocal current
        if current and current.text:
            units.append(current)
        current = None

    for index, line in enumerate(cleaned):
        if not line:
            continue

        next_line = next((l for l in cleaned[index + 1:] if l), None)
        body, bullet = strip_bullet(line)
        if not body:
            continue

        # A line with no letters/digits (e.g. a lone "." read from "Sun.")
        # is not a statement: it can only close the open unit.
        if not re.search(r"\w", body):
            if current is not None and re.search(r"[.!?]", body) and not _TERMINAL.search(current.text):
                current.text += "."
                current.source_lines.append(index)
                close()
            continue

        if not bullet and (current is None or _TERMINAL.search(current.text) or
                           not _continues(current.text, body)):
            if is_heading(body, next_line):
                close()
                section = body.rstrip(":.").strip()
                continue

        if bullet or current is None or not _continues(current.text, body):
            close()
            current = LogicalSentence("", [], section, "bullet" if bullet else "sentence")

        current.text = f"{current.text} {body}".strip()
        if index not in current.source_lines:
            current.source_lines.append(index)

        # Close as soon as the text ends with terminal punctuation, splitting
        # any complete sentences that share one physical line.
        pieces = _SPLIT.split(current.text)
        if len(pieces) > 1 or _TERMINAL.search(current.text):
            done = pieces if _TERMINAL.search(pieces[-1]) else pieces[:-1]
            rest = "" if _TERMINAL.search(pieces[-1]) else pieces[-1]
            for piece in done:
                units.append(LogicalSentence(piece, list(current.source_lines),
                                             section, current.kind))
            current = (LogicalSentence(rest, [index], section, current.kind)
                       if rest else None)

    close()
    for unit in units:                        # TrOCR often drops the capital
        unit.text = unit.text[:1].upper() + unit.text[1:]
    return units


def merge_logical_lines(lines: Sequence[str]) -> list[str]:
    """Backwards-compatible: returns only the unit strings."""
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
