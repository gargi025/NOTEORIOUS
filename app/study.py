"""
Study material from reviewed notes: summaries and flashcards.

Input is a list of sentence dicts (as returned by NoteStore.get_sentences,
normally only status == "accepted"). Each output item lists the source
sentences it was built from, numbered from 1 in input order.

Every function has an LLM mode and a deterministic rule-based mode; the
rule-based mode is also used whenever the LLM fails or returns output
that does not pass validation.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Optional, Sequence

from app.llm import LLMError
from app.rag import extract_citations, strip_invalid_citations


def number_sources(sentences: Sequence[dict]) -> str:
    return "\n".join(
        f"[{i + 1}] " + (f"({s['section']}) " if s.get("section") else "") + s["text"]
        for i, s in enumerate(sentences)
    )


def _triples(sentence: dict) -> list[dict]:
    return [t for t in (sentence.get("triples") or []) if isinstance(t, dict)]


def _valid_refs(refs, n: int) -> list[int]:
    out = []
    for r in refs if isinstance(refs, list) else [refs]:
        try:
            r = int(r)
        except (TypeError, ValueError):
            continue
        if 1 <= r <= n and r not in out:
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

_SUMMARY_SYSTEM = (
    "You write revision summaries from a student's own notes. Use only the "
    "numbered notes provided, never outside knowledge, and cite note "
    "numbers in square brackets after each point."
)

_SUMMARY_PROMPT = """My notes:
{sources}

Write a concise revision summary as 3-8 markdown bullet points grouped by topic. Cite the note numbers for each bullet, e.g. "- Earth orbits the Sun [2][3]"."""


def rule_summary(sentences: Sequence[dict]) -> str:
    """Group facts by subject using the extracted triples."""

    by_section: "OrderedDict[str, list[tuple[int, dict]]]" = OrderedDict()
    for i, s in enumerate(sentences, start=1):
        by_section.setdefault(s.get("section") or "", []).append((i, s))

    out: list[str] = []
    for section, items in by_section.items():
        groups: "OrderedDict[str, list[str]]" = OrderedDict()
        loose: list[str] = []
        for i, s in items:
            triples = _triples(s)
            if not triples:
                loose.append(f"- {s['text']} [{i}]")
                continue
            for t in triples:
                groups.setdefault(t["subject"], []).append(f"{t['relation']} {t['object']} [{i}]")

        if section:
            out.append(("\n" if out else "") + f"#### {section}")
        out += [f"- **{subject}**: " + "; ".join(facts) for subject, facts in groups.items()]
        out += loose
    return "\n".join(out)


def summarize(sentences: Sequence[dict], llm=None) -> dict:
    if not sentences:
        return {"text": "", "mode": "none", "cited": []}

    if llm is not None:
        try:
            raw = llm.generate(
                _SUMMARY_PROMPT.format(sources=number_sources(sentences)),
                system=_SUMMARY_SYSTEM,
                temperature=0.2,
            )
            valid = set(range(1, len(sentences) + 1))
            text = strip_invalid_citations(raw, valid).strip()
            cited = [c for c in extract_citations(text) if c in valid]
            if text and cited:
                return {"text": text, "mode": "llm", "cited": cited}
        except LLMError:
            pass

    text = rule_summary(sentences)
    return {"text": text, "mode": "rules", "cited": extract_citations(text)}


# ---------------------------------------------------------------------------
# Flashcards
# ---------------------------------------------------------------------------

_CARDS_SYSTEM = (
    "You make flashcards from a student's own notes. Every card must be "
    "answerable from the cited note alone. Never add outside facts."
)

_CARDS_PROMPT = """My notes:
{sources}

Create up to {n} flashcards that test the key facts. Keep fronts as short questions and backs as short answers.

Return JSON: {{"cards": [{{"front": "...", "back": "...", "sources": [note numbers]}}]}}"""


def cloze(sentence: str, answer: str) -> Optional[str]:
    pattern = re.compile(rf"\b{re.escape(answer)}\b", re.IGNORECASE)
    if not pattern.search(sentence):
        return None
    return pattern.sub("_____", sentence, count=1)


def rule_flashcards(sentences: Sequence[dict], n: int = 10) -> list[dict]:
    cards, seen = [], set()

    for i, s in enumerate(sentences, start=1):
        for t in _triples(s):
            front = cloze(s["text"], t["object"])
            if not front or front in seen:
                continue
            seen.add(front)
            cards.append({"front": front, "back": t["object"], "sources": [i]})
            if len(cards) >= n:
                return cards
    return cards


def make_flashcards(sentences: Sequence[dict], llm=None, n: int = 10) -> dict:
    if not sentences:
        return {"cards": [], "mode": "none"}

    if llm is not None:
        try:
            data = llm.generate_json(
                _CARDS_PROMPT.format(sources=number_sources(sentences), n=n),
                system=_CARDS_SYSTEM,
            )
            items = data.get("cards", []) if isinstance(data, dict) else data
            cards = []
            for item in items or []:
                if not isinstance(item, dict):
                    continue
                front = str(item.get("front", "")).strip()
                back = str(item.get("back", "")).strip()
                refs = _valid_refs(item.get("sources", []), len(sentences))
                if front and back and refs:
                    cards.append({"front": front, "back": back, "sources": refs})
            if cards:
                return {"cards": cards[:n], "mode": "llm"}
        except LLMError:
            pass

    return {"cards": rule_flashcards(sentences, n), "mode": "rules"}
