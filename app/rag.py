"""
Question answering grounded in the user's own notes.

    question -> retrieve top-k accepted sentences -> LLM answers using only
    those sources and cites them as [n] -> citations are validated.

Without an LLM it returns the best-matching sentences (extractive mode).
If nothing relevant is retrieved, it says so instead of guessing.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from app.llm import LLMError

NOT_FOUND = "I couldn't find this in your saved notes."

_SYSTEM = (
    "You answer a student's question using ONLY the numbered excerpts from "
    "their own notes. Cite every claim with the excerpt number in square "
    "brackets, like [2]. If the excerpts do not contain the answer, reply "
    f"exactly: {NOT_FOUND} Do not use outside knowledge."
)

_PROMPT = """Excerpts from my notes:
{sources}

Question: {question}

Answer briefly (1-4 sentences) with citations."""

_CITATION = re.compile(r"\[(\d+)\]")


def extract_citations(text: str) -> list[int]:
    seen, out = set(), []
    for m in _CITATION.finditer(text):
        n = int(m.group(1))
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def strip_invalid_citations(text: str, valid: set[int]) -> str:
    return _CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text)


def answer_question(
    question: str,
    store,
    llm=None,
    k: int = 5,
    note_ids: Optional[Iterable[int]] = None,
    min_score: float = 0.25,
) -> dict:
    """
    Returns {"answer", "sources", "cited", "grounded", "mode"}.
    `sources` are numbered from 1 in the order shown to the model.
    """

    hits = [h for h in store.search(question, k=k, note_ids=note_ids) if h["score"] >= min_score]

    if not hits:
        return {"answer": NOT_FOUND, "sources": [], "cited": [], "grounded": True, "mode": "none"}

    sources = [dict(h, ref=i + 1) for i, h in enumerate(hits)]

    if llm is not None:
        numbered = "\n".join(f"[{s['ref']}] {s['text']}" for s in sources)
        try:
            raw = llm.generate(
                _PROMPT.format(sources=numbered, question=question.strip()),
                system=_SYSTEM,
                temperature=0.1,
            )
        except LLMError:
            raw = None

        if raw is not None:
            valid = {s["ref"] for s in sources}
            answer = strip_invalid_citations(raw, valid).strip()
            cited = [n for n in extract_citations(answer) if n in valid]
            says_not_found = NOT_FOUND.lower().rstrip(".") in answer.lower()
            return {
                "answer": answer,
                "sources": sources,
                "cited": cited,
                # An answer with no valid citation is flagged as ungrounded.
                "grounded": bool(cited) or says_not_found,
                "mode": "llm",
            }

    # Extractive fallback: show the top matches as the answer.
    top = sources[:3]
    answer = " ".join(f"{s['text']} [{s['ref']}]" for s in top)
    return {
        "answer": answer,
        "sources": sources,
        "cited": [s["ref"] for s in top],
        "grounded": True,
        "mode": "extractive",
    }
