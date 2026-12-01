"""
Multiple-choice quizzes from reviewed notes.

LLM mode asks for questions in JSON and validates each one (distinct
options, valid answer index, valid source numbers). Rule mode turns
knowledge-graph triples into fill-in-the-blank questions and uses other
entities from the same notes as distractors.
"""

from __future__ import annotations

import random
from typing import Optional, Sequence

from app.llm import LLMError
from app.study import _triples, _valid_refs, cloze, number_sources

_SYSTEM = (
    "You write multiple-choice revision questions from a student's own "
    "notes. The correct answer must be stated in the cited note. Wrong "
    "options must be plausible but clearly wrong according to the notes."
)

_PROMPT = """My notes:
{sources}

Write up to {n} multiple-choice questions with exactly 4 options each.

Return JSON: {{"questions": [{{"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "explanation": "...", "sources": [note numbers]}}]}}"""


def validate_question(item, n_sources: int) -> Optional[dict]:
    if not isinstance(item, dict):
        return None

    question = str(item.get("question", "")).strip()
    options = [str(o).strip() for o in item.get("options", []) if str(o).strip()]
    refs = _valid_refs(item.get("sources", []), n_sources)

    try:
        answer = int(item.get("answer_index"))
    except (TypeError, ValueError):
        return None

    if not question or not refs:
        return None
    if len(options) < 3 or len({o.lower() for o in options}) != len(options):
        return None
    if not 0 <= answer < len(options):
        return None

    return {
        "question": question,
        "options": options,
        "answer_index": answer,
        "explanation": str(item.get("explanation", "")).strip(),
        "sources": refs,
    }


def rule_quiz(sentences: Sequence[dict], n: int = 5, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)

    # Candidate distractors: every entity mentioned in the notes.
    entities = []
    for s in sentences:
        for t in _triples(s):
            for e in (t["subject"], t["object"]):
                if e.lower() not in {x.lower() for x in entities}:
                    entities.append(e)

    questions = []
    for i, s in enumerate(sentences, start=1):
        for t in _triples(s):
            stem = cloze(s["text"], t["object"])
            if not stem:
                continue
            pool = [
                e for e in entities
                if e.lower() not in {t["object"].lower(), t["subject"].lower()}
            ]
            if len(pool) < 2:
                continue
            distractors = rng.sample(pool, k=min(3, len(pool)))
            options = distractors + [t["object"]]
            rng.shuffle(options)
            questions.append({
                "question": stem,
                "options": options,
                "answer_index": options.index(t["object"]),
                "explanation": s["text"],
                "sources": [i],
            })
            break  # one question per sentence
        if len(questions) >= n:
            break
    return questions


def make_quiz(
    sentences: Sequence[dict],
    llm=None,
    n: int = 5,
    seed: int = 0,
    stats: Optional[dict] = None,
) -> dict:
    """
    If `stats` (from NoteStore.sentence_stats) is given the quiz is
    adaptive: it is built from a subset of sentences sampled by weakness.
    The returned "sentences" list is what the question "sources" refer to.
    """
    if not sentences:
        return {"questions": [], "mode": "none", "sentences": []}

    if stats is not None:
        from app.srs import select_for_practice
        sentences = select_for_practice(sentences, stats, k=max(2 * n, 8), seed=seed)

    result = _make_quiz(sentences, llm, n, seed)
    result["sentences"] = list(sentences)
    result["adaptive"] = stats is not None
    return result


def _make_quiz(sentences: Sequence[dict], llm, n: int, seed: int) -> dict:
    if llm is not None:
        try:
            data = llm.generate_json(
                _PROMPT.format(sources=number_sources(sentences), n=n),
                system=_SYSTEM,
                temperature=0.3,
            )
            items = data.get("questions", []) if isinstance(data, dict) else data
            questions = [
                q for q in (validate_question(i, len(sentences)) for i in items or []) if q
            ]
            if questions:
                return {"questions": questions[:n], "mode": "llm"}
        except LLMError:
            pass

    return {"questions": rule_quiz(sentences, n, seed), "mode": "rules"}


def grade(questions: Sequence[dict], answers: Sequence[Optional[int]]) -> dict:
    correct = [
        a is not None and a == q["answer_index"] for q, a in zip(questions, answers)
    ]
    return {
        "correct": sum(correct),
        "total": len(questions),
        "per_question": correct,
    }
