"""
Adaptive revision.

* Flashcards are scheduled with the SM-2 spaced-repetition algorithm
  (Wozniak, 1990 — the scheduler behind SuperMemo and early Anki).
* Quiz answers are logged per source sentence; `weakness` turns that
  history into a priority so new quizzes focus on what the student gets
  wrong or has not practised yet.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Optional, Sequence

# UI buttons -> SM-2 quality grades (0..5; < 3 means "forgot").
GRADES = {"Again": 1, "Hard": 3, "Good": 4, "Easy": 5}


@dataclass(frozen=True)
class CardState:
    ease: float = 2.5
    interval: int = 0          # days
    repetitions: int = 0       # consecutive successful reviews
    lapses: int = 0
    due: date = date.min


def sm2(state: CardState, grade: int, today: date) -> CardState:
    if not 0 <= grade <= 5:
        raise ValueError("grade must be 0..5")

    ease = max(1.3, state.ease + 0.1 - (5 - grade) * (0.08 + (5 - grade) * 0.02))

    if grade < 3:
        return replace(state, ease=ease, interval=1, repetitions=0,
                       lapses=state.lapses + 1, due=today + timedelta(days=1))

    repetitions = state.repetitions + 1
    if repetitions == 1:
        interval = 1
    elif repetitions == 2:
        interval = 6
    else:
        interval = max(1, round(state.interval * ease))

    return replace(state, ease=ease, interval=interval, repetitions=repetitions,
                   due=today + timedelta(days=interval))


def is_mature(state: CardState) -> bool:
    """Common convention: a card with an interval of 3+ weeks is 'learned'."""
    return state.interval >= 21


# ---------------------------------------------------------------------------
# Weak-topic selection for quizzes
# ---------------------------------------------------------------------------

def weakness(attempts: int, correct: int, ease: Optional[float] = None) -> float:
    """
    0 (mastered) .. 1 (weak). Laplace-smoothed error rate, so an unseen
    sentence scores 0.5 and is practised before well-known ones; a low
    flashcard ease nudges it up.
    """
    error = (attempts - correct + 1) / (attempts + 2)
    if ease is not None:
        error += max(0.0, (2.5 - ease)) * 0.1
    return min(1.0, error)


def select_for_practice(
    sentences: Sequence[dict],
    stats: dict,
    k: int,
    seed: Optional[int] = None,
) -> list[dict]:
    """
    Weighted sample (without replacement) of k sentences, weight ~ weakness^2.
    `stats` maps sentence id -> {"attempts", "correct", "ease"}.
    Order of the result follows the original note order.
    """
    if len(sentences) <= k:
        return list(sentences)

    rng = random.Random(seed)
    pool = list(enumerate(sentences))
    chosen = []
    for _ in range(k):
        weights = []
        for _, s in pool:
            st = stats.get(s.get("id"), {})
            w = weakness(st.get("attempts", 0), st.get("correct", 0), st.get("ease"))
            # Squaring sharpens the preference for weak sentences; the
            # floor keeps mastered ones in occasional rotation.
            weights.append(0.02 + w * w)
        pick = rng.choices(range(len(pool)), weights=weights, k=1)[0]
        chosen.append(pool.pop(pick))
    return [s for _, s in sorted(chosen, key=lambda x: x[0])]
