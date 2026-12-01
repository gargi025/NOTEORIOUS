"""Tests for spaced repetition, quiz history and adaptive selection."""

from datetime import date, timedelta

import pytest

from app.quiz import make_quiz
from app.srs import CardState, select_for_practice, sm2, weakness
from app.store import NoteStore
from tests.conftest import SOLAR_LINES, FakeEmbedder
from tests.test_store_study_rag import _sentences

TODAY = date(2026, 12, 1)


def test_sm2_progression_and_lapse():
    s = CardState()
    s = sm2(s, 4, TODAY)
    assert (s.repetitions, s.interval, s.due) == (1, 1, TODAY + timedelta(days=1))
    s = sm2(s, 4, TODAY)
    assert s.interval == 6
    s = sm2(s, 5, TODAY)
    assert s.interval == round(6 * s.ease) and s.ease > 2.5
    s = sm2(s, 1, TODAY)
    assert (s.repetitions, s.interval, s.lapses) == (0, 1, 1)


def test_sm2_ease_floor():
    s = CardState()
    for _ in range(20):
        s = sm2(s, 0, TODAY)
    assert s.ease == pytest.approx(1.3)


def test_sm2_rejects_bad_grade():
    with pytest.raises(ValueError):
        sm2(CardState(), 7, TODAY)


def test_weakness_ordering():
    assert weakness(10, 10) < weakness(0, 0) < weakness(10, 0)
    assert weakness(0, 0) == pytest.approx(0.5)
    assert weakness(4, 4, ease=1.3) > weakness(4, 4, ease=2.5)


def test_select_for_practice_prefers_weak():
    sentences = [{"id": i, "text": str(i)} for i in range(10)]
    stats = {i: {"attempts": 20, "correct": 20} for i in range(10)}
    stats[7] = {"attempts": 20, "correct": 0}
    hits = sum(
        any(s["id"] == 7 for s in select_for_practice(sentences, stats, k=2, seed=seed))
        for seed in range(50)
    )
    assert hits > 40
    picked = select_for_practice(sentences, stats, k=4, seed=1)
    assert [s["id"] for s in picked] == sorted(s["id"] for s in picked)


@pytest.fixture
def store():
    s = NoteStore(":memory:", FakeEmbedder())
    s.add_note("Solar", _sentences(SOLAR_LINES))
    return s


def test_cards_schedule_and_due(store):
    sid = store.get_sentences()[0]["id"]
    cards = [{"front": "The Sun is a _____.", "back": "star", "sentence_id": sid}]
    assert store.add_cards(cards, TODAY) == 1
    assert store.add_cards(cards, TODAY) == 0                  # duplicate ignored

    [due] = store.get_cards(due_only=True, today=TODAY)
    out = store.review_card(due["id"], 4, TODAY)
    assert out["interval"] == 1
    assert store.get_cards(due_only=True, today=TODAY) == []
    assert len(store.get_cards(due_only=True, today=TODAY + timedelta(days=1))) == 1


def test_rejected_sentence_hides_its_cards(store):
    sid = store.get_sentences()[0]["id"]
    store.add_cards([{"front": "f", "back": "b", "sentence_id": sid}], TODAY)
    store.update_sentence(sid, status="rejected")
    assert store.get_cards() == []


def test_quiz_history_and_progress(store):
    ids = [s["id"] for s in store.get_sentences()]
    store.log_quiz_attempts([(ids[0], True), (ids[0], False), (ids[1], True)])
    stats = store.sentence_stats()
    assert stats[ids[0]] == {"attempts": 2, "correct": 1, "ease": None}
    p = store.progress()
    assert p["quiz_attempts"] == 3 and p["quiz_accuracy"] == pytest.approx(2 / 3)
    assert p["sentences_practised"] == 2 and p["sentences"] == 5


def test_adaptive_quiz_sources_refer_to_returned_subset(store):
    sentences = store.get_sentences()
    out = make_quiz(sentences, n=2, stats=store.sentence_stats())
    assert out["adaptive"]
    for q in out["questions"]:
        src = out["sentences"][q["sources"][0] - 1]
        assert q["options"][q["answer_index"]].lower() in src["text"].lower()


def test_migration_adds_section_column(tmp_path):
    import sqlite3

    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.executescript("""
        CREATE TABLE notes (id INTEGER PRIMARY KEY, title TEXT, created_at TEXT, image_path TEXT, llm TEXT);
        CREATE TABLE sentences (id INTEGER PRIMARY KEY, note_id INTEGER, position INTEGER, text TEXT,
            raw_text TEXT, status TEXT, action TEXT, reliability REAL, triples TEXT, embedding BLOB);
    """)
    conn.close()
    s = NoteStore(str(path), FakeEmbedder())
    s.add_note("x", [{"text": "Sun is a star", "section": "Space", "action": "ACCEPT"}])
    assert s.get_sentences()[0]["section"] == "Space"
