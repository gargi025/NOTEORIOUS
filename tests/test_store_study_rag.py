"""Tests for the note library, RAG answers, summaries, flashcards and quizzes."""

import pytest

from app.extraction import RuleBasedExtractor
from app.quiz import grade, make_quiz, validate_question
from app.rag import NOT_FOUND, answer_question
from app.store import NoteStore
from app.study import make_flashcards, summarize
from tests.conftest import SOLAR_LINES, FakeEmbedder, FakeLLM


def _sentences(lines, action="ACCEPT"):
    ex = RuleBasedExtractor()
    return [
        {
            "text": l,
            "raw_text": l,
            "action": action,
            "reliability_score": 0.9,
            "triples": [t.__dict__ for t in ex.extract(l)],
        }
        for l in lines
    ]


@pytest.fixture
def store():
    s = NoteStore(":memory:", FakeEmbedder())
    s.add_note("Solar system", _sentences(SOLAR_LINES))
    return s


# ---------------------------------------------------------------- store


def test_store_roundtrip_and_status(store):
    notes = store.list_notes()
    assert notes[0]["n_sentences"] == 5 and notes[0]["n_accepted"] == 5

    note_id = store.add_note("Biology", _sentences(["Plants make food."], action="VERIFY"))
    assert store.get_sentences([note_id]) == []           # pending excluded
    [pending] = store.get_sentences([note_id], statuses=["pending"])
    assert pending["triples"] == []                         # no rule match

    store.update_sentence(pending["id"], text="Plants make glucose.", status="accepted")
    [s] = store.get_sentences([note_id])
    assert s["text"] == "Plants make glucose." and s["note_title"] == "Biology"


def test_store_rejects_unknown_status(store):
    with pytest.raises(ValueError):
        store.update_sentence(1, status="maybe")


def test_store_delete_cascades(store):
    note_id = store.list_notes()[0]["id"]
    store.delete_note(note_id)
    assert store.get_sentences(statuses=None) == []


def test_store_search_ranks_relevant_first(store):
    hits = store.search("what does Earth revolve around", k=2)
    assert "revolves around" in hits[0]["text"]
    assert hits[0]["score"] >= hits[1]["score"]


def test_store_persists_to_disk(tmp_path):
    path = tmp_path / "db" / "notes.db"
    NoteStore(str(path), FakeEmbedder()).add_note("A", _sentences(["Earth has the Moon."]))
    assert NoteStore(str(path), FakeEmbedder()).list_notes()[0]["title"] == "A"


# ---------------------------------------------------------------- RAG


def test_rag_llm_answer_with_valid_citations(store):
    llm = FakeLLM(lambda p, s: "Earth revolves around the Sun [1] [9].")
    out = answer_question("What does Earth revolve around?", store, llm)
    assert out["mode"] == "llm"
    assert "[9]" not in out["answer"]          # invented citation removed
    assert out["cited"] == [1] and out["grounded"]
    assert "Earth revolves around the Sun" in out["sources"][0]["text"]


def test_rag_flags_uncited_answer(store):
    out = answer_question("What does Earth revolve around?", store,
                          FakeLLM(lambda p, s: "The Sun, obviously."))
    assert not out["grounded"]


def test_rag_extractive_without_llm(store):
    out = answer_question("Earth revolves around", store, llm=None)
    assert out["mode"] == "extractive" and "[1]" in out["answer"]


def test_rag_not_found_skips_llm(store):
    llm = FakeLLM(lambda p, s: "should not be called")
    out = answer_question("mitochondria powerhouse cell", store, llm)
    assert out["answer"] == NOT_FOUND and llm.prompts == []


def test_rag_llm_offline_falls_back(store):
    out = answer_question("Earth revolves around", store, FakeLLM(fail=True))
    assert out["mode"] == "extractive"


# ---------------------------------------------------------------- study


@pytest.fixture
def accepted(store):
    return store.get_sentences()


def test_summary_rules_groups_by_subject(accepted):
    out = summarize(accepted)
    assert out["mode"] == "rules"
    assert "**Earth**" in out["text"] and "[3]" in out["text"]


def test_summary_llm_requires_citations(accepted):
    good = summarize(accepted, FakeLLM(lambda p, s: "- Earth orbits the Sun [3]"))
    assert good["mode"] == "llm" and good["cited"] == [3]

    uncited = summarize(accepted, FakeLLM(lambda p, s: "- Earth orbits the Sun"))
    assert uncited["mode"] == "rules"


def test_flashcards_rules_are_cloze(accepted):
    cards = make_flashcards(accepted)["cards"]
    assert cards[0] == {"front": "The Sun is a _____.", "back": "star", "sources": [1]}


def test_flashcards_llm_validation(accepted):
    llm = FakeLLM(lambda p, s: {"cards": [
        {"front": "What does Earth orbit?", "back": "The Sun", "sources": [3]},
        {"front": "No source", "back": "x", "sources": [42]},
        {"front": "", "back": "empty", "sources": [1]},
    ]})
    out = make_flashcards(accepted, llm)
    assert out["mode"] == "llm" and len(out["cards"]) == 1


# ---------------------------------------------------------------- quiz


def test_rule_quiz_is_answerable(accepted):
    out = make_quiz(accepted, n=3)
    assert out["mode"] == "rules" and len(out["questions"]) == 3
    for q in out["questions"]:
        assert q["options"][q["answer_index"]].lower() in q["explanation"].lower()
        assert len(set(q["options"])) == len(q["options"]) >= 3


def test_validate_question():
    ok = {"question": "Q?", "options": ["a", "b", "c", "d"], "answer_index": 2, "sources": [1]}
    assert validate_question(ok, 1)
    assert not validate_question({**ok, "answer_index": 9}, 1)
    assert not validate_question({**ok, "options": ["a", "a", "b", "c"]}, 1)
    assert not validate_question({**ok, "sources": [5]}, 1)


def test_llm_quiz_falls_back_when_invalid(accepted):
    out = make_quiz(accepted, FakeLLM(lambda p, s: {"questions": [{"question": "bad"}]}))
    assert out["mode"] == "rules"


def test_grade():
    qs = [{"answer_index": 0}, {"answer_index": 1}]
    assert grade(qs, [0, None])["correct"] == 1
