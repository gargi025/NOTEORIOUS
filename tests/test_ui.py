"""
Smoke test of the Streamlit app using Streamlit's AppTest.

A fake `sentence_transformers` module is installed so no model download is
needed, Ollama is pointed at a dead port so the rule-based fallbacks run,
and the typed-text path is used so PaddleOCR/TrOCR are never loaded.
"""

import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.conftest import FakeEmbedder  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app" / "ui.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    fake = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, name):
            self._e = FakeEmbedder()

        def encode(self, texts, normalize_embeddings=True):
            return self._e.embed(texts)

    fake.SentenceTransformer = SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    from app import config, llm, semantic_consistency

    monkeypatch.setattr(config.settings, "db_path", str(tmp_path / "t.db"))
    monkeypatch.setattr(config.settings, "upload_dir", str(tmp_path / "up"))
    monkeypatch.setattr(config.settings, "ollama_url", "http://127.0.0.1:9")
    monkeypatch.setattr(config.settings, "preload_models", False)   # no OCR models in CI
    monkeypatch.setattr(semantic_consistency, "_embedder", None)
    llm._cached.clear()

    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def test_full_flow_typed_text(app):
    at = app
    at.radio[0].set_value("Typed text").run()
    at.text_area[0].input(
        "The Sun is a star.\nEarth revolves around the Sun.\n"
        "Earth revolves around the Moon.\nEarth has the Moon."
    ).run()
    next(b for b in at.button if b.label == "Analyse text").click().run()
    assert not at.exception, at.exception

    assert any("4 sentences" in s.value for s in at.success)
    assert any("ASK" in e.value or "Conflicts" in e.value for e in at.error) or at.warning

    # Accept everything except the contradiction, then save.
    at.radio(key="status_0").set_value("accepted")
    at.radio(key="status_1").set_value("accepted")
    at.radio(key="status_2").set_value("rejected")
    at.radio(key="status_3").set_value("accepted")
    at.text_input(key="edit_3").input("Earth has one Moon.")
    next(b for b in at.button if "Save" in b.label).click().run()
    assert not at.exception, at.exception
    assert any("Saved as note" in s.value for s in at.success)

    # Study: summary, flashcards and quiz in rule mode.
    for label in ("Generate summary", "Generate flashcards", "New quiz"):
        next(b for b in at.button if b.label == label).click().run()
        assert not at.exception, at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "**Earth**" in md                       # rule summary grouped by subject
    assert "orbits the Moon" not in md and "around Moon [" not in md  # rejected

    # Flashcards -> review deck -> spaced-repetition review.
    next(b for b in at.button if b.label == "Add to review deck").click().run()
    assert not at.exception, at.exception
    assert any("Added" in x.value for x in at.success)
    next(b for b in at.button if b.label == "Show answer").click().run()
    next(b for b in at.button if b.label == "Good").click().run()
    assert not at.exception, at.exception

    # Quiz: answer everything with the first option and submit; attempts are logged.
    for r in at.radio:
        if r.key and r.key.startswith("q_"):
            r.set_value(r.options[0])
    next(b for b in at.button if b.label == "Submit").click().run()
    assert not at.exception, at.exception
    assert any(m.label == "Score" for m in at.metric)
    from app.store import NoteStore
    from app import config
    store = NoteStore(config.settings.db_path, FakeEmbedder())
    assert store.progress()["quiz_attempts"] > 0
    assert any(c["repetitions"] == 1 for c in store.get_cards())   # one card reviewed

    # Ask: extractive answer with citations.
    at.chat_input[0].set_value("What does Earth revolve around?").run()
    assert not at.exception, at.exception
    reply = at.chat_message[-1].markdown[0].value
    assert "Earth revolves around the Sun" in reply
    assert "around the Moon" not in reply      # rejected line never retrieved


def test_models_preload_in_safe_order(tmp_path, monkeypatch):
    """TrOCR must load before PaddleOCR (the reverse hung on macOS)."""
    fake = types.ModuleType("sentence_transformers")

    class SentenceTransformer:
        def __init__(self, name):
            order.append("minilm")
            self._e = FakeEmbedder()

        def encode(self, texts, normalize_embeddings=True):
            return self._e.embed(texts)

    order = []
    fake.SentenceTransformer = SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)

    from app import config, line_detector, llm, ocr, semantic_consistency

    monkeypatch.setattr(ocr, "get_recognizer", lambda: order.append("trocr") or object())

    class FakeDetector:
        def __init__(self):
            order.append("paddle")

    monkeypatch.setattr(line_detector, "TextLineDetector", FakeDetector)
    monkeypatch.setattr(config.settings, "db_path", str(tmp_path / "t.db"))
    monkeypatch.setattr(config.settings, "ollama_url", "http://127.0.0.1:9")
    monkeypatch.setattr(config.settings, "preload_models", True)
    monkeypatch.setattr(semantic_consistency, "_embedder", None)
    llm._cached.clear()

    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    # MiniLM may already be cached by an earlier test in this process.
    assert order[:2] == ["trocr", "paddle"]
    assert "minilm" not in order or order.index("minilm") > 1
