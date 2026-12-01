"""
Persistent note library (SQLite).

Every saved sentence keeps its note, position, raw OCR text, reliability
and review status, so anything generated later (answers, flashcards,
quizzes) can cite the exact line it came from.

Review status:
    accepted - confirmed by the user (or auto-ACCEPTed by the pipeline)
    pending  - VERIFY/ASK sentences the user has not reviewed yet
    rejected - kept for the record, never used for study material
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import date, datetime, timezone
from typing import Iterable, Optional, Sequence

import numpy as np

from app.srs import CardState, is_mature, sm2

STATUSES = ("accepted", "pending", "rejected")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    image_path TEXT,
    llm TEXT
);
CREATE TABLE IF NOT EXISTS sentences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id INTEGER NOT NULL REFERENCES notes(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    text TEXT NOT NULL,
    raw_text TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    action TEXT,
    reliability REAL,
    triples TEXT,
    embedding BLOB,
    section TEXT
);
CREATE INDEX IF NOT EXISTS idx_sentences_note ON sentences(note_id);

-- Adaptive revision
CREATE TABLE IF NOT EXISTS cards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sentence_id INTEGER NOT NULL REFERENCES sentences(id) ON DELETE CASCADE,
    front TEXT NOT NULL,
    back TEXT NOT NULL,
    ease REAL NOT NULL DEFAULT 2.5,
    interval INTEGER NOT NULL DEFAULT 0,
    repetitions INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    due TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE (sentence_id, front)
);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id INTEGER NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
    grade INTEGER NOT NULL,
    reviewed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sentence_id INTEGER NOT NULL REFERENCES sentences(id) ON DELETE CASCADE,
    correct INTEGER NOT NULL,
    answered_at TEXT NOT NULL
);
"""


def default_status(action: Optional[str]) -> str:
    return "accepted" if action == "ACCEPT" else "pending"


class NoteStore:

    def __init__(self, path: str, embedder):
        self.path = path
        self.embedder = embedder
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add columns introduced after the first release to old databases."""
        columns = {r["name"] for r in self.conn.execute("PRAGMA table_info(sentences)")}
        if "section" not in columns:
            with self.conn:
                self.conn.execute("ALTER TABLE sentences ADD COLUMN section TEXT")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _embed_one(self, text: str) -> bytes:
        return np.asarray(self.embedder.embed([text])[0], dtype=np.float32).tobytes()

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        d = dict(row)
        d.pop("embedding", None)
        if d.get("triples"):
            d["triples"] = json.loads(d["triples"])
        return d

    # ------------------------------------------------------------------
    # Notes
    # ------------------------------------------------------------------

    def add_note(
        self,
        title: str,
        sentences: Sequence[dict],
        image_path: Optional[str] = None,
        llm: Optional[str] = None,
    ) -> int:
        """
        sentences: dicts with at least "text"; optional "raw_text",
        "status", "action", "reliability_score", "triples".
        """

        texts = [s["text"] for s in sentences]
        vectors = self.embedder.embed(texts) if texts else []

        with self.conn:
            cur = self.conn.execute(
                "INSERT INTO notes (title, created_at, image_path, llm) VALUES (?, ?, ?, ?)",
                (title, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 image_path, llm),
            )
            note_id = cur.lastrowid

            for position, (s, vec) in enumerate(zip(sentences, vectors)):
                status = s.get("status") or default_status(s.get("action"))
                if status not in STATUSES:
                    raise ValueError(f"Unknown status {status!r}")
                self.conn.execute(
                    """INSERT INTO sentences
                       (note_id, position, text, raw_text, status, action,
                        reliability, triples, embedding, section)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        note_id, position, s["text"], s.get("raw_text"),
                        status, s.get("action"), s.get("reliability_score"),
                        json.dumps(s.get("triples") or []),
                        np.asarray(vec, dtype=np.float32).tobytes(),
                        s.get("section"),
                    ),
                )
        return note_id

    def list_notes(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT n.*,
                      COUNT(s.id) AS n_sentences,
                      SUM(s.status = 'accepted') AS n_accepted,
                      SUM(s.status = 'pending') AS n_pending
               FROM notes n LEFT JOIN sentences s ON s.note_id = n.id
               GROUP BY n.id ORDER BY n.id DESC"""
        ).fetchall()
        return [dict(r) for r in rows]

    def rename_note(self, note_id: int, title: str) -> None:
        with self.conn:
            self.conn.execute("UPDATE notes SET title = ? WHERE id = ?", (title, note_id))

    def delete_note(self, note_id: int) -> None:
        with self.conn:
            self.conn.execute("DELETE FROM notes WHERE id = ?", (note_id,))

    # ------------------------------------------------------------------
    # Sentences
    # ------------------------------------------------------------------

    def get_sentences(
        self,
        note_ids: Optional[Iterable[int]] = None,
        statuses: Optional[Iterable[str]] = ("accepted",),
    ) -> list[dict]:
        query = (
            "SELECT s.*, n.title AS note_title FROM sentences s "
            "JOIN notes n ON n.id = s.note_id WHERE 1=1"
        )
        params: list = []
        if note_ids is not None:
            ids = list(note_ids)
            if not ids:
                return []
            query += f" AND s.note_id IN ({','.join('?' * len(ids))})"
            params += ids
        if statuses is not None:
            sts = list(statuses)
            query += f" AND s.status IN ({','.join('?' * len(sts))})"
            params += sts
        query += " ORDER BY s.note_id, s.position"
        return [self._row(r) for r in self.conn.execute(query, params).fetchall()]

    def update_sentence(
        self,
        sentence_id: int,
        text: Optional[str] = None,
        status: Optional[str] = None,
    ) -> None:
        if status is not None and status not in STATUSES:
            raise ValueError(f"Unknown status {status!r}")
        with self.conn:
            if text is not None:
                self.conn.execute(
                    "UPDATE sentences SET text = ?, embedding = ? WHERE id = ?",
                    (text, self._embed_one(text), sentence_id),
                )
            if status is not None:
                self.conn.execute(
                    "UPDATE sentences SET status = ? WHERE id = ?",
                    (status, sentence_id),
                )

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        k: int = 5,
        note_ids: Optional[Iterable[int]] = None,
        statuses: Optional[Iterable[str]] = ("accepted",),
    ) -> list[dict]:
        """Cosine-similarity search. Returns sentence dicts with a 'score'."""

        sql = (
            "SELECT s.*, n.title AS note_title FROM sentences s "
            "JOIN notes n ON n.id = s.note_id WHERE s.embedding IS NOT NULL"
        )
        params: list = []
        if note_ids is not None:
            ids = list(note_ids)
            if not ids:
                return []
            sql += f" AND s.note_id IN ({','.join('?' * len(ids))})"
            params += ids
        if statuses is not None:
            sts = list(statuses)
            sql += f" AND s.status IN ({','.join('?' * len(sts))})"
            params += sts

        rows = self.conn.execute(sql, params).fetchall()
        if not rows:
            return []

        matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        q = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
        scores = matrix @ q

        order = np.argsort(-scores)[:k]
        results = []
        for i in order:
            d = self._row(rows[i])
            d["score"] = float(scores[i])
            results.append(d)
        return results

    # ------------------------------------------------------------------
    # Flashcards (spaced repetition)
    # ------------------------------------------------------------------

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    def add_cards(self, cards: Sequence[dict], today: Optional[date] = None) -> int:
        """
        cards: dicts with "front", "back", "sentence_id". Duplicates (same
        front for the same sentence) are ignored. Returns how many were added.
        """
        today = today or date.today()
        added = 0
        with self.conn:
            for c in cards:
                cur = self.conn.execute(
                    """INSERT OR IGNORE INTO cards (sentence_id, front, back, due, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (c["sentence_id"], c["front"], c["back"], today.isoformat(), self._now()),
                )
                added += cur.rowcount
        return added

    def get_cards(
        self,
        note_ids: Optional[Iterable[int]] = None,
        due_only: bool = False,
        today: Optional[date] = None,
        limit: Optional[int] = None,
    ) -> list[dict]:
        today = today or date.today()
        sql = (
            "SELECT c.*, s.text AS sentence, s.note_id, n.title AS note_title "
            "FROM cards c JOIN sentences s ON s.id = c.sentence_id "
            "JOIN notes n ON n.id = s.note_id WHERE s.status = 'accepted'"
        )
        params: list = []
        if note_ids is not None:
            ids = list(note_ids)
            if not ids:
                return []
            sql += f" AND s.note_id IN ({','.join('?' * len(ids))})"
            params += ids
        if due_only:
            sql += " AND c.due <= ?"
            params.append(today.isoformat())
        sql += " ORDER BY c.due, c.id"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def review_card(self, card_id: int, grade: int, today: Optional[date] = None) -> dict:
        today = today or date.today()
        row = self.conn.execute("SELECT * FROM cards WHERE id = ?", (card_id,)).fetchone()
        if row is None:
            raise KeyError(card_id)
        state = CardState(row["ease"], row["interval"], row["repetitions"], row["lapses"],
                          date.fromisoformat(row["due"]))
        new = sm2(state, grade, today)
        with self.conn:
            self.conn.execute(
                """UPDATE cards SET ease = ?, interval = ?, repetitions = ?, lapses = ?, due = ?
                   WHERE id = ?""",
                (new.ease, new.interval, new.repetitions, new.lapses, new.due.isoformat(), card_id),
            )
            self.conn.execute(
                "INSERT INTO reviews (card_id, grade, reviewed_at) VALUES (?, ?, ?)",
                (card_id, grade, self._now()),
            )
        return {"interval": new.interval, "due": new.due.isoformat(), "ease": new.ease}

    # ------------------------------------------------------------------
    # Quiz history and progress
    # ------------------------------------------------------------------

    def log_quiz_attempts(self, results: Sequence[tuple[int, bool]]) -> None:
        """results: (sentence_id, correct) pairs."""
        with self.conn:
            self.conn.executemany(
                "INSERT INTO quiz_attempts (sentence_id, correct, answered_at) VALUES (?, ?, ?)",
                [(sid, int(ok), self._now()) for sid, ok in results],
            )

    def sentence_stats(self, note_ids: Optional[Iterable[int]] = None) -> dict:
        """sentence id -> {"attempts", "correct", "ease"} (ease = mean card ease)."""
        sql = """
            SELECT s.id,
                   (SELECT COUNT(*) FROM quiz_attempts q WHERE q.sentence_id = s.id) AS attempts,
                   (SELECT COALESCE(SUM(correct), 0) FROM quiz_attempts q WHERE q.sentence_id = s.id) AS correct,
                   (SELECT AVG(ease) FROM cards c WHERE c.sentence_id = s.id) AS ease
            FROM sentences s WHERE s.status = 'accepted'"""
        params: list = []
        if note_ids is not None:
            ids = list(note_ids)
            if not ids:
                return {}
            sql += f" AND s.note_id IN ({','.join('?' * len(ids))})"
            params += ids
        return {
            r["id"]: {"attempts": r["attempts"], "correct": r["correct"], "ease": r["ease"]}
            for r in self.conn.execute(sql, params).fetchall()
        }

    def progress(self, note_ids: Optional[Iterable[int]] = None, today: Optional[date] = None) -> dict:
        today = today or date.today()
        cards = self.get_cards(note_ids)
        stats = self.sentence_stats(note_ids)
        attempts = sum(s["attempts"] for s in stats.values())
        correct = sum(s["correct"] for s in stats.values())
        return {
            "cards": len(cards),
            "due": sum(c["due"] <= today.isoformat() for c in cards),
            "mature": sum(is_mature(CardState(interval=c["interval"])) for c in cards),
            "quiz_attempts": attempts,
            "quiz_accuracy": correct / attempts if attempts else None,
            "sentences_practised": sum(1 for s in stats.values() if s["attempts"]),
            "sentences": len(stats),
        }
