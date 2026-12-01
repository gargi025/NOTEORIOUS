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
from datetime import datetime, timezone
from typing import Iterable, Optional, Sequence

import numpy as np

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
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_sentences_note ON sentences(note_id);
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
                        reliability, triples, embedding)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        note_id, position, s["text"], s.get("raw_text"),
                        status, s.get("action"), s.get("reliability_score"),
                        json.dumps(s.get("triples") or []),
                        np.asarray(vec, dtype=np.float32).tobytes(),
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
