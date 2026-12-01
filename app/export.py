"""Export notes and study material to formats students already use."""

from __future__ import annotations

import csv
import io
from typing import Sequence


def note_to_markdown(title: str, sentences: Sequence[dict], include_pending: bool = True) -> str:
    """Saved note -> Markdown, grouped by section, with review markers."""

    lines = [f"# {title}", ""]
    section = object()
    for s in sentences:
        if s["status"] == "rejected" or (s["status"] == "pending" and not include_pending):
            continue
        if s.get("section") != section:
            section = s.get("section")
            if section:
                lines += ["", f"## {section}", ""]
        mark = "" if s["status"] == "accepted" else " _(unverified)_"
        lines.append(f"- {s['text']}{mark}")
    return "\n".join(lines).strip() + "\n"


def cards_to_anki_tsv(cards: Sequence[dict], tag: str = "noteorious") -> str:
    """
    Tab-separated "front<TAB>back<TAB>tags", importable in Anki via
    File > Import (fields separated by Tab, allow HTML off).
    """
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    for c in cards:
        writer.writerow([c["front"], c["back"], tag])
    return buf.getvalue()


def quiz_to_markdown(questions: Sequence[dict], with_answers: bool = True) -> str:
    lines = ["# Quiz", ""]
    for i, q in enumerate(questions, 1):
        lines.append(f"**{i}. {q['question']}**")
        for j, option in enumerate(q["options"]):
            lines.append(f"   {chr(65 + j)}. {option}")
        lines.append("")
    if with_answers:
        lines += ["---", "", "**Answers:** " + ", ".join(
            f"{i}-{chr(65 + q['answer_index'])}" for i, q in enumerate(questions, 1))]
    return "\n".join(lines) + "\n"
