"""
LLM-assisted OCR post-correction, with guards against changing meaning.

TrOCR often produces near-misses ("Earth revolves around the seen"). The
LLM proposes corrections using the surrounding lines, but a student's notes
may contain genuine mistakes ("Earth revolves around the Moon") that the
app must flag, not silently fix. So every word the LLM wants to change is
checked, and the change is kept only if the OCR evidence allows it:

  * TrOCR was unsure about that word (low word confidence), or
  * the original is not a real word (e.g. "Mitrochondria"), or
  * the replacement is spelling-sized (characters mostly shared).

A confidently read, correctly spelled word is never replaced by a
different word: that would be a change of content, not of recognition.
The LLM may not add words, and the line's final punctuation stays as read
(headings must not gain a full stop). Blocked suggestions are recorded so
the UI can show them, and the raw OCR text is always kept.
"""

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Optional, Sequence

from app.llm import LLMError

LOW_CONFIDENCE = 0.6        # word confidence below which TrOCR counts as unsure
SPELLING_SIMILARITY = 0.6   # character similarity of a spelling-sized fix

_SYSTEM = (
    "You fix handwriting-recognition (OCR) mistakes in a student's notes. "
    "Only correct words that were clearly misread (misspellings, garbled "
    "letters). The notes may contain FACTUAL mistakes made by the student: "
    "never correct facts, never change a correctly spelled word into a "
    "different word, never fix grammar, never add or remove punctuation, "
    "never add words."
)

_PROMPT = """These lines were read by OCR from one page of handwritten notes, in order:
{numbered}

Return the same lines with only OCR misreadings fixed. A line may continue the sentence from the previous line, so read neighbouring lines together. If a line is already plausible, return it unchanged, even if the statement is false.

Return JSON: {{"lines": ["line 1", "line 2", ...]}} with exactly {n} lines."""


def change_ratio(a: str, b: str) -> float:
    return 1.0 - SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


@lru_cache(maxsize=1)
def english_words() -> frozenset:
    """System word list (present on macOS and most Linux desktops)."""
    for path in ("/usr/share/dict/words", "/usr/dict/words",
                 "/usr/share/dict/web2", "/usr/share/dict/american-english"):
        if os.path.exists(path):
            with open(path, encoding="utf-8", errors="ignore") as f:
                return frozenset(w.strip().lower() for w in f if w.strip())
    return frozenset()


def _is_word(token: str, words: frozenset) -> Optional[bool]:
    """True/False if the dictionary can tell, None if no dictionary."""
    if not words:
        return None
    t = _norm(token)
    if not t or t.isdigit():
        return True
    if t in words:
        return True
    for suffix in ("s", "es", "ed", "ing", "ly"):        # simple inflections
        if t.endswith(suffix) and t[: -len(suffix)] in words:
            return True
    return False


def align_confidences(raw_words: Sequence[str], ocr_words: Sequence[dict]) -> list[Optional[float]]:
    """Map TrOCR word confidences onto the whitespace-split raw text."""
    if not ocr_words:
        return [None] * len(raw_words)
    if len(ocr_words) == len(raw_words):
        return [w.get("confidence") for w in ocr_words]
    out, j = [], 0
    for word in raw_words:                       # match by text, in order
        conf = None
        for k in range(j, len(ocr_words)):
            if _norm(ocr_words[k].get("text", "")) == _norm(word):
                conf, j = ocr_words[k].get("confidence"), k + 1
                break
        out.append(conf)
    return out


def change_allowed(original: str, replacement: str, confidence: Optional[float],
                   words: frozenset) -> bool:
    if _norm(original) == _norm(replacement):
        return True                                   # case / punctuation only
    if confidence is not None and confidence < LOW_CONFIDENCE:
        return True                                   # OCR was unsure
    if _is_word(original, words) is False:
        return True                                   # original is not a word
    a, b = _norm(original), _norm(replacement)
    return bool(a and b) and SequenceMatcher(None, a, b).ratio() >= SPELLING_SIMILARITY


def guarded_merge(raw: str, proposed: str, confidences: Sequence[Optional[float]],
                  words: frozenset) -> tuple[str, list[dict]]:
    """
    Apply the LLM's word changes that pass `change_allowed`; keep the raw
    words elsewhere. Returns (text, blocked_changes).
    """
    raw_words, new_words = raw.split(), proposed.split()
    confidences = list(confidences) + [None] * (len(raw_words) - len(confidences))
    blocked: list[dict] = []
    out: list[str] = []
    ops = SequenceMatcher(None, [_norm(w) for w in raw_words],
                          [_norm(w) for w in new_words], autojunk=False).get_opcodes()

    for tag, i1, i2, j1, j2 in ops:
        old, new = raw_words[i1:i2], new_words[j1:j2]
        if tag == "equal":
            out.extend(new)                           # may differ in case only
        elif tag == "insert":
            if all(not _norm(w) for w in new):
                out.extend(new)                       # punctuation-only tokens
            else:
                blocked.append({"from": "", "to": " ".join(new), "reason": "added words"})
        elif tag == "delete":
            removable = all(
                not _norm(w) or (c is not None and c < LOW_CONFIDENCE) or _is_word(w, words) is False
                for w, c in zip(old, confidences[i1:i2])
            )
            if not removable:
                out.extend(old)
                blocked.append({"from": " ".join(old), "to": "", "reason": "removed words"})
        else:  # replace
            if len(old) == len(new):
                for w_old, w_new, c in zip(old, new, confidences[i1:i2]):
                    if change_allowed(w_old, w_new, c, words):
                        out.append(w_new)
                    else:
                        out.append(w_old)
                        blocked.append({"from": w_old, "to": w_new,
                                        "reason": "confidently read word", "confidence": c})
            else:
                joined_old, joined_new = " ".join(old), " ".join(new)
                conf = min((c for c in confidences[i1:i2] if c is not None), default=None)
                if change_allowed(joined_old, joined_new, conf, words):
                    out.extend(new)                   # e.g. split / joined words
                else:
                    out.extend(old)
                    blocked.append({"from": joined_old, "to": joined_new,
                                    "reason": "confidently read words"})

    text = " ".join(out)

    # Final punctuation stays as read: the LLM must not turn a heading
    # ("Photosynthesis", "Cell:") into a sentence or vice versa.
    raw_tail = re.search(r"[.!?:;,]*$", raw.strip()).group(0)
    text = re.sub(r"[.!?:;,]+$", "", text.strip()) + raw_tail
    return text, blocked


class OCRCorrector:

    def __init__(self, llm, max_change: Optional[float] = None, words: Optional[frozenset] = None):
        from app.config import settings

        self.llm = llm
        self.max_change = max_change if max_change is not None else settings.max_correction_change
        self.words = english_words() if words is None else words

    def correct(
        self,
        lines: Sequence[str],
        word_confidences: Optional[Sequence[Sequence[dict]]] = None,
    ) -> list[dict]:
        """
        Returns one dict per input line:
            {"raw", "text", "corrected", "rejected", "blocked": [{"from","to","reason"}]}
        """
        results = [
            {"raw": line, "text": line, "corrected": False, "rejected": False, "blocked": []}
            for line in lines
        ]
        if not lines:
            return results
        word_confidences = word_confidences or [[] for _ in lines]

        numbered = "\n".join(f"{i + 1}. {line}" for i, line in enumerate(lines))
        try:
            data = self.llm.generate_json(
                _PROMPT.format(numbered=numbered, n=len(lines)), system=_SYSTEM,
            )
        except LLMError:
            return results

        corrected = data.get("lines") if isinstance(data, dict) else data
        if not isinstance(corrected, list) or len(corrected) != len(lines):
            return results  # misaligned output; trust nothing

        for result, new, ocr_words in zip(results, corrected, word_confidences):
            new = str(new).strip()
            if re.match(r"^\d{1,3}\.\s", new):           # echoed numbering
                new = new.split(" ", 1)[1] if " " in new else ""
            if not new or new == result["raw"]:
                continue
            if change_ratio(result["raw"], new) > self.max_change:
                result["rejected"] = True
                continue

            confidences = align_confidences(result["raw"].split(), ocr_words)
            text, blocked = guarded_merge(result["raw"], new, confidences, self.words)
            result["blocked"] = blocked
            if text != result["raw"]:
                result["text"] = text
                result["corrected"] = True

        return results
