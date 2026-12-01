"""
LLM-assisted OCR post-correction.

TrOCR frequently produces near-misses ("Earth revolves around the seen").
The LLM is asked to fix only obvious recognition errors using the
surrounding lines. Two safeguards keep it from rewriting the student's
notes:

  1. the raw OCR text is always kept alongside the correction;
  2. a correction that changes too many characters (see
     settings.max_correction_change) is rejected as a likely hallucination.
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Optional, Sequence

from app.llm import LLMError

_SYSTEM = (
    "You fix handwriting-recognition (OCR) mistakes. You never add, remove "
    "or change facts, and you never rephrase. You only correct words that "
    "are clearly misrecognised, using the neighbouring lines as context."
)

_PROMPT = """These lines were read by OCR from one page of handwritten notes, in order:
{numbered}

Correct OCR mistakes in each line. Keep line breaks and punctuation, keep the meaning, keep the wording when it is already plausible.

Return JSON: {{"lines": ["corrected line 1", "corrected line 2", ...]}} with exactly {n} lines."""


def change_ratio(a: str, b: str) -> float:
    return 1.0 - SequenceMatcher(None, a.lower(), b.lower()).ratio()


class OCRCorrector:

    def __init__(self, llm, max_change: Optional[float] = None):
        from app.config import settings

        self.llm = llm
        self.max_change = (
            max_change if max_change is not None else settings.max_correction_change
        )

    def correct(self, lines: Sequence[str]) -> list[dict]:
        """
        Returns one dict per input line:
            {"raw": str, "text": str, "corrected": bool, "rejected": bool}
        """

        results = [
            {"raw": line, "text": line, "corrected": False, "rejected": False}
            for line in lines
        ]
        if not lines:
            return results

        numbered = "\n".join(f"{i + 1}. {line}" for i, line in enumerate(lines))
        try:
            data = self.llm.generate_json(
                _PROMPT.format(numbered=numbered, n=len(lines)),
                system=_SYSTEM,
            )
        except LLMError:
            return results

        corrected = data.get("lines") if isinstance(data, dict) else data
        if not isinstance(corrected, list) or len(corrected) != len(lines):
            return results  # misaligned output; trust nothing

        for result, new in zip(results, corrected):
            new = str(new).strip()
            # Strip a "1. " prefix if the model echoed numbering.
            if new[:3].rstrip(". ").isdigit() and ". " in new[:4]:
                new = new.split(". ", 1)[1]
            if not new or new == result["raw"]:
                continue
            if change_ratio(result["raw"], new) > self.max_change:
                result["rejected"] = True
                continue
            result["text"] = new
            result["corrected"] = True

        return results
