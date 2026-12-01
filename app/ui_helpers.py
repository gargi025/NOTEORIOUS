"""Small pure helpers used by the Streamlit UI (kept here so they can be tested)."""

import re
from typing import Sequence


def apply_suggestions(text: str, blocked: Sequence[dict]) -> str:
    """Apply LLM word suggestions the guard held back, once the user agrees."""
    for b in blocked:
        old, new = b.get("from", ""), b.get("to", "")
        if not old or not new:
            continue
        text = re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", new, text, count=1)
    return text
