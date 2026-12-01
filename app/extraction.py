"""
Relation extraction: sentence -> (subject, relation, object) triples.

`RuleBasedExtractor` is the single source of truth for the regex patterns
(previously duplicated in knowledge.py and kg_consistency.py).
`LLMExtractor` asks the local LLM for triples and falls back to the rules
when the model is unavailable or returns nothing usable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from app.llm import LLMError


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    object: str
    source: str = "rule"  # "rule" or "llm"

    def key(self) -> tuple[str, str, str]:
        return (
            self.subject.lower(),
            self.relation.lower(),
            self.object.lower(),
        )


def clean_entity(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^[^\w]+|[^\w]+$", "", text)
    text = re.sub(r"^(the|a|an)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_relation(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text.strip(" .,:;")


# Order matters: most specific first, generic "X is Y" last.
_PATTERNS: list[tuple[re.Pattern, callable]] = [
    # X is the [property] from Y   (Earth is the third planet from the Sun)
    (
        re.compile(
            r"^(.*?)\s+is\s+the\s+(.*?)\s+from\s+(?:the\s+)?(.+?)\.?$",
            re.IGNORECASE,
        ),
        lambda m: (m.group(1), m.group(2) + " from", m.group(3)),
    ),
    # X revolves around Y / X orbits Y
    (
        re.compile(
            r"^(.*?)\s+(revolves around|orbits)\s+(.+?)\.?$",
            re.IGNORECASE,
        ),
        lambda m: (m.group(1), m.group(2), m.group(3)),
    ),
    # X is part of / made of / located in / called / known as Y, X means Y
    (
        re.compile(
            r"^(.*?)\s+(is part of|are part of|is made of|are made of|"
            r"is located in|is found in|are found in|is called|are called|"
            r"is known as|means|refers to)\s+(.+?)\.?$",
            re.IGNORECASE,
        ),
        lambda m: (m.group(1), re.sub(r"^are ", "is ", m.group(2).lower()), m.group(3)),
    ),
    # X <verb> Y for common textbook verbs
    (
        re.compile(
            r"^(.*?)\s+(contains?|consists? of|produces?|causes?|includes?|"
            r"requires?|converts?|absorbs?|releases?|stores?|controls?|"
            r"protects?|transports?|makes?|forms?|uses?|needs?|depends on)\s+(.+?)\.?$",
            re.IGNORECASE,
        ),
        lambda m: (m.group(1), _base_verb(m.group(2)), m.group(3)),
    ),
    # X has Y
    (
        re.compile(r"^(.*?)\s+(?:has|have)\s+(.+?)\.?$", re.IGNORECASE),
        lambda m: (m.group(1), "has", m.group(2)),
    ),
    # X is Y / X are Y
    (
        re.compile(r"^(.*?)\s+(?:is|are)\s+(.+?)\.?$", re.IGNORECASE),
        lambda m: (m.group(1), "is", m.group(2)),
    ),
    # Note-style definitions:  X: Y   X - Y   X → Y   X = Y
    (
        re.compile(r"^([^:=–—→-]{1,40}?)\s*(?::|–|—|→|\s-\s)\s*(.+?)\.?$"),
        lambda m: (m.group(1), "is", m.group(2)),
    ),
    (
        re.compile(r"^([^=]{1,40}?)\s*=\s*(.+?)\.?$"),
        lambda m: (m.group(1), "equals", m.group(2)),
    ),
]


def _base_verb(verb: str) -> str:
    """'contains' -> 'contains', 'contain' -> 'contains' (3rd person form)."""
    verb = verb.lower()
    head, _, rest = verb.partition(" ")
    if not head.endswith("s") and head not in {"depends"}:
        head = head + ("es" if head.endswith(("sh", "ch", "x")) else "s")
    return f"{head} {rest}".strip()


class RuleBasedExtractor:

    name = "rules"

    def extract(self, sentence: str) -> list[Triple]:
        sentence = sentence.strip()

        for pattern, build in _PATTERNS:
            match = pattern.match(sentence)
            if not match:
                continue

            subject, relation, obj = build(match)
            subject, obj = clean_entity(subject), clean_entity(obj)

            # A subject that is itself a clause ("Sun is the star that")
            # means a later verb matched; try the next pattern instead.
            if (not subject or not obj or len(subject.split()) > 6
                    or re.search(r"\b(is|are|that|which)\b", subject, re.IGNORECASE)):
                continue
            return [Triple(subject, clean_relation(relation), obj, "rule")]

        return []


_LLM_SYSTEM = (
    "You extract knowledge-graph triples from short sentences taken from a "
    "student's handwritten notes. Only use information stated in the "
    "sentence. Never add outside knowledge."
)

_LLM_PROMPT = """Extract every factual (subject, relation, object) triple from the sentence.

Rules:
- subject and object are short noun phrases copied from the sentence (drop leading "the", "a", "an").
- relation is a short lowercase verb phrase, e.g. "is", "has", "orbits", "third planet from", "produces", "is part of".
- If the sentence states no fact, return an empty list.

Return JSON: {{"triples": [{{"subject": "...", "relation": "...", "object": "..."}}]}}

Sentence: {sentence}"""


class LLMExtractor:

    def __init__(self, llm, fallback: Optional[RuleBasedExtractor] = None):
        self.llm = llm
        self.fallback = fallback or RuleBasedExtractor()
        self.name = f"llm ({llm.name})"

    def extract(self, sentence: str) -> list[Triple]:
        try:
            data = self.llm.generate_json(
                _LLM_PROMPT.format(sentence=sentence.strip()),
                system=_LLM_SYSTEM,
            )
        except LLMError:
            return self.fallback.extract(sentence)

        items = data.get("triples", []) if isinstance(data, dict) else data
        triples = _parse_triples(items, sentence)
        return triples or self.fallback.extract(sentence)


_LLM_BATCH_PROMPT = """Extract every factual (subject, relation, object) triple from each numbered sentence.

Rules:
- subject and object are short noun phrases copied from that sentence (drop leading "the", "a", "an").
- relation is a short lowercase verb phrase, e.g. "is", "has", "orbits", "third planet from", "produces", "is part of".
- Use only what the sentence states. A sentence with no fact gets an empty list.

Sentences:
{numbered}

Return JSON: {{"results": [{{"id": 1, "triples": [{{"subject": "...", "relation": "...", "object": "..."}}]}}, ...]}} with one entry per sentence id."""

BATCH_SIZE = 15


def _parse_triples(items, sentence: str) -> list[Triple]:
    triples: list[Triple] = []
    seen = set()
    lowered = sentence.lower()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        subject = clean_entity(str(item.get("subject", "")))
        relation = clean_relation(str(item.get("relation", "")))
        obj = clean_entity(str(item.get("object", "")))
        if not (subject and relation and obj):
            continue
        # Grounding guard: entities must appear in the sentence.
        if subject.lower() not in lowered or obj.lower() not in lowered:
            continue
        triple = Triple(subject, relation, obj, "llm")
        if triple.key() not in seen:
            seen.add(triple.key())
            triples.append(triple)
    return triples


def extract_batch(extractor, sentences: list[str]) -> list[list[Triple]]:
    """
    One LLM call per BATCH_SIZE sentences instead of one per sentence
    (free API tiers are rate-limited). Sentences the model skips or answers
    with nothing usable fall back to the regex rules.
    """
    if not isinstance(extractor, LLMExtractor):
        return [extractor.extract(s) for s in sentences]

    out: list[list[Triple]] = []
    for start in range(0, len(sentences), BATCH_SIZE):
        chunk = sentences[start:start + BATCH_SIZE]
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(chunk))
        by_id: dict[int, list] = {}
        try:
            data = extractor.llm.generate_json(
                _LLM_BATCH_PROMPT.format(numbered=numbered), system=_LLM_SYSTEM,
            )
            for entry in (data.get("results", []) if isinstance(data, dict) else data) or []:
                if isinstance(entry, dict):
                    try:
                        by_id[int(entry.get("id"))] = entry.get("triples", [])
                    except (TypeError, ValueError):
                        continue
        except LLMError:
            pass
        for i, sentence in enumerate(chunk, start=1):
            triples = _parse_triples(by_id.get(i), sentence)
            out.append(triples or extractor.fallback.extract(sentence))
    return out


def get_extractor(llm=None):
    from app.config import settings

    if llm is not None and settings.llm_relation_extraction:
        return LLMExtractor(llm)
    return RuleBasedExtractor()
