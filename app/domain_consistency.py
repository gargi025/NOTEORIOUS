"""
Domain / world-knowledge consistency.

Two implementations share one result shape:

    {"verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE",
     "score": 1.0 | 0.0 | 0.5,
     "consistent": bool,           # False only when CONTRADICTED
     "explanation": str,
     "conflicts": [...],
     "checker": "rules" | "llm (...)"}

* `RuleDomainChecker` - the original Solar System prototype. It now only
  judges statements it actually knows about; anything outside its small
  vocabulary is UNVERIFIABLE (neutral) instead of a forced VERIFY.
* `LLMFactChecker` - asks the local LLM whether the statement is supported
  by general knowledge. This makes the check work for any subject.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

from app.extraction import Triple
from app.kg_consistency import is_functional
from app.llm import LLMError

SCORES = {"SUPPORTED": 1.0, "UNVERIFIABLE": 0.5, "CONTRADICTED": 0.0}


def _result(verdict, explanation, checker, conflicts=None):
    return {
        "verdict": verdict,
        "score": SCORES[verdict],
        "consistent": verdict != "CONTRADICTED",
        "explanation": explanation,
        "conflicts": conflicts or [],
        "checker": checker,
    }


# ---------------------------------------------------------------------------
# Rule-based fallback (Solar System prototype)
# ---------------------------------------------------------------------------

KNOWN_ENTITIES = {
    "sun", "star", "earth", "moon", "mercury", "venus", "mars",
    "jupiter", "saturn", "uranus", "neptune", "planet",
}

EXPECTED_RELATIONS = {
    ("sun", "is", "star"),
    ("mercury", "first planet from", "sun"),
    ("venus", "second planet from", "sun"),
    ("earth", "third planet from", "sun"),
    ("mars", "fourth planet from", "sun"),
    ("jupiter", "fifth planet from", "sun"),
    ("saturn", "sixth planet from", "sun"),
    ("uranus", "seventh planet from", "sun"),
    ("neptune", "eighth planet from", "sun"),
    ("earth", "revolves around", "sun"),
    ("earth", "orbits", "sun"),
    ("mars", "revolves around", "sun"),
    ("mars", "orbits", "sun"),
    ("moon", "revolves around", "earth"),
    ("moon", "orbits", "earth"),
    ("earth", "has", "moon"),
}


def normalize(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"^(the|a|an)\s+", "", text)
    return re.sub(r"\s+", " ", text)


class RuleDomainChecker:

    name = "rules"

    def check(
        self, sentence: str, triples: Sequence[Triple], context: str = ""
    ) -> dict:
        for t in triples:
            s, r, o = normalize(t.subject), normalize(t.relation), normalize(t.object)

            if (s, r, o) in EXPECTED_RELATIONS:
                return _result("SUPPORTED", f"Matches known fact: {s} {r} {o}.", self.name)

            if s in KNOWN_ENTITIES and is_functional(r):
                expected = [eo for es, er, eo in EXPECTED_RELATIONS if es == s and er == r]
                if expected and o not in expected:
                    return _result(
                        "CONTRADICTED",
                        f"Reference says {s} {r} {expected[0]}, not {o}.",
                        self.name,
                        [{
                            "type": "DOMAIN_RELATION_CONFLICT",
                            "source": s, "relation": r,
                            "target": o, "expected_target": expected[0],
                        }],
                    )

            # Positional facts are unique per object as well:
            # "Mars is the third planet from the Sun" is wrong.
            expected_subjects = [es for es, er, eo in EXPECTED_RELATIONS if er == r and eo == o]
            if expected_subjects and s not in expected_subjects and "planet from" in r:
                return _result(
                    "CONTRADICTED",
                    f"Reference says {expected_subjects[0]} is the {r} {o}.",
                    self.name,
                    [{
                        "type": "DOMAIN_RELATION_CONFLICT",
                        "source": s, "relation": r,
                        "target": o, "expected_source": expected_subjects[0],
                    }],
                )

        return _result("UNVERIFIABLE", "Outside the built-in reference set.", self.name)


# ---------------------------------------------------------------------------
# LLM fact checker
# ---------------------------------------------------------------------------

_FC_SYSTEM = (
    "You are a careful teaching assistant checking statements from a "
    "student's notes against well-established textbook knowledge. Be "
    "conservative: only say CONTRADICTED when the statement is clearly "
    "false, and UNVERIFIABLE when it is opinion, too vague, or depends "
    "on context you do not have."
)

_FC_PROMPT = """Statement from the notes: "{sentence}"
{context_block}
Is this statement correct according to standard textbook knowledge?

Return JSON:
{{"verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE",
  "explanation": "one short sentence",
  "correction": "the corrected statement if CONTRADICTED, otherwise empty"}}"""


class LLMFactChecker:

    def __init__(self, llm, fallback: Optional[RuleDomainChecker] = None):
        self.llm = llm
        self.fallback = fallback or RuleDomainChecker()
        self.name = f"llm ({llm.name})"

    def check(
        self,
        sentence: str,
        triples: Sequence[Triple],
        context: str = "",
    ) -> dict:
        context_block = (
            f"\nOther lines from the same page (for topic only): {context[:800]}\n"
            if context else ""
        )
        try:
            data = self.llm.generate_json(
                _FC_PROMPT.format(sentence=sentence, context_block=context_block),
                system=_FC_SYSTEM,
            )
        except LLMError:
            return self.fallback.check(sentence, triples)

        result = _verdict_result(data, sentence, self.name)
        return result or self.fallback.check(sentence, triples)


_FC_BATCH_PROMPT = """Statements from one page of a student's notes:
{numbered}

For each statement, decide whether it is correct according to standard textbook knowledge. Judge each statement on its own; other statements on the page may themselves be wrong.

Return JSON:
{{"results": [{{"id": 1, "verdict": "SUPPORTED" | "CONTRADICTED" | "UNVERIFIABLE", "explanation": "one short sentence", "correction": "corrected statement if CONTRADICTED, else empty"}}, ...]}} with one entry per statement id."""

FC_BATCH_SIZE = 15


def _verdict_result(data, sentence: str, checker_name: str) -> Optional[dict]:
    if not isinstance(data, dict):
        return None
    verdict = str(data.get("verdict", "")).strip().upper()
    if verdict not in SCORES:
        verdict = "UNVERIFIABLE"
    correction = str(data.get("correction", "") or "").strip()
    conflicts = []
    if verdict == "CONTRADICTED":
        conflicts.append({"type": "FACT_CHECK_CONFLICT", "statement": sentence,
                          "correction": correction})
    result = _result(verdict, str(data.get("explanation", "")).strip(), checker_name, conflicts)
    result["correction"] = correction
    return result


def check_batch(checker, sentences: list[str], triples: list, context: str = "") -> list[dict]:
    """
    Fact-check a page in a few LLM calls (FC_BATCH_SIZE statements each)
    instead of one call per statement. Statements missing from the answer
    are checked individually.
    """
    if not isinstance(checker, LLMFactChecker):
        return [checker.check(s, t, context) for s, t in zip(sentences, triples)]

    out: list[dict] = []
    for start in range(0, len(sentences), FC_BATCH_SIZE):
        chunk = sentences[start:start + FC_BATCH_SIZE]
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(chunk))
        by_id: dict[int, dict] = {}
        try:
            data = checker.llm.generate_json(_FC_BATCH_PROMPT.format(numbered=numbered),
                                             system=_FC_SYSTEM)
            for entry in (data.get("results", []) if isinstance(data, dict) else data) or []:
                if isinstance(entry, dict):
                    try:
                        by_id[int(entry.get("id"))] = entry
                    except (TypeError, ValueError):
                        continue
        except LLMError:
            pass
        for i, sentence in enumerate(chunk, start=1):
            result = _verdict_result(by_id.get(i), sentence, checker.name)
            out.append(result or checker.check(sentence, triples[start + i - 1], context))
    return out


def get_domain_checker(llm=None):
    from app.config import settings

    if llm is not None and settings.llm_fact_check:
        return LLMFactChecker(llm)
    return RuleDomainChecker()


def check_domain_consistency(graph, candidate_text, builder):
    """Backwards-compatible entry point (rules only)."""

    extractor = getattr(builder, "extractor", None)
    triples = extractor.extract(candidate_text) if extractor else []
    return RuleDomainChecker().check(candidate_text, triples)
