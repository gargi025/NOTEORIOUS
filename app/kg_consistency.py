"""
Knowledge-graph consistency.

A candidate sentence is checked against a graph built from the *other*
sentences in the note (leave-one-out). Checking against a graph that
already contains the candidate made every sentence trivially consistent.

Only relations that can have a single value are treated as conflicting
when the target differs: "Earth orbits the Sun" vs "Earth orbits the Moon"
is a conflict, but "The Sun is a star" vs "The Sun is hot" is not.

Score:
    1.0  consistent and connected to other notes
    0.75 consistent but introduces only new concepts (no corroboration)
    0.0  conflicts with another statement
"""

from __future__ import annotations

import re
from typing import Sequence

import networkx as nx

from app.extraction import RuleBasedExtractor, Triple


# Relations where one subject has exactly one object.
FUNCTIONAL_RELATIONS = {
    "revolves around",
    "orbits",
    "is located in",
    "is the capital of",
    "was born in",
    "is made of",
}

# "third planet from", "largest moon of" ... ordinal/superlative positions
# are functional both ways: one subject per (relation, object) too.
_POSITIONAL = re.compile(
    r"^(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"\d+(st|nd|rd|th)|largest|smallest|closest|farthest|nearest|"
    r"biggest|hottest|coldest)\b.*\b(from|of|in)$"
)


def is_functional(relation: str) -> bool:
    relation = relation.lower()
    return relation in FUNCTIONAL_RELATIONS or bool(_POSITIONAL.match(relation))


def is_positional(relation: str) -> bool:
    return bool(_POSITIONAL.match(relation.lower()))


def extract_relationship(builder, sentence):
    """Backwards-compatible helper returning the first triple as a tuple."""

    extractor = getattr(builder, "extractor", None) or RuleBasedExtractor()
    triples = extractor.extract(sentence)
    if not triples:
        return None
    t = triples[0]
    return (t.subject, t.relation, t.object)


def check_triples_against_graph(
    triples: Sequence[Triple], graph: nx.MultiDiGraph
) -> dict:
    if not triples:
        return {"consistent": True, "score": 1.0, "conflicts": [], "novel": False}

    conflicts = []
    nodes_lower = {str(n).lower() for n in graph.nodes}
    connected = False

    for t in triples:
        s, r, o = t.subject.lower(), t.relation.lower(), t.object.lower()

        if s in nodes_lower or o in nodes_lower:
            connected = True

        for es, eo, data in graph.edges(data=True):
            er = str(data.get("relation", "")).lower()
            if er != r:
                continue

            same_subject_diff_object = es.lower() == s and eo.lower() != o
            same_object_diff_subject = eo.lower() == o and es.lower() != s

            if is_functional(r) and same_subject_diff_object:
                conflicts.append({
                    "type": "RELATION_CONFLICT",
                    "source": t.subject,
                    "relation": t.relation,
                    "candidate_target": t.object,
                    "existing_source": es,
                    "existing_target": eo,
                    "existing_sentence": data.get("sentence_index"),
                })
            elif is_positional(r) and same_object_diff_subject:
                conflicts.append({
                    "type": "POSITION_CONFLICT",
                    "source": t.subject,
                    "relation": t.relation,
                    "candidate_target": t.object,
                    "existing_source": es,
                    "existing_target": eo,
                    "existing_sentence": data.get("sentence_index"),
                })

    if conflicts:
        score = 0.0
    elif connected or graph.number_of_nodes() == 0:
        score = 1.0
    else:
        score = 0.75

    return {
        "consistent": not conflicts,
        "score": score,
        "conflicts": conflicts,
        "novel": not connected and graph.number_of_nodes() > 0,
    }


def check_kg_consistency(graph, candidate_text, builder):
    """
    Backwards-compatible entry point. Removes the candidate's own edges from
    the graph before checking so a sentence cannot corroborate itself.
    """

    extractor = getattr(builder, "extractor", None) or RuleBasedExtractor()
    triples = extractor.extract(candidate_text)

    others = graph.copy()
    own = {t.key() for t in triples}
    for u, v, k, data in list(others.edges(keys=True, data=True)):
        if (u.lower(), str(data.get("relation", "")).lower(), v.lower()) in own:
            others.remove_edge(u, v, k)
    others.remove_nodes_from([n for n in list(others.nodes) if others.degree(n) == 0])

    return check_triples_against_graph(triples, others)
