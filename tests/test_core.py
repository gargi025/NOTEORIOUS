"""Tests for the rule-based core: merging, extraction, graph, checks, scoring."""

import pytest

from app.domain_consistency import RuleDomainChecker
from app.extraction import RuleBasedExtractor, Triple
from app.kg_consistency import check_kg_consistency, check_triples_against_graph
from app.knowledge import KnowledgeGraphBuilder
from app.reliability import calculate_reliability
from app.text_merger import (
    merge_logical_lines,
    merge_logical_lines_with_sources,
    normalize_ocr_text,
    sentence_confidence,
)

# ---------------------------------------------------------------- merger


def test_normalize_ocr_text():
    assert normalize_ocr_text("## Earth  is  big .--") == "Earth is big."


def test_merge_wrapped_lines_keeps_sources():
    merged = merge_logical_lines_with_sources(
        ["Earth is the third", "planet from the Sun.", "Mars is red."]
    )
    assert [s.text for s in merged] == [
        "Earth is the third planet from the Sun.",
        "Mars is red.",
    ]
    assert merged[0].source_lines == [0, 1]
    assert merged[1].source_lines == [2]


def test_merge_splits_two_sentences_on_one_line():
    merged = merge_logical_lines_with_sources(["The Sun is a star. Earth has a Moon."])
    assert [s.text for s in merged] == ["The Sun is a star.", "Earth has a Moon."]
    assert all(s.source_lines == [0] for s in merged)


def test_merge_bullets_headings_and_unpunctuated_notes():
    merged = merge_logical_lines_with_sources([
        "Solar System",
        "- Sun is a star",
        "- Earth has one moon",
        "Planets:",
        "1. Mercury closest to the Sun",
        "Photosynthesis",
        "Plants make food using",
        "sunlight and water",
        "Chlorophyll is green",
    ])
    got = [(s.section, s.kind, s.text, s.source_lines) for s in merged]
    assert got == [
        ("Solar System", "bullet", "Sun is a star", [1]),
        ("Solar System", "bullet", "Earth has one moon", [2]),
        ("Planets", "bullet", "Mercury closest to the Sun", [4]),
        ("Photosynthesis", "sentence", "Plants make food using sunlight and water", [6, 7]),
        ("Photosynthesis", "sentence", "Chlorophyll is green", [8]),
    ]


def test_merge_dangling_word_continues_even_if_next_is_capitalised():
    merged = merge_logical_lines(["Mars is the fourth planet from the", "Sun."])
    assert merged == ["Mars is the fourth planet from the Sun."]


def test_merge_sentence_end_mid_line_carries_rest():
    merged = merge_logical_lines_with_sources(["Earth is round. Mars is", "red."])
    assert [(s.text, s.source_lines) for s in merged] == [
        ("Earth is round.", [0]),
        ("Mars is red.", [0, 1]),
    ]


def test_statement_is_not_mistaken_for_heading():
    merged = merge_logical_lines(["Sun is a star", "Earth has a moon"])
    assert merged == ["Sun is a star", "Earth has a moon"]


def test_merge_backwards_compatible():
    assert merge_logical_lines(["a b", "c."]) == ["A b c."]   # first letter capitalised


def test_sentence_confidence_uses_its_own_lines():
    texts = ["Earth is the third", "planet from the Sun.", "Mars is red."]
    confs = [0.9, 0.5, 0.1]
    merged = merge_logical_lines_with_sources(texts)
    # Sentence 2 must use line 3's confidence, not line 2's (the old bug).
    assert sentence_confidence(merged[1], texts, confs) == pytest.approx(0.1)
    c0 = sentence_confidence(merged[0], texts, confs)
    assert 0.5 < c0 < 0.9


# ---------------------------------------------------------------- extraction


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("Earth is the third planet from the Sun.", ("Earth", "third planet from", "Sun")),
        ("Earth revolves around the Sun.", ("Earth", "revolves around", "Sun")),
        ("Mars orbits the Sun", ("Mars", "orbits", "Sun")),
        ("Earth has the Moon.", ("Earth", "has", "Moon")),
        ("The Sun is a star.", ("Sun", "is", "star")),
        ("Plants are producers.", ("Plants", "is", "producers")),
    ],
)
def test_rule_extraction(sentence, expected):
    [t] = RuleBasedExtractor().extract(sentence)
    assert (t.subject, t.relation, t.object) == expected


@pytest.mark.parametrize(
    "sentence,expected",
    [
        ("Cells contain DNA", ("Cells", "contains", "DNA")),
        ("Nucleus is part of the cell", ("Nucleus", "is part of", "cell")),
        ("Inertia - resistance to change in motion", ("Inertia", "is", "resistance to change in motion")),
        ("Photosynthesis: light to chemical energy", ("Photosynthesis", "is", "light to chemical energy")),
        ("F = ma", ("F", "equals", "ma")),
        # A later verb inside the object must not hijack the subject.
        ("Mitochondria is the powerhouse that makes energy", ("Mitochondria", "is", "powerhouse that makes energy")),
    ],
)
def test_rule_extraction_note_patterns(sentence, expected):
    [t] = RuleBasedExtractor().extract(sentence)
    assert (t.subject, t.relation, t.object) == expected


def test_rule_extraction_no_match():
    assert RuleBasedExtractor().extract("Mercury closest to the Sun") == []


def test_graph_edges_keep_sentence_index(solar_lines):
    graph = KnowledgeGraphBuilder().build(solar_lines)
    indices = {d["sentence_index"] for _, _, d in graph.edges(data=True)}
    assert indices == {0, 1, 2, 3, 4}


# ---------------------------------------------------------------- KG check


def _triples(lines):
    ex = RuleBasedExtractor()
    return [ex.extract(l) for l in lines]


def test_kg_flags_contradiction_leave_one_out():
    lines = ["Earth revolves around the Sun.", "Earth revolves around the Moon."]
    triples = _triples(lines)
    builder = KnowledgeGraphBuilder()
    for i in range(2):
        others = builder.build_from_triples(triples, exclude=i)
        result = check_triples_against_graph(triples[i], others)
        assert not result["consistent"]
        assert result["conflicts"][0]["type"] == "RELATION_CONFLICT"


def test_kg_sentence_does_not_corroborate_itself():
    # Old bug: a lone wrong fact passed because it was in the graph already.
    lines = ["The Sun is a star.", "Earth revolves around the Moon."]
    builder = KnowledgeGraphBuilder()
    graph = builder.build(lines)
    result = check_kg_consistency(graph, lines[1], builder)
    assert result["consistent"]
    assert result["novel"]          # Earth/Moon not mentioned elsewhere
    assert result["score"] == 0.75


def test_kg_is_relation_is_not_functional():
    lines = ["The Sun is a star.", "The Sun is hot."]
    triples = _triples(lines)
    others = KnowledgeGraphBuilder().build_from_triples(triples, exclude=0)
    result = check_triples_against_graph(triples[0], others)
    assert result["consistent"] and result["score"] == 1.0


def test_kg_positional_conflict_two_subjects_same_position():
    lines = [
        "Earth is the third planet from the Sun.",
        "Mars is the third planet from the Sun.",
    ]
    triples = _triples(lines)
    others = KnowledgeGraphBuilder().build_from_triples(triples, exclude=1)
    result = check_triples_against_graph(triples[1], others)
    assert result["conflicts"][0]["type"] == "POSITION_CONFLICT"


def test_kg_sentence_without_triples_is_neutral():
    result = check_triples_against_graph([], KnowledgeGraphBuilder().graph)
    assert result["consistent"] and result["score"] == 1.0


# ---------------------------------------------------------------- domain


def _check(sentence):
    return RuleDomainChecker().check(sentence, RuleBasedExtractor().extract(sentence))


def test_domain_supported():
    assert _check("Earth revolves around the Sun.")["verdict"] == "SUPPORTED"


def test_domain_contradicted_functional():
    r = _check("Earth revolves around the Moon.")
    assert r["verdict"] == "CONTRADICTED" and not r["consistent"]


def test_domain_contradicted_position():
    assert _check("Mars is the third planet from the Sun.")["verdict"] == "CONTRADICTED"


def test_domain_outside_vocabulary_is_neutral():
    # Old behaviour forced VERIFY for anything outside 5 words.
    r = _check("Water is H2O.")
    assert r["verdict"] == "UNVERIFIABLE" and r["consistent"] and r["score"] == 0.5


# ---------------------------------------------------------------- reliability


def test_reliability_accept():
    r = calculate_reliability(0.95, 0.8, True, True)
    assert r["action"] == "ACCEPT"


def test_reliability_conflict_caps_at_verify():
    r = calculate_reliability(1.0, 1.0, False, True, kg_score=1.0)
    assert r["action"] == "VERIFY"


def test_reliability_low_score_with_conflict_still_asks():
    # Old code upgraded this to VERIFY.
    r = calculate_reliability(0.2, 0.3, True, False)
    assert r["action"] == "ASK"


def test_reliability_graded_scores():
    r = calculate_reliability(0.9, 0.7, True, True, kg_score=0.75, domain_score=0.5)
    expected = 0.45 * 0.9 + 0.25 * 0.7 + 0.15 * 0.75 + 0.15 * 0.5
    assert r["score"] == pytest.approx(expected)


def test_triple_key_case_insensitive():
    assert Triple("Earth", "Has", "Moon").key() == Triple("earth", "has", "moon").key()
