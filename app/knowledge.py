"""
Knowledge graph built from extracted triples.

Each edge stores the relation label and the index of the logical sentence
it came from, so every fact in the graph can be traced back to the note.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import networkx as nx

from app.extraction import RuleBasedExtractor, Triple, clean_entity


class KnowledgeGraphBuilder:

    def __init__(self, extractor=None):
        self.extractor = extractor or RuleBasedExtractor()
        self.graph = nx.MultiDiGraph()

    # Kept for backwards compatibility with older callers.
    def clean_entity(self, text: str) -> str:
        return clean_entity(text)

    def add_relationship(
        self,
        source: str,
        relation: str,
        target: str,
        sentence_index: Optional[int] = None,
    ) -> None:
        source, target = clean_entity(source), clean_entity(target)
        if not source or not target:
            return

        self.graph.add_node(source)
        self.graph.add_node(target)
        self.graph.add_edge(
            source,
            target,
            relation=relation,
            sentence_index=sentence_index,
        )

    def extract_from_sentence(
        self, sentence: str, sentence_index: Optional[int] = None
    ) -> list[Triple]:
        triples = self.extractor.extract(sentence)
        for t in triples:
            self.add_relationship(t.subject, t.relation, t.object, sentence_index)
        return triples

    def build(self, text_lines: Iterable[str]) -> nx.MultiDiGraph:
        self.graph = nx.MultiDiGraph()
        for i, line in enumerate(text_lines):
            self.extract_from_sentence(line, i)
        return self.graph

    def build_from_triples(
        self,
        triples_per_sentence: Sequence[Sequence[Triple]],
        exclude: Optional[int] = None,
    ) -> nx.MultiDiGraph:
        """
        Build a graph from pre-extracted triples. `exclude` leaves out one
        sentence so it can be checked against the *rest* of the notes.
        """

        graph = nx.MultiDiGraph()
        for i, triples in enumerate(triples_per_sentence):
            if i == exclude:
                continue
            for t in triples:
                graph.add_node(t.subject)
                graph.add_node(t.object)
                graph.add_edge(
                    t.subject, t.object, relation=t.relation, sentence_index=i
                )

        if exclude is None:
            self.graph = graph
        return graph
