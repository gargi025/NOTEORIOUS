"""Matplotlib rendering of the knowledge graph."""

from __future__ import annotations

from collections import defaultdict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402


def to_simple_digraph(graph) -> nx.DiGraph:
    """Collapse a MultiDiGraph: parallel edges get one combined label."""

    labels = defaultdict(list)
    for u, v, data in graph.edges(data=True):
        rel = data.get("relation", "")
        if rel not in labels[(u, v)]:
            labels[(u, v)].append(rel)

    simple = nx.DiGraph()
    simple.add_nodes_from(graph.nodes)
    for (u, v), rels in labels.items():
        simple.add_edge(u, v, relation=" / ".join(rels))
    return simple


def draw_knowledge_graph(graph, highlight_nodes=None):
    if graph is None or graph.number_of_nodes() == 0:
        return None

    simple = to_simple_digraph(graph)
    highlight = {n.lower() for n in (highlight_nodes or [])}

    size = max(6, min(14, 2 + simple.number_of_nodes() * 0.6))
    fig, ax = plt.subplots(figsize=(size * 1.5, size))
    positions = nx.spring_layout(simple, seed=42, k=1.8)

    colors = [
        "#f4a261" if str(n).lower() in highlight else "#8ecae6"
        for n in simple.nodes
    ]

    nx.draw_networkx_nodes(simple, positions, ax=ax, node_size=2600,
                           node_color=colors, edgecolors="#023047")
    nx.draw_networkx_edges(simple, positions, ax=ax, arrows=True,
                           arrowsize=18, width=1.8, node_size=2600,
                           connectionstyle="arc3,rad=0.08")
    nx.draw_networkx_labels(simple, positions, ax=ax, font_size=10)
    nx.draw_networkx_edge_labels(
        simple, positions, ax=ax, font_size=9,
        edge_labels=nx.get_edge_attributes(simple, "relation"),
        connectionstyle="arc3,rad=0.08",
    )

    ax.axis("off")
    fig.tight_layout()
    return fig
