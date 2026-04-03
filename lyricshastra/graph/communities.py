"""
Community detection and person metrics on the knowledge graph.

Uses NetworkX's built-in Louvain implementation (no extra packages).
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
from pymongo.database import Database


# ---------------------------------------------------------------------------
# Subgraph extraction
# ---------------------------------------------------------------------------

def extract_collaboration_subgraph(G: nx.Graph) -> nx.Graph:
    """Person nodes + COLLABORATED_WITH edges only."""
    person_nodes = [
        n for n, d in G.nodes(data=True) if d.get("node_type") == "person"
    ]
    collab_edges = [
        (u, v, d) for u, v, d in G.edges(data=True)
        if d.get("edge_type") == "COLLABORATED_WITH"
    ]
    H = nx.Graph()
    for n in person_nodes:
        H.add_node(n, **G.nodes[n])
    for u, v, d in collab_edges:
        H.add_edge(u, v, **d)
    return H


def extract_similarity_subgraph(G: nx.Graph) -> nx.Graph:
    """Song nodes + SIMILAR_TO edges only."""
    song_nodes = [
        n for n, d in G.nodes(data=True) if d.get("node_type") == "song"
    ]
    sim_edges = [
        (u, v, d) for u, v, d in G.edges(data=True)
        if d.get("edge_type") == "SIMILAR_TO"
    ]
    H = nx.Graph()
    for n in song_nodes:
        H.add_node(n, **G.nodes[n])
    for u, v, d in sim_edges:
        H.add_edge(u, v, **d)
    return H


# ---------------------------------------------------------------------------
# Community detection
# ---------------------------------------------------------------------------

def detect_communities(
    G: nx.Graph,
    subgraph: str = "collaboration",
    resolution: float = 1.0,
    seed: int = 42,
) -> dict:
    """
    Detect communities using Louvain on a subgraph.

    Args:
        G: Full knowledge graph.
        subgraph: "collaboration" or "similarity".
        resolution: Louvain resolution parameter.
        seed: Random seed for reproducibility.

    Returns:
        dict with communities (id → node list), modularity, n_communities.
    """
    if subgraph == "collaboration":
        H = extract_collaboration_subgraph(G)
    elif subgraph == "similarity":
        H = extract_similarity_subgraph(G)
    else:
        raise ValueError(f"Unknown subgraph type: {subgraph}")

    if H.number_of_nodes() == 0:
        return {"communities": {}, "modularity": 0.0, "n_communities": 0}

    communities_sets = louvain_communities(H, resolution=resolution, seed=seed)
    communities = {
        i: sorted(members) for i, members in enumerate(communities_sets)
    }

    mod = modularity(H, communities_sets)

    return {
        "communities": communities,
        "modularity": round(mod, 4),
        "n_communities": len(communities),
    }


# ---------------------------------------------------------------------------
# Person metrics
# ---------------------------------------------------------------------------

def compute_person_metrics(G: nx.Graph) -> dict[str, dict]:
    """
    Compute centrality metrics for person nodes on the collaboration subgraph.

    Returns dict of person_node_id → {degree, weighted_degree, betweenness, pagerank, community_id}.
    """
    H = extract_collaboration_subgraph(G)
    if H.number_of_nodes() == 0:
        return {}

    # Centrality
    degree = dict(H.degree())
    weighted_degree = dict(H.degree(weight="weight"))
    betweenness = nx.betweenness_centrality(H)
    pagerank = nx.pagerank(H, weight="weight")

    # Community assignment
    communities_sets = louvain_communities(H, seed=42)
    node_community: dict[str, int] = {}
    for cid, members in enumerate(communities_sets):
        for m in members:
            node_community[m] = cid

    metrics: dict[str, dict] = {}
    for n in H.nodes():
        metrics[n] = {
            "degree": degree[n],
            "weighted_degree": weighted_degree[n],
            "betweenness": round(betweenness[n], 6),
            "pagerank": round(pagerank[n], 6),
            "community_id": node_community.get(n, -1),
        }

    return metrics


# ---------------------------------------------------------------------------
# Community labeling
# ---------------------------------------------------------------------------

def label_communities(community_result: dict, G: nx.Graph, db: Database) -> dict:
    """
    Auto-label communities by dominant decade, theme, or person.

    Returns dict of community_id → label string.
    """
    labels: dict[int, str] = {}

    for cid, members in community_result.get("communities", {}).items():
        # Collect songs connected to community members
        decades: dict[int, int] = defaultdict(int)
        themes: dict[str, int] = defaultdict(int)
        person_songs: dict[str, int] = defaultdict(int)

        for node_id in members:
            node_data = G.nodes.get(node_id, {})
            if node_data.get("node_type") != "person":
                continue

            person_songs[node_id] = node_data.get("song_count", 0)

            # Look at connected songs for decade/theme info
            for neighbor in G.neighbors(node_id):
                ndata = G.nodes.get(neighbor, {})
                if ndata.get("node_type") == "song":
                    d = ndata.get("decade", 0)
                    if d:
                        decades[d] += 1
                    t = ndata.get("primary_theme", "")
                    if t:
                        themes[t] += 1

        parts = []

        # Dominant decade
        if decades:
            top_decade = max(decades, key=decades.get)
            parts.append(f"{top_decade}s")

        # Top person
        if person_songs:
            top_person = max(person_songs, key=person_songs.get)
            name = G.nodes[top_person].get("name", top_person)
            parts.append(name)

        # Dominant theme
        if themes:
            top_theme = max(themes, key=themes.get)
            parts.append(top_theme.replace("-", " ").title())

        labels[cid] = " / ".join(parts) if parts else f"Community {cid}"

    return labels


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def get_community_summary(
    G: nx.Graph, db: Database, subgraph: str = "collaboration"
) -> str:
    """Formatted summary of community detection results."""
    result = detect_communities(G, subgraph=subgraph)
    labels = label_communities(result, G, db)
    metrics = compute_person_metrics(G) if subgraph == "collaboration" else {}

    lines = [
        f"Community Detection ({subgraph})",
        "=" * 60,
        f"Communities found: {result['n_communities']}",
        f"Modularity: {result['modularity']}",
        "",
    ]

    for cid, members in sorted(result["communities"].items()):
        label = labels.get(cid, f"Community {cid}")
        lines.append(f"Community {cid}: {label} ({len(members)} members)")

        # Show top members by pagerank if available
        if metrics:
            ranked = sorted(
                members,
                key=lambda n: metrics.get(n, {}).get("pagerank", 0),
                reverse=True,
            )
            for n in ranked[:5]:
                name = G.nodes[n].get("name", n)
                pr = metrics.get(n, {}).get("pagerank", 0)
                lines.append(f"    {name} (PageRank: {pr:.4f})")
        else:
            for n in members[:5]:
                lines.append(f"    {n}")
            if len(members) > 5:
                lines.append(f"    ... and {len(members) - 5} more")

        lines.append("")

    return "\n".join(lines)
