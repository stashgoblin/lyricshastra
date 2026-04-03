"""
Pure query functions on the knowledge graph (no DB access).

All functions take a NetworkX Graph as first argument and return dicts
suitable for JSON serialization.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nodes_by_type(G: nx.Graph, node_type: str) -> list[str]:
    """Return node IDs matching a given type."""
    return [n for n, d in G.nodes(data=True) if d.get("node_type") == node_type]


def _neighbors_by_edge(G: nx.Graph, node: str, edge_type: str) -> list[str]:
    """Return neighbors connected by a specific edge type."""
    return [
        nbr for nbr in G.neighbors(node)
        if G.edges[node, nbr].get("edge_type") == edge_type
    ]


def _node_info(G: nx.Graph, node: str) -> dict:
    """Return node ID + all attributes."""
    data = dict(G.nodes[node])
    data["id"] = node
    return data


# ---------------------------------------------------------------------------
# Person queries
# ---------------------------------------------------------------------------

def person_profile(G: nx.Graph, person_id: str) -> dict:
    """
    Full profile for a person: songs, collaborators, themes, decades, metrics.

    Args:
        G: Knowledge graph.
        person_id: Raw person ID (without 'person:' prefix).

    Returns:
        dict with keys: person, songs, collaborators, themes, decades.
    """
    node = f"person:{person_id}"
    if not G.has_node(node):
        return {}

    info = _node_info(G, node)

    # Songs by role
    songs_wrote = _neighbors_by_edge(G, node, "WROTE")
    songs_composed = _neighbors_by_edge(G, node, "COMPOSED")
    songs_sang = _neighbors_by_edge(G, node, "SANG")

    all_songs = set(songs_wrote + songs_composed + songs_sang)
    song_details = []
    for s in sorted(all_songs):
        sd = _node_info(G, s)
        roles = []
        if s in songs_wrote:
            roles.append("lyricist")
        if s in songs_composed:
            roles.append("composer")
        if s in songs_sang:
            roles.append("singer")
        sd["roles_in_song"] = roles
        song_details.append(sd)

    # Collaborators
    collabs = _neighbors_by_edge(G, node, "COLLABORATED_WITH")
    collab_details = []
    for c in collabs:
        cd = _node_info(G, c)
        edge_data = G.edges[node, c]
        cd["shared_count"] = edge_data.get("weight", 0)
        collab_details.append(cd)
    collab_details.sort(key=lambda x: x.get("shared_count", 0), reverse=True)

    # Themes across songs
    themes: dict[str, int] = defaultdict(int)
    decades: dict[int, int] = defaultdict(int)
    for s in all_songs:
        sdata = G.nodes[s]
        t = sdata.get("primary_theme", "")
        if t:
            themes[t] += 1
        d = sdata.get("decade", 0)
        if d:
            decades[d] += 1

    return {
        "person": info,
        "songs": song_details,
        "collaborators": collab_details,
        "themes": dict(themes),
        "decades": dict(decades),
    }


def compare_lyricists(G: nx.Graph, person_id_1: str, person_id_2: str) -> dict:
    """Side-by-side comparison of two lyricists."""
    p1 = person_profile(G, person_id_1)
    p2 = person_profile(G, person_id_2)

    if not p1 or not p2:
        return {"error": "One or both persons not found"}

    # Shared collaborators
    collabs_1 = {c["id"] for c in p1.get("collaborators", [])}
    collabs_2 = {c["id"] for c in p2.get("collaborators", [])}
    shared_collabs = collabs_1 & collabs_2

    # Shared themes
    themes_1 = set(p1.get("themes", {}).keys())
    themes_2 = set(p2.get("themes", {}).keys())

    # Shared decades
    decades_1 = set(p1.get("decades", {}).keys())
    decades_2 = set(p2.get("decades", {}).keys())

    return {
        "person_1": p1,
        "person_2": p2,
        "shared_collaborators": sorted(shared_collabs),
        "shared_themes": sorted(themes_1 & themes_2),
        "shared_decades": sorted(decades_1 & decades_2),
        "unique_themes_1": sorted(themes_1 - themes_2),
        "unique_themes_2": sorted(themes_2 - themes_1),
    }


# ---------------------------------------------------------------------------
# Song queries
# ---------------------------------------------------------------------------

def song_connections(G: nx.Graph, song_id: str) -> dict:
    """
    All connections for a song: credits, themes, similar songs, era.

    Args:
        song_id: Raw song ID (without 'song:' prefix).
    """
    node = f"song:{song_id}"
    if not G.has_node(node):
        return {}

    info = _node_info(G, node)

    # Credits (person neighbors via WROTE/COMPOSED/SANG)
    lyricists = [_node_info(G, n) for n in _neighbors_by_edge(G, node, "WROTE")]
    composers = [_node_info(G, n) for n in _neighbors_by_edge(G, node, "COMPOSED")]
    singers = [_node_info(G, n) for n in _neighbors_by_edge(G, node, "SANG")]

    # Themes
    themes = [_node_info(G, n) for n in _neighbors_by_edge(G, node, "HAS_THEME")]

    # Similar songs
    similar = []
    for nbr in _neighbors_by_edge(G, node, "SIMILAR_TO"):
        sd = _node_info(G, nbr)
        sd["similarity"] = G.edges[node, nbr].get("weight", 0)
        similar.append(sd)
    similar.sort(key=lambda x: x.get("similarity", 0), reverse=True)

    # Era
    era_nodes = _neighbors_by_edge(G, node, "IN_ERA")
    era = _node_info(G, era_nodes[0]) if era_nodes else None

    return {
        "song": info,
        "lyricists": lyricists,
        "composers": composers,
        "singers": singers,
        "themes": themes,
        "similar_songs": similar,
        "era": era,
    }


# ---------------------------------------------------------------------------
# Path queries
# ---------------------------------------------------------------------------

def shortest_path(G: nx.Graph, source: str, target: str) -> list[dict] | None:
    """
    Find shortest path between any two nodes. Returns hop-by-hop details.

    Args:
        source: Full node ID (e.g. "person:gulzar").
        target: Full node ID (e.g. "person:ar-rahman").

    Returns:
        List of dicts per hop with node and edge info, or None if no path.
    """
    if not G.has_node(source) or not G.has_node(target):
        return None

    try:
        path = nx.shortest_path(G, source, target)
    except nx.NetworkXNoPath:
        return None

    hops = []
    for i, node in enumerate(path):
        hop = _node_info(G, node)
        if i > 0:
            edge_data = dict(G.edges[path[i - 1], node])
            hop["edge_from_previous"] = edge_data
        hops.append(hop)

    return hops


def collaboration_ego(G: nx.Graph, person_id: str, hops: int = 2) -> dict:
    """N-hop ego network for a person on collaboration edges."""
    node = f"person:{person_id}"
    if not G.has_node(node):
        return {}

    # Build ego from collaboration subgraph
    from lyricshastra.graph.communities import extract_collaboration_subgraph
    H = extract_collaboration_subgraph(G)
    if not H.has_node(node):
        return {"center": _node_info(G, node), "nodes": [], "edges": []}

    ego = nx.ego_graph(H, node, radius=hops)

    nodes = [_node_info(G, n) for n in ego.nodes()]
    edges = []
    for u, v, d in ego.edges(data=True):
        edges.append({"source": u, "target": v, **d})

    return {
        "center": _node_info(G, node),
        "nodes": nodes,
        "edges": edges,
        "node_count": ego.number_of_nodes(),
        "edge_count": ego.number_of_edges(),
    }


# ---------------------------------------------------------------------------
# Era / Theme queries
# ---------------------------------------------------------------------------

def era_snapshot(G: nx.Graph, decade: int) -> dict:
    """Top songs, people, and themes for a given decade."""
    era_node = f"era:{decade}"
    if not G.has_node(era_node):
        return {}

    # Songs in this era
    songs = _neighbors_by_edge(G, era_node, "IN_ERA")
    song_details = [_node_info(G, s) for s in songs]

    # People who worked in this era
    people_counts: dict[str, int] = defaultdict(int)
    themes_counts: dict[str, int] = defaultdict(int)

    for s in songs:
        sdata = G.nodes[s]
        t = sdata.get("primary_theme", "")
        if t:
            themes_counts[t] += 1

        # Find person neighbors
        for nbr in G.neighbors(s):
            if G.nodes[nbr].get("node_type") == "person":
                people_counts[nbr] += 1

    top_people = sorted(people_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    top_themes = sorted(themes_counts.items(), key=lambda x: x[1], reverse=True)[:10]

    return {
        "era": _node_info(G, era_node),
        "songs": song_details,
        "top_people": [
            {**_node_info(G, pid), "era_song_count": cnt}
            for pid, cnt in top_people
        ],
        "top_themes": [
            {"theme": t, "count": c} for t, c in top_themes
        ],
    }


def theme_network(G: nx.Graph, theme_id: str) -> dict:
    """Songs and lyricists associated with a theme."""
    node = f"theme:{theme_id}"
    if not G.has_node(node):
        return {}

    songs = _neighbors_by_edge(G, node, "HAS_THEME")
    song_details = [_node_info(G, s) for s in songs]

    # Lyricists of these songs
    lyricist_counts: dict[str, int] = defaultdict(int)
    for s in songs:
        for nbr in G.neighbors(s):
            if G.nodes[nbr].get("node_type") == "person":
                edge = G.edges[nbr, s]
                if edge.get("edge_type") == "WROTE":
                    lyricist_counts[nbr] += 1

    top_lyricists = sorted(lyricist_counts.items(), key=lambda x: x[1], reverse=True)

    return {
        "theme": _node_info(G, node),
        "songs": song_details,
        "top_lyricists": [
            {**_node_info(G, pid), "theme_song_count": cnt}
            for pid, cnt in top_lyricists
        ],
    }


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------

def top_by_metric(
    G: nx.Graph,
    metric: str = "pagerank",
    node_type: str = "person",
    limit: int = 10,
) -> list[dict]:
    """
    Rank nodes of a given type by a centrality metric.

    Supported metrics: pagerank, degree, betweenness.
    """
    nodes = _nodes_by_type(G, node_type)
    if not nodes:
        return []

    # Build subgraph of relevant nodes and their edges
    subgraph = G.subgraph(nodes).copy()

    if metric == "pagerank":
        scores = nx.pagerank(subgraph)
    elif metric == "degree":
        scores = dict(subgraph.degree())
    elif metric == "betweenness":
        scores = nx.betweenness_centrality(subgraph)
    else:
        raise ValueError(f"Unknown metric: {metric}")

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
    return [
        {**_node_info(G, n), metric: round(v, 6)}
        for n, v in ranked
    ]
