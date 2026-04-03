"""
Build the LyricShastra knowledge graph from MongoDB data.

Node types (prefixed IDs):
    song:{id}, person:{id}, theme:{id}, era:{decade}

Edge types:
    WROTE, COMPOSED, SANG — Person → Song
    HAS_THEME — Song → Theme
    IN_ERA — Song → Era
    SIMILAR_TO — Song ↔ Song (cosine ≥ threshold)
    COLLABORATED_WITH — Person ↔ Person (shared songs)
"""

from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from pymongo.database import Database

from lyricshastra.embeddings.similarity import similarity_matrix

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_DEFAULT_GRAPH_DIR = Path(__file__).parent.parent.parent / "data" / "graph"
_DEFAULT_PICKLE = _DEFAULT_GRAPH_DIR / "lyricshastra.gpickle"
_DEFAULT_GRAPHML = _DEFAULT_GRAPH_DIR / "lyricshastra.graphml"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _add_song_nodes(G: nx.Graph, db: Database) -> None:
    """Add song nodes from the songs collection."""
    analyses = {doc["_id"]: doc for doc in db.analyses.find({})}

    for doc in db.songs.find({}):
        song_id = doc["_id"]
        node_id = f"song:{song_id}"
        analysis = analyses.get(song_id, {})
        themes = analysis.get("themes", {})
        vocab = analysis.get("vocabulary", {})
        layers = vocab.get("language_layers", {})

        G.add_node(
            node_id,
            node_type="song",
            song_id=song_id,
            title=doc.get("title", {}).get("romanized", ""),
            movie=doc.get("movie", {}).get("title", ""),
            year=doc.get("movie", {}).get("year", 0),
            decade=doc.get("movie", {}).get("decade", 0),
            has_lyrics=(doc.get("lyrics") or {}).get("devanagari") is not None,
            primary_theme=themes.get("primary", ""),
            ttr=vocab.get("type_token_ratio", 0.0),
            urdu_ratio=layers.get("urdu_persian", 0.0),
        )


def _add_person_nodes(G: nx.Graph, db: Database) -> None:
    """Derive person nodes from song credits."""
    persons: dict[str, dict] = {}  # person_id → {name, roles, song_count}

    for doc in db.songs.find({}):
        credits = doc.get("credits", {})
        for role, field in [
            ("lyricist", "lyricists"),
            ("composer", "composers"),
            ("singer", "singers"),
        ]:
            for person_id in credits.get(field, []):
                if person_id not in persons:
                    persons[person_id] = {
                        "name": person_id.replace("-", " ").title(),
                        "roles": set(),
                        "song_count": 0,
                    }
                persons[person_id]["roles"].add(role)
                persons[person_id]["song_count"] += 1

    for person_id, info in persons.items():
        G.add_node(
            f"person:{person_id}",
            node_type="person",
            person_id=person_id,
            name=info["name"],
            roles=sorted(info["roles"]),
            song_count=info["song_count"],
        )


def _add_theme_nodes(G: nx.Graph, db: Database) -> None:
    """Add theme nodes from analyses."""
    theme_counts: dict[str, int] = defaultdict(int)

    for doc in db.analyses.find({}):
        themes = doc.get("themes", {})
        primary = themes.get("primary")
        if primary:
            theme_counts[primary] += 1
        for sec in themes.get("secondary", []):
            theme_counts[sec] += 1

    for theme, count in theme_counts.items():
        G.add_node(
            f"theme:{theme}",
            node_type="theme",
            theme_id=theme,
            name=theme.replace("-", " ").title(),
            song_count=count,
        )


def _add_era_nodes(G: nx.Graph, db: Database) -> None:
    """Add era (decade) nodes from songs."""
    era_counts: dict[int, int] = defaultdict(int)

    for doc in db.songs.find({}):
        decade = doc.get("movie", {}).get("decade", 0)
        if decade:
            era_counts[decade] += 1

    for decade, count in era_counts.items():
        G.add_node(
            f"era:{decade}",
            node_type="era",
            decade=decade,
            label=f"{decade}s",
            song_count=count,
        )


def _add_credit_edges(G: nx.Graph, db: Database) -> None:
    """Add WROTE/COMPOSED/SANG edges from song credits."""
    for doc in db.songs.find({}):
        song_node = f"song:{doc['_id']}"
        credits = doc.get("credits", {})

        for person_id in credits.get("lyricists", []):
            person_node = f"person:{person_id}"
            if G.has_node(person_node):
                G.add_edge(person_node, song_node, edge_type="WROTE")

        for person_id in credits.get("composers", []):
            person_node = f"person:{person_id}"
            if G.has_node(person_node):
                G.add_edge(person_node, song_node, edge_type="COMPOSED")

        for person_id in credits.get("singers", []):
            person_node = f"person:{person_id}"
            if G.has_node(person_node):
                G.add_edge(person_node, song_node, edge_type="SANG")


def _add_theme_edges(G: nx.Graph, db: Database) -> None:
    """Add HAS_THEME edges from analyses (primary + secondary)."""
    for doc in db.analyses.find({}):
        song_node = f"song:{doc.get('song_id', doc['_id'])}"
        if not G.has_node(song_node):
            continue

        themes = doc.get("themes", {})
        primary = themes.get("primary")
        if primary:
            theme_node = f"theme:{primary}"
            if G.has_node(theme_node):
                G.add_edge(song_node, theme_node, edge_type="HAS_THEME", rank="primary")

        for sec in themes.get("secondary", []):
            theme_node = f"theme:{sec}"
            if G.has_node(theme_node):
                G.add_edge(song_node, theme_node, edge_type="HAS_THEME", rank="secondary")


def _add_era_edges(G: nx.Graph, db: Database) -> None:
    """Add IN_ERA edges from song decade."""
    for doc in db.songs.find({}):
        song_node = f"song:{doc['_id']}"
        decade = doc.get("movie", {}).get("decade", 0)
        era_node = f"era:{decade}"
        if G.has_node(song_node) and G.has_node(era_node):
            G.add_edge(song_node, era_node, edge_type="IN_ERA")


def _add_similarity_edges(
    G: nx.Graph, db: Database, top_k: int, threshold: float
) -> None:
    """Add SIMILAR_TO edges using cosine similarity from embeddings."""
    mat, song_ids = similarity_matrix(db)
    if len(song_ids) == 0:
        return

    n = len(song_ids)
    for i in range(n):
        row = mat[i]
        # Get top_k indices (excluding self)
        indices = np.argsort(row)[::-1]
        count = 0
        for j in indices:
            if j == i:
                continue
            score = float(row[j])
            if score < threshold:
                break
            src = f"song:{song_ids[i]}"
            dst = f"song:{song_ids[j]}"
            if G.has_node(src) and G.has_node(dst) and not G.has_edge(src, dst):
                G.add_edge(src, dst, edge_type="SIMILAR_TO", weight=round(score, 4))
            count += 1
            if count >= top_k:
                break


def _add_collaboration_edges(G: nx.Graph) -> None:
    """Derive COLLABORATED_WITH edges from shared song neighbors."""
    person_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "person"]

    # Build person → set of song neighbors
    person_songs: dict[str, set[str]] = {}
    for p in person_nodes:
        songs = set()
        for neighbor in G.neighbors(p):
            if G.nodes[neighbor].get("node_type") == "song":
                songs.add(neighbor)
        person_songs[p] = songs

    # Find pairs with shared songs
    for i, p1 in enumerate(person_nodes):
        for p2 in person_nodes[i + 1:]:
            shared = person_songs[p1] & person_songs[p2]
            if shared:
                G.add_edge(
                    p1, p2,
                    edge_type="COLLABORATED_WITH",
                    weight=len(shared),
                    shared_songs=sorted(shared),
                )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_graph(
    db: Database,
    *,
    similarity_top_k: int = 5,
    similarity_threshold: float = 0.70,
    verbose: bool = True,
) -> nx.Graph:
    """Build the full knowledge graph from MongoDB data."""
    G = nx.Graph()

    steps = [
        ("song nodes", lambda: _add_song_nodes(G, db)),
        ("person nodes", lambda: _add_person_nodes(G, db)),
        ("theme nodes", lambda: _add_theme_nodes(G, db)),
        ("era nodes", lambda: _add_era_nodes(G, db)),
        ("credit edges", lambda: _add_credit_edges(G, db)),
        ("theme edges", lambda: _add_theme_edges(G, db)),
        ("era edges", lambda: _add_era_edges(G, db)),
        ("similarity edges", lambda: _add_similarity_edges(G, db, similarity_top_k, similarity_threshold)),
        ("collaboration edges", lambda: _add_collaboration_edges(G)),
    ]

    for label, fn in steps:
        fn()
        if verbose:
            print(f"  Added {label}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    return G


def save_graph(G: nx.Graph, path: Path | str | None = None) -> Path:
    """Pickle the graph to disk."""
    p = Path(path) if path else _DEFAULT_PICKLE
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    return p


def load_graph(path: Path | str | None = None) -> nx.Graph | None:
    """Load a pickled graph. Returns None if file doesn't exist."""
    p = Path(path) if path else _DEFAULT_PICKLE
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def export_graphml(G: nx.Graph, path: Path | str | None = None) -> Path:
    """Export graph to GraphML for Gephi / other tools."""
    p = Path(path) if path else _DEFAULT_GRAPHML
    p.parent.mkdir(parents=True, exist_ok=True)

    # GraphML doesn't support list attributes — convert to strings
    H = G.copy()
    for _, data in H.nodes(data=True):
        for k, v in data.items():
            if isinstance(v, (list, set)):
                data[k] = ", ".join(str(x) for x in v)
    for _, _, data in H.edges(data=True):
        for k, v in data.items():
            if isinstance(v, (list, set)):
                data[k] = ", ".join(str(x) for x in v)

    nx.write_graphml(H, str(p))
    return p


def load_or_build(db: Database, **kwargs) -> nx.Graph:
    """Load cached graph or build fresh."""
    G = load_graph()
    if G is not None:
        return G
    G = build_graph(db, **kwargs)
    save_graph(G)
    return G


def graph_summary(G: nx.Graph) -> dict:
    """Compute summary statistics of the graph."""
    node_types: dict[str, int] = defaultdict(int)
    for _, data in G.nodes(data=True):
        node_types[data.get("node_type", "unknown")] += 1

    edge_types: dict[str, int] = defaultdict(int)
    for _, _, data in G.edges(data=True):
        edge_types[data.get("edge_type", "unknown")] += 1

    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "node_types": dict(node_types),
        "edge_types": dict(edge_types),
        "density": nx.density(G),
        "connected_components": nx.number_connected_components(G),
    }
