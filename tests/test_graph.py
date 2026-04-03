"""
Tests for Phase 4: Knowledge Graph (NetworkX + Louvain).

Test fixture: 5 sample songs with credits, analyses, and fake 10-dim
embeddings covering 2 lyricists, 2 composers, 3 singers, 2 decades,
3 themes.
"""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from lyricshastra.models import Song, SongAnalysis, Embedding
from lyricshastra.db import upsert_song, upsert_analysis, upsert_embedding


# ---------------------------------------------------------------------------
# Fixture data: 5 songs, 2 lyricists, 2 composers, 3 singers, 2 decades, 3 themes
# ---------------------------------------------------------------------------

GRAPH_SONGS = [
    {
        "_id": "aandhi-tere-bina",
        "title": {"romanized": "Tere Bina Zindagi Se", "devanagari": "तेरे बिना", "normalized": "tere-bina-zindagi-se"},
        "movie": {"title": "Aandhi", "year": 1975, "decade": 1970},
        "credits": {"lyricists": ["gulzar"], "composers": ["rd-burman"], "singers": ["lata-mangeshkar", "kishore-kumar"]},
        "lyrics": {"devanagari": "तेरे बिना ज़िंदगी से कोई शिकवा तो नहीं"},
        "language": {"primary": "hi", "script_mix": {"devanagari": 1.0}},
        "tags": [],
        "source": {"provider": "csv", "verified": True},
    },
    {
        "_id": "masoom-tujhse-naraz",
        "title": {"romanized": "Tujhse Naraz Nahin", "devanagari": "तुझसे नाराज़", "normalized": "tujhse-naraz-nahin"},
        "movie": {"title": "Masoom", "year": 1983, "decade": 1980},
        "credits": {"lyricists": ["gulzar"], "composers": ["rd-burman"], "singers": ["lata-mangeshkar"]},
        "lyrics": {"devanagari": "तुझसे नाराज़ नहीं ज़िन्दगी"},
        "language": {"primary": "hi", "script_mix": {"devanagari": 1.0}},
        "tags": [],
        "source": {"provider": "csv", "verified": True},
    },
    {
        "_id": "dil-se-chaiyya-chaiyya",
        "title": {"romanized": "Chaiyya Chaiyya", "devanagari": "छैयाँ छैयाँ", "normalized": "chaiyya-chaiyya"},
        "movie": {"title": "Dil Se", "year": 1998, "decade": 1990},
        "credits": {"lyricists": ["gulzar"], "composers": ["ar-rahman"], "singers": ["sukhwinder-singh"]},
        "lyrics": {"devanagari": "छैयाँ छैयाँ छैयाँ छैयाँ"},
        "language": {"primary": "hi", "script_mix": {"devanagari": 1.0}},
        "tags": [],
        "source": {"provider": "csv", "verified": True},
    },
    {
        "_id": "kal-ho-naa-ho-title",
        "title": {"romanized": "Kal Ho Naa Ho", "devanagari": "कल हो न हो", "normalized": "kal-ho-naa-ho"},
        "movie": {"title": "Kal Ho Naa Ho", "year": 2003, "decade": 2000},
        "credits": {"lyricists": ["javed-akhtar"], "composers": ["shankar-ehsaan-loy"], "singers": ["sonu-nigam"]},
        "lyrics": {"devanagari": "हर घड़ी बदल रही है रूप ज़िंदगी"},
        "language": {"primary": "hi", "script_mix": {"devanagari": 1.0}},
        "tags": [],
        "source": {"provider": "csv", "verified": True},
    },
    {
        "_id": "lagaan-mitwa",
        "title": {"romanized": "Mitwa", "devanagari": "मितवा", "normalized": "mitwa"},
        "movie": {"title": "Lagaan", "year": 2001, "decade": 2000},
        "credits": {"lyricists": ["javed-akhtar"], "composers": ["ar-rahman"], "singers": ["sukhwinder-singh"]},
        "lyrics": {"devanagari": "मितवा रे मितवा"},
        "language": {"primary": "hi", "script_mix": {"devanagari": 1.0}},
        "tags": [],
        "source": {"provider": "csv", "verified": True},
    },
]

GRAPH_ANALYSES = [
    {
        "_id": "aandhi-tere-bina",
        "song_id": "aandhi-tere-bina",
        "structure": {"total_lines": 10},
        "vocabulary": {"type_token_ratio": 0.8, "language_layers": {"urdu_persian": 0.3, "hindustani": 0.5, "sanskrit_tatsam": 0.1, "english": 0.0, "other": 0.1}},
        "themes": {"primary": "love-separation", "secondary": ["philosophy"]},
    },
    {
        "_id": "masoom-tujhse-naraz",
        "song_id": "masoom-tujhse-naraz",
        "structure": {"total_lines": 8},
        "vocabulary": {"type_token_ratio": 0.75, "language_layers": {"urdu_persian": 0.2, "hindustani": 0.6, "sanskrit_tatsam": 0.1, "english": 0.0, "other": 0.1}},
        "themes": {"primary": "philosophy", "secondary": ["love-separation"]},
    },
    {
        "_id": "dil-se-chaiyya-chaiyya",
        "song_id": "dil-se-chaiyya-chaiyya",
        "structure": {"total_lines": 12},
        "vocabulary": {"type_token_ratio": 0.7, "language_layers": {"urdu_persian": 0.4, "hindustani": 0.4, "sanskrit_tatsam": 0.1, "english": 0.0, "other": 0.1}},
        "themes": {"primary": "love-devotion", "secondary": ["philosophy"]},
    },
    {
        "_id": "kal-ho-naa-ho-title",
        "song_id": "kal-ho-naa-ho-title",
        "structure": {"total_lines": 14},
        "vocabulary": {"type_token_ratio": 0.65, "language_layers": {"urdu_persian": 0.15, "hindustani": 0.6, "sanskrit_tatsam": 0.05, "english": 0.1, "other": 0.1}},
        "themes": {"primary": "philosophy", "secondary": ["love-separation"]},
    },
    {
        "_id": "lagaan-mitwa",
        "song_id": "lagaan-mitwa",
        "structure": {"total_lines": 10},
        "vocabulary": {"type_token_ratio": 0.6, "language_layers": {"urdu_persian": 0.1, "hindustani": 0.7, "sanskrit_tatsam": 0.1, "english": 0.0, "other": 0.1}},
        "themes": {"primary": "love-devotion", "secondary": []},
    },
]

# Fake 10-dim embeddings designed so:
# - Songs 0,1 (gulzar 70s/80s) are very similar
# - Songs 2,4 (ar-rahman songs) are moderately similar
# - Song 3 (javed-akhtar/SEL) is somewhat different
_rng = np.random.RandomState(42)
_base_gulzar = _rng.randn(10)
_base_rahman = _rng.randn(10)
_base_other = _rng.randn(10)

GRAPH_EMBEDDINGS = [
    {"_id": "aandhi-tere-bina", "song_id": "aandhi-tere-bina", "model": "test", "vector": (_base_gulzar + 0.05 * _rng.randn(10)).tolist(), "dimension": 10},
    {"_id": "masoom-tujhse-naraz", "song_id": "masoom-tujhse-naraz", "model": "test", "vector": (_base_gulzar + 0.1 * _rng.randn(10)).tolist(), "dimension": 10},
    {"_id": "dil-se-chaiyya-chaiyya", "song_id": "dil-se-chaiyya-chaiyya", "model": "test", "vector": (_base_rahman + 0.1 * _rng.randn(10)).tolist(), "dimension": 10},
    {"_id": "kal-ho-naa-ho-title", "song_id": "kal-ho-naa-ho-title", "model": "test", "vector": (_base_other + 0.1 * _rng.randn(10)).tolist(), "dimension": 10},
    {"_id": "lagaan-mitwa", "song_id": "lagaan-mitwa", "model": "test", "vector": (_base_rahman + 0.15 * _rng.randn(10)).tolist(), "dimension": 10},
]


@pytest.fixture
def graph_db(empty_db):
    """Populate empty_db with the 5 graph test songs, analyses, and embeddings."""
    db = empty_db
    for raw in GRAPH_SONGS:
        db.songs.insert_one(raw)
    for raw in GRAPH_ANALYSES:
        db.analyses.insert_one(raw)
    for raw in GRAPH_EMBEDDINGS:
        db.embeddings.insert_one(raw)
    return db


@pytest.fixture
def full_graph(graph_db):
    """Build a complete knowledge graph from graph_db fixture."""
    from lyricshastra.graph.builder import build_graph
    return build_graph(graph_db, verbose=False, similarity_threshold=0.50)


# ===========================================================================
# TestBuildGraph
# ===========================================================================

class TestBuildGraph:

    def test_node_count(self, full_graph):
        """5 songs + persons + themes + eras = expected node count."""
        G = full_graph
        node_types = {}
        for _, d in G.nodes(data=True):
            t = d.get("node_type", "unknown")
            node_types[t] = node_types.get(t, 0) + 1

        assert node_types["song"] == 5
        # Persons: gulzar, rd-burman, ar-rahman, lata-mangeshkar, kishore-kumar,
        #          javed-akhtar, shankar-ehsaan-loy, sukhwinder-singh, sonu-nigam
        assert node_types["person"] == 9
        # Themes: love-separation, philosophy, love-devotion
        assert node_types["theme"] == 3
        # Eras: 1970, 1980, 1990, 2000
        assert node_types["era"] == 4

    def test_song_node_attributes(self, full_graph):
        """Song nodes have expected attributes."""
        G = full_graph
        node = G.nodes["song:aandhi-tere-bina"]
        assert node["node_type"] == "song"
        assert node["title"] == "Tere Bina Zindagi Se"
        assert node["movie"] == "Aandhi"
        assert node["year"] == 1975
        assert node["decade"] == 1970
        assert node["has_lyrics"] is True
        assert node["primary_theme"] == "love-separation"
        assert node["ttr"] == 0.8
        assert node["urdu_ratio"] == 0.3

    def test_person_node_attributes(self, full_graph):
        """Person nodes have derived attributes."""
        G = full_graph
        node = G.nodes["person:gulzar"]
        assert node["node_type"] == "person"
        assert node["person_id"] == "gulzar"
        assert "lyricist" in node["roles"]
        assert node["song_count"] == 3  # 3 songs as lyricist

    def test_theme_node_attributes(self, full_graph):
        G = full_graph
        node = G.nodes["theme:philosophy"]
        assert node["node_type"] == "theme"
        # philosophy: primary for masoom+kal-ho-naa-ho, secondary for aandhi+chaiyya
        assert node["song_count"] == 4

    def test_era_node_attributes(self, full_graph):
        G = full_graph
        node = G.nodes["era:1970"]
        assert node["node_type"] == "era"
        assert node["label"] == "1970s"
        assert node["song_count"] == 1

    def test_credit_edges(self, full_graph):
        """WROTE/COMPOSED/SANG edges exist."""
        G = full_graph
        assert G.has_edge("person:gulzar", "song:aandhi-tere-bina")
        assert G.edges["person:gulzar", "song:aandhi-tere-bina"]["edge_type"] == "WROTE"

        assert G.has_edge("person:rd-burman", "song:aandhi-tere-bina")
        assert G.edges["person:rd-burman", "song:aandhi-tere-bina"]["edge_type"] == "COMPOSED"

        assert G.has_edge("person:lata-mangeshkar", "song:aandhi-tere-bina")
        assert G.edges["person:lata-mangeshkar", "song:aandhi-tere-bina"]["edge_type"] == "SANG"

    def test_theme_edges(self, full_graph):
        """HAS_THEME edges for primary and secondary themes."""
        G = full_graph
        assert G.has_edge("song:aandhi-tere-bina", "theme:love-separation")
        assert G.edges["song:aandhi-tere-bina", "theme:love-separation"]["rank"] == "primary"

        assert G.has_edge("song:aandhi-tere-bina", "theme:philosophy")
        assert G.edges["song:aandhi-tere-bina", "theme:philosophy"]["rank"] == "secondary"

    def test_era_edges(self, full_graph):
        """IN_ERA edges exist."""
        G = full_graph
        assert G.has_edge("song:aandhi-tere-bina", "era:1970")
        assert G.edges["song:aandhi-tere-bina", "era:1970"]["edge_type"] == "IN_ERA"

    def test_similarity_edges(self, full_graph):
        """SIMILAR_TO edges exist between similar songs."""
        G = full_graph
        # At least some similarity edges should exist with threshold 0.50
        sim_edges = [
            (u, v) for u, v, d in G.edges(data=True)
            if d.get("edge_type") == "SIMILAR_TO"
        ]
        assert len(sim_edges) > 0

    def test_collaboration_edges(self, full_graph):
        """COLLABORATED_WITH edges derived from shared songs."""
        G = full_graph
        # Gulzar & RD Burman share 2 songs (aandhi, masoom)
        assert G.has_edge("person:gulzar", "person:rd-burman")
        edge = G.edges["person:gulzar", "person:rd-burman"]
        assert edge["edge_type"] == "COLLABORATED_WITH"
        assert edge["weight"] == 2

        # Gulzar & AR Rahman share 1 song (chaiyya)
        assert G.has_edge("person:gulzar", "person:ar-rahman")
        assert G.edges["person:gulzar", "person:ar-rahman"]["weight"] == 1

    def test_empty_db(self, empty_db):
        """Building from empty DB produces empty graph."""
        from lyricshastra.graph.builder import build_graph
        G = build_graph(empty_db, verbose=False)
        assert G.number_of_nodes() == 0
        assert G.number_of_edges() == 0

    def test_graph_summary(self, full_graph):
        """graph_summary returns expected structure."""
        from lyricshastra.graph.builder import graph_summary
        summary = graph_summary(full_graph)
        assert summary["total_nodes"] == 5 + 9 + 3 + 4  # 21
        assert summary["total_edges"] > 0
        assert "song" in summary["node_types"]
        assert "person" in summary["node_types"]
        assert "WROTE" in summary["edge_types"]
        assert "density" in summary
        assert "connected_components" in summary


# ===========================================================================
# TestGraphSerialization
# ===========================================================================

class TestGraphSerialization:

    def test_pickle_roundtrip(self, full_graph):
        """Save and load graph via pickle."""
        from lyricshastra.graph.builder import save_graph, load_graph
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.gpickle"
            save_graph(full_graph, path)
            assert path.exists()

            loaded = load_graph(path)
            assert loaded is not None
            assert loaded.number_of_nodes() == full_graph.number_of_nodes()
            assert loaded.number_of_edges() == full_graph.number_of_edges()

    def test_graphml_export(self, full_graph):
        """Export to GraphML creates a valid file."""
        from lyricshastra.graph.builder import export_graphml
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.graphml"
            result = export_graphml(full_graph, path)
            assert result.exists()
            assert result.stat().st_size > 0

    def test_load_nonexistent_returns_none(self):
        """Loading from nonexistent path returns None."""
        from lyricshastra.graph.builder import load_graph
        result = load_graph(Path("/nonexistent/path/graph.gpickle"))
        assert result is None

    def test_load_or_build_builds_fresh(self, graph_db):
        """load_or_build builds when no cache exists."""
        from lyricshastra.graph.builder import load_or_build, save_graph
        with tempfile.TemporaryDirectory() as tmpdir:
            # Patch the default path temporarily
            import lyricshastra.graph.builder as mod
            orig_pickle = mod._DEFAULT_PICKLE
            mod._DEFAULT_PICKLE = Path(tmpdir) / "test.gpickle"
            try:
                G = load_or_build(graph_db, verbose=False, similarity_threshold=0.50)
                assert G.number_of_nodes() > 0
                # Second call should load from cache
                G2 = load_or_build(graph_db, verbose=False)
                assert G2.number_of_nodes() == G.number_of_nodes()
            finally:
                mod._DEFAULT_PICKLE = orig_pickle


# ===========================================================================
# TestCommunities
# ===========================================================================

class TestCommunities:

    def test_extract_collaboration_subgraph(self, full_graph):
        """Collaboration subgraph has only person nodes and COLLABORATED_WITH edges."""
        from lyricshastra.graph.communities import extract_collaboration_subgraph
        H = extract_collaboration_subgraph(full_graph)
        for _, d in H.nodes(data=True):
            assert d.get("node_type") == "person"
        for _, _, d in H.edges(data=True):
            assert d.get("edge_type") == "COLLABORATED_WITH"

    def test_extract_similarity_subgraph(self, full_graph):
        """Similarity subgraph has only song nodes and SIMILAR_TO edges."""
        from lyricshastra.graph.communities import extract_similarity_subgraph
        H = extract_similarity_subgraph(full_graph)
        for _, d in H.nodes(data=True):
            assert d.get("node_type") == "song"
        for _, _, d in H.edges(data=True):
            assert d.get("edge_type") == "SIMILAR_TO"

    def test_detect_communities_collaboration(self, full_graph):
        """Louvain detects at least 1 community on collaboration subgraph."""
        from lyricshastra.graph.communities import detect_communities
        result = detect_communities(full_graph, subgraph="collaboration")
        assert result["n_communities"] >= 1
        assert "modularity" in result
        assert isinstance(result["communities"], dict)
        # All person nodes should be assigned
        total_members = sum(len(m) for m in result["communities"].values())
        person_count = sum(
            1 for _, d in full_graph.nodes(data=True)
            if d.get("node_type") == "person"
        )
        assert total_members == person_count

    def test_detect_communities_similarity(self, full_graph):
        """Louvain works on similarity subgraph."""
        from lyricshastra.graph.communities import detect_communities
        result = detect_communities(full_graph, subgraph="similarity")
        assert result["n_communities"] >= 1

    def test_detect_communities_empty(self, empty_db):
        """Communities on empty graph returns empty."""
        from lyricshastra.graph.builder import build_graph
        from lyricshastra.graph.communities import detect_communities
        G = build_graph(empty_db, verbose=False)
        result = detect_communities(G, subgraph="collaboration")
        assert result["n_communities"] == 0
        assert result["communities"] == {}

    def test_compute_person_metrics(self, full_graph):
        """Person metrics include degree, betweenness, pagerank."""
        from lyricshastra.graph.communities import compute_person_metrics
        metrics = compute_person_metrics(full_graph)
        assert "person:gulzar" in metrics
        m = metrics["person:gulzar"]
        assert "degree" in m
        assert "weighted_degree" in m
        assert "betweenness" in m
        assert "pagerank" in m
        assert "community_id" in m
        assert m["degree"] > 0  # Gulzar collaborates with multiple people

    def test_label_communities(self, full_graph, graph_db):
        """Community labels contain meaningful text."""
        from lyricshastra.graph.communities import detect_communities, label_communities
        result = detect_communities(full_graph, subgraph="collaboration")
        labels = label_communities(result, full_graph, graph_db)
        assert len(labels) == result["n_communities"]
        for cid, label in labels.items():
            assert isinstance(label, str)
            assert len(label) > 0

    def test_get_community_summary(self, full_graph, graph_db):
        """Community summary returns a non-empty string."""
        from lyricshastra.graph.communities import get_community_summary
        summary = get_community_summary(full_graph, graph_db)
        assert isinstance(summary, str)
        assert "Community Detection" in summary
        assert "Modularity" in summary

    def test_invalid_subgraph_raises(self, full_graph):
        """Invalid subgraph type raises ValueError."""
        from lyricshastra.graph.communities import detect_communities
        with pytest.raises(ValueError, match="Unknown subgraph"):
            detect_communities(full_graph, subgraph="invalid")


# ===========================================================================
# TestQueries
# ===========================================================================

class TestQueries:

    def test_person_profile(self, full_graph):
        """person_profile returns songs, collaborators, themes."""
        from lyricshastra.graph.queries import person_profile
        profile = person_profile(full_graph, "gulzar")
        assert profile["person"]["name"] == "Gulzar"
        assert len(profile["songs"]) == 3
        assert len(profile["collaborators"]) > 0
        assert "love-separation" in profile["themes"] or "philosophy" in profile["themes"]
        # Decades should include 1970 and/or 1980
        assert len(profile["decades"]) >= 2

    def test_person_profile_not_found(self, full_graph):
        """person_profile returns empty dict for unknown person."""
        from lyricshastra.graph.queries import person_profile
        assert person_profile(full_graph, "nonexistent") == {}

    def test_song_connections(self, full_graph):
        """song_connections returns credits, themes, era."""
        from lyricshastra.graph.queries import song_connections
        conn = song_connections(full_graph, "aandhi-tere-bina")
        assert conn["song"]["title"] == "Tere Bina Zindagi Se"
        assert len(conn["lyricists"]) == 1
        assert conn["lyricists"][0]["person_id"] == "gulzar"
        assert len(conn["composers"]) == 1
        assert len(conn["singers"]) == 2
        assert len(conn["themes"]) >= 1
        assert conn["era"]["decade"] == 1970

    def test_song_connections_not_found(self, full_graph):
        """song_connections returns empty dict for unknown song."""
        from lyricshastra.graph.queries import song_connections
        assert song_connections(full_graph, "nonexistent") == {}

    def test_shortest_path_same_lyricist(self, full_graph):
        """Two Gulzar songs should have a path (possibly direct via SIMILAR_TO)."""
        from lyricshastra.graph.queries import shortest_path
        path = shortest_path(full_graph, "song:aandhi-tere-bina", "song:masoom-tujhse-naraz")
        assert path is not None
        assert len(path) >= 2  # at least source + target
        assert path[0]["id"] == "song:aandhi-tere-bina"
        assert path[-1]["id"] == "song:masoom-tujhse-naraz"

    def test_shortest_path_cross_lyricist(self, full_graph):
        """Gulzar and Javed Akhtar songs should connect via shared singers/composers."""
        from lyricshastra.graph.queries import shortest_path
        path = shortest_path(full_graph, "person:gulzar", "person:javed-akhtar")
        assert path is not None
        assert len(path) >= 3

    def test_shortest_path_no_path(self, full_graph):
        """No path between disconnected nodes returns None."""
        from lyricshastra.graph.queries import shortest_path
        result = shortest_path(full_graph, "song:aandhi-tere-bina", "nonexistent:node")
        assert result is None

    def test_collaboration_ego(self, full_graph):
        """Ego network for gulzar includes direct collaborators."""
        from lyricshastra.graph.queries import collaboration_ego
        ego = collaboration_ego(full_graph, "gulzar", hops=1)
        assert ego["center"]["person_id"] == "gulzar"
        assert ego["node_count"] >= 2  # At least gulzar + 1 collaborator
        node_ids = [n["id"] for n in ego["nodes"]]
        # RD Burman should be a direct collaborator
        assert "person:rd-burman" in node_ids

    def test_collaboration_ego_not_found(self, full_graph):
        """Ego for unknown person returns empty."""
        from lyricshastra.graph.queries import collaboration_ego
        assert collaboration_ego(full_graph, "nonexistent") == {}

    def test_era_snapshot(self, full_graph):
        """era_snapshot returns songs and people for the 2000s."""
        from lyricshastra.graph.queries import era_snapshot
        snapshot = era_snapshot(full_graph, 2000)
        assert snapshot["era"]["decade"] == 2000
        assert len(snapshot["songs"]) == 2  # kal-ho-naa-ho + lagaan-mitwa
        assert len(snapshot["top_people"]) > 0
        assert len(snapshot["top_themes"]) > 0

    def test_era_snapshot_not_found(self, full_graph):
        """Unknown era returns empty dict."""
        from lyricshastra.graph.queries import era_snapshot
        assert era_snapshot(full_graph, 1940) == {}

    def test_theme_network(self, full_graph):
        """theme_network returns songs and lyricists for a theme."""
        from lyricshastra.graph.queries import theme_network
        result = theme_network(full_graph, "love-devotion")
        assert result["theme"]["name"] == "Love Devotion"
        assert len(result["songs"]) >= 2  # chaiyya + mitwa as primary
        assert len(result["top_lyricists"]) >= 1

    def test_theme_network_not_found(self, full_graph):
        from lyricshastra.graph.queries import theme_network
        assert theme_network(full_graph, "nonexistent") == {}

    def test_top_by_metric_pagerank(self, full_graph):
        """top_by_metric returns ranked person nodes."""
        from lyricshastra.graph.queries import top_by_metric
        result = top_by_metric(full_graph, metric="pagerank", node_type="person", limit=5)
        assert len(result) <= 5
        assert len(result) > 0
        assert "pagerank" in result[0]
        # First should have highest pagerank
        if len(result) > 1:
            assert result[0]["pagerank"] >= result[1]["pagerank"]

    def test_top_by_metric_degree(self, full_graph):
        from lyricshastra.graph.queries import top_by_metric
        result = top_by_metric(full_graph, metric="degree", node_type="person", limit=3)
        assert len(result) > 0
        assert "degree" in result[0]

    def test_top_by_metric_invalid(self, full_graph):
        from lyricshastra.graph.queries import top_by_metric
        with pytest.raises(ValueError, match="Unknown metric"):
            top_by_metric(full_graph, metric="invalid")

    def test_compare_lyricists(self, full_graph):
        """compare_lyricists returns side-by-side comparison."""
        from lyricshastra.graph.queries import compare_lyricists
        result = compare_lyricists(full_graph, "gulzar", "javed-akhtar")
        assert "person_1" in result
        assert "person_2" in result
        assert "shared_themes" in result
        assert "shared_decades" in result
        # Both wrote philosophy songs
        assert "philosophy" in result["shared_themes"]

    def test_compare_lyricists_not_found(self, full_graph):
        """compare_lyricists handles missing person."""
        from lyricshastra.graph.queries import compare_lyricists
        result = compare_lyricists(full_graph, "gulzar", "nonexistent")
        assert "error" in result
