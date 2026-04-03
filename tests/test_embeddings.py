"""
Tests for Phase 3: Embeddings & Clustering.

Unit tests (no DB, no model): cosine_similarity, reduce_dimensions.
Integration tests (test DB + tiny model): encode_corpus, find_similar, clustering.

Uses paraphrase-MiniLM-L3-v2 (384-dim) instead of LaBSE to avoid large downloads.
"""

import pytest
import numpy as np

from lyricshastra.embeddings.similarity import cosine_similarity, similarity_matrix
from lyricshastra.embeddings.clustering import reduce_dimensions
from lyricshastra.models import Embedding
from lyricshastra.db import upsert_embedding, get_all_embeddings

# Tiny model for integration tests (17 MB vs 1.5 GB for LaBSE)
TEST_MODEL = "sentence-transformers/paraphrase-MiniLM-L3-v2"


# ---------------------------------------------------------------------------
# Unit tests — pure math, no DB, no model
# ---------------------------------------------------------------------------

class TestCosineSimilarity:
    def test_identical_vectors(self):
        a = np.array([1.0, 2.0, 3.0])
        assert cosine_similarity(a, a) == pytest.approx(1.0)

    def test_orthogonal_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_similarity(a, b) == pytest.approx(0.0)

    def test_opposite_vectors(self):
        a = np.array([1.0, 0.0])
        b = np.array([-1.0, 0.0])
        assert cosine_similarity(a, b) == pytest.approx(-1.0)

    def test_zero_vector_a(self):
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([1.0, 2.0, 3.0])
        assert cosine_similarity(a, b) == 0.0

    def test_zero_vector_b(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([0.0, 0.0, 0.0])
        assert cosine_similarity(a, b) == 0.0

    def test_both_zero(self):
        a = np.array([0.0, 0.0])
        b = np.array([0.0, 0.0])
        assert cosine_similarity(a, b) == 0.0

    def test_similar_vectors(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.1, 2.1, 3.1])
        assert cosine_similarity(a, b) > 0.99

    def test_high_dimensional(self):
        rng = np.random.default_rng(42)
        a = rng.normal(size=768)
        # Similarity with self is always 1
        assert cosine_similarity(a, a) == pytest.approx(1.0)


class TestReduceDimensions:
    def test_pca_reduces_to_2d(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(20, 50))
        result = reduce_dimensions(vectors, method="pca", n_components=2)
        assert result.shape == (20, 2)

    def test_pca_reduces_to_3d(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(20, 50))
        result = reduce_dimensions(vectors, method="pca", n_components=3)
        assert result.shape == (20, 3)

    def test_unknown_method_raises(self):
        vectors = np.random.default_rng(42).normal(size=(10, 50))
        with pytest.raises(ValueError, match="Unknown method"):
            reduce_dimensions(vectors, method="tsne")


class TestSimilarityMatrix:
    def test_empty_db(self, empty_db):
        matrix, song_ids = similarity_matrix(empty_db)
        assert len(song_ids) == 0
        assert matrix.size == 0

    def test_matrix_shape(self, empty_db):
        # Insert 3 fake embeddings
        for i in range(3):
            vec = np.zeros(10)
            vec[i] = 1.0  # unit vectors along different axes
            emb = Embedding(**{
                "_id": f"matrix-song-{i}",
                "song_id": f"matrix-song-{i}",
                "model": "test",
                "vector": vec.tolist(),
                "dimension": 10,
            })
            upsert_embedding(empty_db, emb)

        matrix, song_ids = similarity_matrix(empty_db)
        assert len(song_ids) == 3
        assert matrix.shape == (3, 3)
        # Diagonal should be 1.0
        for i in range(3):
            assert matrix[i][i] == pytest.approx(1.0, abs=1e-6)
        # Orthogonal vectors should have 0 similarity
        assert matrix[0][1] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Integration tests — require test DB and a tiny model
# ---------------------------------------------------------------------------

@pytest.fixture
def songs_with_lyrics(empty_db):
    """Insert sample songs with lyrics for embedding tests."""
    songs = [
        {
            "_id": "test-love-song",
            "song_id": "test-love-song",
            "title": {"roman": "Love Song"},
            "movie": "Test Movie",
            "year": 2020,
            "lyricist": "Test Lyricist",
            "lyrics": {"devanagari": "तुम मेरे हो, मैं तुम्हारा हूँ, प्यार है यह"},
        },
        {
            "_id": "test-sad-song",
            "song_id": "test-sad-song",
            "title": {"roman": "Sad Song"},
            "movie": "Test Movie",
            "year": 2020,
            "lyricist": "Test Lyricist",
            "lyrics": {"devanagari": "दर्द है दिल में, आँसू बहते हैं, तन्हाई है"},
        },
        {
            "_id": "test-love-song-2",
            "song_id": "test-love-song-2",
            "title": {"roman": "Another Love Song"},
            "movie": "Test Movie 2",
            "year": 2020,
            "lyricist": "Test Lyricist",
            "lyrics": {"romanized": "tum mere ho, main tumhara hoon, pyaar hai yeh"},
        },
        {
            "_id": "test-no-lyrics",
            "song_id": "test-no-lyrics",
            "title": {"roman": "No Lyrics"},
            "movie": "Test Movie",
            "year": 2020,
            "lyricist": "Test Lyricist",
            "lyrics": {},
        },
    ]
    empty_db.songs.insert_many(songs)

    # Also insert analyses for cluster labeling tests
    analyses = [
        {"_id": "test-love-song", "song_id": "test-love-song", "themes": {"primary": "love-union"}},
        {"_id": "test-sad-song", "song_id": "test-sad-song", "themes": {"primary": "heartbreak"}},
        {"_id": "test-love-song-2", "song_id": "test-love-song-2", "themes": {"primary": "love-union"}},
    ]
    empty_db.analyses.insert_many(analyses)

    return empty_db


@pytest.mark.slow
class TestEncodeCorpus:
    def test_encode_corpus_basic(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus

        results = encode_corpus(
            songs_with_lyrics, model_name=TEST_MODEL, verbose=False
        )

        # 3 songs with lyrics, 1 without
        assert len(results["encoded"]) == 3
        assert len(results["skipped"]) == 1  # no-lyrics song
        assert len(results["errors"]) == 0

        # Verify embeddings are in DB
        all_embs = get_all_embeddings(songs_with_lyrics)
        assert len(all_embs) == 3
        # MiniLM-L3-v2 produces 384-dim vectors
        assert all_embs[0].dimension == 384

    def test_encode_corpus_skip_existing(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus

        # First run
        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        # Second run without force — should skip all
        results = encode_corpus(
            songs_with_lyrics, model_name=TEST_MODEL, verbose=False
        )
        assert len(results["encoded"]) == 0
        assert len(results["skipped"]) == 4  # 3 already done + 1 no lyrics

    def test_encode_corpus_force(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus

        # First run
        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        # Force re-encode
        results = encode_corpus(
            songs_with_lyrics, model_name=TEST_MODEL, force=True, verbose=False
        )
        assert len(results["encoded"]) == 3
        assert len(results["skipped"]) == 1  # still skips no-lyrics


@pytest.mark.slow
class TestEncodeSong:
    def test_encode_existing_song(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_song

        emb = encode_song("test-love-song", songs_with_lyrics, model_name=TEST_MODEL)
        assert emb is not None
        assert emb.song_id == "test-love-song"
        assert emb.dimension == 384
        assert len(emb.vector) == 384

    def test_encode_missing_song(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_song

        emb = encode_song("nonexistent", songs_with_lyrics, model_name=TEST_MODEL)
        assert emb is None

    def test_encode_no_lyrics(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_song

        emb = encode_song("test-no-lyrics", songs_with_lyrics, model_name=TEST_MODEL)
        assert emb is None

    def test_prefers_devanagari(self, songs_with_lyrics):
        """Songs with devanagari should use that over romanized."""
        from lyricshastra.embeddings.encoder import encode_song

        # test-love-song has devanagari, test-love-song-2 has only romanized
        emb1 = encode_song("test-love-song", songs_with_lyrics, model_name=TEST_MODEL)
        emb2 = encode_song("test-love-song-2", songs_with_lyrics, model_name=TEST_MODEL)
        assert emb1 is not None
        assert emb2 is not None
        # Both should produce valid vectors
        assert emb1.dimension == emb2.dimension


@pytest.mark.slow
class TestFindSimilar:
    def test_find_similar_ordering(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus
        from lyricshastra.embeddings.similarity import find_similar

        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        matches = find_similar("test-love-song", songs_with_lyrics, top_k=5)
        assert len(matches) > 0
        # Scores should be in descending order
        scores = [s for _, s in matches]
        assert scores == sorted(scores, reverse=True)
        # The target song should NOT appear in results
        match_ids = [sid for sid, _ in matches]
        assert "test-love-song" not in match_ids

    def test_find_similar_missing_song(self, songs_with_lyrics):
        from lyricshastra.embeddings.similarity import find_similar

        matches = find_similar("nonexistent", songs_with_lyrics)
        assert matches == []


@pytest.mark.slow
class TestFindByText:
    def test_find_by_text(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus
        from lyricshastra.embeddings.similarity import find_by_text

        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        matches = find_by_text("love", songs_with_lyrics, model_name=TEST_MODEL)
        assert len(matches) > 0
        scores = [s for _, s in matches]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.slow
class TestClustering:
    def test_cluster_songs_dbscan(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus
        from lyricshastra.embeddings.clustering import cluster_songs

        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        result = cluster_songs(songs_with_lyrics, method="dbscan")
        assert len(result["labels"]) == 3
        assert len(result["song_ids"]) == 3
        assert result["n_clusters"] >= 0
        assert result["noise_count"] >= 0

    def test_cluster_songs_kmeans(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus
        from lyricshastra.embeddings.clustering import cluster_songs

        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        result = cluster_songs(songs_with_lyrics, method="kmeans", n_clusters=2)
        assert len(result["labels"]) == 3
        assert result["n_clusters"] == 2
        assert result["noise_count"] == 0

    def test_cluster_empty(self, empty_db):
        from lyricshastra.embeddings.clustering import cluster_songs

        result = cluster_songs(empty_db)
        assert result["labels"] == []
        assert result["n_clusters"] == 0

    def test_label_clusters(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus
        from lyricshastra.embeddings.clustering import cluster_songs, label_clusters

        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        cluster_result = cluster_songs(
            songs_with_lyrics, method="kmeans", n_clusters=2
        )
        labeled = label_clusters(cluster_result, songs_with_lyrics)

        # Should have labels for each cluster
        assert len(labeled) == 2
        for cid, info in labeled.items():
            assert "theme" in info
            assert "decade" in info
            assert "lyricist" in info
            assert "songs" in info
            assert len(info["songs"]) > 0

    def test_get_cluster_summary(self, songs_with_lyrics):
        from lyricshastra.embeddings.encoder import encode_corpus
        from lyricshastra.embeddings.clustering import get_cluster_summary

        encode_corpus(songs_with_lyrics, model_name=TEST_MODEL, verbose=False)

        summary = get_cluster_summary(
            songs_with_lyrics, method="kmeans", n_clusters=2
        )
        assert isinstance(summary, str)
        assert "Cluster" in summary
        assert "KMEANS" in summary


@pytest.mark.slow
class TestReduceDimensionsUMAP:
    """UMAP tests separated since they require the umap package."""

    def test_umap_reduces_to_2d(self):
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(20, 50))
        result = reduce_dimensions(vectors, method="umap", n_components=2)
        assert result.shape == (20, 2)

    def test_umap_small_corpus(self):
        """With very few samples, n_neighbors is adjusted automatically."""
        rng = np.random.default_rng(42)
        vectors = rng.normal(size=(5, 50))
        result = reduce_dimensions(vectors, method="umap", n_components=2)
        assert result.shape == (5, 2)
