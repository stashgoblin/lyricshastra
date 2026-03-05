"""
Integration tests for lyricshastra/db.py.

Uses the lyricshastra_test MongoDB database.
Requires MongoDB running on localhost:27017.
"""

import pytest
from datetime import datetime

from lyricshastra.models import Song, SongTitle, SongMovie, SongCredits, SongLanguage, SongSource, SongAnalysis, Embedding
from lyricshastra.db import (
    insert_song, upsert_song, get_song, update_song, delete_song,
    list_songs, count_songs, search_text,
    upsert_analysis, get_analysis,
    upsert_embedding, get_embedding, get_all_embeddings,
)
from tests.conftest import SAMPLE_SONGS_RAW
from lyricshastra.normalizer import normalize_song_dict


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_song(raw: dict) -> Song:
    d = normalize_song_dict(raw)
    return Song.model_validate(d)


def seed_songs(db) -> list[Song]:
    songs = [make_song(r) for r in SAMPLE_SONGS_RAW]
    for s in songs:
        upsert_song(db, s)
    return songs


# ---------------------------------------------------------------------------
# CRUD tests
# ---------------------------------------------------------------------------

class TestSongCRUD:
    def test_insert_and_get(self, empty_db):
        song = make_song(SAMPLE_SONGS_RAW[0])
        song_id = insert_song(empty_db, song)
        assert song_id == song.id

        fetched = get_song(empty_db, song_id)
        assert fetched is not None
        assert fetched.id == song_id
        assert fetched.title.romanized == song.title.romanized

    def test_get_nonexistent_returns_none(self, empty_db):
        result = get_song(empty_db, "nonexistent-song-id")
        assert result is None

    def test_upsert_replaces_document(self, empty_db):
        song = make_song(SAMPLE_SONGS_RAW[0])
        upsert_song(empty_db, song)

        # Modify and upsert again
        song2 = song.model_copy(update={"lyrics": None})
        upsert_song(empty_db, song2)

        assert count_songs(empty_db) == 1  # still one document

    def test_update_song(self, empty_db):
        song = make_song(SAMPLE_SONGS_RAW[0])
        upsert_song(empty_db, song)

        updated = update_song(empty_db, song.id, {"source.verified": True})
        assert updated is True

        fetched = get_song(empty_db, song.id)
        assert fetched.source.verified is True

    def test_update_nonexistent_returns_false(self, empty_db):
        result = update_song(empty_db, "no-such-song", {"source.verified": True})
        assert result is False

    def test_delete_song(self, empty_db):
        song = make_song(SAMPLE_SONGS_RAW[0])
        upsert_song(empty_db, song)

        deleted = delete_song(empty_db, song.id)
        assert deleted is True
        assert get_song(empty_db, song.id) is None

    def test_delete_nonexistent_returns_false(self, empty_db):
        result = delete_song(empty_db, "no-such-song")
        assert result is False


# ---------------------------------------------------------------------------
# List / filter tests
# ---------------------------------------------------------------------------

class TestListSongs:
    @pytest.fixture(autouse=True)
    def _seed(self, empty_db):
        seed_songs(empty_db)

    def test_list_all(self, empty_db):
        songs = list_songs(empty_db, limit=100)
        assert len(songs) == len(SAMPLE_SONGS_RAW)

    def test_list_by_lyricist(self, empty_db):
        songs = list_songs(empty_db, lyricist="gulzar")
        assert len(songs) == 3  # Tere Bina, Tujhse Naraz, Chaiyya Chaiyya
        for s in songs:
            assert "gulzar" in s.credits.lyricists

    def test_list_by_decade(self, empty_db):
        songs = list_songs(empty_db, decade=1960)
        assert len(songs) == 1
        assert songs[0].title.romanized == "Lag Ja Gale"

    def test_list_by_mood(self, empty_db):
        songs = list_songs(empty_db, mood="romantic")
        assert len(songs) >= 2

    def test_count_songs(self, empty_db):
        total = count_songs(empty_db)
        assert total == len(SAMPLE_SONGS_RAW)

    def test_pagination_limit(self, empty_db):
        songs = list_songs(empty_db, limit=3)
        assert len(songs) == 3

    def test_pagination_offset(self, empty_db):
        first_page = list_songs(empty_db, limit=5, offset=0)
        second_page = list_songs(empty_db, limit=5, offset=5)
        all_songs = list_songs(empty_db, limit=100)

        combined = first_page + second_page
        assert len(combined) == len(all_songs)
        assert {s.id for s in combined} == {s.id for s in all_songs}


# ---------------------------------------------------------------------------
# Text search tests
# ---------------------------------------------------------------------------

class TestTextSearch:
    @pytest.fixture(autouse=True)
    def _seed(self, empty_db):
        seed_songs(empty_db)

    def test_search_romanized_title(self, empty_db):
        results = search_text(empty_db, "Chaiyya")
        assert any("chaiyya" in s.id for s in results)

    def test_search_devanagari(self, empty_db):
        results = search_text(empty_db, "गले")
        assert len(results) >= 1

    def test_search_no_results(self, empty_db):
        results = search_text(empty_db, "xyzxyzxyz_no_match_ever")
        assert results == []


# ---------------------------------------------------------------------------
# Analysis CRUD
# ---------------------------------------------------------------------------

class TestAnalysisCRUD:
    def test_upsert_and_get(self, empty_db):
        analysis = SongAnalysis(
            **{
                "_id": "test-song-id",
                "song_id": "test-song-id",
            }
        )
        upsert_analysis(empty_db, analysis)

        fetched = get_analysis(empty_db, "test-song-id")
        assert fetched is not None
        assert fetched.song_id == "test-song-id"

    def test_get_nonexistent_returns_none(self, empty_db):
        result = get_analysis(empty_db, "no-analysis-here")
        assert result is None


# ---------------------------------------------------------------------------
# Embedding CRUD
# ---------------------------------------------------------------------------

class TestEmbeddingCRUD:
    def test_upsert_and_get(self, empty_db):
        emb = Embedding(
            **{
                "_id": "test-song-emb",
                "song_id": "test-song-emb",
                "model": "LaBSE",
                "vector": [0.1, 0.2, 0.3],
                "dimension": 3,
            }
        )
        upsert_embedding(empty_db, emb)

        fetched = get_embedding(empty_db, "test-song-emb")
        assert fetched is not None
        assert fetched.vector == [0.1, 0.2, 0.3]

    def test_get_all_embeddings(self, empty_db):
        for i in range(3):
            emb = Embedding(
                **{
                    "_id": f"song-{i}",
                    "song_id": f"song-{i}",
                    "model": "LaBSE",
                    "vector": [float(i)],
                    "dimension": 1,
                }
            )
            upsert_embedding(empty_db, emb)

        all_embs = get_all_embeddings(empty_db)
        assert len(all_embs) == 3
