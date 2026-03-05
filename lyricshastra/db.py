"""
MongoDB operations for LyricShastra.

All functions take a `db` (pymongo Database) as first argument.
Use get_db() for the dev database, get_test_db() for tests.
"""

from __future__ import annotations

from typing import Any

import pymongo
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.collection import Collection

from lyricshastra.config import MONGODB_URI, MONGODB_DB, MONGODB_TEST_DB
from lyricshastra.models import Song, Person, SongAnalysis, Embedding


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def get_client() -> MongoClient:
    return MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)


def get_db(client: MongoClient | None = None) -> Database:
    c = client or get_client()
    return c[MONGODB_DB]


def get_test_db(client: MongoClient | None = None) -> Database:
    c = client or get_client()
    return c[MONGODB_TEST_DB]


# ---------------------------------------------------------------------------
# Index setup
# ---------------------------------------------------------------------------

def create_indexes(db: Database) -> None:
    """Create all required indexes. Safe to call repeatedly (idempotent)."""
    songs: Collection = db.songs

    # Full-text search across title and lyrics fields
    songs.create_index(
        [
            ("title.romanized", pymongo.TEXT),
            ("title.devanagari", pymongo.TEXT),
            ("lyrics.devanagari", pymongo.TEXT),
            ("lyrics.romanized", pymongo.TEXT),
            ("lyrics.translation_en", pymongo.TEXT),
        ],
        name="songs_text",
        default_language="none",  # no stemming — let Hindi tokens be exact
        language_override="_no_language_override",  # our 'language' field is not a language specifier
    )

    # Query pattern indexes
    songs.create_index([("movie.year", pymongo.ASCENDING)])
    songs.create_index([("movie.decade", pymongo.ASCENDING)])
    songs.create_index([("credits.lyricists", pymongo.ASCENDING)])
    songs.create_index([("credits.composers", pymongo.ASCENDING)])
    songs.create_index([("credits.singers", pymongo.ASCENDING)])
    songs.create_index([("tags.name", pymongo.ASCENDING)])
    songs.create_index([("source.verified", pymongo.ASCENDING)])

    # Analyses — unique per song
    db.analyses.create_index([("song_id", pymongo.ASCENDING)], unique=True)

    # Embeddings — unique per song
    db.embeddings.create_index([("song_id", pymongo.ASCENDING)], unique=True)

    # People — role filter
    db.people.create_index([("roles", pymongo.ASCENDING)])


# ---------------------------------------------------------------------------
# Song CRUD
# ---------------------------------------------------------------------------

def insert_song(db: Database, song: Song) -> str:
    """Insert a song document. Returns the song _id."""
    doc = song.to_mongo()
    db.songs.insert_one(doc)
    return doc["_id"]


def upsert_song(db: Database, song: Song) -> str:
    """Insert or replace a song document by _id. Returns the _id."""
    doc = song.to_mongo()
    db.songs.replace_one({"_id": doc["_id"]}, doc, upsert=True)
    return doc["_id"]


def get_song(db: Database, song_id: str) -> Song | None:
    """Fetch a single song by _id. Returns None if not found."""
    doc = db.songs.find_one({"_id": song_id})
    return Song.from_mongo(doc) if doc else None


def update_song(db: Database, song_id: str, updates: dict) -> bool:
    """Partially update a song document. Returns True if found and updated."""
    result = db.songs.update_one({"_id": song_id}, {"$set": updates})
    return result.matched_count > 0


def delete_song(db: Database, song_id: str) -> bool:
    """Delete a song by _id. Returns True if deleted."""
    result = db.songs.delete_one({"_id": song_id})
    return result.deleted_count > 0


def list_songs(
    db: Database,
    *,
    lyricist: str | None = None,
    composer: str | None = None,
    singer: str | None = None,
    decade: int | None = None,
    mood: str | None = None,
    theme: str | None = None,
    verified: bool | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Song]:
    """List songs with optional filters."""
    query: dict[str, Any] = {}

    if lyricist:
        query["credits.lyricists"] = lyricist
    if composer:
        query["credits.composers"] = composer
    if singer:
        query["credits.singers"] = singer
    if decade:
        query["movie.decade"] = decade
    if mood:
        query["tags"] = {"$elemMatch": {"name": mood, "category": "mood"}}
    if theme:
        query["tags"] = {"$elemMatch": {"name": theme, "category": "theme"}}
    if verified is not None:
        query["source.verified"] = verified

    cursor = (
        db.songs.find(query)
        .sort("movie.year", pymongo.ASCENDING)
        .skip(offset)
        .limit(limit)
    )
    return [Song.from_mongo(doc) for doc in cursor]


def count_songs(db: Database, query: dict | None = None) -> int:
    return db.songs.count_documents(query or {})


def search_text(db: Database, q: str, limit: int = 20) -> list[Song]:
    """
    Full-text search across title and lyrics fields.
    Uses MongoDB's $text index (created by create_indexes).
    """
    cursor = (
        db.songs.find(
            {"$text": {"$search": q}},
            {"score": {"$meta": "textScore"}},
        )
        .sort([("score", {"$meta": "textScore"})])
        .limit(limit)
    )
    return [Song.from_mongo(doc) for doc in cursor]


# ---------------------------------------------------------------------------
# Person CRUD
# ---------------------------------------------------------------------------

def upsert_person(db: Database, person: Person) -> str:
    doc = person.to_mongo()
    db.people.replace_one({"_id": doc["_id"]}, doc, upsert=True)
    return doc["_id"]


def get_person(db: Database, person_id: str) -> Person | None:
    doc = db.people.find_one({"_id": person_id})
    return Person.from_mongo(doc) if doc else None


def list_people(db: Database, role: str | None = None) -> list[Person]:
    query = {"roles": role} if role else {}
    return [Person.from_mongo(doc) for doc in db.people.find(query)]


# ---------------------------------------------------------------------------
# Analysis CRUD
# ---------------------------------------------------------------------------

def upsert_analysis(db: Database, analysis: SongAnalysis) -> str:
    doc = analysis.to_mongo()
    db.analyses.replace_one({"_id": doc["_id"]}, doc, upsert=True)
    return doc["_id"]


def get_analysis(db: Database, song_id: str) -> SongAnalysis | None:
    doc = db.analyses.find_one({"_id": song_id})
    return SongAnalysis.from_mongo(doc) if doc else None


# ---------------------------------------------------------------------------
# Embedding CRUD
# ---------------------------------------------------------------------------

def upsert_embedding(db: Database, embedding: Embedding) -> str:
    doc = embedding.to_mongo()
    db.embeddings.replace_one({"_id": doc["_id"]}, doc, upsert=True)
    return doc["_id"]


def get_embedding(db: Database, song_id: str) -> Embedding | None:
    doc = db.embeddings.find_one({"_id": song_id})
    return Embedding.from_mongo(doc) if doc else None


def get_all_embeddings(db: Database) -> list[Embedding]:
    return [Embedding.from_mongo(doc) for doc in db.embeddings.find({})]
