"""
Load songs from a curated CSV file into MongoDB.

CSV columns (all optional except title_roman, movie, year):
  title_roman, title_dev, movie, year, lyricist, composer, singer,
  music_director, mood, theme, genre, lyrics_dev, lyrics_roman, lyrics_en,
  source_url, verified, provider
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

from lyricshastra.models import Song
from lyricshastra.normalizer import normalize_song_dict
from lyricshastra.ingestion.deduplicator import is_duplicate


def iter_csv(path: str | Path) -> Iterator[dict]:
    """Yield raw row dicts from a CSV file."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Strip whitespace from all values
            yield {k: v.strip() for k, v in row.items()}


def load_csv(path: str | Path, db=None, *, dry_run: bool = False) -> dict:
    """
    Load songs from a CSV file into MongoDB.

    Args:
        path: Path to the CSV file
        db: MongoDB Database object. If None, only parses without inserting.
        dry_run: Parse and validate but don't write to DB.

    Returns:
        dict with keys: inserted, skipped_duplicate, errors
    """
    from lyricshastra.db import upsert_song

    results = {"inserted": [], "skipped_duplicate": [], "errors": []}

    # Track what's already in DB for dedup
    existing_ids: set[str] = set()
    existing_songs: list[dict] = []

    if db is not None and not dry_run:
        for doc in db.songs.find({}, {"_id": 1, "title.romanized": 1, "movie.title": 1}):
            existing_ids.add(doc["_id"])
            existing_songs.append({
                "_id": doc["_id"],
                "title": doc.get("title", {}).get("romanized", ""),
                "movie": doc.get("movie", {}).get("title", ""),
            })

    for i, raw in enumerate(iter_csv(path), start=1):
        try:
            normalized = normalize_song_dict(raw)
        except ValueError as e:
            results["errors"].append({"row": i, "error": str(e), "raw": raw})
            continue

        # Dedup check
        is_dup, dup_id = is_duplicate(
            new_title=raw.get("title_roman") or raw.get("title", ""),
            new_movie=raw.get("movie", ""),
            existing_ids=existing_ids,
            existing_songs=existing_songs,
        )

        if is_dup:
            results["skipped_duplicate"].append({"row": i, "id": dup_id})
            continue

        song = Song.model_validate(normalized)

        if db is not None and not dry_run:
            upsert_song(db, song)

        # Track for subsequent dedup within the same file
        existing_ids.add(song.id)
        existing_songs.append({
            "_id": song.id,
            "title": raw.get("title_roman") or raw.get("title", ""),
            "movie": raw.get("movie", ""),
        })

        results["inserted"].append(song.id)

    return results
