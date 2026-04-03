"""
Musixmatch API client for fetching Hindi song lyrics.

Uses the official Musixmatch API (free tier: 2000 calls/day).
Key endpoints:
  - matcher.lyrics.get: Match artist+title → lyrics (best for known songs)
  - track.search: Search by query → track list
  - track.lyrics.get: Get lyrics by track ID
"""

from __future__ import annotations

import re
import time
import logging
from typing import Any

import requests

from lyricshastra.config import MUSIXMATCH_API_KEY
from lyricshastra.normalizer import normalize_devanagari

logger = logging.getLogger(__name__)

_API_BASE = "https://api.musixmatch.com/ws/1.1"


# ---------------------------------------------------------------------------
# Low-level API calls
# ---------------------------------------------------------------------------

def _api_call(endpoint: str, params: dict, api_key: str) -> dict | None:
    """Make a Musixmatch API call. Returns the message body or None on error."""
    params["apikey"] = api_key
    try:
        r = requests.get(f"{_API_BASE}/{endpoint}", params=params, timeout=15)
        r.raise_for_status()
    except Exception as e:
        logger.warning(f"Musixmatch API error on {endpoint}: {e}")
        return None

    data = r.json()
    header = data.get("message", {}).get("header", {})
    status = header.get("status_code", 0)

    if status != 200:
        logger.debug(f"Musixmatch {endpoint} returned status {status}")
        return None

    return data.get("message", {}).get("body", {})


def matcher_lyrics(title: str, artist: str, api_key: str) -> dict | None:
    """
    Use matcher.lyrics.get to find lyrics by artist + title.
    Returns dict with lyrics_body and track info, or None.
    """
    body = _api_call("matcher.lyrics.get", {
        "q_track": title,
        "q_artist": artist,
    }, api_key)
    if not body:
        return None

    lyrics = body.get("lyrics", {})
    lyrics_body = lyrics.get("lyrics_body", "")
    if not lyrics_body:
        return None

    return {
        "lyrics_body": lyrics_body,
        "lyrics_id": lyrics.get("lyrics_id"),
        "track_id": lyrics.get("track_id"),
        "lyrics_copyright": lyrics.get("lyrics_copyright", ""),
    }


def search_tracks(query: str, api_key: str, page_size: int = 10) -> list[dict]:
    """
    Search for tracks matching a query.
    Returns list of track dicts with: track_id, track_name, artist_name, album_name.
    """
    body = _api_call("track.search", {
        "q": query,
        "page_size": page_size,
        "s_track_rating": "desc",
    }, api_key)
    if not body:
        return []

    track_list = body.get("track_list", [])
    results = []
    for item in track_list:
        t = item.get("track", {})
        results.append({
            "track_id": t.get("track_id"),
            "track_name": t.get("track_name", ""),
            "artist_name": t.get("artist_name", ""),
            "album_name": t.get("album_name", ""),
            "has_lyrics": t.get("has_lyrics", 0) == 1,
        })
    return results


def get_track_lyrics(track_id: int, api_key: str) -> str | None:
    """Get lyrics text for a specific track ID."""
    body = _api_call("track.lyrics.get", {"track_id": track_id}, api_key)
    if not body:
        return None
    return body.get("lyrics", {}).get("lyrics_body", "") or None


# ---------------------------------------------------------------------------
# Script detection
# ---------------------------------------------------------------------------

def _detect_script(text: str) -> str:
    """Returns 'devanagari' if text contains Devanagari chars, else 'roman'."""
    return "devanagari" if re.search(r"[\u0900-\u097F]", text) else "roman"


# ---------------------------------------------------------------------------
# High-level fetch
# ---------------------------------------------------------------------------

def fetch_lyrics(
    title: str,
    artist: str = "",
    movie: str | None = None,
    api_key: str | None = None,
) -> dict | None:
    """
    Fetch lyrics from Musixmatch for a song.

    Strategy:
      1. Try matcher.lyrics.get with title + artist (fastest, most accurate)
      2. Try matcher.lyrics.get with title + movie name
      3. Fall back to track.search → track.lyrics.get

    Returns dict with: lyrics_devanagari|lyrics_romanized, source_provider, track_id
    Returns None if not found.
    """
    api_key = api_key or MUSIXMATCH_API_KEY
    if not api_key:
        raise ValueError("MUSIXMATCH_API_KEY not configured")

    # Strategy 1: Direct match with artist
    if artist:
        result = matcher_lyrics(title, artist, api_key)
        if result:
            return _build_result(result)

    # Strategy 2: Direct match with movie name as artist (Bollywood convention)
    if movie:
        result = matcher_lyrics(title, movie, api_key)
        if result:
            return _build_result(result)

    # Strategy 3: Search then fetch
    queries = [f"{title} {artist}".strip()]
    if movie:
        queries.append(f"{title} {movie}")
    queries.append(title)

    for query in queries:
        tracks = search_tracks(query, api_key, page_size=5)
        for track in tracks:
            if not track["has_lyrics"]:
                continue
            lyrics_text = get_track_lyrics(track["track_id"], api_key)
            if lyrics_text:
                return _build_result({
                    "lyrics_body": lyrics_text,
                    "track_id": track["track_id"],
                    "lyrics_id": None,
                    "lyrics_copyright": "",
                })
        time.sleep(0.3)

    return None


def _build_result(raw: dict) -> dict:
    """Convert raw Musixmatch result to our standard format."""
    lyrics_text = raw["lyrics_body"]

    # Musixmatch free tier appends a disclaimer — strip it
    lyrics_text = _strip_musixmatch_disclaimer(lyrics_text)

    script = _detect_script(lyrics_text)
    out = {
        "source_provider": "musixmatch",
        "track_id": raw.get("track_id"),
        "lyrics_id": raw.get("lyrics_id"),
        "lyrics_devanagari": None,
        "lyrics_romanized": None,
    }

    if script == "devanagari":
        out["lyrics_devanagari"] = normalize_devanagari(lyrics_text)
    else:
        out["lyrics_romanized"] = lyrics_text

    return out


def _strip_musixmatch_disclaimer(text: str) -> str:
    """Remove the Musixmatch free-tier disclaimer from lyrics."""
    # Musixmatch appends: "******* This Lyrics is NOT for Commercial use *******"
    # and sometimes: "..." at the end (truncation marker)
    lines = text.strip().split("\n")
    cleaned = []
    for line in lines:
        if "This Lyrics is NOT for Commercial use" in line:
            continue
        if line.strip() == "...":
            continue
        if line.strip().startswith("*******"):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


# ---------------------------------------------------------------------------
# Corpus enrichment
# ---------------------------------------------------------------------------

def enrich_song(song_id: str, db, api_key: str | None = None) -> dict:
    """
    Fetch and store lyrics for one song from Musixmatch.
    Returns status dict.
    """
    api_key = api_key or MUSIXMATCH_API_KEY
    doc = db.songs.find_one({"_id": song_id})
    if not doc:
        return {"status": "error", "song_id": song_id, "reason": "not in DB"}

    existing = doc.get("lyrics") or {}
    if existing.get("devanagari") or existing.get("romanized"):
        return {"status": "skipped", "song_id": song_id, "reason": "already has lyrics"}

    title = doc["title"]["romanized"]
    movie = doc["movie"]["title"]
    credits = doc.get("credits", {})
    singers = credits.get("singers", [])
    artist = singers[0].replace("-", " ").title() if singers else ""

    result = fetch_lyrics(title=title, artist=artist, movie=movie, api_key=api_key)

    if result is None:
        return {"status": "not_found", "song_id": song_id}

    update: dict[str, Any] = {}
    if result["lyrics_devanagari"]:
        update["lyrics.devanagari"] = result["lyrics_devanagari"]
        script = "devanagari"
    else:
        update["lyrics.romanized"] = result["lyrics_romanized"]
        script = "roman"

    update["source.provider"] = "musixmatch"
    if result.get("track_id"):
        update["source.musixmatch_track_id"] = result["track_id"]

    db.songs.update_one({"_id": song_id}, {"$set": update})
    return {
        "status": "ok",
        "song_id": song_id,
        "script": script,
    }


def enrich_corpus(db, *, limit: int | None = None, verbose: bool = True) -> dict:
    """Fetch lyrics for all songs missing them via Musixmatch."""
    api_key = MUSIXMATCH_API_KEY
    results: dict[str, list] = {"ok": [], "skipped": [], "not_found": [], "errors": []}

    query = {
        "$or": [
            {"lyrics": None},
            {"lyrics.devanagari": None, "lyrics.romanized": None},
        ]
    }
    song_ids = [d["_id"] for d in db.songs.find(query, {"_id": 1})]
    if limit:
        song_ids = song_ids[:limit]

    total = len(song_ids)
    for i, song_id in enumerate(song_ids, 1):
        r = enrich_song(song_id, db, api_key=api_key)
        bucket = r["status"] if r["status"] in results else "errors"
        results[bucket].append(r)

        if verbose:
            tag = {"ok": "OK", "skipped": "--", "not_found": "XX", "error": "!!"}.get(r["status"], "?")
            script = f" [{r.get('script','')}]" if r.get("script") else ""
            print(f"  [{i}/{total}] {tag} {song_id}{script}")

        time.sleep(0.5)  # polite delay

    return results
