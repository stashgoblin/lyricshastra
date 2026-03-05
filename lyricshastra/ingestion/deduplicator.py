"""
Fuzzy deduplication for songs.

A song is considered a duplicate if:
- The existing song_id matches exactly, OR
- title similarity > 0.90 AND same movie (case-insensitive)
"""

from __future__ import annotations

from rapidfuzz import fuzz

from lyricshastra.normalizer import slugify


def is_duplicate(
    new_title: str,
    new_movie: str,
    existing_ids: set[str],
    existing_songs: list[dict],
    title_threshold: float = 0.90,
) -> tuple[bool, str | None]:
    """
    Check if a song is a duplicate of something already in the list.

    Returns: (is_dup, matching_id)
    """
    from lyricshastra.normalizer import generate_song_id
    candidate_id = generate_song_id(new_movie, new_title)

    # Exact ID match
    if candidate_id in existing_ids:
        return True, candidate_id

    # Fuzzy match on title within same movie
    new_movie_slug = slugify(new_movie)
    new_title_slug = slugify(new_title)

    for song in existing_songs:
        existing_movie_slug = slugify(song.get("movie", ""))
        if existing_movie_slug != new_movie_slug:
            continue  # different movie, skip

        existing_title_slug = slugify(song.get("title", ""))
        similarity = fuzz.ratio(new_title_slug, existing_title_slug) / 100.0

        if similarity >= title_threshold:
            return True, song.get("_id")

    return False, None
