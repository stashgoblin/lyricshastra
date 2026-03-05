"""
Input normalization and validation functions.

All functions here are pure Python — no DB, no I/O.
They take raw, messy input and return clean, validated values.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FIRST_HINDI_TALKIE_YEAR = 1931
CURRENT_YEAR = datetime.utcnow().year

VALID_ROLES = {"lyricist", "composer", "singer", "music_director", "director"}

VALID_TAG_CATEGORIES = {"mood", "theme", "genre", "occasion"}

# Devanagari unicode block: U+0900–U+097F
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[a-zA-Z]")

# Devanagari digit map (used in normalize_year)
_DEVANAGARI_DIGITS = {
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

# ---------------------------------------------------------------------------
# Year
# ---------------------------------------------------------------------------

def normalize_year(raw: Any) -> int:
    """
    Convert various year representations to int.

    Accepts: int, str (numeric), str (Devanagari digits), float
    Raises: ValueError for invalid or out-of-range values.

    >>> normalize_year(2013)
    2013
    >>> normalize_year("2013")
    2013
    >>> normalize_year("२०१३")
    2013
    """
    if raw is None:
        raise ValueError("Year cannot be None")

    # Convert Devanagari digits first
    raw_str = str(raw).strip()
    for dev, western in _DEVANAGARI_DIGITS.items():
        raw_str = raw_str.replace(dev, western)

    # Strip trailing .0 from floats
    raw_str = re.sub(r"\.0+$", "", raw_str)

    if not raw_str.lstrip("-").isdigit():
        raise ValueError(f"Cannot parse year from: {raw!r}")

    year = int(raw_str)

    if year < FIRST_HINDI_TALKIE_YEAR:
        raise ValueError(
            f"Year {year} predates the first Hindi talkie (1931)"
        )
    if year > CURRENT_YEAR:
        raise ValueError(f"Year {year} is in the future")

    return year


def compute_decade(year: int) -> int:
    """
    Return the decade start for a given year.

    >>> compute_decade(1974)
    1970
    >>> compute_decade(1980)
    1980
    """
    return (year // 10) * 10


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """
    NFC Unicode normalize and collapse whitespace.

    >>> normalize_text("  तुम  ही  हो  ")
    'तुम ही हो'
    """
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def normalize_devanagari(text: str) -> str:
    """
    Canonical normalization for Devanagari text.

    - NFC Unicode normalization (canonical matras)
    - Collapse whitespace
    - Strip ZWJ (U+200D) and ZWNJ (U+200C) used incorrectly
    """
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200d", "").replace("\u200c", "")
    return " ".join(text.split())


def normalize_title(title: str) -> str:
    """
    Clean and title-case a romanized song/movie title.

    >>> normalize_title("  tum hi ho  ")
    'Tum Hi Ho'
    """
    if not title or not title.strip():
        raise ValueError("Title cannot be empty")
    return normalize_text(title).title()


def slugify(text: str) -> str:
    """
    Convert text to a URL/ID-safe slug.

    >>> slugify("Aashiqui 2")
    'aashiqui-2'
    >>> slugify("Tum Hi Ho")
    'tum-hi-ho'
    >>> slugify("A.R. Rahman")
    'ar-rahman'
    """
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)   # remove punctuation except hyphen
    text = re.sub(r"[\s_]+", "-", text)     # spaces → hyphens
    text = re.sub(r"-+", "-", text)         # collapse repeated hyphens
    return text.strip("-")


def generate_song_id(movie: str, title: str) -> str:
    """
    Generate a stable song identifier from movie + title.

    >>> generate_song_id("Aashiqui 2", "Tum Hi Ho")
    'aashiqui-2-tum-hi-ho'
    >>> generate_song_id("Dil Se", "Chaiyya Chaiyya")
    'dil-se-chaiyya-chaiyya'
    """
    if not movie or not movie.strip():
        raise ValueError("Movie title cannot be empty")
    if not title or not title.strip():
        raise ValueError("Song title cannot be empty")
    return f"{slugify(movie)}-{slugify(title)}"


def generate_person_id(name: str) -> str:
    """
    Generate a stable person identifier from name.

    >>> generate_person_id("Gulzar")
    'gulzar'
    >>> generate_person_id("Javed Akhtar")
    'javed-akhtar'
    >>> generate_person_id("A.R. Rahman")
    'ar-rahman'
    """
    if not name or not name.strip():
        raise ValueError("Person name cannot be empty")
    return slugify(name)


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

def detect_script_mix(text: str) -> dict[str, float]:
    """
    Compute the ratio of Devanagari vs Latin characters in a string.

    Returns: {"devanagari": float, "latin": float}
    Ignores punctuation, digits, and spaces.

    >>> mix = detect_script_mix("तुम hi हो")
    >>> mix["devanagari"] > mix["latin"]
    True
    """
    dev_count = len(_DEVANAGARI_RE.findall(text))
    latin_count = len(_LATIN_RE.findall(text))
    total = dev_count + latin_count

    if total == 0:
        return {"devanagari": 0.0, "latin": 0.0}

    return {
        "devanagari": round(dev_count / total, 3),
        "latin": round(latin_count / total, 3),
    }


def detect_language(text: str) -> str:
    """
    Classify text language based on script mix.

    Returns: "hi" (Hindi/Devanagari), "hi-en" (Hinglish), "en" (English), "ur" (Urdu)

    >>> detect_language("तुम ही हो")
    'hi'
    >>> detect_language("tum hi ho")
    'en'
    >>> detect_language("तुम hi हो aur main")
    'hi-en'
    """
    mix = detect_script_mix(text)
    dev = mix.get("devanagari", 0.0)
    lat = mix.get("latin", 0.0)

    if dev == 0.0 and lat == 0.0:
        return "hi"  # default for empty/symbol-only text
    if dev >= 0.7:
        return "hi"
    if lat >= 0.9:
        return "en"
    return "hi-en"


# ---------------------------------------------------------------------------
# Credits / people
# ---------------------------------------------------------------------------

def normalize_names(raw: Any) -> list[str]:
    """
    Normalize a singer/lyricist/composer field to a list of name strings.

    Accepts:
    - str: "Arijit Singh" → ["Arijit Singh"]
    - str (CSV): "Arijit Singh, Shreya Ghoshal" → ["Arijit Singh", "Shreya Ghoshal"]
    - list[str]: already a list → cleaned
    - None / empty → []

    >>> normalize_names("Arijit Singh")
    ['Arijit Singh']
    >>> normalize_names("Arijit Singh, Shreya Ghoshal")
    ['Arijit Singh', 'Shreya Ghoshal']
    >>> normalize_names(["Arijit Singh", "Shreya Ghoshal"])
    ['Arijit Singh', 'Shreya Ghoshal']
    >>> normalize_names(None)
    []
    """
    if raw is None or raw == "":
        return []
    if isinstance(raw, list):
        return [normalize_text(n) for n in raw if str(n).strip()]
    if isinstance(raw, str):
        parts = re.split(r"[,/&]+", raw)
        return [normalize_text(p) for p in parts if p.strip()]
    return [normalize_text(str(raw))]


def names_to_ids(names: list[str]) -> list[str]:
    """
    Convert a list of name strings to person_id slugs.

    >>> names_to_ids(["Gulzar", "Javed Akhtar"])
    ['gulzar', 'javed-akhtar']
    """
    return [generate_person_id(n) for n in names]


# ---------------------------------------------------------------------------
# Role / tag validation
# ---------------------------------------------------------------------------

def validate_role(role: str) -> str:
    """
    Validate a contributor role.

    >>> validate_role("lyricist")
    'lyricist'
    >>> validate_role("LYRICIST")
    'lyricist'
    """
    normalized = role.strip().lower()
    if normalized not in VALID_ROLES:
        raise ValueError(
            f"Invalid role {role!r}. Must be one of: {sorted(VALID_ROLES)}"
        )
    return normalized


def validate_tag_category(category: str) -> str:
    """
    Validate a tag category.

    >>> validate_tag_category("mood")
    'mood'
    """
    normalized = category.strip().lower()
    if normalized not in VALID_TAG_CATEGORIES:
        raise ValueError(
            f"Invalid tag category {category!r}. Must be one of: {sorted(VALID_TAG_CATEGORIES)}"
        )
    return normalized


# ---------------------------------------------------------------------------
# Full song normalization
# ---------------------------------------------------------------------------

def normalize_song_dict(raw: dict) -> dict:
    """
    Normalize a raw song dictionary (e.g. from CSV) into a clean, validated
    dict ready for Song model construction.

    Required keys: title (romanized), movie, year
    Raises: ValueError for missing required fields or invalid values.
    """
    # Required fields
    raw_title = raw.get("title_roman") or raw.get("title") or ""
    raw_movie = raw.get("movie") or ""
    raw_year = raw.get("year")

    if not raw_title.strip():
        raise ValueError("Song must have a title (title_roman or title)")
    if not raw_movie.strip():
        raise ValueError("Song must have a movie title")
    if raw_year is None:
        raise ValueError("Song must have a year")

    year = normalize_year(raw_year)
    decade = compute_decade(year)

    title_roman = normalize_title(raw_title)
    title_dev = raw.get("title_dev") or raw.get("title_devanagari")
    if title_dev:
        title_dev = normalize_devanagari(title_dev)

    normalized_slug = slugify(raw_title)
    song_id = generate_song_id(raw_movie, raw_title)

    # Credits
    lyricists = names_to_ids(normalize_names(raw.get("lyricist") or raw.get("lyricists")))
    composers = names_to_ids(normalize_names(raw.get("composer") or raw.get("composers")))
    singers = names_to_ids(normalize_names(raw.get("singer") or raw.get("singers")))
    music_directors = names_to_ids(normalize_names(raw.get("music_director") or raw.get("music_directors", "")))

    # Lyrics
    lyrics_dev = normalize_devanagari(raw["lyrics_dev"]) if raw.get("lyrics_dev") else None
    lyrics_roman = normalize_text(raw["lyrics_roman"]) if raw.get("lyrics_roman") else None
    lyrics_en = normalize_text(raw["lyrics_en"]) if raw.get("lyrics_en") else None

    # Language detection
    sample_text = lyrics_dev or lyrics_roman or title_dev or title_roman
    lang_primary = detect_language(sample_text)
    script_mix = detect_script_mix(sample_text) if sample_text else {}

    # Tags
    tags = []
    for tag_field, category in [("mood", "mood"), ("theme", "theme"), ("genre", "genre")]:
        tag_val = raw.get(tag_field)
        if tag_val:
            for t in normalize_names(tag_val):
                tags.append({
                    "name": t.lower().replace(" ", "-"),
                    "category": category,
                    "confidence": 1.0,
                    "source": "manual",
                })

    return {
        "_id": song_id,
        "title": {
            "romanized": title_roman,
            "devanagari": title_dev,
            "normalized": normalized_slug,
        },
        "movie": {
            "title": normalize_title(raw_movie),
            "year": year,
            "decade": decade,
        },
        "credits": {
            "lyricists": lyricists,
            "composers": composers,
            "singers": singers,
            "music_directors": music_directors,
        },
        "lyrics": {
            "devanagari": lyrics_dev,
            "romanized": lyrics_roman,
            "translation_en": lyrics_en,
        } if any([lyrics_dev, lyrics_roman, lyrics_en]) else None,
        "language": {
            "primary": lang_primary,
            "script_mix": script_mix,
        },
        "tags": tags,
        "source": {
            "url": raw.get("source_url"),
            "provider": raw.get("provider", "csv"),
            "verified": bool(raw.get("verified", False)),
        },
    }
