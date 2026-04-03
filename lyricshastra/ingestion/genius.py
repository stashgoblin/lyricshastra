"""
Genius API client for fetching Hindi song lyrics.

Flow:
  1. Search api.genius.com/search → get song URL + song ID
  2. Load the song page via undetected-chromedriver to bypass Cloudflare
  3. Parse lyrics from <div data-lyrics-container> elements
"""

from __future__ import annotations

import re
import time
import logging
from typing import Any

import requests
from bs4 import BeautifulSoup

from lyricshastra.config import GENIUS_API_TOKEN
from lyricshastra.normalizer import normalize_devanagari

logger = logging.getLogger(__name__)

_API_BASE = "https://api.genius.com"
_HEADERS_API = lambda token: {"Authorization": f"Bearer {token}"}

# Terms to exclude from search results (cover versions, karaoke, etc.)
_EXCLUDE = re.compile(
    r"\b(remix|live|karaoke|instrumental|romanized|translated|cover|tribute)\b",
    re.IGNORECASE,
)

# Shared Chrome driver (created on first use, reused across pages)
_driver = None


def _get_driver():
    """Lazy-init a shared undetected Chrome driver."""
    global _driver
    if _driver is not None:
        # Verify the driver is still alive
        try:
            _driver.title  # noqa: simple connectivity check
            return _driver
        except Exception:
            logger.info("Stale driver detected, creating new one")
            _driver = None

    import undetected_chromedriver as uc
    options = uc.ChromeOptions()
    options.add_argument("--no-first-run")
    options.add_argument("--no-default-browser-check")
    _driver = uc.Chrome(options=options, headless=False, version_main=145)
    logger.info("Chrome browser launched (undetected)")
    return _driver


def close_browser():
    """Shut down the shared Chrome driver."""
    global _driver
    if _driver:
        try:
            _driver.quit()
        except Exception:
            pass
        _driver = None


# ---------------------------------------------------------------------------
# API search
# ---------------------------------------------------------------------------

def search_genius(query: str, token: str, max_results: int = 5) -> list[dict]:
    """
    Search Genius API. Returns list of song result dicts.
    Each dict has: id, title, artist, url, year
    """
    try:
        r = requests.get(
            f"{_API_BASE}/search",
            params={"q": query},
            headers=_HEADERS_API(token),
            timeout=15,
        )
        r.raise_for_status()
    except Exception as e:
        logger.warning(f"Genius API search failed for '{query}': {e}")
        return []

    hits = r.json().get("response", {}).get("hits", [])
    results = []
    for hit in hits[:max_results]:
        s = hit.get("result", {})
        title = s.get("title", "")
        if _EXCLUDE.search(title):
            continue
        results.append({
            "id": s.get("id"),
            "title": title,
            "artist": s.get("primary_artist", {}).get("name", ""),
            "url": s.get("url", ""),
            "year": s.get("release_date_components", {}).get("year") if s.get("release_date_components") else None,
        })
    return results


# ---------------------------------------------------------------------------
# Lyrics scraping via undetected Chrome
# ---------------------------------------------------------------------------

def _clean_lyrics(raw: str) -> str:
    """Clean raw lyrics text extracted from Genius HTML."""
    # Remove section headers like [Verse 1], [Chorus], etc.
    cleaned = re.sub(r"\[.*?\]", "", raw)
    # Remove contributor/translation lines at the top
    cleaned = re.sub(r"^\d+\s+Contributors?.*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^Translations?\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^Romanization\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^.*Lyrics$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r'^.*\[".*के बोल\].*$', "", cleaned, flags=re.MULTILINE)
    # Clean up whitespace
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def scrape_lyrics(url: str, wait_seconds: int = 15) -> str | None:
    """
    Scrape lyrics from a Genius song page using undetected-chromedriver.
    Loads the page in a real Chrome browser to bypass Cloudflare.
    """
    try:
        driver = _get_driver()
        driver.get(url)
        time.sleep(wait_seconds)

        html = driver.page_source
    except Exception as e:
        logger.warning(f"Chrome scraper failed for {url}: {e}")
        return None

    if "data-lyrics-container" not in html:
        logger.warning(f"No lyrics container found at {url}")
        return None

    soup = BeautifulSoup(html, "html.parser")
    containers = soup.find_all("div", attrs={"data-lyrics-container": "true"})
    if not containers:
        containers = soup.find_all("div", class_=re.compile(r"Lyrics__Container"))

    if not containers:
        return None

    lines = []
    for container in containers:
        for br in container.find_all("br"):
            br.replace_with("\n")
        text = container.get_text(separator="\n")
        lines.append(text)

    raw = "\n\n".join(lines)
    return _clean_lyrics(raw) or None


# ---------------------------------------------------------------------------
# High-level fetch
# ---------------------------------------------------------------------------

def _detect_script(text: str) -> str:
    """Returns 'devanagari' if text contains Devanagari chars, else 'roman'."""
    return "devanagari" if re.search(r"[\u0900-\u097F]", text) else "roman"


def _score_result(result: dict, title: str, artist: str, movie: str) -> float:
    """
    Score a Genius search result for relevance to a Hindi film song.
    Higher = better match. Returns negative for clearly wrong results.
    """
    from rapidfuzz import fuzz

    score = 0.0
    r_title = result["title"].lower()
    r_artist = result["artist"].lower()

    title_l = title.lower()
    artist_l = artist.lower()
    movie_l = (movie or "").lower()

    # Title similarity (fuzzy — handles slight spelling variations)
    title_ratio = fuzz.token_sort_ratio(title_l, r_title)
    if title_ratio >= 80:
        score += 3.0
    elif title_ratio >= 60:
        score += 1.5
    elif title_ratio < 40:
        score -= 2.0  # title is way off — penalise heavily

    # Artist match (singer name)
    if artist_l:
        artist_ratio = fuzz.token_sort_ratio(artist_l, r_artist)
        if artist_ratio >= 60:
            score += 1.5

    # Movie name appears in result title or artist
    if movie_l and (movie_l in r_title or movie_l in r_artist):
        score += 1.5

    # Bonus: Devanagari in result title (strong signal it's a Hindi song)
    if re.search(r"[\u0900-\u097F]", result["title"]):
        score += 1.0

    # Penalise romanized/translated/cover versions
    if _EXCLUDE.search(result["title"]):
        score -= 3.0

    return score


def fetch_lyrics(
    title: str,
    artist: str = "",
    movie: str | None = None,
    token: str | None = None,
) -> dict | None:
    """
    Search Genius for a song and return its lyrics.

    Returns dict with: lyrics_devanagari|lyrics_romanized, genius_id, genius_url, genius_title
    Returns None if not found or lyrics couldn't be scraped.
    """
    token = token or GENIUS_API_TOKEN
    if not token:
        raise ValueError("GENIUS_API_TOKEN not configured")

    # Build search queries — include "Bollywood" to bias toward Hindi results
    queries = []
    if movie:
        queries.append(f"{title} {movie}")          # most specific
    if artist:
        queries.append(f"{title} {artist}")
    queries.append(f"{title} Bollywood")             # fallback with Hindi bias
    queries.append(title)                            # bare title last resort

    best_result = None
    best_score = -999.0

    for query in queries:
        results = search_genius(query.strip(), token)
        for r in results:
            score = _score_result(r, title, artist or "", movie or "")
            if score > best_score:
                best_score = score
                best_result = r

    # Require a meaningful match (at least partial title similarity)
    if best_result is None or best_score < 1.5:
        return None

    # Scrape lyrics from the best match's page
    lyrics_text = scrape_lyrics(best_result["url"])
    if not lyrics_text:
        return None

    # Post-scrape validation: reject if lyrics are clearly not Hindi
    # Hindi songs have either Devanagari text OR common Hindi/Urdu romanized words
    script = _detect_script(lyrics_text)
    if script == "roman":
        hindi_markers = re.compile(
            r"\b(hai|hain|mein|tere|mera|meri|tera|teri|dil|pyar|pyaar|ishq|"
            r"tum|hum|jab|kab|yeh|kya|nahi|nahin|aur|se|ke|ki|ka|ko|ho|"
            r"zindagi|mohabbat|duniya|raat|din|saath|tera|jaana|aaja)\b",
            re.IGNORECASE,
        )
        hindi_word_count = len(hindi_markers.findall(lyrics_text))
        total_words = len(lyrics_text.split())
        if total_words > 20 and hindi_word_count < 3:
            logger.info(f"Rejected non-Hindi lyrics from {best_result['url']}")
            return None

    out = {
        "genius_id": best_result["id"],
        "genius_url": best_result["url"],
        "genius_title": best_result["title"],
        "lyrics_devanagari": None,
        "lyrics_romanized": None,
    }

    if script == "devanagari":
        out["lyrics_devanagari"] = normalize_devanagari(lyrics_text)
    else:
        out["lyrics_romanized"] = lyrics_text

    return out


# ---------------------------------------------------------------------------
# Corpus enrichment
# ---------------------------------------------------------------------------

def enrich_song(song_id: str, db, token: str | None = None) -> dict:
    """
    Fetch and store lyrics for one song.
    Returns status dict.
    """
    token = token or GENIUS_API_TOKEN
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

    result = fetch_lyrics(title=title, artist=artist, movie=movie, token=token)

    if result is None:
        return {"status": "not_found", "song_id": song_id}

    # Build the lyrics subdocument (can't $set nested fields on a null parent)
    lyrics_doc = {"devanagari": None, "romanized": None}
    if result["lyrics_devanagari"]:
        lyrics_doc["devanagari"] = result["lyrics_devanagari"]
        script = "devanagari"
    else:
        lyrics_doc["romanized"] = result["lyrics_romanized"]
        script = "roman"

    update: dict[str, Any] = {
        "lyrics": lyrics_doc,
        "source.url": result["genius_url"],
        "source.provider": "genius",
    }

    db.songs.update_one({"_id": song_id}, {"$set": update})
    return {
        "status": "ok",
        "song_id": song_id,
        "genius_title": result["genius_title"],
        "script": script,
    }


def enrich_corpus(db, *, limit: int | None = None, verbose: bool = True, only_ids: list | None = None) -> dict:
    """Fetch lyrics for all songs missing them. Closes browser when done."""
    token = GENIUS_API_TOKEN
    results: dict[str, list] = {"ok": [], "skipped": [], "not_found": [], "errors": []}

    query = {
        "$or": [
            {"lyrics": None},
            {"lyrics.devanagari": None, "lyrics.romanized": None},
        ]
    }
    if only_ids:
        query["_id"] = {"$in": only_ids}
    song_ids = [d["_id"] for d in db.songs.find(query, {"_id": 1})]
    if limit:
        song_ids = song_ids[:limit]

    total = len(song_ids)
    logger.info(f"Processing {total} songs for lyrics...")
    for i, song_id in enumerate(song_ids, 1):
        if verbose:
            print(f"  [{i}/{total}] Searching: {song_id} ...", end="", flush=True)
        r = enrich_song(song_id, db, token=token)
        bucket = r["status"] if r["status"] in results else "errors"
        results[bucket].append(r)

        if verbose:
            tag = {"ok": "OK", "skipped": "--", "not_found": "XX", "error": "!!"}.get(r["status"], "?")
            detail = r.get("genius_title") or r.get("reason", "")
            script = f" [{r.get('script','')}]" if r.get("script") else ""
            print(f"\r  [{i}/{total}] {tag} {song_id}{script}          ")
            if detail and r["status"] != "ok":
                print(f"         -> {detail}")

        time.sleep(1.0)  # polite delay between requests

    close_browser()
    return results
