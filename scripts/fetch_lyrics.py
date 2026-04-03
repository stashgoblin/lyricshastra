"""
Fetch lyrics for all songs missing them, then optionally re-run analysis.

Supports multiple providers:
  - musixmatch (default): Official API, best coverage
  - genius: Genius API + scraping (currently blocked by Cloudflare)

Usage:
    python scripts/fetch_lyrics.py                          # fetch all via musixmatch
    python scripts/fetch_lyrics.py --limit 10               # fetch max 10 songs
    python scripts/fetch_lyrics.py --song aashiqui-2-tum-hi-ho  # single song
    python scripts/fetch_lyrics.py --provider genius         # use genius instead
    python scripts/fetch_lyrics.py --analyze                 # also run analysis after
"""

import sys
import os
import argparse
from pathlib import Path

# Force UTF-8 for Windows console (prevents charmap errors with Devanagari)
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent.parent))

from lyricshastra.db import get_client, get_db


def _get_provider(name: str):
    """Import and return the provider module."""
    if name == "musixmatch":
        from lyricshastra.ingestion import musixmatch
        return musixmatch
    elif name == "genius":
        from lyricshastra.ingestion import genius
        return genius
    else:
        raise ValueError(f"Unknown provider: {name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Max songs to fetch")
    parser.add_argument("--song", help="Fetch a single song by ID")
    parser.add_argument("--provider", default="musixmatch", choices=["musixmatch", "genius"],
                        help="Lyrics provider (default: musixmatch)")
    parser.add_argument("--analyze", action="store_true", help="Re-run analysis after fetch")
    args = parser.parse_args()

    provider = _get_provider(args.provider)
    client = get_client()
    db = get_db(client)

    print(f"Provider: {args.provider}")

    if args.song:
        print(f"Fetching lyrics for: {args.song}")
        r = provider.enrich_song(args.song, db)
        print(f"Status: {r['status']}")
        if r.get("script"):
            print(f"Script: {r['script']}")
    else:
        total = db.songs.count_documents({})
        print(f"Fetching lyrics for corpus ({total} songs)")
        if args.limit:
            print(f"Limit: {args.limit}")
        print("-" * 60)

        results = provider.enrich_corpus(db, limit=args.limit, verbose=True)

        print("-" * 60)
        print(f"Fetched:    {len(results['ok'])}")
        print(f"Skipped:    {len(results['skipped'])} (already had lyrics)")
        print(f"Not found:  {len(results['not_found'])}")
        print(f"Errors:     {len(results['errors'])}")

    if args.analyze:
        print("\nRunning analysis on updated songs...")
        from lyricshastra.analysis.pipeline import analyze_corpus
        analyze_results = analyze_corpus(db, force=True, verbose=True)
        print(f"\nAnalyzed: {len(analyze_results['analyzed'])}")
        print(f"Errors:   {len(analyze_results['errors'])}")

    client.close()


if __name__ == "__main__":
    main()
