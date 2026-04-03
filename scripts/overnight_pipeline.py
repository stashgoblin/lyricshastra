"""
Overnight pipeline — seed new songs, fetch lyrics, analyze, and encode.

Run before bed:
    python scripts/overnight_pipeline.py

Steps:
    1. Seed new songs from data/seed/seed_500.csv
    2. Fetch lyrics via Genius API (with polite 1s delays)
    3. Run analysis pipeline on all songs with lyrics
    4. Build embeddings for all analyzed songs

Progress is logged to logs/overnight_YYYYMMDD_HHMMSS.log
"""

import sys
import os
import argparse
import logging
from datetime import datetime
from pathlib import Path

# Force UTF-8 for Windows console (prevents charmap errors with Devanagari)
if sys.platform == "win32":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).parent.parent))

from lyricshastra.db import get_client, get_db


def setup_logging():
    """Log to both console and file."""
    log_dir = Path(__file__).parent.parent / "logs"
    log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"overnight_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    logging.info(f"Log file: {log_file}")
    return log_file


def step_seed(db, csv_path=None):
    """Step 1: Load new songs from a seed CSV."""
    logging.info("=" * 60)
    logging.info("STEP 1: Seeding new songs")
    logging.info("=" * 60)

    if csv_path is None:
        csv_path = Path(__file__).parent.parent / "data" / "seed" / "seed_500.csv"
    else:
        csv_path = Path(csv_path)
    if not csv_path.exists():
        logging.warning(f"Seed file not found: {csv_path}")
        return
    logging.info(f"Seed file: {csv_path.name}")

    from lyricshastra.ingestion.csv_loader import load_csv

    before = db.songs.count_documents({})
    results = load_csv(csv_path, db)
    after = db.songs.count_documents({})

    logging.info(f"Inserted:   {len(results['inserted'])}")
    logging.info(f"Duplicates: {len(results['skipped_duplicate'])}")
    logging.info(f"Errors:     {len(results['errors'])}")
    logging.info(f"Total songs in DB: {before} -> {after}")

    if results["errors"]:
        for err in results["errors"][:10]:
            logging.warning(f"  Row {err['row']}: {err['error']}")


def step_fetch(db, provider_name="genius", limit=None, only_ids=None):
    """Step 2: Fetch lyrics for songs missing them."""
    logging.info("=" * 60)
    logging.info(f"STEP 2: Fetching lyrics ({provider_name})")
    logging.info("=" * 60)

    if provider_name == "genius":
        from lyricshastra.ingestion import genius as provider
    else:
        from lyricshastra.ingestion import musixmatch as provider

    # Count songs needing lyrics
    query = {
        "$or": [
            {"lyrics": None},
            {"lyrics.devanagari": None, "lyrics.romanized": None},
        ]
    }
    if only_ids:
        query["_id"] = {"$in": only_ids}
        logging.info(f"Restricted to {len(only_ids)} songs from CSV")

    need_lyrics = db.songs.count_documents(query)
    logging.info(f"Songs needing lyrics: {need_lyrics}")

    if need_lyrics == 0:
        logging.info("All songs already have lyrics. Skipping.")
        return

    results = provider.enrich_corpus(db, limit=limit, verbose=True, only_ids=only_ids)

    logging.info("-" * 40)
    logging.info(f"Fetched:    {len(results['ok'])}")
    logging.info(f"Skipped:    {len(results['skipped'])}")
    logging.info(f"Not found:  {len(results['not_found'])}")
    logging.info(f"Errors:     {len(results['errors'])}")


def step_analyze(db):
    """Step 3: Run analysis on all songs."""
    logging.info("=" * 60)
    logging.info("STEP 3: Running analysis pipeline")
    logging.info("=" * 60)

    from lyricshastra.analysis.pipeline import analyze_corpus

    results = analyze_corpus(db, force=False, verbose=True)

    logging.info("-" * 40)
    logging.info(f"Analyzed: {len(results['analyzed'])}")
    logging.info(f"Skipped:  {len(results['skipped'])}")
    logging.info(f"Errors:   {len(results['errors'])}")


def step_encode(db):
    """Step 4: Build embeddings for all songs."""
    logging.info("=" * 60)
    logging.info("STEP 4: Building embeddings")
    logging.info("=" * 60)

    from lyricshastra.embeddings.encoder import encode_corpus

    results = encode_corpus(db, force=False, verbose=True)

    logging.info("-" * 40)
    logging.info(f"Encoded: {len(results['encoded'])}")
    logging.info(f"Skipped: {len(results['skipped'])}")
    logging.info(f"Errors:  {len(results['errors'])}")


def main():
    parser = argparse.ArgumentParser(description="Overnight pipeline")
    parser.add_argument("--csv", type=str, help="Path to seed CSV (default: data/seed/seed_500.csv)")
    parser.add_argument("--provider", default="genius", choices=["genius", "musixmatch"])
    parser.add_argument("--limit", type=int, help="Max songs to fetch lyrics for")
    parser.add_argument("--skip-seed", action="store_true", help="Skip seeding step")
    parser.add_argument("--skip-fetch", action="store_true", help="Skip lyrics fetch")
    parser.add_argument("--skip-analyze", action="store_true", help="Skip analysis")
    parser.add_argument("--skip-encode", action="store_true", help="Skip embeddings")
    args = parser.parse_args()

    log_file = setup_logging()
    logging.info("Overnight pipeline started")

    client = get_client()
    db = get_db(client)

    # If --csv is given, compute the song IDs from that CSV so fetch
    # only processes those songs (skips old failures from previous batches)
    csv_song_ids = None
    if args.csv:
        import csv as csv_mod
        from lyricshastra.normalizer import slugify
        csv_path = Path(args.csv)
        if csv_path.exists():
            with open(csv_path, encoding="utf-8") as f:
                rows = list(csv_mod.DictReader(f))
            csv_song_ids = [
                slugify(r["movie"].strip()) + "-" + slugify(r["title_roman"].strip())
                for r in rows
            ]
            logging.info(f"CSV contains {len(csv_song_ids)} songs")

    try:
        if not args.skip_seed:
            step_seed(db, csv_path=args.csv)

        if not args.skip_fetch:
            step_fetch(db, provider_name=args.provider, limit=args.limit, only_ids=csv_song_ids)

        if not args.skip_analyze:
            step_analyze(db)

        if not args.skip_encode:
            step_encode(db)

        logging.info("=" * 60)
        logging.info("DONE")
        total = db.songs.count_documents({})
        with_lyrics = db.songs.count_documents({
            "$or": [
                {"lyrics.devanagari": {"$ne": None}},
                {"lyrics.romanized": {"$ne": None}},
            ]
        })
        analyses = db.analyses.count_documents({})
        embeddings = db.embeddings.count_documents({})
        logging.info(f"Songs: {total} | With lyrics: {with_lyrics} | Analyzed: {analyses} | Embedded: {embeddings}")
        logging.info(f"Log: {log_file}")

    except KeyboardInterrupt:
        logging.info("Interrupted by user. Progress is saved.")
    except Exception as e:
        logging.exception(f"Pipeline failed: {e}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
