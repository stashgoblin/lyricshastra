"""
Seed the lyricshastra MongoDB database from the CSV file.

Usage:
    python scripts/seed_db.py
    python scripts/seed_db.py --dry-run
    python scripts/seed_db.py --path data/seed/my_songs.csv
"""

import sys
import argparse
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from lyricshastra.db import get_client, get_db, create_indexes
from lyricshastra.ingestion.csv_loader import load_csv


def main():
    parser = argparse.ArgumentParser(description="Seed lyricshastra MongoDB from CSV")
    parser.add_argument(
        "--path",
        default="data/seed/seed_songs.csv",
        help="Path to CSV file (default: data/seed/seed_songs.csv)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and validate without writing to DB",
    )
    args = parser.parse_args()

    csv_path = Path(args.path)
    if not csv_path.exists():
        print(f"ERROR: CSV file not found: {csv_path}")
        sys.exit(1)

    client = get_client()
    db = get_db(client)
    create_indexes(db)

    print(f"Loading from: {csv_path}")
    print(f"Database: {db.name}")
    print(f"Dry run: {args.dry_run}")
    print("-" * 50)

    results = load_csv(csv_path, db if not args.dry_run else None, dry_run=args.dry_run)

    print(f"Inserted:   {len(results['inserted'])}")
    print(f"Duplicates: {len(results['skipped_duplicate'])}")
    print(f"Errors:     {len(results['errors'])}")

    if results["inserted"]:
        print("\nInserted songs:")
        for song_id in results["inserted"]:
            print(f"  + {song_id}")

    if results["errors"]:
        print("\nErrors:")
        for err in results["errors"]:
            print(f"  Row {err['row']}: {err['error']}")
            print(f"    Data: {err['raw']}")

    client.close()


if __name__ == "__main__":
    main()
