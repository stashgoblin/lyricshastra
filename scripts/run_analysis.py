"""
Run the analysis pipeline on all songs in the corpus.

Usage:
    python scripts/run_analysis.py
    python scripts/run_analysis.py --force        # re-analyze already-done songs
    python scripts/run_analysis.py --song aashiqui-2-tum-hi-ho  # single song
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
from lyricshastra.analysis.pipeline import analyze_and_store, analyze_corpus


def main():
    parser = argparse.ArgumentParser(description="Run analysis pipeline on songs")
    parser.add_argument("--force", action="store_true", help="Re-analyze already-done songs")
    parser.add_argument("--song", help="Analyze a single song by ID")
    args = parser.parse_args()

    client = get_client()
    db = get_db(client)

    if args.song:
        print(f"Analyzing: {args.song}")
        analysis = analyze_and_store(args.song, db)
        if analysis:
            print(f"  Theme: {analysis.themes.primary}")
            print(f"  Rhyme: {analysis.structure.rhyme.scheme}")
            print(f"  Vocab richness: {analysis.vocabulary.vocabulary_richness:.3f}")
            print(f"  Lines: {analysis.structure.total_lines}")
            print(f"  Language layers: {analysis.vocabulary.language_layers}")
        else:
            print("  Song not found or has no lyrics.")
    else:
        total = db.songs.count_documents({})
        print(f"Analyzing corpus: {total} songs")
        print(f"Force re-analyze: {args.force}")
        print("-" * 60)

        results = analyze_corpus(db, force=args.force, verbose=True)

        print("-" * 60)
        print(f"Analyzed: {len(results['analyzed'])}")
        print(f"Skipped:  {len(results['skipped'])}")
        print(f"Errors:   {len(results['errors'])}")

        if results["errors"]:
            print("\nErrors:")
            for err in results["errors"]:
                print(f"  {err['song_id']}: {err['error']}")

    client.close()


if __name__ == "__main__":
    main()
