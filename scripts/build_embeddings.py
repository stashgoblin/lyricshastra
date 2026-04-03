"""
Phase 3 CLI — encode lyrics, find similar songs, and cluster the corpus.

Usage:
    python scripts/build_embeddings.py --encode              # generate embeddings
    python scripts/build_embeddings.py --cluster             # run clustering
    python scripts/build_embeddings.py --similar <song_id>   # find similar songs
    python scripts/build_embeddings.py --all                 # encode + cluster
    python scripts/build_embeddings.py --force               # re-encode existing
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


def cmd_encode(db, force: bool):
    from lyricshastra.embeddings.encoder import encode_corpus

    total = db.songs.count_documents({})
    print(f"Corpus: {total} songs")
    print(f"Force re-encode: {force}")
    print("-" * 60)

    results = encode_corpus(db, force=force, verbose=True)

    print("-" * 60)
    print(f"Encoded: {len(results['encoded'])}")
    print(f"Skipped: {len(results['skipped'])}")
    print(f"Errors:  {len(results['errors'])}")

    if results["errors"]:
        print("\nErrors:")
        for err in results["errors"]:
            print(f"  {err['song_id']}: {err['error']}")


def cmd_similar(db, song_id: str):
    from lyricshastra.embeddings.similarity import find_similar

    print(f"Finding songs similar to: {song_id}")
    print("-" * 60)

    matches = find_similar(song_id, db, top_k=10)
    if not matches:
        print("  No matches found. Is the song encoded?")
        return

    for rank, (sid, score) in enumerate(matches, 1):
        print(f"  {rank:2d}. {sid}  ({score:.4f})")


def cmd_cluster(db, method="dbscan", n_clusters=5):
    from lyricshastra.embeddings.clustering import get_cluster_summary

    print(f"Clustering embeddings ({method.upper()}) ...")
    print("-" * 60)
    kwargs = {}
    if method == "kmeans":
        kwargs["n_clusters"] = n_clusters
    summary = get_cluster_summary(db, method=method, **kwargs)
    print(summary)


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: Embeddings & Clustering"
    )
    parser.add_argument("--encode", action="store_true", help="Generate embeddings for all songs")
    parser.add_argument("--cluster", action="store_true", help="Cluster songs by embedding")
    parser.add_argument("--method", choices=["dbscan", "kmeans"], default="kmeans", help="Clustering method (default: kmeans)")
    parser.add_argument("--n-clusters", type=int, default=5, help="Number of clusters for kmeans (default: 5)")
    parser.add_argument("--similar", metavar="SONG_ID", help="Find songs similar to SONG_ID")
    parser.add_argument("--all", action="store_true", help="Encode + cluster")
    parser.add_argument("--force", action="store_true", help="Re-encode existing embeddings")
    args = parser.parse_args()

    if not (args.encode or args.cluster or args.similar or args.all):
        parser.print_help()
        return

    client = get_client()
    db = get_db(client)

    try:
        if args.all or args.encode:
            cmd_encode(db, force=args.force)

        if args.similar:
            cmd_similar(db, args.similar)

        if args.all or args.cluster:
            cmd_cluster(db, method=args.method, n_clusters=args.n_clusters)
    finally:
        client.close()


if __name__ == "__main__":
    main()
