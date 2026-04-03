"""
Phase 4 CLI — build knowledge graph, detect communities, and query.

Usage:
    python scripts/build_graph.py --build              # build from MongoDB
    python scripts/build_graph.py --communities        # detect communities
    python scripts/build_graph.py --person gulzar      # person profile
    python scripts/build_graph.py --song <song_id>     # song connections
    python scripts/build_graph.py --path <id1> <id2>   # shortest path
    python scripts/build_graph.py --era 1970           # era snapshot
    python scripts/build_graph.py --stats              # graph statistics
    python scripts/build_graph.py --all                # build + communities
    python scripts/build_graph.py --force              # rebuild from scratch
    python scripts/build_graph.py --export-graphml     # export for Gephi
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


def cmd_build(db, force: bool):
    from lyricshastra.graph.builder import build_graph, save_graph, load_graph

    if not force:
        G = load_graph()
        if G is not None:
            print("Graph already cached. Use --force to rebuild.")
            return G

    print("Building knowledge graph from MongoDB ...")
    print("-" * 60)
    G = build_graph(db, verbose=True)
    path = save_graph(G)
    print("-" * 60)
    print(f"Saved to: {path}")
    return G


def cmd_stats(G):
    from lyricshastra.graph.builder import graph_summary

    summary = graph_summary(G)
    print("Graph Statistics")
    print("=" * 60)
    print(f"Total nodes: {summary['total_nodes']}")
    print(f"Total edges: {summary['total_edges']}")
    print(f"Density: {summary['density']:.6f}")
    print(f"Connected components: {summary['connected_components']}")
    print()
    print("Node types:")
    for ntype, count in sorted(summary["node_types"].items()):
        print(f"  {ntype:12s} {count:6d}")
    print()
    print("Edge types:")
    for etype, count in sorted(summary["edge_types"].items()):
        print(f"  {etype:22s} {count:6d}")


def cmd_communities(G, db):
    from lyricshastra.graph.communities import get_community_summary

    print(get_community_summary(G, db, subgraph="collaboration"))


def cmd_person(G, person_id: str):
    from lyricshastra.graph.queries import person_profile

    profile = person_profile(G, person_id)
    if not profile:
        print(f"Person not found: {person_id}")
        return

    info = profile["person"]
    print(f"Person: {info.get('name', person_id)}")
    print(f"Roles: {', '.join(info.get('roles', []))}")
    print(f"Songs: {info.get('song_count', 0)}")
    print("-" * 60)

    if profile["songs"]:
        print(f"\nSongs ({len(profile['songs'])}):")
        for s in profile["songs"][:15]:
            roles = ", ".join(s.get("roles_in_song", []))
            print(f"  {s.get('title', '')} ({s.get('movie', '')}, {s.get('year', '')}) [{roles}]")
        if len(profile["songs"]) > 15:
            print(f"  ... and {len(profile['songs']) - 15} more")

    if profile["collaborators"]:
        print(f"\nTop Collaborators:")
        for c in profile["collaborators"][:10]:
            print(f"  {c.get('name', '')} ({c.get('shared_count', 0)} shared songs)")

    if profile["themes"]:
        print(f"\nThemes:")
        for theme, count in sorted(profile["themes"].items(), key=lambda x: x[1], reverse=True):
            print(f"  {theme}: {count}")

    if profile["decades"]:
        print(f"\nDecades:")
        for decade, count in sorted(profile["decades"].items()):
            print(f"  {decade}s: {count} songs")


def cmd_song(G, song_id: str):
    from lyricshastra.graph.queries import song_connections

    conn = song_connections(G, song_id)
    if not conn:
        print(f"Song not found: {song_id}")
        return

    info = conn["song"]
    print(f"Song: {info.get('title', '')} ({info.get('movie', '')}, {info.get('year', '')})")
    print("-" * 60)

    for role, key in [("Lyricists", "lyricists"), ("Composers", "composers"), ("Singers", "singers")]:
        people = conn.get(key, [])
        if people:
            names = ", ".join(p.get("name", "") for p in people)
            print(f"{role}: {names}")

    if conn["themes"]:
        print(f"Themes: {', '.join(t.get('name', '') for t in conn['themes'])}")

    if conn["era"]:
        print(f"Era: {conn['era'].get('label', '')}")

    if conn["similar_songs"]:
        print(f"\nSimilar Songs:")
        for s in conn["similar_songs"][:10]:
            print(f"  {s.get('title', '')} ({s.get('movie', '')}) — {s.get('similarity', 0):.4f}")


def cmd_path(G, source: str, target: str):
    from lyricshastra.graph.queries import shortest_path

    hops = shortest_path(G, source, target)
    if hops is None:
        print(f"No path found between {source} and {target}")
        return

    print(f"Shortest path ({len(hops) - 1} hops):")
    print("-" * 60)
    for i, hop in enumerate(hops):
        node_type = hop.get("node_type", "")
        name = hop.get("name", "") or hop.get("title", "") or hop.get("label", "")
        prefix = "  " if i > 0 else ""

        if i > 0:
            edge = hop.get("edge_from_previous", {})
            etype = edge.get("edge_type", "?")
            print(f"    --[{etype}]-->")

        print(f"{prefix}({node_type}) {name} [{hop.get('id', '')}]")


def cmd_era(G, decade: int):
    from lyricshastra.graph.queries import era_snapshot

    snapshot = era_snapshot(G, decade)
    if not snapshot:
        print(f"Era not found: {decade}s")
        return

    era = snapshot["era"]
    print(f"Era: {era.get('label', '')} ({era.get('song_count', 0)} songs)")
    print("=" * 60)

    if snapshot["top_people"]:
        print("\nTop People:")
        for p in snapshot["top_people"]:
            print(f"  {p.get('name', '')} ({p.get('era_song_count', 0)} songs in era)")

    if snapshot["top_themes"]:
        print("\nTop Themes:")
        for t in snapshot["top_themes"]:
            print(f"  {t['theme']}: {t['count']}")

    print(f"\nSongs ({len(snapshot['songs'])}):")
    for s in snapshot["songs"][:20]:
        print(f"  {s.get('title', '')} ({s.get('movie', '')})")
    if len(snapshot["songs"]) > 20:
        print(f"  ... and {len(snapshot['songs']) - 20} more")


def cmd_export_graphml(G):
    from lyricshastra.graph.builder import export_graphml

    path = export_graphml(G)
    print(f"Exported GraphML to: {path}")


def _ensure_graph(db, force: bool):
    """Load or build graph as needed."""
    from lyricshastra.graph.builder import load_graph, build_graph, save_graph

    if not force:
        G = load_graph()
        if G is not None:
            return G

    print("Building graph ...")
    G = build_graph(db, verbose=True)
    save_graph(G)
    return G


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4: Knowledge Graph (NetworkX + Louvain)"
    )
    parser.add_argument("--build", action="store_true", help="Build graph from MongoDB")
    parser.add_argument("--communities", action="store_true", help="Detect communities")
    parser.add_argument("--person", metavar="ID", help="Person profile (e.g. gulzar)")
    parser.add_argument("--song", metavar="ID", help="Song connections (e.g. dil-se-chaiyya-chaiyya)")
    parser.add_argument("--path", nargs=2, metavar="ID", help="Shortest path between two nodes")
    parser.add_argument("--era", type=int, metavar="DECADE", help="Era snapshot (e.g. 1970)")
    parser.add_argument("--stats", action="store_true", help="Graph statistics")
    parser.add_argument("--all", action="store_true", help="Build + communities")
    parser.add_argument("--force", action="store_true", help="Rebuild from scratch")
    parser.add_argument("--export-graphml", action="store_true", help="Export for Gephi")
    args = parser.parse_args()

    has_action = any([
        args.build, args.communities, args.person, args.song,
        args.path, args.era, args.stats, args.all, args.export_graphml,
    ])
    if not has_action:
        parser.print_help()
        return

    client = get_client()
    db = get_db(client)

    try:
        G = None

        if args.all or args.build:
            G = cmd_build(db, force=args.force)

        # For query commands, ensure graph is loaded
        if G is None and any([
            args.communities, args.person, args.song, args.path,
            args.era, args.stats, args.export_graphml,
        ]):
            G = _ensure_graph(db, force=args.force)

        if args.stats or args.all:
            cmd_stats(G)

        if args.communities or args.all:
            print()
            cmd_communities(G, db)

        if args.person:
            cmd_person(G, args.person)

        if args.song:
            cmd_song(G, args.song)

        if args.path:
            cmd_path(G, args.path[0], args.path[1])

        if args.era:
            cmd_era(G, args.era)

        if args.export_graphml:
            cmd_export_graphml(G)

    finally:
        client.close()


if __name__ == "__main__":
    main()
