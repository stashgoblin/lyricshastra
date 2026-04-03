"""Knowledge graph construction, community detection, and queries."""

from lyricshastra.graph.builder import (
    build_graph,
    save_graph,
    load_graph,
    export_graphml,
    load_or_build,
    graph_summary,
)
from lyricshastra.graph.communities import (
    extract_collaboration_subgraph,
    extract_similarity_subgraph,
    detect_communities,
    compute_person_metrics,
    label_communities,
    get_community_summary,
)
from lyricshastra.graph.queries import (
    person_profile,
    song_connections,
    shortest_path,
    collaboration_ego,
    era_snapshot,
    theme_network,
    top_by_metric,
    compare_lyricists,
)

__all__ = [
    "build_graph",
    "save_graph",
    "load_graph",
    "export_graphml",
    "load_or_build",
    "graph_summary",
    "extract_collaboration_subgraph",
    "extract_similarity_subgraph",
    "detect_communities",
    "compute_person_metrics",
    "label_communities",
    "get_community_summary",
    "person_profile",
    "song_connections",
    "shortest_path",
    "collaboration_ego",
    "era_snapshot",
    "theme_network",
    "top_by_metric",
    "compare_lyricists",
]
