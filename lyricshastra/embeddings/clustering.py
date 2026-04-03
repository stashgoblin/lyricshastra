"""
Cluster songs by embedding similarity and reduce dimensions for visualization.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from lyricshastra.db import get_all_embeddings


def reduce_dimensions(
    vectors: np.ndarray,
    method: str = "umap",
    n_components: int = 2,
) -> np.ndarray:
    """
    Reduce high-dimensional vectors for visualization.

    Args:
        vectors: (N, D) array of embedding vectors.
        method: "umap" or "pca".
        n_components: Target dimensionality (2 or 3).

    Returns:
        (N, n_components) array.
    """
    if method == "pca":
        from sklearn.decomposition import PCA

        pca = PCA(n_components=n_components)
        return pca.fit_transform(vectors)

    elif method == "umap":
        import umap

        n_neighbors = min(15, len(vectors) - 1)
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            metric="cosine",
            random_state=42,
        )
        return reducer.fit_transform(vectors)

    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'umap' or 'pca'.")


def cluster_songs(
    db, method: str = "dbscan", **kwargs
) -> dict:
    """
    Cluster all songs by their embedding vectors.

    Args:
        db: MongoDB database.
        method: "dbscan" or "kmeans".
        **kwargs: Passed to the clustering algorithm.

    Returns:
        dict with keys: labels, song_ids, n_clusters, noise_count.
    """
    all_embeddings = get_all_embeddings(db)
    if not all_embeddings:
        return {"labels": [], "song_ids": [], "n_clusters": 0, "noise_count": 0}

    song_ids = [emb.song_id for emb in all_embeddings]
    vectors = np.array([emb.vector for emb in all_embeddings])

    if method == "dbscan":
        from sklearn.cluster import DBSCAN

        eps = kwargs.get("eps", 0.4)
        min_samples = kwargs.get("min_samples", 2)
        clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="cosine")
        labels = clustering.fit_predict(vectors)

    elif method == "kmeans":
        from sklearn.cluster import KMeans

        n_clusters = kwargs.get("n_clusters", 5)
        clustering = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = clustering.fit_predict(vectors)

    else:
        raise ValueError(f"Unknown method: {method!r}. Use 'dbscan' or 'kmeans'.")

    labels_list = labels.tolist()
    real_labels = [l for l in labels_list if l != -1]
    n_clusters = len(set(real_labels)) if real_labels else 0
    noise_count = labels_list.count(-1)

    return {
        "labels": labels_list,
        "song_ids": song_ids,
        "n_clusters": n_clusters,
        "noise_count": noise_count,
    }


def label_clusters(cluster_result: dict, db) -> dict:
    """
    Auto-label each cluster by most common theme, decade, and lyricist.

    Returns:
        {cluster_id: {"theme": str, "decade": int, "lyricist": str, "songs": [...]}}
    """
    labels = cluster_result["labels"]
    song_ids = cluster_result["song_ids"]

    # Build cluster → song_id mapping
    clusters: dict[int, list[str]] = {}
    for sid, label in zip(song_ids, labels):
        if label == -1:
            continue
        clusters.setdefault(label, []).append(sid)

    result = {}
    for cluster_id, sids in clusters.items():
        themes: list[str] = []
        decades: list[int] = []
        lyricists: list[str] = []

        for sid in sids:
            # Get song metadata
            song_doc = db.songs.find_one({"_id": sid})
            if song_doc:
                year = song_doc.get("year")
                if year:
                    decades.append((year // 10) * 10)
                lyricist = song_doc.get("lyricist")
                if lyricist:
                    lyricists.append(lyricist)

            # Get analysis for theme
            analysis_doc = db.analyses.find_one({"_id": sid})
            if analysis_doc:
                themes_obj = analysis_doc.get("themes") or {}
                primary = themes_obj.get("primary")
                if primary:
                    themes.append(primary)

        top_theme = Counter(themes).most_common(1)[0][0] if themes else "unknown"
        top_decade = Counter(decades).most_common(1)[0][0] if decades else 0
        top_lyricist = Counter(lyricists).most_common(1)[0][0] if lyricists else "unknown"

        result[cluster_id] = {
            "theme": top_theme,
            "decade": top_decade,
            "lyricist": top_lyricist,
            "songs": sids,
        }

    return result


def get_cluster_summary(db, method: str = "dbscan", **kwargs) -> str:
    """
    Run clustering + labeling and return a formatted summary string.
    """
    cluster_result = cluster_songs(db, method=method, **kwargs)

    if not cluster_result["song_ids"]:
        return "No embeddings found. Run encoding first."

    labeled = label_clusters(cluster_result, db)

    lines = [
        f"Clustering: {method.upper()}",
        f"Songs: {len(cluster_result['song_ids'])}",
        f"Clusters: {cluster_result['n_clusters']}",
        f"Noise: {cluster_result['noise_count']}",
        "",
    ]

    for cid in sorted(labeled.keys()):
        info = labeled[cid]
        lines.append(
            f"Cluster {cid}: {info['theme']} | {info['decade']}s | {info['lyricist']}"
            f" ({len(info['songs'])} songs)"
        )
        for sid in info["songs"]:
            lines.append(f"  - {sid}")
        lines.append("")

    # Noise songs
    noise = [
        sid
        for sid, label in zip(cluster_result["song_ids"], cluster_result["labels"])
        if label == -1
    ]
    if noise:
        lines.append(f"Noise ({len(noise)} songs):")
        for sid in noise:
            lines.append(f"  - {sid}")

    return "\n".join(lines)
