"""
Cosine similarity search over stored embedding vectors.
"""

from __future__ import annotations

import numpy as np

from lyricshastra.db import get_all_embeddings
from lyricshastra.embeddings.encoder import encode_text


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors. Returns 0.0 for zero vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def find_similar(
    song_id: str, db, top_k: int = 10
) -> list[tuple[str, float]]:
    """
    Find the most similar songs to a given song by cosine similarity.

    Returns list of (song_id, score) sorted descending, excluding the
    query song itself.
    """
    all_embeddings = get_all_embeddings(db)
    if not all_embeddings:
        return []

    target = None
    others = []
    for emb in all_embeddings:
        if emb.song_id == song_id:
            target = np.array(emb.vector)
        else:
            others.append(emb)

    if target is None:
        return []

    scored = []
    for emb in others:
        vec = np.array(emb.vector)
        score = cosine_similarity(target, vec)
        scored.append((emb.song_id, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def find_by_text(
    query: str, db, top_k: int = 10, model_name: str | None = None
) -> list[tuple[str, float]]:
    """
    Encode a query string and find the most similar songs.

    Returns list of (song_id, score) sorted descending.
    """
    query_vec = encode_text(query, model_name)
    all_embeddings = get_all_embeddings(db)
    if not all_embeddings:
        return []

    scored = []
    for emb in all_embeddings:
        vec = np.array(emb.vector)
        score = cosine_similarity(query_vec, vec)
        scored.append((emb.song_id, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def similarity_matrix(db) -> tuple[np.ndarray, list[str]]:
    """
    Build an N x N cosine similarity matrix for all embeddings.

    Returns:
        (matrix, song_ids) where matrix[i][j] is the cosine similarity
        between song_ids[i] and song_ids[j].
    """
    all_embeddings = get_all_embeddings(db)
    if not all_embeddings:
        return np.array([]), []

    song_ids = [emb.song_id for emb in all_embeddings]
    vectors = np.array([emb.vector for emb in all_embeddings])

    # Normalize rows
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid division by zero
    normed = vectors / norms

    matrix = normed @ normed.T
    return matrix, song_ids
