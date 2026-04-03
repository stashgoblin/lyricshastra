"""
Encode song lyrics into semantic vectors using LaBSE (or any SentenceTransformer model).
"""

from __future__ import annotations

from datetime import datetime, UTC

import numpy as np

from lyricshastra.config import EMBEDDING_MODEL
from lyricshastra.models import Embedding
from lyricshastra.db import upsert_embedding, get_all_embeddings


# Module-level model cache: {model_name: SentenceTransformer}
_model_cache: dict = {}


def load_model(model_name: str | None = None):
    """
    Lazy-load a SentenceTransformer model and cache it.

    First download of LaBSE is ~1.5 GB; subsequent runs use
    ~/.cache/huggingface/.
    """
    from sentence_transformers import SentenceTransformer

    model_name = model_name or EMBEDDING_MODEL
    if model_name not in _model_cache:
        print(f"Loading model: {model_name} ...")
        _model_cache[model_name] = SentenceTransformer(model_name)
        print(f"Model loaded ({_model_cache[model_name].get_sentence_embedding_dimension()}-dim).")
    return _model_cache[model_name]


def encode_text(text: str, model_name: str | None = None) -> np.ndarray:
    """Encode a single text string into a vector."""
    model = load_model(model_name)
    return model.encode(text, show_progress_bar=False)


def encode_song(song_id: str, db, model_name: str | None = None) -> Embedding | None:
    """
    Fetch a song from DB and encode its lyrics.

    Prefers Devanagari lyrics over romanized.
    Returns None if song not found or has no lyrics.
    Does NOT write to DB.
    """
    doc = db.songs.find_one({"_id": song_id})
    if not doc:
        return None

    lyrics_obj = doc.get("lyrics") or {}
    lyrics_text = lyrics_obj.get("devanagari") or lyrics_obj.get("romanized") or ""

    if not lyrics_text.strip():
        return None

    model_name = model_name or EMBEDDING_MODEL
    vector = encode_text(lyrics_text, model_name)

    return Embedding(
        **{
            "_id": song_id,
            "song_id": song_id,
            "model": model_name,
            "vector": vector.tolist(),
            "dimension": len(vector),
            "created_at": datetime.now(UTC),
        }
    )


def encode_and_store(song_id: str, db, model_name: str | None = None) -> Embedding | None:
    """Encode a song and store the embedding in MongoDB."""
    embedding = encode_song(song_id, db, model_name)
    if embedding:
        upsert_embedding(db, embedding)
    return embedding


def encode_corpus(
    db,
    *,
    force: bool = False,
    batch_size: int = 32,
    verbose: bool = True,
    model_name: str | None = None,
) -> dict:
    """
    Batch-encode all songs in the corpus.

    Collects all lyrics first and encodes in a single model.encode() call
    for efficiency.

    Returns:
        dict with keys: encoded, skipped, errors
    """
    model_name = model_name or EMBEDDING_MODEL
    results = {"encoded": [], "skipped": [], "errors": []}

    already_done = set(
        doc["_id"] for doc in db.embeddings.find({}, {"_id": 1})
    )

    # Collect songs and their lyrics
    songs_to_encode = []
    for doc in db.songs.find({}):
        song_id = doc["_id"]

        if not force and song_id in already_done:
            results["skipped"].append(song_id)
            continue

        lyrics_obj = doc.get("lyrics") or {}
        lyrics_text = lyrics_obj.get("devanagari") or lyrics_obj.get("romanized") or ""

        if not lyrics_text.strip():
            results["skipped"].append(song_id)
            continue

        songs_to_encode.append((song_id, lyrics_text))

    if not songs_to_encode:
        if verbose:
            print("Nothing to encode.")
        return results

    if verbose:
        print(f"Encoding {len(songs_to_encode)} songs with {model_name} ...")

    # Load model and batch-encode
    model = load_model(model_name)
    texts = [text for _, text in songs_to_encode]
    vectors = model.encode(texts, batch_size=batch_size, show_progress_bar=verbose)

    # Store results
    for i, (song_id, _) in enumerate(songs_to_encode):
        try:
            embedding = Embedding(
                **{
                    "_id": song_id,
                    "song_id": song_id,
                    "model": model_name,
                    "vector": vectors[i].tolist(),
                    "dimension": len(vectors[i]),
                    "created_at": datetime.now(UTC),
                }
            )
            upsert_embedding(db, embedding)
            results["encoded"].append(song_id)
            if verbose:
                print(f"  [{i + 1}/{len(songs_to_encode)}] OK: {song_id}")
        except Exception as e:
            results["errors"].append({"song_id": song_id, "error": str(e)})
            if verbose:
                print(f"  [{i + 1}/{len(songs_to_encode)}] ERROR: {song_id} - {e}")

    return results
