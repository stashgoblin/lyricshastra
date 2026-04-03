"""
Analysis pipeline — orchestrates structure, vocabulary, and theme analysis
for individual songs or the entire corpus. Results are stored in MongoDB.
"""

from __future__ import annotations

from datetime import datetime, UTC

from lyricshastra.models import SongAnalysis, StructureAnalysis, VocabularyAnalysis, ThemeAnalysis, RhymeInfo, LyricSection
from lyricshastra.analysis.structure import analyze_structure
from lyricshastra.analysis.vocabulary import analyze_vocabulary, tokenize
from lyricshastra.analysis.themes import extract_themes


ANALYZER_VERSION = "1.0"


def _build_structure_model(result) -> StructureAnalysis:
    sections = [
        LyricSection(
            type=s["type"],
            lines=s["lines"],
            line_count=s["line_count"],
        )
        for s in result.sections
    ]
    return StructureAnalysis(
        total_lines=result.total_lines,
        unique_lines=result.unique_lines,
        repetition_ratio=result.repetition_ratio,
        sections=sections,
        rhyme=RhymeInfo(
            scheme=result.rhyme_scheme,
            pairs=result.rhyme_pairs,
        ),
        avg_syllables_per_line=result.avg_syllables_per_line,
        avg_words_per_line=result.avg_words_per_line,
    )


def _build_vocabulary_model(result) -> VocabularyAnalysis:
    return VocabularyAnalysis(
        total_tokens=result.total_tokens,
        unique_tokens=result.unique_tokens,
        type_token_ratio=result.type_token_ratio,
        hapax_legomena=result.hapax_legomena,
        vocabulary_richness=result.vocabulary_richness,
        language_layers=result.language_layers,
        top_words=result.top_words,
    )


def _build_theme_model(result) -> ThemeAnalysis:
    return ThemeAnalysis(
        primary=result.primary,
        secondary=result.secondary,
        imagery=result.imagery,
        keyword_matches=result.keyword_matches,
    )


def analyze_song(song_id: str, db) -> SongAnalysis | None:
    """
    Run full analysis pipeline on a single song.

    1. Fetch song from MongoDB
    2. Determine best lyrics text to analyze (prefers Devanagari)
    3. Run structure, vocabulary, theme analysis
    4. Build SongAnalysis model and return it

    Does NOT write to DB — caller decides whether to persist.
    Returns None if song not found or has no lyrics.
    """
    doc = db.songs.find_one({"_id": song_id})
    if not doc:
        return None

    lyrics_obj = doc.get("lyrics") or {}
    lyrics_text = (
        lyrics_obj.get("devanagari")
        or lyrics_obj.get("romanized")
        or ""
    )

    if not lyrics_text.strip():
        # No lyrics to analyze — return empty analysis
        return SongAnalysis(
            **{
                "_id": song_id,
                "song_id": song_id,
                "analyzer_version": ANALYZER_VERSION,
                "analyzed_at": datetime.now(UTC),
            }
        )

    # Run analyses
    structure_result = analyze_structure(lyrics_text)
    vocab_result = analyze_vocabulary(lyrics_text)

    tokens = tokenize(lyrics_text)
    theme_result = extract_themes(lyrics_text, tokens=tokens)

    return SongAnalysis(
        **{
            "_id": song_id,
            "song_id": song_id,
            "structure": _build_structure_model(structure_result),
            "vocabulary": _build_vocabulary_model(vocab_result),
            "themes": _build_theme_model(theme_result),
            "analyzer_version": ANALYZER_VERSION,
            "analyzed_at": datetime.now(UTC),
        }
    )


def analyze_and_store(song_id: str, db) -> SongAnalysis | None:
    """Analyze a song and store the result in the analyses collection."""
    from lyricshastra.db import upsert_analysis
    analysis = analyze_song(song_id, db)
    if analysis:
        upsert_analysis(db, analysis)
    return analysis


def analyze_corpus(db, *, force: bool = False, verbose: bool = True) -> dict:
    """
    Analyze all songs in the corpus.

    Args:
        db: MongoDB database
        force: If True, re-analyze songs that already have results
        verbose: Print progress

    Returns:
        dict with keys: analyzed, skipped, errors
    """
    from lyricshastra.db import upsert_analysis

    results = {"analyzed": [], "skipped": [], "errors": []}

    already_done = set(
        doc["_id"] for doc in db.analyses.find({}, {"_id": 1})
    )

    total = db.songs.count_documents({})
    processed = 0

    for doc in db.songs.find({}, {"_id": 1}):
        song_id = doc["_id"]
        processed += 1

        if not force and song_id in already_done:
            results["skipped"].append(song_id)
            if verbose:
                print(f"  [{processed}/{total}] SKIP (already analyzed): {song_id}")
            continue

        try:
            analysis = analyze_song(song_id, db)
            if analysis:
                upsert_analysis(db, analysis)
                results["analyzed"].append(song_id)
                if verbose:
                    theme = analysis.themes.primary or "?"
                    scheme = analysis.structure.rhyme.scheme
                    richness = analysis.vocabulary.vocabulary_richness
                    print(
                        f"  [{processed}/{total}] OK: {song_id}"
                        f" | theme={theme} | rhyme={scheme} | richness={richness:.2f}"
                    )
        except Exception as e:
            results["errors"].append({"song_id": song_id, "error": str(e)})
            if verbose:
                err_msg = str(e).encode("ascii", errors="replace").decode("ascii")
                print(f"  [{processed}/{total}] ERROR: {song_id} - {err_msg}")

    return results
