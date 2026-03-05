"""
Tests for Phase 2 — Linguistic Analysis Engine.

Tests are pure Python (no DB) wherever possible.
DB tests use the test database fixture from conftest.py.
"""

import pytest

from lyricshastra.analysis.structure import (
    count_syllables,
    syllables_per_line,
    split_into_stanzas,
    detect_sections,
    detect_rhyme_scheme,
    analyze_structure,
)
from lyricshastra.analysis.vocabulary import (
    tokenize,
    classify_word,
    type_token_ratio,
    hapax_count,
    vocabulary_richness_score,
    top_words,
    analyze_vocabulary,
)
from lyricshastra.analysis.themes import extract_themes, THEME_TAXONOMY
from lyricshastra.analysis.pipeline import analyze_song, analyze_corpus


# ---------------------------------------------------------------------------
# Sample lyrics fixtures
# ---------------------------------------------------------------------------

# Lag Ja Gale — classic rhyme, clear mukhda
LAG_JA_GALE = """लग जा गले कि फिर ये हसीं रात हो न हो
शायद फिर इस जनम में मुलाक़ात हो न हो

लग जा गले कि फिर ये हसीं रात हो न हो

पास आओ कि हम नहीं रोएंगे
दिल में छुपाकर यार तुम्हें खोएंगे

लग जा गले कि फिर ये हसीं रात हो न हो
"""

# Tum Hi Ho — repetitive, devotion theme
TUM_HI_HO = """हम तेरे बिन अब रह नहीं सकते
तेरे बिना क्या वजूद मेरा

हम तेरे बिन अब रह नहीं सकते
तेरे बिना क्या वजूद मेरा

तुझसे जुदा गर हो जाएंगे
तो ख़ुद से ही हो जाएंगे जुदा
"""

# Simple two-line rhyming couplets
SIMPLE_COUPLET = """सुन ले मेरी बात प्यारे
आजा मेरे पास सारे
"""

EMPTY = ""
NO_STRUCTURE = "बस एक ही लाइन"


# ---------------------------------------------------------------------------
# Syllable counting tests
# ---------------------------------------------------------------------------

class TestCountSyllables:
    def test_simple_word_tum(self):
        # तुम = त + ु + म = 1 syllable (consonant + matra)
        result = count_syllables("तुम")
        assert result >= 1

    def test_word_pyaar(self):
        # प्यार = consonant cluster + matra = 1 syllable
        result = count_syllables("प्यार")
        assert result >= 1

    def test_empty_word(self):
        assert count_syllables("") == 0

    def test_syllables_per_line_nonempty(self):
        result = syllables_per_line("तुम ही हो")
        assert result > 0

    def test_syllables_per_line_empty(self):
        assert syllables_per_line("") == 0


# ---------------------------------------------------------------------------
# Stanza splitting tests
# ---------------------------------------------------------------------------

class TestSplitIntoStanzas:
    def test_two_stanzas(self):
        lyrics = "line1\nline2\n\nline3\nline4"
        stanzas = split_into_stanzas(lyrics)
        assert len(stanzas) == 2
        assert stanzas[0] == ["line1", "line2"]
        assert stanzas[1] == ["line3", "line4"]

    def test_single_stanza(self):
        stanzas = split_into_stanzas("line1\nline2")
        assert len(stanzas) == 1

    def test_empty_lyrics(self):
        assert split_into_stanzas("") == []
        assert split_into_stanzas("   ") == []

    def test_trailing_blank_lines_ignored(self):
        stanzas = split_into_stanzas("line1\nline2\n\n\n")
        assert len(stanzas) == 1


# ---------------------------------------------------------------------------
# Section detection tests
# ---------------------------------------------------------------------------

class TestDetectSections:
    def test_lag_ja_gale_has_mukhda(self):
        sections = detect_sections(LAG_JA_GALE)
        types = [s["type"] for s in sections]
        assert "mukhda" in types

    def test_lag_ja_gale_has_antara(self):
        sections = detect_sections(LAG_JA_GALE)
        types = [s["type"] for s in sections]
        assert "antara" in types

    def test_empty_returns_empty(self):
        assert detect_sections("") == []

    def test_single_stanza_type(self):
        sections = detect_sections(NO_STRUCTURE)
        assert len(sections) == 1
        assert sections[0]["type"] in ("mukhda", "antara", "unknown")

    def test_section_has_required_keys(self):
        sections = detect_sections(LAG_JA_GALE)
        for s in sections:
            assert "type" in s
            assert "lines" in s
            assert "line_count" in s
            assert isinstance(s["lines"], list)


# ---------------------------------------------------------------------------
# Rhyme scheme detection
# ---------------------------------------------------------------------------

class TestRhymeScheme:
    def test_empty_lines_returns_free(self):
        scheme, pairs = detect_rhyme_scheme([])
        assert scheme == "FREE"

    def test_single_line_returns_free(self):
        scheme, pairs = detect_rhyme_scheme(["एक लाइन"])
        assert scheme == "FREE"

    def test_rhyme_scheme_is_string(self):
        lines = ["line1 abc", "line2 abc", "line3 xyz", "line4 xyz"]
        scheme, _ = detect_rhyme_scheme(lines)
        assert isinstance(scheme, str)
        assert len(scheme) > 0

    def test_rhyme_pairs_are_lists(self):
        lines = ["line1 gale", "line2 hale", "line3 chale", "line4 pale"]
        _, pairs = detect_rhyme_scheme(lines)
        for pair in pairs:
            assert isinstance(pair, list)


# ---------------------------------------------------------------------------
# Full structural analysis
# ---------------------------------------------------------------------------

class TestAnalyzeStructure:
    def test_lag_ja_gale(self):
        result = analyze_structure(LAG_JA_GALE)
        assert result.total_lines > 0
        assert result.unique_lines > 0
        assert result.unique_lines <= result.total_lines
        assert 0.0 <= result.repetition_ratio <= 1.0
        assert len(result.sections) > 0

    def test_empty_lyrics(self):
        result = analyze_structure("")
        assert result.total_lines == 0

    def test_syllable_stats_positive(self):
        result = analyze_structure(TUM_HI_HO)
        assert result.avg_syllables_per_line > 0
        assert result.avg_words_per_line > 0

    def test_repetitive_song_has_high_repetition(self):
        result = analyze_structure(TUM_HI_HO)
        # TUM_HI_HO has repeated mukhda lines
        assert result.repetition_ratio > 0


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class TestTokenize:
    def test_devanagari_words(self):
        tokens = tokenize("तुम ही हो")
        assert "तुम" in tokens
        assert "हो" in tokens

    def test_mixed_script(self):
        tokens = tokenize("तुम hi हो")
        devanagari = [t for t in tokens if any("\u0900" <= c <= "\u097F" for c in t)]
        latin = [t for t in tokens if t.isascii()]
        assert len(devanagari) > 0
        assert len(latin) > 0

    def test_empty_string(self):
        assert tokenize("") == []

    def test_punctuation_stripped(self):
        tokens = tokenize("तुम, ही। हो!")
        assert "," not in tokens
        assert "।" not in tokens


# ---------------------------------------------------------------------------
# Word classification
# ---------------------------------------------------------------------------

class TestClassifyWord:
    def test_english_word(self):
        assert classify_word("love") == "english"

    def test_english_word_uppercase(self):
        assert classify_word("LOVE") == "english"

    def test_urdu_word(self):
        # मोहब्बत is in the Urdu lexicon
        assert classify_word("मोहब्बत") == "urdu_persian"

    def test_sanskrit_word(self):
        # प्रेम is in the Sanskrit lexicon
        assert classify_word("प्रेम") == "sanskrit_tatsam"

    def test_hindustani_default(self):
        # A word not in any special lexicon
        assert classify_word("बारिश") in ("hindustani", "urdu_persian")  # baarish could be either

    def test_latin_script_always_english(self):
        assert classify_word("zindagi") == "english"  # Latin script = english bucket


# ---------------------------------------------------------------------------
# Vocabulary metrics
# ---------------------------------------------------------------------------

class TestVocabularyMetrics:
    def test_ttr_all_unique(self):
        tokens = ["a", "b", "c", "d"]
        assert type_token_ratio(tokens) == 1.0

    def test_ttr_all_same(self):
        tokens = ["a", "a", "a", "a"]
        assert type_token_ratio(tokens) == 0.25

    def test_hapax_count(self):
        tokens = ["a", "b", "b", "c"]
        assert hapax_count(tokens) == 2  # "a" and "c" appear once

    def test_vocabulary_richness_range(self):
        tokens = ["तुम", "ही", "हो", "मोहब्बत", "इश्क़", "दर्द", "प्रेम"]
        score = vocabulary_richness_score(tokens)
        assert 0.0 <= score <= 1.0

    def test_empty_tokens(self):
        assert type_token_ratio([]) == 0.0
        assert hapax_count([]) == 0
        assert vocabulary_richness_score([]) == 0.0

    def test_top_words_structure(self):
        tokens = ["तुम", "ही", "हो", "तुम", "तुम"]
        words = top_words(tokens, n=5)
        for w in words:
            assert "word" in w
            assert "count" in w
            assert "layer" in w


# ---------------------------------------------------------------------------
# Full vocabulary analysis
# ---------------------------------------------------------------------------

class TestAnalyzeVocabulary:
    def test_lag_ja_gale_has_tokens(self):
        result = analyze_vocabulary(LAG_JA_GALE)
        assert result.total_tokens > 0
        assert result.unique_tokens > 0

    def test_language_layers_sum_to_1(self):
        result = analyze_vocabulary(LAG_JA_GALE)
        total = sum(result.language_layers.values())
        assert abs(total - 1.0) < 0.01

    def test_vocabulary_richness_in_range(self):
        result = analyze_vocabulary(TUM_HI_HO)
        assert 0.0 <= result.vocabulary_richness <= 1.0

    def test_empty_lyrics(self):
        result = analyze_vocabulary("")
        assert result.total_tokens == 0


# ---------------------------------------------------------------------------
# Theme extraction
# ---------------------------------------------------------------------------

class TestExtractThemes:
    def test_love_separation_theme(self):
        # LAG_JA_GALE is about separation/meeting
        result = extract_themes(LAG_JA_GALE)
        assert result.primary is not None

    def test_tum_hi_ho_devotion(self):
        result = extract_themes(TUM_HI_HO)
        # Should detect some love/devotion theme
        assert result.primary is not None

    def test_empty_returns_no_primary(self):
        result = extract_themes("")
        assert result.primary is None

    def test_theme_scores_are_floats(self):
        result = extract_themes(LAG_JA_GALE)
        for theme, score in result.theme_scores.items():
            assert isinstance(score, float)
            assert score >= 0.0

    def test_secondary_themes_are_list(self):
        result = extract_themes(TUM_HI_HO)
        assert isinstance(result.secondary, list)

    def test_imagery_is_list(self):
        result = extract_themes(LAG_JA_GALE)
        assert isinstance(result.imagery, list)

    def test_rain_imagery_detected(self):
        rain_lyrics = "बारिश हो रही है सावन आया है"
        result = extract_themes(rain_lyrics)
        assert "rain" in result.imagery or result.primary == "rain-monsoon"

    def test_taxonomy_coverage(self):
        # All theme IDs should be non-empty strings
        for theme_id, keywords in THEME_TAXONOMY.items():
            assert isinstance(theme_id, str) and theme_id
            assert isinstance(keywords, list) and len(keywords) > 0


# ---------------------------------------------------------------------------
# Pipeline (DB integration tests)
# ---------------------------------------------------------------------------

class TestAnalysisPipeline:
    def test_analyze_song_no_lyrics(self, empty_db):
        """Songs without lyrics return an empty analysis, not an error."""
        from lyricshastra.normalizer import normalize_song_dict
        from lyricshastra.models import Song
        from lyricshastra.db import upsert_song

        raw = {
            "title_roman": "Test Song",
            "movie": "Test Movie",
            "year": 2000,
            "lyricist": "Test Lyricist",
            "composer": "Test Composer",
            "singer": "Test Singer",
        }
        song = Song.model_validate(normalize_song_dict(raw))
        upsert_song(empty_db, song)

        analysis = analyze_song(song.id, empty_db)
        assert analysis is not None
        assert analysis.song_id == song.id
        assert analysis.structure.total_lines == 0

    def test_analyze_song_not_found(self, empty_db):
        result = analyze_song("nonexistent-song-id", empty_db)
        assert result is None

    def test_analyze_corpus_empty(self, empty_db):
        results = analyze_corpus(empty_db, verbose=False)
        assert results["analyzed"] == []
        assert results["errors"] == []
