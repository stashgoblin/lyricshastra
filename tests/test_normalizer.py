"""
Unit tests for lyricshastra/normalizer.py.

All tests are pure Python — no DB, no I/O.
"""

import pytest

from lyricshastra.normalizer import (
    normalize_year,
    compute_decade,
    normalize_text,
    normalize_devanagari,
    normalize_title,
    slugify,
    generate_song_id,
    generate_person_id,
    detect_script_mix,
    detect_language,
    normalize_names,
    names_to_ids,
    validate_role,
    validate_tag_category,
    normalize_song_dict,
)


# ---------------------------------------------------------------------------
# normalize_year
# ---------------------------------------------------------------------------

class TestNormalizeYear:
    def test_integer_input(self):
        assert normalize_year(2013) == 2013

    def test_string_input(self):
        assert normalize_year("2013") == 2013

    def test_devanagari_digits(self):
        assert normalize_year("२०१३") == 2013

    def test_float_input(self):
        assert normalize_year(1975.0) == 1975

    def test_float_string(self):
        assert normalize_year("1999.0") == 1999

    def test_boundary_1931(self):
        assert normalize_year(1931) == 1931

    def test_before_1931_raises(self):
        with pytest.raises(ValueError, match="1931"):
            normalize_year(1920)

    def test_year_0_raises(self):
        with pytest.raises(ValueError):
            normalize_year(0)

    def test_future_year_raises(self):
        with pytest.raises(ValueError, match="future"):
            normalize_year(2099)

    def test_none_raises(self):
        with pytest.raises(ValueError):
            normalize_year(None)

    def test_non_numeric_string_raises(self):
        with pytest.raises(ValueError):
            normalize_year("abc")

    def test_mixed_devanagari_and_western(self):
        # "१975" — should still work after digit substitution
        assert normalize_year("१975") == 1975


# ---------------------------------------------------------------------------
# compute_decade
# ---------------------------------------------------------------------------

class TestComputeDecade:
    def test_1974_is_1970(self):
        assert compute_decade(1974) == 1970

    def test_exact_decade_boundary(self):
        assert compute_decade(1980) == 1980

    def test_1999_is_1990(self):
        assert compute_decade(1999) == 1990

    def test_2023_is_2020(self):
        assert compute_decade(2023) == 2020


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

class TestNormalizeText:
    def test_strips_whitespace(self):
        assert normalize_text("  hello  ") == "hello"

    def test_collapses_internal_spaces(self):
        assert normalize_text("hello   world") == "hello world"

    def test_nfc_normalization(self):
        # Two different Unicode representations of the same character
        import unicodedata
        nfd = unicodedata.normalize("NFD", "é")
        assert normalize_text(nfd) == "é"


class TestNormalizeDevanagari:
    def test_strips_zwj(self):
        text_with_zwj = "तुम\u200dहो"
        assert "\u200d" not in normalize_devanagari(text_with_zwj)

    def test_strips_zwnj(self):
        text_with_zwnj = "तुम\u200cहो"
        assert "\u200c" not in normalize_devanagari(text_with_zwnj)

    def test_collapses_spaces(self):
        assert normalize_devanagari("तुम   ही   हो") == "तुम ही हो"


class TestNormalizeTitle:
    def test_title_case(self):
        assert normalize_title("tum hi ho") == "Tum Hi Ho"

    def test_strips_whitespace(self):
        assert normalize_title("  Lag Ja Gale  ") == "Lag Ja Gale"

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            normalize_title("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValueError):
            normalize_title("   ")


# ---------------------------------------------------------------------------
# slugify / ID generation
# ---------------------------------------------------------------------------

class TestSlugify:
    def test_basic(self):
        assert slugify("Tum Hi Ho") == "tum-hi-ho"

    def test_number_in_name(self):
        assert slugify("Aashiqui 2") == "aashiqui-2"

    def test_punctuation_stripped(self):
        assert slugify("A.R. Rahman") == "ar-rahman"

    def test_repeated_spaces(self):
        assert slugify("Dil  Se") == "dil-se"

    def test_leading_trailing_hyphens_stripped(self):
        result = slugify("  hello  ")
        assert not result.startswith("-")
        assert not result.endswith("-")


class TestGenerateSongId:
    def test_basic(self):
        assert generate_song_id("Aashiqui 2", "Tum Hi Ho") == "aashiqui-2-tum-hi-ho"

    def test_dil_se(self):
        assert generate_song_id("Dil Se", "Chaiyya Chaiyya") == "dil-se-chaiyya-chaiyya"

    def test_empty_movie_raises(self):
        with pytest.raises(ValueError):
            generate_song_id("", "Tum Hi Ho")

    def test_empty_title_raises(self):
        with pytest.raises(ValueError):
            generate_song_id("Aashiqui 2", "")


class TestGeneratePersonId:
    def test_single_name(self):
        assert generate_person_id("Gulzar") == "gulzar"

    def test_full_name(self):
        assert generate_person_id("Javed Akhtar") == "javed-akhtar"

    def test_dotted_abbreviation(self):
        assert generate_person_id("A.R. Rahman") == "ar-rahman"

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            generate_person_id("")


# ---------------------------------------------------------------------------
# Language detection
# ---------------------------------------------------------------------------

class TestDetectScriptMix:
    def test_pure_devanagari(self):
        mix = detect_script_mix("तुम ही हो")
        assert mix["devanagari"] == 1.0
        assert mix["latin"] == 0.0

    def test_pure_latin(self):
        mix = detect_script_mix("tum hi ho")
        assert mix["latin"] == 1.0
        assert mix["devanagari"] == 0.0

    def test_mixed(self):
        mix = detect_script_mix("तुम hi हो")
        assert 0 < mix["devanagari"] < 1
        assert 0 < mix["latin"] < 1
        assert abs(mix["devanagari"] + mix["latin"] - 1.0) < 0.01

    def test_empty_string(self):
        mix = detect_script_mix("")
        assert mix == {"devanagari": 0.0, "latin": 0.0}


class TestDetectLanguage:
    def test_hindi_devanagari(self):
        assert detect_language("तुम ही हो") == "hi"

    def test_english_roman(self):
        assert detect_language("tum hi ho") == "en"

    def test_hinglish_mixed(self):
        result = detect_language("तुम hi हो aur main")
        assert result == "hi-en"

    def test_mostly_devanagari_is_hindi(self):
        result = detect_language("तुम ही हो aur")
        assert result == "hi"


# ---------------------------------------------------------------------------
# normalize_names
# ---------------------------------------------------------------------------

class TestNormalizeNames:
    def test_single_string(self):
        assert normalize_names("Arijit Singh") == ["Arijit Singh"]

    def test_csv_string(self):
        result = normalize_names("Arijit Singh, Shreya Ghoshal")
        assert result == ["Arijit Singh", "Shreya Ghoshal"]

    def test_ampersand_separator(self):
        result = normalize_names("Arijit Singh & Shreya Ghoshal")
        assert len(result) == 2

    def test_list_input(self):
        result = normalize_names(["Arijit Singh", "Shreya Ghoshal"])
        assert result == ["Arijit Singh", "Shreya Ghoshal"]

    def test_none_returns_empty(self):
        assert normalize_names(None) == []

    def test_empty_string_returns_empty(self):
        assert normalize_names("") == []

    def test_whitespace_stripped(self):
        result = normalize_names("  Arijit Singh  ")
        assert result == ["Arijit Singh"]

    def test_names_to_ids(self):
        ids = names_to_ids(["Gulzar", "Javed Akhtar"])
        assert ids == ["gulzar", "javed-akhtar"]


# ---------------------------------------------------------------------------
# Role / tag validation
# ---------------------------------------------------------------------------

class TestValidateRole:
    def test_valid_role_lowercase(self):
        assert validate_role("lyricist") == "lyricist"

    def test_valid_role_uppercase(self):
        assert validate_role("LYRICIST") == "lyricist"

    def test_invalid_role_raises(self):
        with pytest.raises(ValueError):
            validate_role("actor")

    @pytest.mark.parametrize("role", ["lyricist", "composer", "singer", "music_director", "director"])
    def test_all_valid_roles(self, role):
        assert validate_role(role) == role


class TestValidateTagCategory:
    def test_valid_category(self):
        assert validate_tag_category("mood") == "mood"

    def test_invalid_category_raises(self):
        with pytest.raises(ValueError):
            validate_tag_category("vibe")

    @pytest.mark.parametrize("cat", ["mood", "theme", "genre", "occasion"])
    def test_all_valid_categories(self, cat):
        assert validate_tag_category(cat) == cat


# ---------------------------------------------------------------------------
# normalize_song_dict
# ---------------------------------------------------------------------------

class TestNormalizeSongDict:
    def _valid_raw(self):
        return {
            "title_roman": "Tum Hi Ho",
            "title_dev": "तुम ही हो",
            "movie": "Aashiqui 2",
            "year": 2013,
            "lyricist": "Mithoon",
            "composer": "Mithoon",
            "singer": "Arijit Singh",
            "mood": "romantic",
            "theme": "love-devotion",
        }

    def test_happy_path(self):
        result = normalize_song_dict(self._valid_raw())
        assert result["_id"] == "aashiqui-2-tum-hi-ho"
        assert result["movie"]["decade"] == 2010
        assert result["credits"]["lyricists"] == ["mithoon"]
        assert result["credits"]["singers"] == ["arijit-singh"]

    def test_missing_title_raises(self):
        raw = self._valid_raw()
        raw["title_roman"] = ""
        with pytest.raises(ValueError):
            normalize_song_dict(raw)

    def test_missing_movie_raises(self):
        raw = self._valid_raw()
        raw["movie"] = ""
        with pytest.raises(ValueError):
            normalize_song_dict(raw)

    def test_missing_year_raises(self):
        raw = self._valid_raw()
        del raw["year"]
        with pytest.raises(ValueError):
            normalize_song_dict(raw)

    def test_future_year_raises(self):
        raw = self._valid_raw()
        raw["year"] = 2099
        with pytest.raises(ValueError):
            normalize_song_dict(raw)

    def test_pre_talkie_year_raises(self):
        raw = self._valid_raw()
        raw["year"] = 1920
        with pytest.raises(ValueError):
            normalize_song_dict(raw)

    def test_multiple_singers(self):
        raw = self._valid_raw()
        raw["singer"] = "Arijit Singh, Shreya Ghoshal"
        result = normalize_song_dict(raw)
        assert len(result["credits"]["singers"]) == 2

    def test_devanagari_year(self):
        raw = self._valid_raw()
        raw["year"] = "२०१३"
        result = normalize_song_dict(raw)
        assert result["movie"]["year"] == 2013

    def test_tags_created_from_mood_theme(self):
        result = normalize_song_dict(self._valid_raw())
        tag_names = [t["name"] for t in result["tags"]]
        assert "romantic" in tag_names
        assert "love-devotion" in tag_names

    def test_no_lyrics_gives_none(self):
        raw = self._valid_raw()
        result = normalize_song_dict(raw)
        assert result["lyrics"] is None

    def test_lyrics_normalized(self):
        raw = self._valid_raw()
        raw["lyrics_dev"] = "  तुम ही हो  "
        result = normalize_song_dict(raw)
        assert result["lyrics"]["devanagari"] == "तुम ही हो"
