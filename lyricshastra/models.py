"""Pydantic models for all MongoDB documents."""

from __future__ import annotations

from datetime import datetime
from typing import Literal, Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Sub-models for Song
# ---------------------------------------------------------------------------

class SongTitle(BaseModel):
    romanized: str
    devanagari: str | None = None
    normalized: str  # lowercase slug used for matching/dedup


class SongMovie(BaseModel):
    title: str
    year: int = Field(ge=1931, le=2030)
    decade: int  # computed from year


class SongLyrics(BaseModel):
    devanagari: str | None = None
    romanized: str | None = None
    translation_en: str | None = None


class SongLanguage(BaseModel):
    primary: Literal["hi", "hi-en", "en", "ur"] = "hi"
    script_mix: dict[str, float] = Field(default_factory=lambda: {"devanagari": 1.0})


class SongTag(BaseModel):
    name: str
    category: Literal["mood", "theme", "genre", "occasion"]
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    source: Literal["manual", "model"] = "manual"


class SongSource(BaseModel):
    url: str | None = None
    provider: Literal["manual", "genius", "musicbrainz", "csv"] = "manual"
    verified: bool = False


# ---------------------------------------------------------------------------
# Core Song document
# ---------------------------------------------------------------------------

class Song(BaseModel):
    model_config = {"populate_by_name": True}

    id: str = Field(alias="_id")
    title: SongTitle
    movie: SongMovie
    credits: SongCredits
    lyrics: SongLyrics | None = None
    language: SongLanguage = Field(default_factory=SongLanguage)
    tags: list[SongTag] = Field(default_factory=list)
    source: SongSource = Field(default_factory=SongSource)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)

    def to_mongo(self) -> dict:
        """Serialize for MongoDB insertion (uses _id, not id)."""
        d = self.model_dump(by_alias=True)
        return d

    @classmethod
    def from_mongo(cls, doc: dict) -> "Song":
        """Deserialize from a MongoDB document."""
        return cls.model_validate(doc)


class SongCredits(BaseModel):
    lyricists: list[str] = Field(default_factory=list)   # person_id slugs
    composers: list[str] = Field(default_factory=list)
    singers: list[str] = Field(default_factory=list)
    music_directors: list[str] = Field(default_factory=list)


# Rebuild Song so SongCredits is resolved (forward ref)
Song.model_rebuild()


# ---------------------------------------------------------------------------
# Person document
# ---------------------------------------------------------------------------

class PersonName(BaseModel):
    romanized: str
    devanagari: str | None = None
    birth_name: str | None = None


class Person(BaseModel):
    model_config = {"populate_by_name": True}

    id: str = Field(alias="_id")
    name: PersonName
    roles: list[Literal["lyricist", "composer", "singer", "music_director", "director"]]
    active_period: dict[str, int | None] = Field(
        default_factory=lambda: {"from": None, "to": None}
    )
    birth_year: int | None = None
    song_count: int = 0

    def to_mongo(self) -> dict:
        return self.model_dump(by_alias=True)

    @classmethod
    def from_mongo(cls, doc: dict) -> "Person":
        return cls.model_validate(doc)


# ---------------------------------------------------------------------------
# Analysis document (computed, stored separately)
# ---------------------------------------------------------------------------

class RhymeInfo(BaseModel):
    scheme: str = "UNKNOWN"   # "AABB", "ABAB", "FREE", etc.
    pairs: list[list[str]] = Field(default_factory=list)


class LyricSection(BaseModel):
    type: Literal["mukhda", "antara", "bridge", "unknown"]
    lines: list[str]
    line_count: int


class StructureAnalysis(BaseModel):
    total_lines: int = 0
    unique_lines: int = 0
    repetition_ratio: float = 0.0
    sections: list[LyricSection] = Field(default_factory=list)
    rhyme: RhymeInfo = Field(default_factory=RhymeInfo)
    avg_syllables_per_line: float = 0.0
    avg_words_per_line: float = 0.0


class VocabularyAnalysis(BaseModel):
    total_tokens: int = 0
    unique_tokens: int = 0
    type_token_ratio: float = 0.0
    hapax_legomena: int = 0
    vocabulary_richness: float = 0.0
    language_layers: dict[str, float] = Field(
        default_factory=lambda: {
            "hindustani": 0.0,
            "urdu_persian": 0.0,
            "sanskrit_tatsam": 0.0,
            "english": 0.0,
            "other": 0.0,
        }
    )
    top_words: list[dict[str, Any]] = Field(default_factory=list)


class ThemeAnalysis(BaseModel):
    primary: str | None = None
    secondary: list[str] = Field(default_factory=list)
    imagery: list[str] = Field(default_factory=list)
    keyword_matches: dict[str, list[str]] = Field(default_factory=dict)


class SongAnalysis(BaseModel):
    model_config = {"populate_by_name": True}

    id: str = Field(alias="_id")   # same as song_id
    song_id: str
    structure: StructureAnalysis = Field(default_factory=StructureAnalysis)
    vocabulary: VocabularyAnalysis = Field(default_factory=VocabularyAnalysis)
    themes: ThemeAnalysis = Field(default_factory=ThemeAnalysis)
    analyzed_at: datetime = Field(default_factory=datetime.utcnow)
    analyzer_version: str = "1.0"

    def to_mongo(self) -> dict:
        return self.model_dump(by_alias=True)

    @classmethod
    def from_mongo(cls, doc: dict) -> "SongAnalysis":
        return cls.model_validate(doc)


# ---------------------------------------------------------------------------
# Embedding document
# ---------------------------------------------------------------------------

class Embedding(BaseModel):
    model_config = {"populate_by_name": True}

    id: str = Field(alias="_id")   # same as song_id
    song_id: str
    model: str
    vector: list[float]
    dimension: int
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def to_mongo(self) -> dict:
        return self.model_dump(by_alias=True)

    @classmethod
    def from_mongo(cls, doc: dict) -> "Embedding":
        return cls.model_validate(doc)
