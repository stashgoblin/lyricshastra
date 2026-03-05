# Hindi Movie Lyrics Knowledge Base — Project Plan

**Project Name:** `lyricshastra` *(from "shastra" — Sanskrit for systematic knowledge)*
**Stack:** Python · SQLite → PostgreSQL · FastAPI · pytest · indic-nlp
**Philosophy:** Test-Driven Development · Simulate first, hit DB/API last

---

## Table of Contents

1. [Vision & Goals](#1-vision--goals)
2. [Architecture Overview](#2-architecture-overview)
3. [Data Schema](#3-data-schema)
4. [Data Sources & Legal Notes](#4-data-sources--legal-notes)
5. [Phase Roadmap](#5-phase-roadmap)
6. [Phase 1 — Schema, Models & Normalizer](#phase-1--schema-models--normalizer)
7. [Phase 2 — Storage Layer (SQLite + FTS5)](#phase-2--storage-layer-sqlite--fts5)
8. [Phase 3 — Data Ingestion Pipeline](#phase-3--data-ingestion-pipeline)
9. [Phase 4 — Hindi/Devanagari NLP Layer](#phase-4--hindidevanagari-nlp-layer)
10. [Phase 5 — Query API (FastAPI)](#phase-5--query-api-fastapi)
11. [Phase 6 — Enrichment & Embeddings](#phase-6--enrichment--embeddings)
12. [Phase 7 — Frontend / Explorer UI](#phase-7--frontend--explorer-ui)
13. [Testing Strategy](#13-testing-strategy)
14. [Folder Structure](#14-folder-structure)
15. [Dependencies](#15-dependencies)
16. [Milestone Summary](#16-milestone-summary)

---

## 1. Vision & Goals

### What We're Building
A structured, searchable, and enriched knowledge base of great Hindi movie lyrics — covering Devanagari text, romanized transliteration, English translation, full metadata, and semantic search capabilities.

### Core Use Cases
- Search songs by lyricist, composer, era, genre, mood
- Full-text search in Devanagari, romanized Hindi, or English
- Explore a composer's body of work across decades
- Find songs with similar lyrical themes via embeddings
- Export clean datasets for NLP research

### Non-Goals (for now)
- Streaming or audio playback
- Real-time chart data
- Social/community features

---

## 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                      DATA SOURCES                       │
│  Genius API · MusicBrainz · Wikipedia · Manual CSV      │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  INGESTION PIPELINE                     │
│  Fetcher → Raw Parser → Validator → Normalizer          │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  STORAGE LAYER                          │
│  SQLite (dev) / PostgreSQL (prod) + FTS5 index          │
│  + Optional: pgvector for semantic search               │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                  NLP ENRICHMENT                         │
│  indic-nlp: tokenize · normalize · transliterate        │
│  LaBSE / multilingual embeddings for semantic search    │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                   QUERY API                             │
│  FastAPI: /songs · /search · /lyricist · /embed-search  │
└────────────────────┬────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────┐
│                 FRONTEND / EXPLORER                     │
│  React or Streamlit dashboard                           │
└─────────────────────────────────────────────────────────┘
```

---

## 3. Data Schema

### Core Tables

#### `songs` — One record per unique song
```
song_id             TEXT PRIMARY KEY   -- e.g. "aashiqui2-tum-hi-ho"
title               TEXT NOT NULL      -- romanized title
title_devanagari    TEXT               -- "तुम ही हो"
movie               TEXT NOT NULL
movie_id            TEXT               -- FK → movies table
year                INTEGER
decade              INTEGER            -- computed: 1960, 1970, ...
language_code       TEXT               -- "hi", "hi-en" (hinglish)
verified            BOOLEAN            -- human reviewed
source_url          TEXT
created_at          DATETIME
updated_at          DATETIME
```

#### `lyrics` — Separated for size management
```
song_id             TEXT FK → songs
lyrics_devanagari   TEXT               -- original script
lyrics_romanized    TEXT               -- IAST or informal
lyrics_translation  TEXT               -- English
```

#### `people` — Reusable artist/contributor table
```
person_id           TEXT PRIMARY KEY
name                TEXT
name_devanagari     TEXT
role                TEXT               -- lyricist, composer, singer
birth_year          INTEGER
active_from         INTEGER
active_to           INTEGER
```

#### `song_credits` — Many-to-many: songs ↔ people
```
song_id             TEXT FK → songs
person_id           TEXT FK → people
role                TEXT               -- lyricist, composer, singer, music_director
```

#### `movies`
```
movie_id            TEXT PRIMARY KEY
title               TEXT
year                INTEGER
studio              TEXT
director            TEXT
language            TEXT
```

#### `tags` — Flexible tagging system
```
tag_id              TEXT PRIMARY KEY
name                TEXT               -- "sad", "devotional", "dance", "patriotic"
category            TEXT               -- mood, genre, occasion
```

#### `song_tags` — Many-to-many
```
song_id             TEXT FK → songs
tag_id              TEXT FK → tags
confidence          REAL               -- 0.0–1.0 (for ML-assigned tags)
assigned_by         TEXT               -- "human" or "model"
```

#### `embeddings` — For semantic search (Phase 6)
```
song_id             TEXT FK → songs
embedding           BLOB / vector(768)
model_name          TEXT               -- "LaBSE", "multilingual-e5"
created_at          DATETIME
```

---

## 4. Data Sources & Legal Notes

### ⚠️ Copyright Notice
Lyrics are copyrighted by their publishers and lyricists. This knowledge base is designed for:
- **Metadata** (title, movie, year, credits) — freely usable
- **Short excerpts** for research/identification — fair use
- **Full lyrics** — obtain via licensed APIs or manual input with proper attribution

### Recommended Sources

| Source | What You Get | Access | Notes |
|--------|-------------|--------|-------|
| **Genius API** | Lyrics + metadata | Free API key | Most complete for Bollywood |
| **MusicBrainz** | Credits, recordings | Free REST API | Excellent for lyricist/composer data |
| **Wikipedia** | Film info, song lists | Free API | Good for decades-old data |
| **Lyrics.ovh** | Lyrics | Free REST | Simpler than Genius |
| **Manual CSV** | Curated picks | You build it | Highest quality control |
| **Gaana / JioSaavn** | Metadata | Unofficial | Use carefully |

### Recommended Starting Approach
1. Build the metadata layer first (no lyrics needed)
2. Manually curate 50–100 "great" songs as your seed dataset
3. Use Genius API to enrich with lyrics where licensed
4. Mark `verified = True` only for manually reviewed entries

---

## 5. Phase Roadmap

| Phase | Name | Output | Tests |
|-------|------|--------|-------|
| 1 | Schema & Normalizer | `models.py`, `normalizer.py` | 20+ unit tests on simulated data |
| 2 | Storage Layer | `db.py`, SQLite with FTS5 | CRUD + FTS tests on 10-song fixture |
| 3 | Ingestion Pipeline | `ingestion/` package | Mock API tests, no real HTTP |
| 4 | Hindi NLP Layer | `nlp/` package | Devanagari tests on known samples |
| 5 | Query API | FastAPI app | Integration tests with test client |
| 6 | Enrichment & Embeddings | `embeddings/` package | Similarity tests on small corpus |
| 7 | Frontend Explorer | React or Streamlit | Manual smoke tests |

---

## Phase 1 — Schema, Models & Normalizer

**Goal:** Define all data structures and write a normalizer that cleans raw input.
No database. No API. Just pure Python + tests.

### Deliverables
- `lyricshastra/models.py` — dataclasses for Song, Person, Movie, Tag
- `lyricshastra/normalizer.py` — cleans and validates raw dicts
- `tests/fixtures.py` — 10 simulated songs for reuse across all test phases
- `tests/test_normalizer.py` — 20+ unit tests

### Key Normalizer Functions
```python
normalize_song(raw: dict) -> Song
normalize_year(year: any) -> int           # "2013", 2013, "२०१३" → 2013
normalize_singers(singers: any) -> list    # "Arijit Singh" → ["Arijit Singh"]
normalize_title(title: str) -> str         # strip, title-case, remove special chars
detect_language(text: str) -> str          # "hi", "hi-en", "en"
generate_song_id(title: str, movie: str) -> str  # "aashiqui2-tum-hi-ho"
```

### Test Battery (Phase 1)
```
test_normalize_year_string         # "2013" → 2013
test_normalize_year_devanagari     # "२०१३" → 2013
test_normalize_year_invalid        # "abc" → raises ValueError
test_normalize_singers_string      # "Arijit" → ["Arijit"]
test_normalize_singers_list        # already a list → unchanged
test_normalize_singers_csv         # "Arijit, Shreya" → ["Arijit", "Shreya"]
test_detect_language_hindi         # Devanagari → "hi"
test_detect_language_hinglish      # mixed → "hi-en"
test_detect_language_english       # all Latin → "en"
test_generate_song_id_basic        # "Tum Hi Ho", "Aashiqui 2" → "aashiqui-2-tum-hi-ho"
test_generate_song_id_special_chars # handles punctuation
test_normalize_song_full_valid     # full happy path
test_normalize_song_missing_title  # raises ValueError
test_normalize_song_missing_movie  # raises ValueError
test_normalize_song_future_year    # year > current → raises ValueError
test_normalize_song_old_year       # year < 1931 → raises ValueError (first Hindi talkie)
test_decade_computation            # year 1974 → decade 1970
test_song_dataclass_equality       # same data → equal
test_person_role_validation        # invalid role → raises ValueError
test_tag_category_validation       # invalid category → raises ValueError
```

---

## Phase 2 — Storage Layer (SQLite + FTS5)

**Goal:** Persist Song objects to SQLite. Enable full-text search.

### Deliverables
- `lyricshastra/db.py` — all DB operations
- `lyricshastra/migrations/001_initial.sql`
- `tests/test_db.py` — CRUD + FTS tests

### Key DB Functions
```python
init_db(path: str) -> Connection
insert_song(conn, song: Song) -> str        # returns song_id
get_song(conn, song_id: str) -> Song
update_song(conn, song_id: str, **kwargs)
delete_song(conn, song_id: str)
search_fts(conn, query: str) -> list[Song]  # FTS5 full-text
list_by_lyricist(conn, lyricist: str) -> list[Song]
list_by_decade(conn, decade: int) -> list[Song]
list_by_movie(conn, movie_id: str) -> list[Song]
```

### FTS5 Setup
```sql
-- Virtual FTS table mirrors key text fields
CREATE VIRTUAL TABLE songs_fts USING fts5(
    song_id UNINDEXED,
    title,
    title_devanagari,
    movie,
    lyrics_romanized,
    lyrics_translation,
    content='songs',
    tokenize='unicode61'  -- handles Devanagari characters
);
```

### Test Strategy
- Use `:memory:` SQLite for all tests — no file I/O
- Fixture: insert 10 songs at test start, run all assertions, teardown
- Never hit a file-based DB in unit tests

---

## Phase 3 — Data Ingestion Pipeline

**Goal:** Fetch from external sources, parse into Song objects, deduplicate.

### Deliverables
- `lyricshastra/ingestion/genius.py` — Genius API client
- `lyricshastra/ingestion/musicbrainz.py` — MusicBrainz client
- `lyricshastra/ingestion/csv_loader.py` — manual CSV ingestion
- `lyricshastra/ingestion/deduplicator.py` — fuzzy match on title+movie
- `tests/test_ingestion.py` — all mocked, no real HTTP

### Deduplication Strategy
```python
# Fuzzy title match using rapidfuzz
# song considered duplicate if:
# - title similarity > 0.9 AND same movie
# - OR exact song_id match
# On duplicate: merge fields (prefer verified source)
```

### CSV Format for Manual Entry
```csv
title,title_devanagari,movie,year,lyricist,composer,singers,genre,source_url
Tum Hi Ho,तुम ही हो,Aashiqui 2,2013,Mithoon,Mithoon,Arijit Singh,romantic,https://...
```

---

## Phase 4 — Hindi/Devanagari NLP Layer

**Goal:** Tokenize, normalize, and transliterate Hindi lyrics. Extract themes.

### Deliverables
- `lyricshastra/nlp/devanagari.py` — script normalization
- `lyricshastra/nlp/transliterator.py` — Devanagari ↔ Roman
- `lyricshastra/nlp/tagger.py` — auto-tag songs by mood/theme
- `tests/test_nlp.py` — tests on known Hindi phrases

### Libraries
```
indic-nlp-library    # tokenization, normalization
aksharamukha         # transliteration (Devanagari → IAST/Roman)
langdetect           # language detection
```

### Key Functions
```python
normalize_devanagari(text: str) -> str      # canonical Unicode form (NFC)
tokenize_hindi(text: str) -> list[str]      # word tokens
transliterate_to_roman(text: str) -> str    # "तुम" → "tum"
extract_themes(lyrics: str) -> list[str]    # ["love", "separation", "nature"]
detect_mixed_script(text: str) -> dict      # {"hi": 0.7, "en": 0.3}
```

### Test Cases
```python
# Known transformations to test against
KNOWN_PAIRS = [
    ("तुम", "tum"),
    ("प्यार", "pyaar"),
    ("दिल", "dil"),
    ("ज़िन्दगी", "zindagi"),
]
```

---

## Phase 5 — Query API (FastAPI)

**Goal:** Expose the knowledge base via REST API.

### Deliverables
- `lyricshastra/api/main.py` — FastAPI app
- `lyricshastra/api/routers/songs.py`
- `lyricshastra/api/routers/search.py`
- `lyricshastra/api/routers/people.py`
- `tests/test_api.py` — TestClient tests, no real server

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/songs` | List songs (paginated, filterable) |
| GET | `/songs/{song_id}` | Get single song with full lyrics |
| GET | `/search?q=` | Full-text search (FTS5) |
| GET | `/lyricist/{name}` | All songs by lyricist |
| GET | `/movie/{movie_id}` | All songs from a movie |
| GET | `/decade/{year}` | Songs from a decade (e.g. 1970) |
| GET | `/tags` | List all tags |
| GET | `/songs?tag=sad` | Filter by mood/tag |
| POST | `/songs` | Add new song (authenticated) |
| PUT | `/songs/{song_id}` | Update song |

### Filter Parameters
```
?lyricist=Gulzar
?composer=R.D.+Burman
?decade=1970
?tag=sad
?language=hi
?verified=true
?limit=20&offset=0
```

---

## Phase 6 — Enrichment & Embeddings

**Goal:** Enable semantic / mood-based search using multilingual embeddings.

### Deliverables
- `lyricshastra/embeddings/encoder.py` — encode lyrics to vectors
- `lyricshastra/embeddings/search.py` — cosine similarity search
- `tests/test_embeddings.py` — similarity tests on 10-song corpus

### Embedding Model
```
LaBSE (Language-agnostic BERT Sentence Embeddings)
- Supports Hindi natively
- 768-dim vectors
- Available via sentence-transformers
```

### Example Semantic Queries
```python
# "Find songs about longing and separation"
# → returns Lag Ja Gale, Tere Bina, Ek Pyaar Ka Nagma Hai...

# "Songs similar to Tum Hi Ho in theme"
# → returns other introspective love songs
```

### Storage Options
- **Dev:** Store as numpy arrays + pickle (small corpus)
- **Prod:** pgvector extension in PostgreSQL

---

## Phase 7 — Frontend / Explorer UI

**Goal:** Visual interface to browse and search the knowledge base.

### Option A — Streamlit (faster to build)
```python
# pages: Browse · Search · Lyricist Profile · Decade Explorer
# Streamlit + st.dataframe + st.text_input for search
```

### Option B — React Dashboard (richer UI)
```
Components:
- SongCard: title, movie, year, lyricist chip, tags
- SearchBar: FTS + semantic toggle
- FilterPanel: decade slider, lyricist dropdown, mood tags
- LyricistProfile: timeline of works, genre breakdown
- DecadeHeatmap: song count by year + genre
```

---

## 13. Testing Strategy

### Core Principle
> Simulate first. No DB, no API, no file I/O in unit tests.

### Test Layers

| Layer | Scope | Data Source | Tools |
|-------|-------|-------------|-------|
| Unit | Single function | Simulated fixtures | pytest |
| Integration | Module interactions | In-memory SQLite | pytest + TestClient |
| API | Endpoint contracts | TestClient (no real server) | FastAPI TestClient |
| E2E | Full pipeline | Small real dataset (10 songs) | pytest + real DB |

### Fixtures (`tests/fixtures.py`)
```python
# 10 hand-picked songs spanning decades and genres
SAMPLE_SONGS = [
    # 1950s: Pyaasa era
    {"title": "Waqt Ne Kiya", "movie": "Kaagaz Ke Phool", "year": 1959,
     "lyricist": "Shailendra", "decade": 1950},

    # 1960s: Golden era
    {"title": "Lag Ja Gale", "movie": "Woh Kaun Thi", "year": 1964,
     "lyricist": "Raja Mehdi Ali Khan", "decade": 1960},

    # 1970s: RD Burman era
    {"title": "Tere Bina Zindagi Se", "movie": "Aandhi", "year": 1975,
     "lyricist": "Gulzar", "decade": 1970},

    # 1980s
    {"title": "Tujhse Naraz Nahin", "movie": "Masoom", "year": 1983,
     "lyricist": "Gulzar", "decade": 1980},

    # 1990s
    {"title": "Pehla Nasha", "movie": "Jo Jeeta Wohi Sikandar", "year": 1992,
     "lyricist": "Majrooh Sultanpuri", "decade": 1990},

    # 2000s
    {"title": "Kal Ho Naa Ho", "movie": "Kal Ho Naa Ho", "year": 2003,
     "lyricist": "Javed Akhtar", "decade": 2000},

    # 2010s
    {"title": "Tum Hi Ho", "movie": "Aashiqui 2", "year": 2013,
     "lyricist": "Mithoon", "decade": 2010},

    # Hinglish
    {"title": "Apna Time Aayega", "movie": "Gully Boy", "year": 2019,
     "lyricist": "Ankur Tewari", "language_code": "hi-en", "decade": 2010},

    # Classical-leaning
    {"title": "Mohe Rang Do Laal", "movie": "Bajirao Mastani", "year": 2015,
     "lyricist": "Prakash Ispa", "decade": 2010},

    # Playful/Dance
    {"title": "Chaiyya Chaiyya", "movie": "Dil Se", "year": 1998,
     "lyricist": "Gulzar", "decade": 1990},
]
```

### Running Tests
```bash
# Unit tests only (fast, no I/O)
pytest tests/test_normalizer.py tests/test_models.py -v

# Storage tests (in-memory SQLite)
pytest tests/test_db.py -v

# All tests
pytest -v --cov=lyricshastra --cov-report=term-missing

# Watch mode during development
pytest-watch tests/ -v
```

---

## 14. Folder Structure

```
lyricshastra/
│
├── lyricshastra/               # Main package
│   ├── __init__.py
│   ├── models.py               # Dataclasses: Song, Person, Movie, Tag
│   ├── normalizer.py           # Cleaning & validation
│   ├── db.py                   # SQLite CRUD + FTS5
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── genius.py           # Genius API client
│   │   ├── musicbrainz.py      # MusicBrainz client
│   │   ├── csv_loader.py       # Manual CSV entry
│   │   └── deduplicator.py     # Fuzzy dedup logic
│   │
│   ├── nlp/
│   │   ├── __init__.py
│   │   ├── devanagari.py       # Unicode normalization
│   │   ├── transliterator.py   # Devanagari ↔ Roman
│   │   └── tagger.py           # Auto mood/theme tagging
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── encoder.py          # LaBSE sentence encoder
│   │   └── search.py           # Cosine similarity search
│   │
│   └── api/
│       ├── __init__.py
│       ├── main.py             # FastAPI app entry point
│       └── routers/
│           ├── songs.py
│           ├── search.py
│           └── people.py
│
├── tests/
│   ├── fixtures.py             # Shared 10-song simulated dataset
│   ├── test_models.py
│   ├── test_normalizer.py      # Phase 1 — 20+ tests
│   ├── test_db.py              # Phase 2 — CRUD + FTS
│   ├── test_ingestion.py       # Phase 3 — mocked API
│   ├── test_nlp.py             # Phase 4 — NLP
│   ├── test_api.py             # Phase 5 — API endpoints
│   └── test_embeddings.py      # Phase 6 — similarity
│
├── data/
│   ├── seed/
│   │   └── seed_songs.csv      # Your manual curation
│   └── exports/
│       └── .gitkeep
│
├── migrations/
│   ├── 001_initial.sql
│   └── 002_fts5_index.sql
│
├── scripts/
│   ├── seed_db.py              # Load seed_songs.csv → DB
│   └── export_json.py          # Export full DB to JSON
│
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml
├── .env.example
└── README.md
```

---

## 15. Dependencies

### Core (`requirements.txt`)
```
fastapi>=0.104.0
uvicorn>=0.24.0
pydantic>=2.0.0
requests>=2.31.0
python-dotenv>=1.0.0
rapidfuzz>=3.0.0         # fuzzy deduplication
```

### NLP (`requirements.txt`)
```
indic-nlp-library>=0.91
aksharamukha>=2.0.0      # transliteration
langdetect>=1.0.9
sentence-transformers>=2.2.0  # LaBSE embeddings (Phase 6)
```

### Dev (`requirements-dev.txt`)
```
pytest>=7.4.0
pytest-cov>=4.0.0
pytest-watch>=4.2.0
httpx>=0.25.0            # FastAPI TestClient dependency
```

### Optional (Phase 6+)
```
numpy>=1.24.0
pgvector                 # if moving to PostgreSQL
psycopg2-binary
```

---

## 16. Milestone Summary

| Milestone | Deliverable | Estimated Effort |
|-----------|-------------|-----------------|
| M1 | Schema + Normalizer + 20 tests passing | 1–2 days |
| M2 | SQLite storage + FTS5 + CRUD tests | 1–2 days |
| M3 | CSV loader + 50 seed songs in DB | 1 day |
| M4 | Genius API enrichment (mocked + real) | 2–3 days |
| M5 | Devanagari NLP pipeline | 2 days |
| M6 | FastAPI with 8 endpoints live | 2 days |
| M7 | LaBSE embeddings + semantic search | 2–3 days |
| M8 | Streamlit or React explorer UI | 2–4 days |
| **Total** | **Full working knowledge base** | **~3 weeks** |

---

## Quick Start (After Phase 1 & 2)

```bash
# Setup
git clone https://github.com/yourname/lyricshastra
cd lyricshastra
pip install -r requirements-dev.txt

# Run all tests against simulated data (no DB needed)
pytest tests/test_normalizer.py -v

# Seed the database with your CSV
python scripts/seed_db.py data/seed/seed_songs.csv

# Start the API
uvicorn lyricshastra.api.main:app --reload

# Search
curl "http://localhost:8000/search?q=तुम"
curl "http://localhost:8000/lyricist/Gulzar"
```

---

*Built with love for the golden age of Hindi cinema and its poetry.*
*"Ye jo mohabbat hai, ye unka hai kaam..." — Shailendra*
