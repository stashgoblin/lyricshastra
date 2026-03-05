# LyricShastra — Architecture Reference

## System Overview

```
┌──────────────────────────────────────────────────────────────┐
│                     DATA SOURCES                              │
│  Manual CSV (curated) · Genius API · MusicBrainz · Wikipedia  │
└───────────────────────┬──────────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────────┐
│                  INGESTION & NORMALIZATION                     │
│  csv_loader.py → normalizer.py → deduplicator.py → db.py     │
└───────────────────────┬──────────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────────┐
│                    MONGODB (localhost:27017)                   │
│  db: lyricshastra    test db: lyricshastra_test               │
│  collections: songs, people, analyses, embeddings             │
└──────────┬──────────────────┬────────────────────────────────┘
           │                  │
           ▼                  ▼
┌─────────────────┐  ┌────────────────────────────────────────┐
│ ANALYSIS ENGINE  │  │         KNOWLEDGE GRAPH                 │
│ analysis/        │  │  NetworkX graph from MongoDB data       │
│ · structure.py   │  │  Louvain community detection            │
│ · vocabulary.py  │  │  graph/builder.py, queries.py           │
│ · themes.py      │  └────────────────────────────────────────┘
│ · pipeline.py    │
└────────┬────────┘       ┌──────────────────────────────────┐
         │                │     EMBEDDINGS & CLUSTERING        │
         ▼                │  embeddings/encoder.py (LaBSE)     │
┌─────────────────┐       │  embeddings/clustering.py (DBSCAN) │
│    FastAPI       │       │  umap-learn for 2D projection      │
│  api/main.py     │       └──────────────────────────────────┘
│  api/routers/    │
└─────────────────┘
```

## MongoDB Collections

### `songs`
Primary document store. One document per unique song.

**Key fields:**
- `_id`: slug string, e.g. `"aashiqui-2-tum-hi-ho"`
- `title.romanized` / `title.devanagari` / `title.normalized`
- `movie.title` / `movie.year` / `movie.decade`
- `credits.lyricists[]` / `composers[]` / `singers[]` — person_id slugs
- `lyrics.devanagari` / `lyrics.romanized` / `lyrics.translation_en`
- `language.primary` — "hi" | "hi-en" | "en"
- `language.script_mix` — `{"devanagari": 0.9, "latin": 0.1}`
- `tags[]` — `{name, category, confidence, source}`
- `source.verified` — boolean (manual review)

**Indexes:**
- Text index on title + lyrics fields (`language_override="_no_language_override"` — critical)
- Single-field indexes on decade, lyricists, composers, singers, tags.name, verified

### `analyses`
Computed analysis results. Keyed by `_id = song_id`. Regenerable.

**Key fields:**
- `structure` — lines, sections (mukhda/antara), rhyme scheme, syllable stats
- `vocabulary` — TTR, hapax, language_layers (urdu/sanskrit/english ratios), top words
- `themes` — primary/secondary themes, imagery, keyword matches

### `embeddings`
LaBSE/mE5 vectors. Keyed by `_id = song_id`. Regenerable.

**Key fields:**
- `model` — model name string
- `vector[]` — float array (768-dim for LaBSE)
- `dimension` — int

### `people`
Artist/contributor profiles.

**Key fields:**
- `_id`: slugified name, e.g. `"gulzar"`, `"javed-akhtar"`
- `name.romanized` / `name.devanagari`
- `roles[]` — lyricist | composer | singer | music_director | director

## ID Conventions

| Entity | ID Format | Example |
|--------|-----------|---------|
| Song | `{movie-slug}-{title-slug}` | `aashiqui-2-tum-hi-ho` |
| Person | `{name-slug}` | `gulzar`, `ar-rahman`, `javed-akhtar` |
| Analysis | Same as song_id | `aashiqui-2-tum-hi-ho` |
| Embedding | Same as song_id | `aashiqui-2-tum-hi-ho` |

## Data Flow

```
CSV Row
  → normalizer.normalize_song_dict(raw) → clean dict
  → Song.model_validate(dict)           → Pydantic model
  → db.upsert_song(db, song)            → MongoDB

Song in MongoDB
  → analysis/pipeline.analyze_song()    → SongAnalysis
  → db.upsert_analysis()                → analyses collection

Song in MongoDB
  → embeddings/encoder.encode_song()    → Embedding
  → db.upsert_embedding()               → embeddings collection

analyses + embeddings + songs
  → graph/builder.build_graph()         → NetworkX graph (in-memory)
```

## Environment

- Python: 3.12 (conda env `lyricshastra`)
- MongoDB: 4.x+ running on localhost:27017
- Key packages: pymongo 4.x, pydantic 2.x, sentence-transformers 5.x, networkx 3.x

## Module Map

```
lyricshastra/
├── config.py           — env vars, MongoDB URIs
├── models.py           — Pydantic v2 document models
├── normalizer.py       — pure Python input cleaning
├── db.py               — pymongo CRUD operations
├── ingestion/
│   ├── csv_loader.py   — CSV → Song → MongoDB
│   └── deduplicator.py — fuzzy title+movie dedup (rapidfuzz)
├── analysis/
│   ├── structure.py    — rhyme, meter, mukhda/antara detection
│   ├── vocabulary.py   — token analysis, language layer classification
│   ├── themes.py       — keyword taxonomy + embedding-based theme extraction
│   └── pipeline.py     — orchestrates full analysis, writes to analyses collection
├── embeddings/
│   ├── encoder.py      — LaBSE sentence encoding
│   ├── similarity.py   — cosine nearest-neighbor search
│   └── clustering.py   — DBSCAN/K-Means + UMAP projection
├── graph/
│   ├── builder.py      — NetworkX graph from MongoDB
│   ├── queries.py      — path finding, lyricist profiles, era snapshots
│   └── communities.py  — Louvain community detection, influence analysis
└── api/
    ├── main.py         — FastAPI app
    └── routers/        — songs, search, analysis, people, graph, explore
```
