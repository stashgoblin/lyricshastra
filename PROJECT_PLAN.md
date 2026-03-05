# LyricShastra — The Art & Science of Hindi Lyrics

**Project:** `lyricshastra`
**Stack:** Python 3.12 · MongoDB · FastAPI · NetworkX · scikit-learn · sentence-transformers
**Conda Env:** `lyricshastra`
**Philosophy:** Analysis-first. Build the insight engine before the CRUD shell.

---

## Status

| Phase | Name | Status |
|-------|------|--------|
| **1** | Foundation & Seed Data | ✅ Complete — 50 songs in MongoDB, 101 tests passing |
| **2** | Linguistic Analysis Engine | ✅ Complete — structure, vocabulary, themes; 154 tests passing |
| **3** | Embeddings & Clustering | ⏳ Pending |
| **4** | Knowledge Graph | ⏳ Pending |
| **5** | API & Query Layer | ⏳ Pending |
| **6** | Insights & Visualization | ⏳ Pending |

### Phase 1 Deliverables (Complete)
- `lyricshastra/models.py` — Pydantic v2 models for Song, Person, SongAnalysis, Embedding
- `lyricshastra/normalizer.py` — 12 pure-Python normalization functions, 80+ unit tests
- `lyricshastra/db.py` — MongoDB CRUD: songs, people, analyses, embeddings + text search + indexes
- `lyricshastra/ingestion/csv_loader.py` — CSV → validate → MongoDB with fuzzy dedup
- `lyricshastra/ingestion/deduplicator.py` — rapidfuzz-based title+movie deduplication
- `data/seed/seed_songs.csv` — 50 curated songs 1951–2022, 10 major lyricists
- `scripts/seed_db.py` — CLI seed tool with --dry-run flag
- `tests/conftest.py`, `test_normalizer.py`, `test_db.py` — 101 tests, all passing
- Indexes: text index (multilingual, `language_override` fix applied), query indexes on decade/lyricist/etc.

---

## 1. What This Actually Is

A research-grade analytical platform for Hindi film lyrics. Not a lyrics database with search bolted on — a system that understands the **craft** of Hindi lyric writing: how structure works, how language layers interact, how themes evolve across decades, and what makes a Gulzar different from a Javed Akhtar at the linguistic level.

### Core Questions We Want to Answer

- **Structural:** What rhyme schemes dominate each era? How has mukhda/antara structure evolved? Are modern lyrics structurally simpler?
- **Linguistic:** How has the Urdu-Sanskrit-English vocabulary mix shifted over 70 years? Which lyricists use the richest vocabulary? What's the "readability grade" of lyrics across decades?
- **Thematic:** Can we build a taxonomy of Hindi lyric themes and track their prevalence? Do certain composers attract certain themes?
- **Relational:** What are the strongest lyricist-composer partnerships? Which lyricists influenced which? Can we detect "schools" of lyric writing?
- **Semantic:** Given a lyric, what other lyrics live in the same emotional/thematic space? Can we cluster the entire corpus into meaningful groups?

### Non-Goals
- Audio analysis, streaming, playback
- Real-time charts, social features
- Production-scale web app (this is a research tool)

---

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     DATA SOURCES                              │
│  Manual CSV (curated) · Genius API · MusicBrainz · Wikipedia  │
└───────────────────────┬──────────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────────┐
│                  INGESTION & NORMALIZATION                     │
│  Raw → validate → normalize Devanagari → deduplicate → store  │
└───────────────────────┬──────────────────────────────────────┘
                        │
                        ▼
┌──────────────────────────────────────────────────────────────┐
│                    MONGODB (localhost:27017)                   │
│  db: lyricshastra                                             │
│  collections: songs, people, movies, analyses, embeddings     │
│  indexes: text (multilingual), geospatial-style for vectors   │
└──────────┬──────────────────┬────────────────────────────────┘
           │                  │
           ▼                  ▼
┌─────────────────┐  ┌────────────────────────────────────────┐
│  ANALYSIS ENGINE │  │         KNOWLEDGE GRAPH                 │
│                  │  │  NetworkX in-memory graph built from    │
│ • Structure      │  │  MongoDB relationships                  │
│   (rhyme, meter) │  │                                         │
│ • Linguistic     │  │  Nodes: songs, people, themes, eras     │
│   (vocab layers) │  │  Edges: wrote, composed, similar_to,    │
│ • Thematic       │  │         influenced_by, shares_theme     │
│   (topic model)  │  │                                         │
│ • Embeddings     │  │  Algorithms: community detection,       │
│   (LaBSE/mE5)   │  │  centrality, shortest paths, PageRank   │
│ • Clustering     │  │                                         │
│   (DBSCAN/KMeans)│  └────────────────────────────────────────┘
└────────┬────────┘
         │
         ▼
┌──────────────────────────────────────────────────────────────┐
│                    QUERY & EXPLORATION                         │
│  FastAPI endpoints + Jupyter notebooks for deep exploration    │
└──────────────────────────────────────────────────────────────┘
```

---

## 3. MongoDB Document Model

### `songs` collection — one document per song

```json
{
  "_id": "aashiqui-2-tum-hi-ho",
  "title": {
    "romanized": "Tum Hi Ho",
    "devanagari": "तुम ही हो",
    "normalized": "tum hi ho"
  },
  "movie": {
    "title": "Aashiqui 2",
    "year": 2013,
    "decade": 2010
  },
  "credits": {
    "lyricists": ["mithoon"],
    "composers": ["mithoon"],
    "singers": ["arijit-singh"],
    "music_directors": ["mithoon"]
  },
  "lyrics": {
    "devanagari": "हम तेरे बिन अब रह नहीं सकते...",
    "romanized": "hum tere bin ab reh nahi sakte...",
    "translation_en": "We can't live without you now..."
  },
  "language": {
    "primary": "hi",
    "script_mix": { "devanagari": 0.95, "latin": 0.05 }
  },
  "tags": [
    { "name": "romantic", "category": "mood", "confidence": 0.95, "source": "manual" },
    { "name": "devotion", "category": "theme", "confidence": 0.8, "source": "model" }
  ],
  "source": {
    "url": null,
    "provider": "manual",
    "verified": true
  },
  "created_at": "2026-03-05T00:00:00Z",
  "updated_at": "2026-03-05T00:00:00Z"
}
```

### `analyses` collection — computed per song, regenerable

```json
{
  "_id": "aashiqui-2-tum-hi-ho",
  "song_id": "aashiqui-2-tum-hi-ho",
  "structure": {
    "total_lines": 24,
    "unique_lines": 18,
    "repetition_ratio": 0.25,
    "sections": [
      { "type": "mukhda", "lines": ["हम तेरे बिन अब रह नहीं सकते", "..."], "line_count": 4 },
      { "type": "antara", "lines": ["..."], "line_count": 6 },
      { "type": "antara", "lines": ["..."], "line_count": 6 }
    ],
    "rhyme_scheme": "AABB",
    "rhyme_pairs": [["sakte", "rakte"], ["tere", "mere"]],
    "avg_syllables_per_line": 9.2,
    "avg_words_per_line": 6.1
  },
  "vocabulary": {
    "total_tokens": 142,
    "unique_tokens": 78,
    "type_token_ratio": 0.55,
    "hapax_legomena": 34,
    "vocabulary_richness": 0.68,
    "language_layers": {
      "hindustani_common": 0.60,
      "urdu_persian": 0.25,
      "sanskrit_tatsam": 0.05,
      "english": 0.02,
      "other": 0.08
    },
    "top_words": [
      { "word": "तुम", "count": 12, "layer": "hindustani" },
      { "word": "बिन", "count": 4, "layer": "hindustani" }
    ]
  },
  "themes": {
    "primary": "love-devotion",
    "secondary": ["longing", "dependence"],
    "imagery": ["nature", "spiritual"],
    "sentiment": { "valence": 0.4, "arousal": 0.5, "dominance": 0.3 }
  },
  "analyzed_at": "2026-03-05T00:00:00Z",
  "analyzer_version": "1.0"
}
```

### `people` collection

```json
{
  "_id": "gulzar",
  "name": { "romanized": "Gulzar", "devanagari": "गुलज़ार", "birth_name": "Sampooran Singh Kalra" },
  "roles": ["lyricist", "director", "poet"],
  "active_period": { "from": 1963, "to": null },
  "birth_year": 1934,
  "song_count": 0,
  "notable_partnerships": []
}
```

### `embeddings` collection — vector store

```json
{
  "_id": "aashiqui-2-tum-hi-ho",
  "song_id": "aashiqui-2-tum-hi-ho",
  "model": "LaBSE",
  "vector": [0.023, -0.118, ...],
  "dimension": 768,
  "created_at": "2026-03-05T00:00:00Z"
}
```

### Indexes

```javascript
// Text search across lyrics and metadata
db.songs.createIndex({
  "title.romanized": "text",
  "title.devanagari": "text",
  "lyrics.devanagari": "text",
  "lyrics.romanized": "text",
  "lyrics.translation_en": "text"
}, { default_language: "none" })  // "none" to avoid English stemming on Hindi

// Query patterns
db.songs.createIndex({ "movie.year": 1 })
db.songs.createIndex({ "movie.decade": 1 })
db.songs.createIndex({ "credits.lyricists": 1 })
db.songs.createIndex({ "credits.composers": 1 })
db.songs.createIndex({ "credits.singers": 1 })
db.songs.createIndex({ "tags.name": 1 })
db.songs.createIndex({ "source.verified": 1 })

// Analyses
db.analyses.createIndex({ "song_id": 1 }, { unique: true })
db.analyses.createIndex({ "vocabulary.type_token_ratio": 1 })
db.analyses.createIndex({ "structure.rhyme_scheme": 1 })

// People
db.people.createIndex({ "roles": 1 })
```

---

## 4. Phase Roadmap

The phases are ordered by **insight value**, not by traditional app-building sequence.

| Phase | Name | What You Get | Depends On | Status |
|-------|------|-------------|------------|--------|
| **1** | Foundation & Seed Data | MongoDB with 50 curated songs | Nothing | ✅ Complete |
| **2** | Linguistic Analysis Engine | Structural + vocabulary analysis per song | Phase 1 | ✅ Complete |
| **3** | Embeddings & Clustering | Semantic grouping, similarity search | Phase 1 | ⏳ Pending |
| **4** | Knowledge Graph | Relationship graph, community detection | Phases 1-3 | ⏳ Pending |
| **5** | API & Query Layer | FastAPI endpoints exposing everything | Phases 1-4 | ⏳ Pending |
| **6** | Insights & Visualization | The payoff — generated insights about Hindi lyrics | All | ⏳ Pending |

---

## Phase 1 — Foundation & Seed Data

**Goal:** MongoDB running, document model implemented, 50-100 curated songs loaded.

### Deliverables

```
lyricshastra/
├── lyricshastra/
│   ├── __init__.py
│   ├── config.py              # MongoDB connection, env vars
│   ├── models.py              # Pydantic models for all documents
│   ├── normalizer.py          # Clean raw input → normalized documents
│   ├── db.py                  # MongoDB operations (pymongo)
│   └── ingestion/
│       ├── __init__.py
│       ├── csv_loader.py      # Load curated CSV → MongoDB
│       └── deduplicator.py    # Fuzzy match on title+movie
├── data/
│   └── seed/
│       └── seed_songs.csv     # 50-100 hand-curated songs
├── tests/
│   ├── conftest.py            # MongoDB test fixtures (test DB)
│   ├── test_models.py
│   ├── test_normalizer.py
│   └── test_db.py
└── pyproject.toml
```

### Models (Pydantic v2)

```python
class SongTitle(BaseModel):
    romanized: str
    devanagari: str | None = None
    normalized: str  # lowercase, stripped, for matching

class SongMovie(BaseModel):
    title: str
    year: int = Field(ge=1931, le=2030)  # 1931 = first Hindi talkie
    decade: int  # computed

class SongCredits(BaseModel):
    lyricists: list[str]        # person_id references
    composers: list[str]
    singers: list[str]
    music_directors: list[str] = []

class SongTag(BaseModel):
    name: str
    category: Literal["mood", "theme", "genre", "occasion"]
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    source: Literal["manual", "model"] = "manual"

class Song(BaseModel):
    id: str = Field(alias="_id")      # "movie-slug-title-slug"
    title: SongTitle
    movie: SongMovie
    credits: SongCredits
    lyrics: SongLyrics | None = None
    language: SongLanguage
    tags: list[SongTag] = []
    source: SongSource
    created_at: datetime
    updated_at: datetime
```

### Normalizer Functions

```python
def normalize_year(raw: Any) -> int
    # "2013", 2013, "२०१३" → 2013

def normalize_title(title: str) -> str
    # strip, NFC normalize, collapse whitespace

def generate_song_id(movie: str, title: str) -> str
    # "Aashiqui 2", "Tum Hi Ho" → "aashiqui-2-tum-hi-ho"

def normalize_devanagari(text: str) -> str
    # Unicode NFC, canonical matras, remove ZWJ/ZWNJ

def detect_language(text: str) -> dict
    # {"primary": "hi", "script_mix": {"devanagari": 0.9, "latin": 0.1}}

def normalize_singers(raw: Any) -> list[str]
    # "Arijit Singh, Shreya Ghoshal" → ["arijit-singh", "shreya-ghoshal"]
```

### CSV Seed Format

```csv
title_roman,title_dev,movie,year,lyricist,composer,singer,mood,theme,lyrics_dev,lyrics_roman,lyrics_en
Tum Hi Ho,तुम ही हो,Aashiqui 2,2013,Mithoon,Mithoon,Arijit Singh,romantic,love-devotion,...,...,...
Lag Ja Gale,लग जा गले,Woh Kaun Thi,1964,Raja Mehdi Ali Khan,Madan Mohan,Lata Mangeshkar,melancholic,love-transience,...,...,...
```

### Test Strategy
- Use a **separate test database** (`lyricshastra_test`) — drop on setup, don't touch dev data
- 10-song fixture set spanning decades 1950s-2010s
- Normalizer tests: 20+ unit tests (pure functions, no DB)
- DB tests: CRUD operations against test database

---

## Phase 2 — Linguistic Analysis Engine

**Goal:** For every song, compute deep structural and vocabulary analysis. This is the core differentiator.

### Deliverables

```
lyricshastra/
├── lyricshastra/
│   └── analysis/
│       ├── __init__.py
│       ├── structure.py       # Rhyme, meter, mukhda/antara detection
│       ├── vocabulary.py      # Token analysis, language layer classification
│       ├── themes.py          # Theme extraction via keyword + embedding
│       └── pipeline.py        # Run all analyses, store to MongoDB
├── data/
│   └── lexicons/
│       ├── urdu_persian.txt   # Known Urdu/Persian-origin words
│       ├── sanskrit_tatsam.txt # Known Sanskrit/tatsam words
│       └── english_loan.txt   # English loanwords common in lyrics
└── tests/
    └── test_analysis.py
```

### 2a. Structural Analysis (`structure.py`)

```python
def detect_sections(lyrics: str) -> list[Section]:
    """
    Identify mukhda (refrain) and antara (verse) sections.

    Strategy:
    - Split lyrics into line groups by blank lines
    - Repeated line groups → mukhda
    - Non-repeated groups → antaras
    - Handle partial repetitions (first line of mukhda repeated)
    """

def detect_rhyme_scheme(lines: list[str]) -> str:
    """
    Detect end-rhyme patterns.

    For Hindi: compare the last 2-3 syllables of each line.
    Use transliterated form for phonetic matching.
    Returns: "AABB", "ABAB", "ABCB", "FREE", etc.
    """

def count_syllables_hindi(word: str) -> int:
    """
    Count syllables in a Hindi/Devanagari word.
    Each vowel sound = 1 syllable.
    Handle matras (vowel signs) and inherent 'a' in consonants.
    """

def compute_structural_metrics(lyrics: str) -> StructureAnalysis:
    """
    Full structural analysis:
    - line count, unique lines, repetition ratio
    - section detection
    - rhyme scheme
    - syllable stats (mean, std per line)
    - word count stats
    """
```

### 2b. Vocabulary Analysis (`vocabulary.py`)

```python
def classify_word_layer(word: str) -> str:
    """
    Classify a Hindi word into its etymological layer:
    - "hindustani": common shared vocabulary
    - "urdu_persian": Urdu/Persian/Arabic origin (ishq, dard, junoon, arzoo)
    - "sanskrit_tatsam": Sanskrit-derived formal words (prem, hridaya, nayan)
    - "english": English loanwords (time, life, love, baby)
    - "other": unclassified

    Uses curated lexicon files + heuristics (script analysis, suffix patterns).
    """

def compute_vocabulary_metrics(tokens: list[str]) -> VocabularyAnalysis:
    """
    - type_token_ratio: unique/total (lexical diversity)
    - hapax_legomena: words appearing exactly once (vocabulary breadth)
    - vocabulary_richness: composite score
    - language_layer_distribution: % of tokens per etymological layer
    - top_words: frequency-ranked word list with layer labels
    """

def compute_readability_score(lyrics: str) -> float:
    """
    Hindi readability heuristic based on:
    - avg word length (aksharas)
    - avg sentence length
    - proportion of low-frequency words
    Returns 0.0 (very simple) to 1.0 (very complex/literary)
    """
```

### 2c. Theme Extraction (`themes.py`)

```python
THEME_TAXONOMY = {
    "love": {
        "love-union": ["milan", "saath", "pyaar", "mohabbat", "prem"],
        "love-separation": ["judai", "birha", "viraha", "door", "alvida"],
        "love-unrequited": ["bewafa", "tanha", "intezaar"],
        "love-devotion": ["pooja", "bhakti", "sanam", "ibadat"],
    },
    "philosophy": {
        "life": ["zindagi", "jeena", "jiwan"],
        "death": ["maut", "fanaa", "mit"],
        "time": ["waqt", "zamana", "kal", "lamha"],
        "fate": ["kismat", "muqaddar", "taqdeer", "nasib"],
    },
    "nature": {
        "rain": ["baarish", "sawan", "barsaat", "rimjhim"],
        "night": ["raat", "shaam", "chandni", "chaand"],
        "flowers": ["phool", "gulab", "kamal"],
        "seasons": ["basant", "patjhad", "bahar"],
    },
    "social": {
        "freedom": ["azaadi", "inquilab"],
        "justice": ["insaaf", "haq"],
        "celebration": ["jashn", "masti", "rang"],
    },
}

def extract_themes(lyrics_tokens: list[str], embeddings: np.ndarray | None = None) -> ThemeAnalysis:
    """
    Two-pass theme extraction:
    1. Keyword matching against THEME_TAXONOMY (fast, interpretable)
    2. Embedding similarity to theme centroids (captures nuance)

    Returns ranked themes with confidence scores.
    """
```

### Analysis Pipeline

```python
def analyze_song(song_id: str, db) -> AnalysisDocument:
    """
    Run full analysis pipeline on a song:
    1. Fetch lyrics from MongoDB
    2. Tokenize (Hindi-aware)
    3. Structural analysis
    4. Vocabulary analysis
    5. Theme extraction
    6. Store results in `analyses` collection
    """

def analyze_corpus(db, force_reanalyze: bool = False):
    """Batch-analyze all songs. Skip already-analyzed unless force=True."""
```

---

## Phase 3 — Embeddings & Clustering

**Goal:** Encode every song as a vector. Cluster the corpus. Enable "find similar songs."

### Deliverables

```
lyricshastra/
├── lyricshastra/
│   └── embeddings/
│       ├── __init__.py
│       ├── encoder.py         # LaBSE encoding
│       ├── similarity.py      # Cosine search, nearest neighbors
│       └── clustering.py      # DBSCAN, K-Means, topic modeling
└── tests/
    └── test_embeddings.py
```

### Encoding Strategy

```python
def encode_song(lyrics_text: str, model_name: str = "LaBSE") -> np.ndarray:
    """
    Encode lyrics into a dense vector.

    Model options:
    - LaBSE: Language-agnostic BERT, good Hindi support, 768-dim
    - multilingual-e5-large: Newer, potentially better, 1024-dim

    For songs with both Devanagari and Roman: encode Devanagari (richer signal).
    """

def encode_corpus(db, batch_size: int = 32):
    """Batch-encode all songs, store vectors in `embeddings` collection."""
```

### Similarity Search

```python
def find_similar(song_id: str, db, top_k: int = 10) -> list[SimilarityResult]:
    """
    Find top-k most similar songs by cosine similarity.
    Load all vectors from MongoDB, compute pairwise (for corpus < 10k, this is fine).
    """

def find_by_description(query: str, db, top_k: int = 10) -> list[SimilarityResult]:
    """
    Semantic search: encode a natural language query, find nearest songs.
    e.g., "songs about rain and longing" → relevant results
    """
```

### Clustering

```python
def cluster_corpus(db, method: str = "dbscan") -> ClusteringResult:
    """
    Cluster all songs by embedding similarity.

    Methods:
    - "dbscan": Density-based, finds natural clusters + outliers
    - "kmeans": Fixed k clusters, good for forced grouping
    - "hierarchical": Dendrogram, good for visualizing relationships

    Returns cluster assignments + cluster summaries (top themes, top lyricists per cluster).
    """

def reduce_dimensions(vectors: np.ndarray, method: str = "umap") -> np.ndarray:
    """
    Reduce to 2D/3D for visualization.
    UMAP preferred over t-SNE for preserving global structure.
    """

def label_clusters(cluster_assignments: dict, db) -> dict:
    """
    Auto-label each cluster based on:
    - Most common themes in cluster
    - Dominant decade
    - Dominant lyricists
    e.g., "Cluster 3: 1970s Gulzar melancholy"
    """
```

---

## Phase 4 — Knowledge Graph

**Goal:** Build a rich relationship graph. Enable graph queries and community detection.

### Deliverables

```
lyricshastra/
├── lyricshastra/
│   └── graph/
│       ├── __init__.py
│       ├── builder.py         # Construct NetworkX graph from MongoDB
│       ├── queries.py         # Graph traversal, path finding
│       └── communities.py     # Community detection, influence analysis
└── tests/
    └── test_graph.py
```

### Graph Schema

```
NODE TYPES:
  - Song       { id, title, year, decade }
  - Person     { id, name, roles }
  - Theme      { id, name, category }
  - Era        { id, decade }
  - Cluster    { id, label }

EDGE TYPES:
  - (Person) -[WROTE]-> (Song)             # lyricist
  - (Person) -[COMPOSED]-> (Song)          # composer
  - (Person) -[SANG]-> (Song)              # singer
  - (Song)   -[FROM_MOVIE]-> (Movie)
  - (Song)   -[HAS_THEME]-> (Theme)
  - (Song)   -[IN_ERA]-> (Era)
  - (Song)   -[IN_CLUSTER]-> (Cluster)
  - (Song)   -[SIMILAR_TO]-> (Song)        # weight = cosine similarity
  - (Person) -[COLLABORATED_WITH]-> (Person) # weight = # of songs together
  - (Person) -[ACTIVE_IN]-> (Era)
  - (Theme)  -[PREVALENT_IN]-> (Era)       # weight = song count
```

### Graph Construction

```python
def build_graph(db) -> nx.Graph:
    """
    Construct the full knowledge graph from MongoDB data.

    1. Add all songs, people, themes, eras as nodes
    2. Add credit edges (wrote, composed, sang)
    3. Add theme edges from analysis results
    4. Add similarity edges (top-5 similar per song, threshold > 0.7)
    5. Add collaboration edges (aggregate from shared songs)
    6. Compute and cache node metrics (degree, centrality)
    """

def save_graph(G: nx.Graph, path: str):
    """Serialize to GraphML or pickle for fast reload."""

def load_graph(path: str) -> nx.Graph:
    """Load cached graph."""
```

### Graph Queries

```python
def lyricist_profile(G: nx.Graph, person_id: str) -> dict:
    """
    Comprehensive lyricist profile:
    - Total songs, active years
    - Top themes (by frequency)
    - Top collaborators (composers, singers)
    - Vocabulary signature (from analyses)
    - Centrality scores (how connected in the graph)
    """

def find_path(G: nx.Graph, song_a: str, song_b: str) -> list:
    """
    Find the shortest path between two songs through the graph.
    'Lag Ja Gale' → (written_by) → 'Raja Mehdi Ali Khan' → (wrote) → ... → 'Tum Hi Ho'
    Reveals hidden connections.
    """

def era_snapshot(G: nx.Graph, decade: int) -> dict:
    """
    What defined this decade?
    - Top lyricists, composers, singers (by PageRank within era subgraph)
    - Dominant themes
    - Cluster distribution
    - Avg vocabulary complexity
    """
```

### Community Detection

```python
def detect_communities(G: nx.Graph) -> dict:
    """
    Find natural communities in the lyricist-composer collaboration graph.
    Uses Louvain method for modularity optimization.

    Expected to reveal "schools" or "camps" of Hindi film music:
    - Sahir + SD Burman + golden era directors
    - Gulzar + RD Burman + Asha Bhosle
    - Javed Akhtar + AR Rahman + 90s-2000s
    - Modern: Irshad Kamil + Pritam
    """

def influence_analysis(G: nx.Graph) -> dict:
    """
    Who influenced whom?
    Based on:
    - Temporal ordering (earlier lyricist → later lyricist)
    - Vocabulary similarity between lyricists' corpora
    - Theme overlap
    - Graph proximity
    """
```

---

## Phase 5 — API & Query Layer

**Goal:** FastAPI exposing all data, analysis, graph, and search capabilities.

### Endpoints

```
SONGS & SEARCH
  GET  /songs                        # paginated, filterable
  GET  /songs/{song_id}              # full song + analysis + embedding neighbors
  GET  /search?q=                    # MongoDB text search (Devanagari + Roman + English)
  GET  /search/semantic?q=           # embedding-based semantic search
  POST /songs                        # add new song

ANALYSIS
  GET  /songs/{song_id}/analysis     # full structural + vocabulary analysis
  GET  /analysis/compare?ids=a,b,c   # side-by-side comparison of songs
  GET  /analysis/stats               # corpus-wide statistics

PEOPLE
  GET  /people                       # list all with role filter
  GET  /people/{person_id}           # profile with graph-derived insights
  GET  /people/{person_id}/songs     # all songs by person
  GET  /people/{id}/collaborators    # graph-based collaborator network

EXPLORATION
  GET  /decades/{decade}             # era snapshot
  GET  /themes                       # theme taxonomy with song counts
  GET  /themes/{theme}               # songs for a theme
  GET  /clusters                     # all clusters with summaries
  GET  /clusters/{cluster_id}        # songs in cluster

GRAPH
  GET  /graph/path?from=&to=         # shortest path between entities
  GET  /graph/communities            # detected communities
  GET  /graph/stats                  # graph-level metrics

FILTERS (apply to /songs, /search)
  ?lyricist=gulzar
  ?composer=rd-burman
  ?decade=1970
  ?theme=love-separation
  ?mood=melancholic
  ?min_vocab_richness=0.6
  ?rhyme_scheme=AABB
  ?limit=20&offset=0
```

---

## Phase 6 — Insights & Visualization

**Goal:** Generate actual insights. This is the payoff.

### Key Analyses to Produce

**1. "The Urdu Recession"**
Plot the ratio of Urdu/Persian vocabulary in lyrics across decades. Hypothesis: sharp decline after 1970s, partial revival in 2000s with Irshad Kamil.

**2. "Lyricist Fingerprints"**
For each major lyricist, compute a signature vector:
- vocabulary richness score
- urdu/sanskrit/english layer ratios
- preferred rhyme schemes
- dominant themes
- average structural complexity
Cluster lyricists by signature → find "schools of writing."

**3. "The Simplification Curve"**
Track across decades:
- avg vocabulary richness (type-token ratio)
- avg line count per song
- avg unique words per song
- readability score
Hypothesis: lyrics got simpler over time, with a nuance revival in indie/art film space.

**4. "Chemistry Scores"**
For every lyricist-composer pair with 3+ songs, compute:
- number of collaborations
- average quality signal (if we can proxy via theme diversity, structural complexity)
- theme range of their collaborations
Rank the greatest partnerships.

**5. "Theme River"**
Stacked area chart of theme prevalence over decades.
- Love always dominant, but subtypes shift (separation → union → devotion)
- Nature imagery peaks in 1960s-70s
- Social themes spike around independence era, then again in modern indie

**6. "The Semantic Map"**
UMAP projection of all song embeddings, colored by:
- decade → shows temporal drift
- lyricist → shows personal clusters
- theme → shows thematic neighborhoods
- cluster → shows natural groupings

---

## 5. Seed Dataset Design

The initial 50-100 songs should be carefully curated to cover:

### By Decade (roughly equal representation)
- **1950s** (8-10): Pyaasa, Kaagaz Ke Phool, Shree 420 era
- **1960s** (8-10): Golden age — Madan Mohan, SD Burman, Shankar Jaikishan
- **1970s** (8-10): RD Burman revolution, Gulzar's emergence
- **1980s** (8-10): Transition era
- **1990s** (8-10): AR Rahman entry, Javed Akhtar's peak
- **2000s** (8-10): New wave composers
- **2010s** (8-10): Modern lyricists, Irshad Kamil, Amitabh Bhattacharya
- **2020s** (4-6): Contemporary

### By Lyricist (ensure major voices represented)
Must include: Sahir Ludhianvi, Shailendra, Majrooh Sultanpuri, Gulzar, Javed Akhtar, Anand Bakshi, Sameer, Irshad Kamil, Amitabh Bhattacharya, Prasoon Joshi

### By Theme/Mood (ensure diversity)
- Romantic (multiple subtypes)
- Melancholic/separation
- Philosophical
- Nature-imagery heavy
- Social commentary
- Playful/dance
- Devotional
- Patriotic

---

## 6. Folder Structure

```
lyricshastra/
│
├── lyricshastra/                    # Main package
│   ├── __init__.py
│   ├── config.py                    # MongoDB URI, settings
│   ├── models.py                    # Pydantic models
│   ├── normalizer.py                # Input cleaning
│   ├── db.py                        # MongoDB operations
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── csv_loader.py
│   │   └── deduplicator.py
│   │
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── structure.py             # Rhyme, meter, sections
│   │   ├── vocabulary.py            # Token analysis, language layers
│   │   ├── themes.py                # Theme taxonomy + extraction
│   │   └── pipeline.py              # Orchestrate full analysis
│   │
│   ├── embeddings/
│   │   ├── __init__.py
│   │   ├── encoder.py               # LaBSE / mE5 encoding
│   │   ├── similarity.py            # Cosine search
│   │   └── clustering.py            # DBSCAN, K-Means, UMAP
│   │
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── builder.py               # NetworkX graph from MongoDB
│   │   ├── queries.py               # Path finding, profiles
│   │   └── communities.py           # Louvain, influence analysis
│   │
│   └── api/
│       ├── __init__.py
│       ├── main.py                  # FastAPI app
│       └── routers/
│           ├── songs.py
│           ├── search.py
│           ├── analysis.py
│           ├── people.py
│           ├── graph.py
│           └── explore.py
│
├── notebooks/                       # Jupyter exploration
│   ├── 01_data_exploration.ipynb
│   ├── 02_structural_analysis.ipynb
│   ├── 03_vocabulary_layers.ipynb
│   ├── 04_embeddings_viz.ipynb
│   └── 05_knowledge_graph.ipynb
│
├── data/
│   ├── seed/
│   │   └── seed_songs.csv
│   └── lexicons/
│       ├── urdu_persian.txt
│       ├── sanskrit_tatsam.txt
│       └── english_loan.txt
│
├── tests/
│   ├── conftest.py                  # MongoDB test fixtures
│   ├── test_models.py
│   ├── test_normalizer.py
│   ├── test_db.py
│   ├── test_analysis.py
│   ├── test_embeddings.py
│   ├── test_graph.py
│   └── test_api.py
│
├── scripts/
│   ├── seed_db.py                   # Load CSV → MongoDB
│   ├── run_analysis.py              # Batch-analyze all songs
│   ├── build_embeddings.py          # Batch-encode all songs
│   └── build_graph.py               # Construct knowledge graph
│
├── environment.yml                  # Conda environment spec
├── pyproject.toml
├── .env.example
└── CLAUDE.md                        # Dev instructions for Claude Code
```

---

## 7. Dependencies

### Core
```
pymongo>=4.6           # MongoDB driver
motor>=3.3             # Async MongoDB (for FastAPI)
fastapi>=0.109
uvicorn>=0.27
pydantic>=2.5
python-dotenv>=1.0
httpx>=0.26            # Async HTTP + test client
```

### NLP & Analysis
```
indic-nlp-library>=0.91    # Hindi tokenization, normalization
aksharamukha>=2.0          # Devanagari ↔ Roman transliteration
langdetect>=1.0.9          # Language detection
rapidfuzz>=3.5             # Fuzzy string matching (dedup)
```

### ML & Embeddings
```
sentence-transformers>=2.3  # LaBSE, multilingual-e5
scikit-learn>=1.4           # Clustering, dimensionality reduction
umap-learn>=0.5             # UMAP for visualization
numpy>=1.26
```

### Graph
```
networkx>=3.2               # Knowledge graph
python-louvain>=0.16        # Community detection (Louvain method)
```

### Visualization
```
matplotlib>=3.8
plotly>=5.18                # Interactive plots
```

### Dev & Test
```
pytest>=7.4
pytest-cov>=4.1
pytest-asyncio>=0.23
jupyter>=1.0
ipykernel>=6.28
```

---

## 8. What to Build First (Immediate Next Steps)

1. **Initialize the project** — `pyproject.toml`, folder structure, conda env
2. **Write `models.py`** — Pydantic models for Song, Analysis, Person, Embedding
3. **Write `normalizer.py`** — with 20+ tests against simulated data
4. **Write `db.py`** — MongoDB CRUD with pymongo, test against `lyricshastra_test` DB
5. **Curate `seed_songs.csv`** — 50 songs minimum, with lyrics where possible
6. **Write `csv_loader.py`** — parse CSV, normalize, insert into MongoDB
7. **Run seed** — get 50 songs into MongoDB, verify with queries

Then the real fun begins: Phase 2 analysis engine.
