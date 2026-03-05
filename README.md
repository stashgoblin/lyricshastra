# LyricShastra

> *"Shastra" — Sanskrit for systematic knowledge*

A research-grade platform for understanding the **craft and art of Hindi film lyrics** — not just a database, but an analytical engine that asks: What makes Gulzar, Gulzar? How has the Urdu-Sanskrit-English vocabulary mix shifted over 70 years? What rhyme schemes define each era?

## What This Is

LyricShastra builds a knowledge graph and semantic analysis platform over Hindi film lyrics spanning 1951–present. It's designed for researchers, linguists, and music enthusiasts who want to understand lyric writing at a structural, linguistic, and thematic level.

### Core Analytical Questions
- **Structural:** What rhyme schemes dominate each era? How has mukhda/antara structure evolved?
- **Linguistic:** How has the Urdu/Persian–Sanskrit–English vocabulary mix shifted over 70 years?
- **Thematic:** What themes dominate each decade? Do certain composers attract certain themes?
- **Relational:** What are the strongest lyricist-composer partnerships? Which lyricists influenced which?
- **Semantic:** Can we cluster the entire corpus into meaningful stylistic groups?

## Stack

| Layer | Technology |
|-------|-----------|
| Storage | MongoDB (localhost:27017) |
| Models | Pydantic v2 |
| NLP | indic-nlp-library, aksharamukha |
| Embeddings | LaBSE (sentence-transformers) |
| Graph | NetworkX + Louvain |
| Clustering | scikit-learn + UMAP |
| API | FastAPI |
| Language | Python 3.12 |

## Project Status

| Phase | Status | Description |
|-------|--------|-------------|
| 1 — Foundation | ✅ Complete | MongoDB schema, 50 seed songs, 154 tests |
| 2 — Linguistic Analysis | ✅ Complete | Rhyme detection, vocabulary layers, theme extraction |
| 3 — Embeddings & Clustering | ⏳ Pending | LaBSE encoding, DBSCAN/K-Means |
| 4 — Knowledge Graph | ⏳ Pending | NetworkX graph, Louvain communities |
| 5 — API | ⏳ Pending | FastAPI endpoints |
| 6 — Insights | ⏳ Pending | Visualizations, the payoff |

## Quick Start

```bash
# 1. Activate environment
conda activate lyricshastra

# 2. Copy and configure env
cp .env.example .env
# Edit .env: set MONGODB_URI etc.

# 3. Seed the database
python scripts/seed_db.py

# 4. Run analysis pipeline
python scripts/run_analysis.py

# 5. Run all tests
python -m pytest tests/ -v
```

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — System design, MongoDB schema, data flow
- [`docs/DECISIONS.md`](docs/DECISIONS.md) — Architecture decision records (why MongoDB, why these phases, etc.)
- [`docs/GOTCHAS.md`](docs/GOTCHAS.md) — Hard-won lessons and known pitfalls
- [`docs/SKILLS.md`](docs/SKILLS.md) — Reusable patterns and code snippets
- [`docs/HINDI_NLP_REFERENCE.md`](docs/HINDI_NLP_REFERENCE.md) — Devanagari, syllables, lexical layers reference
- [`PROJECT_PLAN.md`](PROJECT_PLAN.md) — Full project plan with phase details

## Seed Dataset

50 hand-curated Hindi film songs spanning 1951–2022:
- **Decades:** 1950s through 2020s, roughly equal representation
- **Lyricists:** Sahir Ludhianvi, Shailendra, Gulzar, Javed Akhtar, Majrooh Sultanpuri, Irshad Kamil, Amitabh Bhattacharya, and more
- **Themes:** romantic, philosophical, social commentary, celebratory, melancholic, patriotic

## Key Analytical Features (Phase 2)

### Structural Analysis
- Mukhda (refrain) vs antara (verse) detection
- Rhyme scheme detection (AABB, ABAB, FREE, etc.) via transliteration-based phonetic comparison
- Syllable counting for Devanagari using Unicode consonant/matra rules
- Repetition ratio and line statistics

### Vocabulary Analysis
- Type-token ratio (lexical diversity)
- Hapax legomena (vocabulary breadth)
- Language layer classification:
  - **Urdu/Persian:** ishq, mohabbat, junoon, arzoo...
  - **Sanskrit/Tatsam:** prem, nayan, hridaya, virah...
  - **English:** love, baby, time, crazy...
  - **Hindustani:** common shared vocabulary
- Composite vocabulary richness score

### Theme Extraction
- 20-theme taxonomy covering love (5 subtypes), philosophy, nature, social themes
- Keyword-based matching with confidence scoring
- Imagery detection (rain, moonlight, flowers, seasons)

---

*"Ye jo mohabbat hai, ye unka hai kaam..." — Shailendra*
