# LyricShastra — Architecture Decision Records

## ADR-001: MongoDB over SQLite/PostgreSQL
**Decision:** Use MongoDB (localhost:27017) as the primary datastore.

**Rejected:** SQLite (dev) → PostgreSQL (prod) migration path from original plan.

**Rationale:**
- Lyrics data is document-shaped: variable nested fields (credits, lyrics, tags, analysis results)
- Different songs have very different metadata completeness — schema flexibility is real
- No joins needed: songs are the primary entity, everything else is embedded or referenced by ID
- MongoDB's text index handles multilingual search (Devanagari + Roman + English) without FTS5 setup
- Aggregation pipeline is powerful for analytics queries we'll need in Phase 6
- Eliminates the dev→prod migration problem entirely

**Trade-offs accepted:**
- Less familiar to SQL-trained devs
- No ACID transactions across documents (not needed for this use case)
- Slightly more complex to set up indexes correctly (see GOTCHAS.md #1)

---

## ADR-002: Separate `analyses` and `embeddings` Collections
**Decision:** Store computed analysis results and embeddings in separate collections, not embedded in the song document.

**Rationale:**
- Analysis and embeddings are **regenerable** — they can be recomputed from the lyrics
- Separating them means the core song document stays small and fast to query
- Can independently re-run analysis with new algorithm versions without touching song data
- Makes it trivial to check "has this song been analyzed?" (`get_analysis(db, song_id) is None`)
- Embeddings are large (768 floats × 4 bytes = ~3KB per song) — keeping them separate avoids bloating every song query

---

## ADR-003: Song IDs as Slugified Strings
**Decision:** Use `"{movie-slug}-{title-slug}"` as the MongoDB `_id`.

**Rejected:** UUID or auto-increment integer IDs.

**Rationale:**
- Human-readable: `aashiqui-2-tum-hi-ho` is self-documenting in logs and URLs
- Deterministic: same song always gets the same ID regardless of insertion order
- Enables deduplication without querying: if you know the ID exists, it's a dup
- Works well as URL path param in FastAPI endpoints: `/songs/aashiqui-2-tum-hi-ho`

**Trade-offs accepted:**
- Songs with identical (movie, title) combinations will collide — handled by deduplicator
- Non-ASCII titles (Devanagari-only titles) must always have a romanized version

---

## ADR-004: Pydantic v2 for All Document Models
**Decision:** Use Pydantic v2 (`pydantic>=2.5`) for all MongoDB document models.

**Rationale:**
- Type safety and validation at ingestion time catches bad data before it reaches the DB
- `model_validate()` / `model_dump()` provide clean serialization to/from MongoDB dicts
- Better performance than v1 (Rust core)
- `Field(alias="_id")` pattern handles MongoDB's `_id` convention cleanly

**Pattern for MongoDB ↔ Pydantic:**
```python
class Song(BaseModel):
    model_config = {"populate_by_name": True}
    id: str = Field(alias="_id")

    def to_mongo(self) -> dict:
        return self.model_dump(by_alias=True)

    @classmethod
    def from_mongo(cls, doc: dict) -> "Song":
        return cls.model_validate(doc)
```

---

## ADR-005: Analysis-First Phase Ordering
**Decision:** Build the linguistic analysis engine (Phase 2) before the API (Phase 5) or UI (Phase 6).

**Rejected:** Original plan's order: schema → storage → ingestion → NLP → API → enrichment → frontend.

**Rationale:**
- This is a **research platform**, not a CRUD app. The value is in the insights.
- Building analysis early creates the interesting data that motivates everything else.
- The API and visualization are just delivery mechanisms — they're only valuable if there's something to deliver.
- Jupyter notebooks serve as the exploration UI during research phases — no React/Streamlit needed early.

---

## ADR-006: LaBSE as Default Embedding Model
**Decision:** Use `sentence-transformers/LaBSE` (Language-agnostic BERT Sentence Embeddings) for encoding lyrics.

**Alternatives considered:**
- `multilingual-e5-large` — newer, potentially better, but 1024-dim (more expensive to store/compute)
- `paraphrase-multilingual-mpnet-base-v2` — good multilingual support, 768-dim
- `ai4bharat/indic-bert` — Hindi-specific, but less semantic richness for our use case

**Rationale:**
- LaBSE explicitly trained to align sentence embeddings across 109 languages including Hindi
- 768-dim vectors are manageable without vector DB (for corpus < 10k songs, in-memory numpy is fine)
- Available in `sentence-transformers` which is already installed
- Well-documented similarity scores (cosine)

---

## ADR-007: NetworkX for Knowledge Graph (in-memory)
**Decision:** Build the knowledge graph in-memory using NetworkX, sourced from MongoDB.

**Rejected:** Graph databases like Neo4j or Amazon Neptune.

**Rationale:**
- Corpus size is manageable (< 10k songs, < 1k people, < 50 themes)
- NetworkX has all the algorithms we need: Louvain, PageRank, shortest paths, centrality
- No additional infrastructure to install/maintain
- Graph is rebuilt from MongoDB on demand (minutes, not hours)
- Can serialize to GraphML or pickle for fast reload between sessions

**Trade-off:** Not suitable for real-time graph traversal at scale — acceptable for this research tool.

---

## ADR-008: Pure Python Normalizer (No DB in Unit Tests)
**Decision:** All normalizer functions are pure Python with no side effects. Tests for them need no DB.

**Rationale:**
- Normalizer is the most critical validation layer — must be fast and thoroughly tested
- Pure functions are trivially parallelizable and mockable
- 80+ unit tests run in < 0.3 seconds because there's no DB overhead
- Separation of concerns: normalization logic is independent of storage logic
