# LyricShastra — Developer Instructions

## Environment
- Conda env: `lyricshastra` (Python 3.12)
- Activate: `conda activate lyricshastra`
- Python path: `C:\Users\Chetan Mathur\anaconda3\envs\lyricshastra\python.exe`
- MongoDB: localhost:27017 (always running)

## Running Tests
```bash
# All tests
pytest -v --cov=lyricshastra

# Single file
pytest tests/test_normalizer.py -v

# Exclude slow embedding tests
pytest -v -m "not slow"
```

## MongoDB
- Dev DB: `lyricshastra`
- Test DB: `lyricshastra_test` (dropped and recreated by conftest.py)
- Never use the dev DB in tests.

## Key Design Decisions
- All normalizer functions are pure Python (no DB, no I/O) — test them with simulated data
- Analysis results go in `analyses` collection, keyed by `song_id` — they are regenerable
- Embeddings go in `embeddings` collection — also regenerable
- `_id` for songs: slugified "movie-title" e.g. "aashiqui-2-tum-hi-ho"
- `_id` for people: slugified name e.g. "gulzar", "javed-akhtar"

## Scripts
```bash
# Load seed CSV into MongoDB
python scripts/seed_db.py

# Run analysis pipeline on all songs
python scripts/run_analysis.py

# Build embeddings
python scripts/build_embeddings.py

# Build knowledge graph
python scripts/build_graph.py

# Start API
uvicorn lyricshastra.api.main:app --reload
```
