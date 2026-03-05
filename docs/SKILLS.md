# LyricShastra — Skills & Patterns Reference

## Python Patterns

### Pydantic v2 MongoDB Document Pattern
The canonical pattern for any MongoDB-backed model:

```python
class MyDoc(BaseModel):
    model_config = {"populate_by_name": True}

    id: str = Field(alias="_id")
    # ... other fields

    def to_mongo(self) -> dict:
        return self.model_dump(by_alias=True)

    @classmethod
    def from_mongo(cls, doc: dict) -> "MyDoc":
        return cls.model_validate(doc)
```

Usage:
```python
# Insert
db.collection.insert_one(doc.to_mongo())

# Fetch
raw = db.collection.find_one({"_id": some_id})
doc = MyDoc.from_mongo(raw) if raw else None
```

---

### Pure Function + Test Pattern (Normalizer)
Keep all validation/transformation logic as pure functions. Test them without a DB.

```python
# normalizer.py
def normalize_year(raw: Any) -> int:
    """No DB, no I/O, no side effects."""
    ...

# test_normalizer.py
def test_normalize_year_devanagari():
    assert normalize_year("२०१३") == 2013
```

---

### MongoDB Upsert Pattern (Idempotent Writes)
Use `replace_one(..., upsert=True)` for all writes. Makes the loader re-runnable safely.

```python
def upsert_song(db, song: Song) -> str:
    doc = song.to_mongo()
    db.songs.replace_one({"_id": doc["_id"]}, doc, upsert=True)
    return doc["_id"]
```

---

### CSV Loader Pattern
Standard pattern for loading any tabular data into MongoDB:

```python
def load_csv(path, db, *, dry_run=False) -> dict:
    results = {"inserted": [], "skipped_duplicate": [], "errors": []}
    for i, raw in enumerate(iter_csv(path), start=1):
        try:
            normalized = normalize_X(raw)
        except ValueError as e:
            results["errors"].append({"row": i, "error": str(e)})
            continue
        # dedup check ...
        obj = MyModel.model_validate(normalized)
        if not dry_run:
            upsert_X(db, obj)
        results["inserted"].append(obj.id)
    return results
```

---

### Slugify Pattern
For deterministic, URL-safe IDs from human text:

```python
def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    return text.strip("-")
```

---

### MongoDB Text Search Setup
For multilingual (Hindi + English) full-text search:

```python
# Create index
db.songs.create_index(
    [
        ("title.romanized", pymongo.TEXT),
        ("title.devanagari", pymongo.TEXT),
        ("lyrics.devanagari", pymongo.TEXT),
    ],
    name="songs_text",
    default_language="none",               # disable stemming
    language_override="_no_language_override",  # avoid field collision
)

# Query
results = db.songs.find(
    {"$text": {"$search": query}},
    {"score": {"$meta": "textScore"}},
).sort([("score", {"$meta": "textScore"})])
```

---

### MongoDB Aggregation for Analytics
Pattern for computing corpus-level statistics:

```python
# Example: count songs per decade
pipeline = [
    {"$group": {"_id": "$movie.decade", "count": {"$sum": 1}}},
    {"$sort": {"_id": 1}},
]
results = list(db.songs.aggregate(pipeline))

# Example: lyricist ranking by song count
pipeline = [
    {"$unwind": "$credits.lyricists"},
    {"$group": {"_id": "$credits.lyricists", "count": {"$sum": 1}}},
    {"$sort": {"count": -1}},
    {"$limit": 10},
]
```

---

### pytest Session + Function Fixture Layering
Efficient pattern: session-scoped DB connection, function-scoped cleanup.

```python
@pytest.fixture(scope="session")
def mongo_client():
    client = pymongo.MongoClient(MONGODB_URI)
    yield client
    client.close()

@pytest.fixture(scope="session")
def test_db(mongo_client):
    db = mongo_client[MONGODB_TEST_DB]
    db.client.drop_database(MONGODB_TEST_DB)
    create_indexes(db)
    yield db
    db.client.drop_database(MONGODB_TEST_DB)

@pytest.fixture
def empty_db(test_db):
    """Function-scoped: truncate, not recreate."""
    test_db.songs.delete_many({})
    yield test_db
```

---

## Hindi NLP Patterns

### Script Mix Detection
```python
import re
_DEV = re.compile(r"[\u0900-\u097F]")
_LAT = re.compile(r"[a-zA-Z]")

def script_mix(text: str) -> dict:
    d = len(_DEV.findall(text))
    l = len(_LAT.findall(text))
    total = d + l or 1
    return {"devanagari": d/total, "latin": l/total}
```

### Devanagari Digit Normalization
```python
DEV_DIGITS = {"०":"0","१":"1","२":"2","३":"3","४":"4",
              "५":"5","६":"6","७":"7","८":"8","९":"9"}

def dev_to_western(s: str) -> str:
    for dev, w in DEV_DIGITS.items():
        s = s.replace(dev, w)
    return s
```

### Rhyme Detection (Transliteration-based)
```python
from aksharamukha import transliterate

def get_rhyme_ending(line: str, syllables: int = 2) -> str:
    """Get the last N syllables of a line for rhyme comparison."""
    roman = transliterate.process("Devanagari", "IAST", line.strip())
    # Take last word(s) and compare endings
    last_word = roman.strip().split()[-1] if roman.strip().split() else ""
    return last_word[-4:] if len(last_word) >= 4 else last_word
```

---

## Project-Specific Conventions

### Running Python in the lyricshastra env
```bash
# Direct
"C:\Users\Chetan Mathur\anaconda3\envs\lyricshastra\python.exe" script.py

# As module
"C:\Users\Chetan Mathur\anaconda3\envs\lyricshastra\python.exe" -m pytest tests/ -v
```

### Scripts (run from project root)
```bash
python scripts/seed_db.py              # Load CSV → MongoDB
python scripts/seed_db.py --dry-run    # Validate without writing
python scripts/run_analysis.py         # Batch analyze all songs
python scripts/build_embeddings.py     # Generate LaBSE embeddings
python scripts/build_graph.py          # Build knowledge graph
```

### MongoDB Quick Access
```python
from lyricshastra.db import get_client, get_db
client = get_client()
db = get_db(client)
# ... work ...
client.close()
```

### Checking Analysis Coverage
```python
total = db.songs.count_documents({})
analyzed = db.analyses.count_documents({})
print(f"{analyzed}/{total} songs analyzed ({analyzed/total:.0%})")
```
