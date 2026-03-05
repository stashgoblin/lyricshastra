# LyricShastra — Gotchas & Hard-Won Lessons

## MongoDB

### 1. The `language` Field Collision with Text Index
**Problem:** MongoDB text indexes have a special field called `language` used for language-specific stemming. If your document has a field named `language` (with a non-string value like an object), MongoDB throws:
```
WriteError: found language override field in document with non-string type
```
**Fix:** When creating the text index, set `language_override` to a field name that doesn't exist in your documents:
```python
db.songs.create_index(
    [...],
    default_language="none",
    language_override="_no_language_override",  # <-- this
)
```
**File:** `lyricshastra/db.py → create_indexes()`

### 2. Text Index with `default_language="none"`
For multilingual content (Hindi Devanagari + Roman), set `default_language="none"` to disable language-specific stemming. Otherwise MongoDB will apply English stemming to Hindi tokens, breaking search.

### 3. Drop Test DB Before Changing Index Structure
If you change index options (like adding `language_override`), the old index persists. You must drop the collection/DB first:
```python
client.drop_database('lyricshastra_test')
```
Or drop the specific index:
```python
db.songs.drop_index("songs_text")
```

### 4. `pymongo` vs `motor` — Sync vs Async
- `pymongo` — synchronous. Use for scripts, tests, CLI tools.
- `motor` — async wrapper over pymongo. Use in FastAPI route handlers.
- Both share the same document model and query syntax.
- In tests, always use `pymongo` (simpler, no event loop needed).

## Python / Pydantic

### 5. Pydantic v2 `model_rebuild()` for Forward References
If a model references another model defined *after* it (forward reference), Pydantic v2 needs an explicit `model_rebuild()` call after both are defined:
```python
class Song(BaseModel):
    credits: SongCredits  # SongCredits defined below

class SongCredits(BaseModel):
    ...

Song.model_rebuild()  # <-- required
```
**File:** `lyricshastra/models.py`

### 6. Pydantic `populate_by_name=True` for `_id`
MongoDB uses `_id` but Python can't use `_id` as a regular attribute name safely. Use `Field(alias="_id")` plus `model_config = {"populate_by_name": True}` so both `._id` and `.id` work.

### 7. `datetime.utcnow()` Deprecation Warning
In Python 3.12+, `datetime.utcnow()` is deprecated. Use:
```python
from datetime import datetime, UTC
datetime.now(UTC)
```
Currently using `utcnow()` in models.py and normalizer.py — low priority fix.

## Hindi/Devanagari Text

### 8. Devanagari Unicode Normalization
Always normalize to NFC before storing or comparing:
```python
unicodedata.normalize("NFC", text)
```
The same visible character can have multiple Unicode representations (composed vs decomposed matras). Failing to normalize leads to mismatched text searches.

### 9. ZWJ/ZWNJ in Hindi Text
Zero-Width Joiner (U+200D) and Zero-Width Non-Joiner (U+200C) appear frequently in copied Devanagari text. Strip them:
```python
text.replace("\u200d", "").replace("\u200c", "")
```

### 10. Devanagari Digit Support
Hindi content from web sources often uses Devanagari digits (०-९) for years. The normalizer handles this, but keep this in mind when parsing any numeric field.

### 11. `slugify()` Drops Non-ASCII
The `slugify()` function uses NFKD normalization + ASCII encoding to generate IDs. This means Devanagari titles become empty slugs. Song IDs should always be generated from the **romanized** title, not Devanagari.

## Testing

### 12. Session-Scoped `test_db` Fixture is Faster
Use `scope="session"` for the MongoDB connection and DB setup. Only the `empty_db` fixture (which truncates collections) needs function scope. This avoids reconnecting for every test.

### 13. Text Search Index Takes a Moment
MongoDB text indexes are built asynchronously on first data load. In tests, call `create_indexes()` before inserting data (already handled in `conftest.py`).

### 14. Test for Deduplication Order Sensitivity
The deduplicator maintains state within a single CSV load (tracks already-seen IDs in memory). Tests for deduplication must insert songs in a specific order to be reliable.

## Environment / Setup

### 15. conda via `python.exe -m conda`
The `conda` command doesn't work directly in bash on this machine. Use:
```bash
"C:\Users\Chetan Mathur\anaconda3\python.exe" -m conda <command>
```

### 16. PATH Warnings for Script Binaries
After `pip install`, many scripts are installed to `envs/lyricshastra/Scripts/` which isn't on PATH. Run them via Python module:
```bash
python -m pytest  # instead of pytest
python -m uvicorn  # instead of uvicorn
```
Or use the full path to the env's Python.
