import os
from pathlib import Path
from dotenv import load_dotenv

# Try .env first, then .env.txt (Windows users sometimes get .txt extension)
_root = Path(__file__).parent.parent
for _candidate in [".env", ".env.txt"]:
    _path = _root / _candidate
    if _path.exists():
        load_dotenv(_path)
        break

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "lyricshastra")
MONGODB_TEST_DB = os.getenv("MONGODB_TEST_DB", "lyricshastra_test")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/LaBSE")

GENIUS_API_TOKEN = os.getenv("GENIUS_API_TOKEN", "")
MUSIXMATCH_API_KEY = os.getenv("MUSIXMATCH_API_KEY", "")
