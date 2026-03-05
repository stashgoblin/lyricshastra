import os
from dotenv import load_dotenv

load_dotenv()

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB = os.getenv("MONGODB_DB", "lyricshastra")
MONGODB_TEST_DB = os.getenv("MONGODB_TEST_DB", "lyricshastra_test")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/LaBSE")

GENIUS_API_TOKEN = os.getenv("GENIUS_API_TOKEN", "")
