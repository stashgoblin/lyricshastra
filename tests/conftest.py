"""
pytest fixtures shared across all test modules.

Uses a separate MongoDB test database (lyricshastra_test).
The database is dropped before each test session.
"""

import pytest
import pymongo

from lyricshastra.config import MONGODB_URI, MONGODB_TEST_DB
from lyricshastra.db import create_indexes, get_test_db


# ---------------------------------------------------------------------------
# 10 representative songs covering different decades, lyricists, languages
# ---------------------------------------------------------------------------

SAMPLE_SONGS_RAW = [
    {
        "title_roman": "Waqt Ne Kiya",
        "title_dev": "वक़्त ने किया",
        "movie": "Kaagaz Ke Phool",
        "year": 1959,
        "lyricist": "Shailendra",
        "composer": "S.D. Burman",
        "singer": "Geeta Dutt",
        "mood": "melancholic",
        "theme": "time",
    },
    {
        "title_roman": "Lag Ja Gale",
        "title_dev": "लग जा गले",
        "movie": "Woh Kaun Thi",
        "year": 1964,
        "lyricist": "Raja Mehdi Ali Khan",
        "composer": "Madan Mohan",
        "singer": "Lata Mangeshkar",
        "mood": "melancholic",
        "theme": "love-separation",
    },
    {
        "title_roman": "Tere Bina Zindagi Se",
        "title_dev": "तेरे बिना ज़िंदगी से",
        "movie": "Aandhi",
        "year": 1975,
        "lyricist": "Gulzar",
        "composer": "R.D. Burman",
        "singer": "Lata Mangeshkar, Kishore Kumar",
        "mood": "melancholic",
        "theme": "love-separation",
    },
    {
        "title_roman": "Tujhse Naraz Nahin",
        "title_dev": "तुझसे नाराज़ नहीं",
        "movie": "Masoom",
        "year": 1983,
        "lyricist": "Gulzar",
        "composer": "R.D. Burman",
        "singer": "Lata Mangeshkar",
        "mood": "melancholic",
        "theme": "philosophy",
    },
    {
        "title_roman": "Pehla Nasha",
        "title_dev": "पहला नशा",
        "movie": "Jo Jeeta Wohi Sikandar",
        "year": 1992,
        "lyricist": "Majrooh Sultanpuri",
        "composer": "Jatin-Lalit",
        "singer": "Udit Narayan, Sadhana Sargam",
        "mood": "romantic",
        "theme": "love-union",
    },
    {
        "title_roman": "Chaiyya Chaiyya",
        "title_dev": "छैयाँ छैयाँ",
        "movie": "Dil Se",
        "year": 1998,
        "lyricist": "Gulzar",
        "composer": "A.R. Rahman",
        "singer": "Sukhwinder Singh, Sapna Awasthi",
        "mood": "celebratory",
        "theme": "love-devotion",
    },
    {
        "title_roman": "Kal Ho Naa Ho",
        "title_dev": "कल हो न हो",
        "movie": "Kal Ho Naa Ho",
        "year": 2003,
        "lyricist": "Javed Akhtar",
        "composer": "Shankar-Ehsaan-Loy",
        "singer": "Sonu Nigam",
        "mood": "bittersweet",
        "theme": "life",
    },
    {
        "title_roman": "Tum Hi Ho",
        "title_dev": "तुम ही हो",
        "movie": "Aashiqui 2",
        "year": 2013,
        "lyricist": "Mithoon",
        "composer": "Mithoon",
        "singer": "Arijit Singh",
        "mood": "romantic",
        "theme": "love-devotion",
    },
    {
        "title_roman": "Apna Time Aayega",
        "title_dev": "अपना टाइम आयेगा",
        "movie": "Gully Boy",
        "year": 2019,
        "lyricist": "Ankur Tewari",
        "composer": "DIVINE",
        "singer": "DIVINE",
        "mood": "motivational",
        "theme": "ambition",
    },
    {
        "title_roman": "Kesariya",
        "title_dev": "केसरिया",
        "movie": "Brahmastra",
        "year": 2022,
        "lyricist": "Amitabh Bhattacharya",
        "composer": "Pritam",
        "singer": "Arijit Singh",
        "mood": "romantic",
        "theme": "love-union",
    },
]


@pytest.fixture(scope="session")
def mongo_client():
    client = pymongo.MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
    yield client
    client.close()


@pytest.fixture(scope="session")
def test_db(mongo_client):
    """Fresh test database for the entire test session."""
    db = mongo_client[MONGODB_TEST_DB]
    db.client.drop_database(MONGODB_TEST_DB)  # start clean
    create_indexes(db)
    yield db
    db.client.drop_database(MONGODB_TEST_DB)  # clean up after


@pytest.fixture
def empty_db(test_db):
    """Empty collections for tests that need a clean slate."""
    test_db.songs.delete_many({})
    test_db.people.delete_many({})
    test_db.analyses.delete_many({})
    test_db.embeddings.delete_many({})
    yield test_db
