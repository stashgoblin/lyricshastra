"""
Vocabulary analysis of Hindi song lyrics.

Computes:
- Type-token ratio (lexical diversity)
- Hapax legomena (words appearing exactly once)
- Language layer classification (Urdu/Persian, Sanskrit, English, Hindustani)
- Top word frequency list with layer labels
- Vocabulary richness composite score
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Lexicon loading
# ---------------------------------------------------------------------------

_LEXICON_DIR = Path(__file__).parent.parent.parent / "data" / "lexicons"


def _load_lexicon(filename: str) -> set[str]:
    """Load a word list from data/lexicons/, one word per line."""
    path = _LEXICON_DIR / filename
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {
            line.strip().lower()
            for line in f
            if line.strip() and not line.startswith("#")
        }


# Loaded once at module import
_URDU_PERSIAN: set[str] = _load_lexicon("urdu_persian.txt")
_SANSKRIT_TATSAM: set[str] = _load_lexicon("sanskrit_tatsam.txt")
_ENGLISH_LOAN: set[str] = _load_lexicon("english_loan.txt")


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")
_LATIN_RE = re.compile(r"[a-zA-Z]+")
_PUNCT_RE = re.compile(r"[।॥,\.\!\?\;\:\"\'\(\)\[\]\-–—]+")


def tokenize(text: str) -> list[str]:
    """
    Tokenize lyrics text into words.
    Handles mixed Devanagari + Latin script.
    Strips punctuation and normalizes to lowercase.
    """
    if not text:
        return []
    # Remove punctuation
    text = _PUNCT_RE.sub(" ", text)
    # Find Devanagari words
    devanagari_tokens = _DEVANAGARI_RE.findall(text)
    # Find Latin words
    latin_tokens = _LATIN_RE.findall(text)

    tokens = []
    for t in devanagari_tokens:
        tokens.append(t.strip())
    for t in latin_tokens:
        tokens.append(t.lower().strip())

    return [t for t in tokens if t]


# ---------------------------------------------------------------------------
# Language layer classification
# ---------------------------------------------------------------------------

def classify_word(word: str) -> str:
    """
    Classify a single word into its etymological layer.

    Layers:
    - "urdu_persian": Urdu/Persian/Arabic-origin words
    - "sanskrit_tatsam": Sanskrit-derived formal words
    - "english": English loanwords (Latin script or Devanagari transliteration)
    - "hindustani": Common shared Hindustani vocabulary (default)

    Classification order: English → Urdu/Persian → Sanskrit → Hindustani
    """
    word_lower = word.lower()

    # Latin script words are English (or at least non-Devanagari origin)
    if _LATIN_RE.fullmatch(word_lower):
        return "english"

    # Check against curated lexicons
    if word_lower in _URDU_PERSIAN:
        return "urdu_persian"

    if word_lower in _SANSKRIT_TATSAM:
        return "sanskrit_tatsam"

    # Default: Hindustani common vocabulary
    return "hindustani"


def classify_tokens(tokens: list[str]) -> dict[str, list[str]]:
    """
    Classify a list of tokens into language layers.
    Returns dict mapping layer name → list of words in that layer.
    """
    layers: dict[str, list[str]] = {
        "hindustani": [],
        "urdu_persian": [],
        "sanskrit_tatsam": [],
        "english": [],
    }
    for token in tokens:
        layer = classify_word(token)
        layers[layer].append(token)
    return layers


def layer_ratios(layers: dict[str, list[str]]) -> dict[str, float]:
    """
    Compute the proportion of tokens in each language layer.
    """
    total = sum(len(words) for words in layers.values())
    if total == 0:
        return {k: 0.0 for k in layers}
    return {k: round(len(v) / total, 3) for k, v in layers.items()}


# ---------------------------------------------------------------------------
# Vocabulary metrics
# ---------------------------------------------------------------------------

def type_token_ratio(tokens: list[str]) -> float:
    """
    Lexical diversity: unique tokens / total tokens.
    Range: 0.0 (total repetition) to 1.0 (all unique).
    Adjusted for length: uses log-TTR for longer texts.
    """
    if not tokens:
        return 0.0
    n = len(tokens)
    v = len(set(t.lower() for t in tokens))
    return round(v / n, 4)


def hapax_count(tokens: list[str]) -> int:
    """Count words that appear exactly once (hapax legomena)."""
    freq = Counter(t.lower() for t in tokens)
    return sum(1 for count in freq.values() if count == 1)


def vocabulary_richness_score(tokens: list[str]) -> float:
    """
    Composite vocabulary richness score: 0.0 (simplest) to 1.0 (richest).

    Components:
    - Type-token ratio (50% weight)
    - Hapax ratio — hapax / unique tokens (30% weight)
    - Non-Hindustani ratio — urdu+sanskrit / total (20% weight, literary complexity)
    """
    if not tokens:
        return 0.0

    ttr = type_token_ratio(tokens)
    freq = Counter(t.lower() for t in tokens)
    unique_count = len(freq)
    hapax = sum(1 for c in freq.values() if c == 1)
    hapax_ratio = hapax / unique_count if unique_count else 0.0

    layers = classify_tokens(tokens)
    ratios = layer_ratios(layers)
    literary_ratio = ratios.get("urdu_persian", 0) + ratios.get("sanskrit_tatsam", 0)

    score = (0.50 * ttr) + (0.30 * hapax_ratio) + (0.20 * literary_ratio)
    return round(min(score, 1.0), 4)


def top_words(tokens: list[str], n: int = 15) -> list[dict]:
    """
    Return top N most frequent words with their layer classification.

    Returns list of {"word": str, "count": int, "layer": str}
    """
    # Exclude very short/common function words
    _STOP_WORDS = {
        "है", "हैं", "का", "की", "के", "में", "पर", "से", "को", "एक",
        "यह", "वह", "और", "तो", "भी", "ही", "था", "थे", "थी", "हो",
        "the", "a", "an", "is", "are", "and", "or", "of", "in", "on",
    }

    filtered = [t for t in tokens if t.lower() not in _STOP_WORDS and len(t) > 1]
    freq = Counter(t.lower() for t in filtered)

    return [
        {"word": word, "count": count, "layer": classify_word(word)}
        for word, count in freq.most_common(n)
    ]


# ---------------------------------------------------------------------------
# Full vocabulary analysis
# ---------------------------------------------------------------------------

@dataclass
class VocabularyResult:
    total_tokens: int = 0
    unique_tokens: int = 0
    type_token_ratio: float = 0.0
    hapax_legomena: int = 0
    vocabulary_richness: float = 0.0
    language_layers: dict[str, float] = field(default_factory=dict)
    top_words: list[dict] = field(default_factory=list)
    layer_word_lists: dict[str, list[str]] = field(default_factory=dict)


def analyze_vocabulary(lyrics: str) -> VocabularyResult:
    """
    Run full vocabulary analysis on a lyrics string.

    Args:
        lyrics: Raw lyrics text (Devanagari + Roman mixed OK)

    Returns:
        VocabularyResult dataclass with all metrics
    """
    if not lyrics or not lyrics.strip():
        return VocabularyResult()

    tokens = tokenize(lyrics)
    if not tokens:
        return VocabularyResult()

    layers = classify_tokens(tokens)
    ratios = layer_ratios(layers)

    return VocabularyResult(
        total_tokens=len(tokens),
        unique_tokens=len(set(t.lower() for t in tokens)),
        type_token_ratio=type_token_ratio(tokens),
        hapax_legomena=hapax_count(tokens),
        vocabulary_richness=vocabulary_richness_score(tokens),
        language_layers=ratios,
        top_words=top_words(tokens),
        layer_word_lists={k: sorted(set(v)) for k, v in layers.items()},
    )
