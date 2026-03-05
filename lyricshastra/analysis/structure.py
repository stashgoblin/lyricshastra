"""
Structural analysis of Hindi song lyrics.

Detects:
- Mukhda (refrain) vs antara (verse) sections
- Rhyme scheme (AABB, ABAB, etc.)
- Syllable statistics
- Repetition patterns
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Devanagari constants
# ---------------------------------------------------------------------------

# Independent vowels
_VOWELS = set("अआइईउऊऋएऐओऔ")
# Dependent vowel signs (matras)
_MATRAS = set("ािीुूृेैोौं")
# Virama / halant — cancels inherent vowel
_HALANT = "्"
# Consonant range in Devanagari unicode block
_CONSONANT_START = "\u0915"  # क
_CONSONANT_END = "\u0939"    # ह


# ---------------------------------------------------------------------------
# Syllable counting
# ---------------------------------------------------------------------------

def count_syllables(word: str) -> int:
    """
    Approximate syllable count for a Devanagari word.

    Rules:
    - Each independent vowel = 1 syllable
    - Each matra = 1 syllable (replaces inherent 'a')
    - Each consonant without following matra/halant = 1 syllable (inherent 'a')
    - Halant cancels the preceding consonant's inherent vowel
    - Anusvara (ं) adds nasalization but not a new syllable
    """
    syllables = 0
    i = 0
    chars = list(word)

    while i < len(chars):
        ch = chars[i]
        next_ch = chars[i + 1] if i + 1 < len(chars) else None

        if ch in _VOWELS:
            syllables += 1
        elif _CONSONANT_START <= ch <= _CONSONANT_END:
            if next_ch == _HALANT:
                # Consonant cluster — no inherent vowel, consume the halant
                i += 1  # skip halant
            elif next_ch in _MATRAS:
                syllables += 1  # matra replaces inherent 'a'
                i += 1  # skip matra
            else:
                syllables += 1  # inherent 'a'
        # Ignore: punctuation, digits, anusvara (ं), visarga (ः), spaces
        i += 1

    return max(syllables, 0)


def syllables_per_line(line: str) -> int:
    """Count total syllables in a line of lyrics."""
    words = line.split()
    return sum(count_syllables(w) for w in words)


# ---------------------------------------------------------------------------
# Line grouping / section detection
# ---------------------------------------------------------------------------

def split_into_stanzas(lyrics: str) -> list[list[str]]:
    """
    Split lyrics text into stanzas (groups of lines separated by blank lines).
    Returns list of stanzas, each stanza is a list of non-empty lines.
    """
    stanzas = []
    current: list[str] = []

    for raw_line in lyrics.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            if current:
                stanzas.append(current)
                current = []
        else:
            current.append(stripped)

    if current:
        stanzas.append(current)

    return stanzas


def _stanza_key(stanza: list[str]) -> str:
    """Normalize a stanza to a hashable key for comparing repetitions."""
    return "\n".join(line.strip().lower() for line in stanza)


def detect_sections(lyrics: str) -> list[dict]:
    """
    Detect mukhda (refrain) and antara (verse) sections.

    Strategy:
    1. Split lyrics into stanzas by blank lines
    2. Count stanza occurrences
    3. The most-repeated stanza (if repeated at all) = mukhda
    4. All others = antaras
    5. Assign types and maintain original order

    Returns list of section dicts:
      {"type": "mukhda"|"antara"|"unknown", "lines": [...], "line_count": int}
    """
    stanzas = split_into_stanzas(lyrics)
    if not stanzas:
        return []

    # Count normalized stanza occurrences
    keys = [_stanza_key(s) for s in stanzas]
    key_counts = Counter(keys)

    # The most repeated stanza that appears > 1 time = mukhda candidate
    mukhda_key = None
    max_count = max(key_counts.values())
    if max_count > 1:
        # Among ties, prefer the one that appears first
        for key in keys:
            if key_counts[key] == max_count:
                mukhda_key = key
                break

    # If first stanza appears only once but second one repeats, still check
    # (Some songs have the mukhda at position 0 but non-first position repeats)
    if mukhda_key is None and len(stanzas) > 1:
        # Check if any stanza other than first repeats
        for key, count in key_counts.most_common():
            if count > 1:
                mukhda_key = key
                break

    sections = []
    for stanza, key in zip(stanzas, keys):
        if mukhda_key and key == mukhda_key:
            section_type = "mukhda"
        elif len(stanzas) == 1:
            section_type = "unknown"
        else:
            section_type = "antara"

        sections.append({
            "type": section_type,
            "lines": stanza,
            "line_count": len(stanza),
        })

    return sections


# ---------------------------------------------------------------------------
# Rhyme detection
# ---------------------------------------------------------------------------

def _get_rhyme_tag(line: str) -> str:
    """
    Extract a rhyme tag from the last word of a line.
    Uses the last few characters of the transliterated form.
    Falls back to Devanagari suffix if transliteration not available.
    """
    words = line.strip().split()
    if not words:
        return ""

    last_word = words[-1]

    # Try to transliterate for phonetic comparison
    try:
        from aksharamukha import transliterate
        roman = transliterate.process("Devanagari", "IAST", last_word)
        roman = re.sub(r"[^a-zA-Z]", "", roman).lower()
        return roman[-4:] if len(roman) >= 4 else roman
    except Exception:
        # Fallback: use last 3 chars of the Devanagari word
        return last_word[-2:] if len(last_word) >= 2 else last_word


def detect_rhyme_scheme(lines: list[str]) -> tuple[str, list[list[str]]]:
    """
    Detect the end-rhyme scheme for a list of lines.

    Returns:
        (scheme_str, rhyme_pairs)
        scheme_str: "AABB", "ABAB", "ABCB", "FREE", etc.
        rhyme_pairs: list of [word1, word2] pairs that rhyme
    """
    if len(lines) < 2:
        return "FREE", []

    tags = [_get_rhyme_tag(line) for line in lines]

    # Assign rhyme labels A, B, C... based on tag similarity
    labels = []
    tag_to_label: dict[str, str] = {}
    next_label_ord = ord("A")

    for tag in tags:
        if not tag:
            labels.append("?")
            continue

        # Check if this tag rhymes with an existing group (within edit distance 1)
        matched = False
        for existing_tag, label in tag_to_label.items():
            if _tags_rhyme(tag, existing_tag):
                labels.append(label)
                matched = True
                break

        if not matched:
            new_label = chr(next_label_ord)
            next_label_ord += 1
            tag_to_label[tag] = new_label
            labels.append(new_label)

    scheme = "".join(labels)

    # Identify pairs that actually rhyme (different lines, same label)
    label_lines: dict[str, list[str]] = {}
    for line, label in zip(lines, labels):
        if label != "?":
            label_lines.setdefault(label, []).append(line.strip().split()[-1] if line.strip() else "")

    rhyme_pairs = []
    for label, words in label_lines.items():
        if len(words) >= 2:
            # Report first pair only to keep it concise
            rhyme_pairs.append(words[:2])

    return scheme, rhyme_pairs


def _tags_rhyme(tag1: str, tag2: str) -> bool:
    """Two rhyme tags rhyme if they share at least 3 terminal characters."""
    if not tag1 or not tag2:
        return False
    min_len = min(len(tag1), len(tag2))
    if min_len < 2:
        return tag1 == tag2
    # Compare last min(3, min_len) characters
    match_len = min(3, min_len)
    return tag1[-match_len:] == tag2[-match_len:]


# ---------------------------------------------------------------------------
# Full structural analysis
# ---------------------------------------------------------------------------

@dataclass
class StructureResult:
    total_lines: int = 0
    unique_lines: int = 0
    repetition_ratio: float = 0.0
    sections: list[dict] = field(default_factory=list)
    rhyme_scheme: str = "UNKNOWN"
    rhyme_pairs: list[list[str]] = field(default_factory=list)
    avg_syllables_per_line: float = 0.0
    avg_words_per_line: float = 0.0
    syllable_counts: list[int] = field(default_factory=list)


def analyze_structure(lyrics: str) -> StructureResult:
    """
    Run full structural analysis on a lyrics string.

    Args:
        lyrics: Raw lyrics text (Devanagari preferred)

    Returns:
        StructureResult dataclass with all structural metrics
    """
    if not lyrics or not lyrics.strip():
        return StructureResult()

    all_lines = [
        line.strip()
        for line in lyrics.splitlines()
        if line.strip()
    ]

    if not all_lines:
        return StructureResult()

    total = len(all_lines)
    unique = len(set(line.lower() for line in all_lines))
    repetition = round(1.0 - (unique / total), 3) if total > 0 else 0.0

    # Section detection
    sections = detect_sections(lyrics)

    # Rhyme scheme on all lines (ignoring blank lines)
    scheme, pairs = detect_rhyme_scheme(all_lines)

    # Syllable stats
    syl_counts = [syllables_per_line(line) for line in all_lines]
    avg_syl = round(sum(syl_counts) / len(syl_counts), 2) if syl_counts else 0.0

    # Word stats
    word_counts = [len(line.split()) for line in all_lines]
    avg_words = round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0

    return StructureResult(
        total_lines=total,
        unique_lines=unique,
        repetition_ratio=repetition,
        sections=sections,
        rhyme_scheme=scheme,
        rhyme_pairs=pairs,
        avg_syllables_per_line=avg_syl,
        avg_words_per_line=avg_words,
        syllable_counts=syl_counts,
    )
