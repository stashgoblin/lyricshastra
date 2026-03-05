"""
Theme extraction for Hindi song lyrics.

Two-pass approach:
1. Keyword matching against a curated taxonomy (fast, interpretable)
2. Proportional scoring across themes based on keyword density

The taxonomy is built from common Hindi/Urdu vocabulary for each theme.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import defaultdict

# ---------------------------------------------------------------------------
# Theme taxonomy
# ---------------------------------------------------------------------------

# Structure: {theme_id: [keyword_list]}
# Keywords in Devanagari (primary) — romanized equivalents checked separately
THEME_TAXONOMY: dict[str, list[str]] = {
    # -----------------------------------------------------------------------
    # Love & Relationships
    # -----------------------------------------------------------------------
    "love-union": [
        "मिलन", "मिले", "साथ", "संग", "पास", "आना", "आ जा", "मिलना",
        "तेरा", "मेरा", "हमारा", "जोड़", "बाँहें", "गले", "pyaar", "mohabbat",
    ],
    "love-separation": [
        "जुदाई", "विरह", "बिछड़", "दूर", "अलविदा", "जाना", "छोड़", "बिन",
        "तेरे बिना", "तेरी याद", "इंतज़ार", "birha", "judai", "alvida",
    ],
    "love-longing": [
        "तड़प", "इंतज़ार", "आस", "आरज़ू", "तमन्ना", "चाहत", "ख्वाहिश",
        "ख्वाब", "सपना", "इंतज़ार", "wait", "arzoo", "tamanna",
    ],
    "love-unrequited": [
        "बेवफ़ा", "तन्हा", "अकेला", "एकतरफा", "धोखा", "दगा", "रुसवाई",
        "bewafa", "tanha", "dard", "dil",
    ],
    "love-devotion": [
        "इबादत", "भक्ति", "पूजा", "सजदा", "दुआ", "रब", "ईश्वर",
        "ibadat", "pooja", "rab", "dua", "sanam",
    ],

    # -----------------------------------------------------------------------
    # Philosophy & Existential
    # -----------------------------------------------------------------------
    "life": [
        "ज़िंदगी", "जीवन", "जिओ", "जीना", "दुनिया", "जहाँ", "जग",
        "zindagi", "jeevan", "duniya", "jeena",
    ],
    "death-impermanence": [
        "मृत्यु", "मौत", "फ़ना", "मिट", "जाना", "ख़त्म", "अंत",
        "maut", "fanaa", "mit jana", "the end",
    ],
    "time": [
        "वक़्त", "समय", "ज़माना", "पल", "लम्हा", "कल", "आज", "गुज़रना",
        "waqt", "lamha", "kal", "aaj", "zamana", "pal",
    ],
    "fate": [
        "किस्मत", "मुक़द्दर", "तकदीर", "नसीब", "भाग्य", "लिखा",
        "kismat", "muqaddar", "taqdeer", "nasib", "bhagya",
    ],
    "philosophy": [
        "सच", "झूठ", "दर्शन", "अर्थ", "माने", "जानना", "समझ",
        "sach", "jhooth", "truth", "meaning",
    ],

    # -----------------------------------------------------------------------
    # Nature & Environment
    # -----------------------------------------------------------------------
    "rain-monsoon": [
        "बारिश", "सावन", "बरसात", "रिमझिम", "मेघ", "घटा", "पानी",
        "baarish", "sawan", "barsaat", "rimjhim", "megh",
    ],
    "night-moonlight": [
        "रात", "शाम", "चाँदनी", "चाँद", "तारे", "अँधेरा", "रात्रि",
        "raat", "shaam", "chandni", "chaand", "taare",
    ],
    "flowers-nature": [
        "फूल", "गुलाब", "कमल", "बागीचा", "बाग़", "प्रकृति", "हरियाली",
        "phool", "gulab", "kamal", "baag",
    ],
    "seasons": [
        "बसंत", "पतझड़", "बहार", "मौसम", "ऋतु", "सर्दी", "गर्मी",
        "basant", "patjhad", "bahar", "mausam",
    ],

    # -----------------------------------------------------------------------
    # Social & Political
    # -----------------------------------------------------------------------
    "social-commentary": [
        "समाज", "व्यवस्था", "नाइंसाफ़ी", "इंसाफ़", "हक़", "आवाज़",
        "samaj", "insaaf", "haq", "awaaz",
    ],
    "freedom-rebellion": [
        "आज़ादी", "इंकलाब", "विद्रोह", "बंधन", "मुक्ति", "उड़ना",
        "azaadi", "inquilab", "mukti", "rebellion",
    ],

    # -----------------------------------------------------------------------
    # Celebration & Joy
    # -----------------------------------------------------------------------
    "celebration": [
        "जश्न", "मस्ती", "रंग", "खुशी", "उत्सव", "नाचना", "गाना",
        "jashn", "masti", "rang", "khushi", "naach",
    ],
    "ambition": [
        "सपना", "मंज़िल", "रास्ता", "मेहनत", "संघर्ष", "जीत", "हार न मानना",
        "sapna", "manzil", "mehnat", "sangharsh", "jeet",
    ],

    # -----------------------------------------------------------------------
    # Memory & Nostalgia
    # -----------------------------------------------------------------------
    "memories-nostalgia": [
        "याद", "यादें", "बचपन", "पुराना", "वो दिन", "गुज़रा",
        "yaad", "yaadein", "bachpan", "purana", "wo din",
    ],
}

# Romanized → Devanagari hints for cross-script matching
ROMANIZED_HINTS: dict[str, str] = {
    "love": "love-union",
    "zindagi": "life",
    "waqt": "time",
    "baarish": "rain-monsoon",
    "tanha": "love-unrequited",
    "yaad": "memories-nostalgia",
    "azaadi": "freedom-rebellion",
    "jashn": "celebration",
    "manzil": "ambition",
}


# ---------------------------------------------------------------------------
# Theme extraction
# ---------------------------------------------------------------------------

@dataclass
class ThemeResult:
    primary: str | None = None
    secondary: list[str] = field(default_factory=list)
    imagery: list[str] = field(default_factory=list)
    keyword_matches: dict[str, list[str]] = field(default_factory=dict)
    theme_scores: dict[str, float] = field(default_factory=dict)


_NATURE_THEMES = {"rain-monsoon", "night-moonlight", "flowers-nature", "seasons"}
_IMAGERY_MAP = {
    "rain-monsoon": "rain",
    "night-moonlight": "moonlight",
    "flowers-nature": "nature",
    "seasons": "nature",
}


def extract_themes(lyrics: str, tokens: list[str] | None = None) -> ThemeResult:
    """
    Extract themes from lyrics via keyword matching.

    Args:
        lyrics: Full lyrics text
        tokens: Pre-tokenized word list (optional, for efficiency)

    Returns:
        ThemeResult with ranked themes and matched keywords
    """
    if not lyrics or not lyrics.strip():
        return ThemeResult()

    # Use provided tokens or do a simple split
    if tokens is None:
        tokens = lyrics.lower().split()
    else:
        tokens = [t.lower() for t in tokens]

    # Build token set for fast lookup
    token_set = set(tokens)
    lyrics_lower = lyrics.lower()

    scores: dict[str, float] = defaultdict(float)
    matches: dict[str, list[str]] = defaultdict(list)

    for theme_id, keywords in THEME_TAXONOMY.items():
        for kw in keywords:
            kw_lower = kw.lower()
            # Check for keyword in token set (whole word) or as substring of lyrics
            if kw_lower in token_set or kw_lower in lyrics_lower:
                scores[theme_id] += 1.0
                matches[theme_id].append(kw)

    if not scores:
        return ThemeResult(theme_scores={})

    # Normalize scores by keyword list length
    for theme_id in scores:
        scores[theme_id] = round(
            scores[theme_id] / len(THEME_TAXONOMY[theme_id]), 4
        )

    # Sort by score descending
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    primary = ranked[0][0] if ranked else None
    secondary = [theme for theme, _ in ranked[1:4] if scores[theme] > 0.05]

    # Extract imagery (nature themes present in top matches)
    imagery = []
    all_matched_themes = {theme for theme, _ in ranked if scores[theme] > 0.03}
    for nature_theme in _NATURE_THEMES:
        if nature_theme in all_matched_themes:
            imagery_label = _IMAGERY_MAP[nature_theme]
            if imagery_label not in imagery:
                imagery.append(imagery_label)

    return ThemeResult(
        primary=primary,
        secondary=secondary,
        imagery=imagery,
        keyword_matches={k: v for k, v in matches.items() if v},
        theme_scores=dict(scores),
    )
