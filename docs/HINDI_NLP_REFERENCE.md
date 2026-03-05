# Hindi/Devanagari NLP Reference

## Script & Encoding

### Unicode Blocks
- **Devanagari:** U+0900–U+097F
- **Devanagari Extended:** U+A8E0–U+A8FF
- **Vedic Extensions:** U+1CD0–U+1CFF (rarely needed)

### Common Problem Characters
| Character | Unicode | Name | Action |
|-----------|---------|------|--------|
| ​ | U+200B | Zero-Width Space | Strip |
| ‍ | U+200D | Zero-Width Joiner | Strip |
| ‌ | U+200C | Zero-Width Non-Joiner | Strip (unless intentional) |
| ​ | U+FEFF | BOM | Strip |

### Normalization Forms
- **NFC** (Canonical Decomposition + Canonical Composition): Use this for storage and comparison. Matras are represented as combined characters.
- **NFD**: Decomposes combined characters. Useful for analysis but don't store this way.

```python
import unicodedata
text = unicodedata.normalize("NFC", text)
```

## Devanagari Structure

### Consonants (व्यंजन)
Hindi has 33 primary consonants. Each inherently carries the vowel 'अ' (a).

### Vowels (स्वर)
Independent vowels (अ, आ, इ, ई...) and dependent vowel signs / matras (ा, ि, ी...).

### Syllable Counting
A syllable = one vowel sound. Rules for counting:
1. Each independent vowel = 1 syllable
2. Each consonant with inherent 'a' = 1 syllable
3. Each consonant + matra = 1 syllable
4. Consonant cluster (halant) = no extra syllable

```python
def count_syllables_hindi(word: str) -> int:
    """Approximate syllable count for Devanagari words."""
    # Vowels (independent)
    VOWELS = set("अआइईउऊऋएऐओऔ")
    # Matras (dependent vowel signs)
    MATRAS = set("ािीुूृेैोौं")
    # Halant (virama - joins consonants, removes inherent vowel)
    HALANT = "्"

    syllables = 0
    prev_was_consonant = False

    for char in word:
        if char in VOWELS:
            syllables += 1
            prev_was_consonant = False
        elif char in MATRAS:
            syllables += 1
            prev_was_consonant = False
        elif char == HALANT:
            # Halant cancels the inherent vowel of previous consonant
            if prev_was_consonant:
                syllables -= 1
            prev_was_consonant = False
        elif '\u0915' <= char <= '\u0939':  # consonant range
            syllables += 1  # inherent 'a'
            prev_was_consonant = True
        # else: ignore punctuation, digits, etc.

    return max(syllables, 0)
```

## Lyric Structure: Mukhda & Antara

### Hindi Song Structure
```
Mukhda (मुखड़ा) — The refrain / hook
  - First section of the song
  - Usually 2-4 lines
  - Repeated after each antara
  - Most memorable part

Antara (अंतरा) — The verse
  - Body sections between mukhdas
  - Usually 4-6 lines each
  - Contains the narrative/development
  - Typically 2-3 antaras per song

Bridge (Optional)
  - Sometimes called "pallav" in classical-influenced songs
```

### Detection Algorithm
```
1. Split lyrics by blank lines → "stanza groups"
2. Find the most-repeated stanza → mukhda candidate
3. If a stanza appears at position 0 and also after others → mukhda confirmed
4. Non-repeated stanzas → antaras (in order of appearance)
5. Handle partial repetition: first N lines of mukhda repeated as refrain
```

## Language Layer Classification

Hindi lyrics draw from multiple etymological layers:

### 1. Hindustani Common (हिंदुस्तानी)
The shared vocabulary base understood by all Hindi/Urdu speakers.
- Examples: तुम, हम, दिल, यार, आना, जाना, प्यार, दोस्त
- Identification: If in neither the Urdu nor Sanskrit lexicon, default to Hindustani

### 2. Urdu/Persian/Arabic (उर्दू/फ़ारसी)
Heavy in classical and romantic lyrics. Declined post-1980s.
- Urdu examples: मोहब्बत, इश्क़, ज़िंदगी, दर्द, जुनून, आरज़ू, तमन्ना
- Persian examples: दिलरुबा, परवाना, शमा, गुलाब, नगमा
- Arabic examples: इनायत, क़यामत, मसला, ख़याल
- Identification: Presence of ज़, ख़, ग़, क़ (nukta letters); Persian/Arabic roots in lexicon

### 3. Sanskrit/Tatsam (संस्कृत/तत्सम)
Formal, literary vocabulary. Found in classical-influenced songs and devotional music.
- Examples: प्रेम, नयन, नेत्र, हृदय, विरह, प्राण, आत्मा, स्नेह
- Identification: Match against tatsam lexicon; often longer, more complex words

### 4. English Loanwords
Modern, especially post-2000. Significant in Hinglish/rap content.
- Examples: टाइम, लाइफ, लव, बेबी, पार्टी, दिल (wait, that's Hindustani!)
- Identification: Latin script OR transliterated into Devanagari but clearly English origin

### 5. Other (Regional/Folk)
Regional words from Punjabi, Braj Bhasha, Awadhi, Rajasthani, etc.
- Examples: साजना (Punjabi), पिया (Braj), मोरे (Braj)
- Default bucket when not classified elsewhere

## Rhyme in Hindi

### Rhyme Types
- **अंत्यानुप्रास (End rhyme)**: Most common. Last syllables match.
- **आदि-तुकबंदी (Initial rhyme)**: First syllable of each line matches (alliteration-style).
- **मध्यम तुकबंदी (Internal rhyme)**: Within the line.

### Rhyme Detection (for end rhyme)
Compare the last 1-2 syllables of each line in transliterated (Roman) form:
```
"sakte" / "rakte" → "kte" match → rhyme
"gale" / "hale" → "le" match → rhyme
"tum" / "hum" → "um" match → rhyme
```

### Common Rhyme Schemes
- **AABB**: Most common in Bollywood (aa rhymes with aa, bb rhymes with bb)
- **ABAB**: Alternating rhyme, more sophisticated
- **ABCB**: Second and fourth lines rhyme, first and third are free
- **FREE**: No consistent rhyme pattern (Gulzar favors this)

## Libraries in Use

### indic-nlp-library
```python
from indicnlp.tokenize import indic_tokenize
from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

factory = IndicNormalizerFactory()
normalizer = factory.get_normalizer("hi")
normalized = normalizer.normalize(text)

tokens = list(indic_tokenize.trivial_tokenize(text, lang="hi"))
```

### aksharamukha (Transliteration)
```python
from aksharamukha import transliterate

roman = transliterate.process("Devanagari", "IAST", devanagari_text)
# or for informal Roman:
roman = transliterate.process("Devanagari", "HK", devanagari_text)
```

### langdetect
```python
from langdetect import detect
lang = detect(text)  # returns "hi", "en", etc.
# WARNING: Unreliable for short strings and mixed script
# Better to use script_mix ratio for Hindi/English classification
```

## Key Lyricist Vocabulary Signatures

| Lyricist | Urdu Ratio | Sanskrit Ratio | English Ratio | Signature |
|----------|-----------|----------------|---------------|-----------|
| Sahir Ludhianvi | High (0.4+) | Low | Minimal | Classic Urdu-Hindustani, social themes |
| Gulzar | Medium (0.25) | Low | Minimal | Nature metaphors, free verse |
| Shailendra | Low-Medium | Low | Minimal | Simple, earthy Hindustani |
| Javed Akhtar | Medium | Medium | Low | Philosophical, structured |
| Irshad Kamil | Medium | Low | Low-Medium | Sufi undertones, modern sensibility |
| Amitabh Bhattacharya | Low-Medium | Low | Medium | Contemporary, accessible |
| DIVINE/rap | Low | Very Low | High | Street Hinglish, code-switching |
