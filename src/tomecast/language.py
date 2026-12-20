"""Book languages and scripts: what a language tag means, which language a voice reads, which
script a text is written in, and which letters no voice has a sound for.

**Language tags.** Books say their language in many ways: ``en``, ``en-GB``, ``eng`` (the
three-letter code, common in EPUB metadata), ``English``, `` en`` with a stray space, or
``und`` ("undetermined"). :func:`normalize_language` turns all of these into one two-letter
code, or ``None`` when the book doesn't say. Text prep (:func:`tomecast.textprep.rules_for`),
language routing (:func:`tomecast.voices.route`), the listen-back check and the voice
check in :func:`tomecast.convert.plan_chunks` all go through it.

**Voices.** A Kokoro voice's first letter is its language (:func:`voice_language`):
``af_heart`` reads American English, ``ff_siwis`` French, ``zf_xiaobei`` Mandarin Chinese. A
premium voice (``UK_George``, ``US_Emma``...) reads English, the only language Tomecast lets it
read so far.

**Scripts.** :func:`script_of` tells which script a letter is in, from its Unicode name
("GREEK SMALL LETTER ALPHA" is Greek). A voice reads only its own language's scripts
(:func:`reads`): English, Spanish, French, Italian and Portuguese voices read Latin letters,
the Hindi voices Devanagari, and the Chinese voices Chinese characters. Most other scripts
come out wrong. (Kokoro's Japanese voices, for kanji and kana, aren't offered:
:data:`tomecast.engines.audiocpp.VOICES`.) The other Kokoro voices go through eSpeak NG,
which reads Greek, Cyrillic, Hebrew, Arabic, Chinese or Thai letter by letter ("lambda
omicron gamma", "Chinese letter"). For Hangul and most Indic scripts, and for Latin
letters in a Hindi voice, it reads each word in its own language instead (Korean, Hindi,
English...), so the voice says it with its own accent (:func:`garbles`). A few of those
scripts' letters and combining marks it still spells out or drops, and the word with them
(:func:`spelled_out`, and the Vedic accents of "अ॒ग्निमी॑ळे"), and so it may with a word it
doesn't see as ending where the letters end: one joined to another script ("d’अहिंसा",
"BTS의") or to a character it reads as a letter ("김〇〇"). A word counts as read only between
characters measured to end eSpeak's word. It names a Hangul vowel syllable on its own ("의").
The Hindi voices' eSpeak does the same in Devanagari, which they read themselves, and spells
out the English words "THE", "NOT" and the like when they're written in capitals.
The Chinese voices pass Latin letters to the model as raw sounds ("iPhone" becomes "ihone"),
and skip the rare Chinese characters outside Unicode's main CJK block (U+4E00 to U+9FFF).
:func:`unreadable_counts` and :func:`unreadable_runs` find what a voice can't read.

**Letters with no sound.** eSpeak NG 1.52 says nothing at all for some letters and digits:
Cherokee, circled numbers, digits of many scripts, the newest CJK extensions and Unicode's
newest scripts. A piece of text made only of them gives Kokoro an empty phoneme string, which
it refuses ("Kokoro phoneme string must not be empty"), so the book would stop there, hours
in. :func:`has_no_sound` says when a piece is like that, so it's refused before anything is
voiced. The table was measured with eSpeak's own phonemes and no audio, one character at a
time, for every letter and digit, in each language a Kokoro voice uses eSpeak for (en-us, en,
es, fr, hi, it, pt-br); ``tests/test_language.py`` measures it again (``-m integration``).
"""

from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from tomecast.manifest import AUDIOCPP_STRIPS_LANGUAGE_TAGS

# --- Language tags --------------------------------------------------------------------------

# The two-letter codes of the languages Kokoro and Ming read, with their names.
LANGUAGE_NAMES = {
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "hi": "Hindi",
    "zh": "Chinese",
    "ja": "Japanese",
    "de": "German",
    "ko": "Korean",
}

# The other ways books write those languages: the ISO 639-2 codes (B and T) and the English
# names.
_ALIASES = {
    "eng": "en", "english": "en",
    "spa": "es", "spanish": "es",
    "fre": "fr", "fra": "fr", "french": "fr",
    "ita": "it", "italian": "it",
    "por": "pt", "portuguese": "pt",
    "hin": "hi", "hindi": "hi",
    "jpn": "ja", "japanese": "ja",
    "chi": "zh", "zho": "zh", "chinese": "zh", "cmn": "zh", "mandarin": "zh",
    "ger": "de", "deu": "de", "german": "de",
    "kor": "ko", "korean": "ko",
}  # fmt: skip

# Codes that say no language: undetermined, several, no language content, uncoded.
_NO_LANGUAGE = frozenset({"und", "mul", "zxx", "mis"})
_PRIMARY = re.compile(r"[^-_\s(),;/]+")


def normalize_language(tag: str | None) -> str | None:
    """A book's language as a two-letter code where there is one: ``"en-GB"``, ``"eng"``,
    ``"English"`` and ``" en"`` are all ``"en"``. Another code comes back as its primary
    subtag in lowercase (``"grc"``, ``"ru"``). ``None`` when the book doesn't say: no tag, an
    empty one, or ``und``, ``mul``, ``zxx`` and ``mis``."""
    if tag is None:
        return None
    found = _PRIMARY.search(tag.strip().lower())
    if found is None:
        return None
    primary = found.group()
    if primary in _NO_LANGUAGE:
        return None
    return _ALIASES.get(primary, primary)


def language_name(code: str) -> str:
    """``"French"`` for ``"fr"``; a code without a name here comes back as it is."""
    return LANGUAGE_NAMES.get(code, code)


# --- Voices ---------------------------------------------------------------------------------

# A Kokoro voice's first letter: its language, and what it reads, for messages.
_VOICE_LANGUAGES = {
    "a": ("en", "American English"),
    "b": ("en", "British English"),
    "e": ("es", "Spanish"),
    "f": ("fr", "French"),
    "h": ("hi", "Hindi"),
    "i": ("it", "Italian"),
    "p": ("pt", "Brazilian Portuguese"),
    "z": ("zh", "Mandarin Chinese"),
}
_KOKORO_VOICE = re.compile(r"[a-z][fm]_\w+")
# The Kokoro voices that read through eSpeak NG (audio.cpp's g2p_multilingual.cpp): all but
# the Chinese ones.
_ESPEAK_VOICES = frozenset("abefhip")
# A premium (Ming) voice's name starts with its accent: UK_George, US_Emma. It reads English:
# Tomecast tells it to read only the languages it's been checked for
# (tomecast.engines.ming.CHECKED_LANGUAGES, English so far), and a book in another language
# goes to a Kokoro voice (tomecast.voices.route). The Kokoro voice that stands in for it, when
# the graphics card fails or for a piece the listen-back check can't fix, is English too.
_PREMIUM_VOICES = {"UK": "British English", "US": "American English"}
_PREMIUM_VOICE = re.compile(r"(UK|US)_[A-Z][a-z]+")


def voice_language(voice: str) -> str | None:
    """The language a voice reads (``"af_heart"`` -> ``"en"``, ``"UK_George"`` -> ``"en"``),
    or ``None`` for a voice whose name doesn't say."""
    if _PREMIUM_VOICE.fullmatch(voice):
        return "en"
    if _KOKORO_VOICE.fullmatch(voice) is None or voice[0] not in _VOICE_LANGUAGES:
        return None
    return _VOICE_LANGUAGES[voice[0]][0]


def reads_through_espeak(voice: str) -> bool:
    """Whether ``voice`` reads through eSpeak NG: the Kokoro voices for English, Spanish,
    French, Hindi, Italian and Portuguese. Not the Chinese ones (their own G2P), nor a
    premium voice (Ming reads text itself)."""
    return _KOKORO_VOICE.fullmatch(voice) is not None and voice[0] in _ESPEAK_VOICES


def voice_reads(voice: str) -> str:
    """What a voice reads, for messages: ``"American English"``, ``"French"``."""
    if voice_language(voice) is None:
        return "another language"
    if _PREMIUM_VOICE.fullmatch(voice):
        return _PREMIUM_VOICES[voice[:2]]
    return _VOICE_LANGUAGES[voice[0]][1]


def voices_for(*languages: str) -> str | None:
    """The Kokoro voices that read any of ``languages``, for messages: ``"the French
    voices"``, ``"the American English and British English voices"``, or ``None`` if none
    does."""
    names = list(
        dict.fromkeys(name for code, name in _VOICE_LANGUAGES.values() if code in languages)
    )
    if not names:
        return None
    listed = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
    return f"the {listed} voices"


# --- Scripts --------------------------------------------------------------------------------

LATIN = "Latin"
HAN = "Han"
# Rare Chinese characters: the ones outside Unicode's main CJK block (U+4E00 to U+9FFF), which
# is all audio.cpp's Chinese G2P knows (its han(c)), so the Chinese voices skip them without a
# sound. They're CJK Extension A, the compatibility ideographs, and Extension B and on (all of
# planes 2 and 3). eSpeak reads them as "Chinese letter", or says nothing for the newest.
RARE_HAN = "Rare Han"
_RARE_HAN = ((0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))
_RARE_HAN_TABLE = " ".join(f"{first:04X}-{last:04X}" for first, last in _RARE_HAN)

# What each language's voices read, and so how the language is written. They read most other
# scripts as letter names or noise (but see _SAID_AS_WORDS). (No Japanese voice is offered, but
# a Japanese book's note needs to know it isn't in Latin letters.)
_READS = {
    "en": frozenset({LATIN}),
    "es": frozenset({LATIN}),
    "fr": frozenset({LATIN}),
    "it": frozenset({LATIN}),
    "pt": frozenset({LATIN}),
    "hi": frozenset({"Devanagari"}),
    "ja": frozenset({HAN, "Hiragana", "Katakana"}),
    "zh": frozenset({HAN}),
}

# Scripts eSpeak NG reads as words of their own language, in every language a Kokoro voice uses
# it for: it switches to Korean for a Hangul word, Hindi for Devanagari, Tamil for Tamil, and
# so on, so the voice says the word in that language, with its own accent. The Hindi voices'
# eSpeak reads Latin letters as English the same way. eSpeak marks each switch with a tag
# like "(^k^o)", which audio.cpp 0.9.8 left in, to be spoken as sounds; Tomecast's engine
# build takes the tags out (.github/patches/audiocpp/0002-strip-language-tags.patch), while
# manifest.AUDIOCPP_STRIPS_LANGUAGE_TAGS says the pinned build does. Left out, because some
# of their words still come out letter by letter: Armenian (a word with the ligature "և",
# which is also the word "and"), Telugu (every letter, by name), and Greek and Cyrillic,
# which a few of the voices switch to (polytonic Greek is spelled out).
_SAID_AS_WORDS = frozenset({
    "Hangul", "Devanagari", "Bengali", "Gujarati", "Gurmukhi", "Kannada", "Malayalam",
    "Sinhala", "Tamil", "Georgian",
})  # fmt: skip
_ALSO_SAID_AS_WORDS = {"hi": frozenset({LATIN})}
# The scripts a voice reads itself through eSpeak whose words it still spells out with a letter
# or mark off the tables below: the Hindi voices' Devanagari ("अ॒ग्निमी॑ळे" is "a, anudatta, ga,
# halant..." in Hindi too). Measured the same way: they read the same letters and marks.
_OWN_CHECKED = {"hi": frozenset({"Devanagari"})}


def _ranges(table: str) -> list[tuple[int, int]]:
    ranges = []
    for item in table.split():
        first, _, last = item.partition("-")
        ranges.append((int(first, 16), int(last or first, 16)))
    return sorted(ranges)


def _within(ranges: list[tuple[int, int]], code: int) -> bool:
    index = bisect.bisect_right(ranges, code, key=lambda r: r[0]) - 1
    return index >= 0 and code <= ranges[index][1]


# In their own Devanagari (_OWN_CHECKED), the Hindi voices also read the avagraha, as a long
# vowel ("सोऽहम्"), which the other voices spell out.
_OWN_SAID_ALSO = {"hi": _ranges("093D")}


# Not every letter of those scripts, though: these are the ones eSpeak reads that way, as code
# point ranges (hex). Each letter was measured with eSpeak NG 1.52, in each Kokoro language's
# eSpeak voice (en-us, en, es, fr, hi, it, pt-br; all gave the same letters): alone, and in a
# word eSpeak reads whole (in the middle, at the start and at the end), where it had to give
# the word one switch of language and back, read as one word, and sound different from the
# word without it. The others are spelled out ("Bengali letter...", "letter 2D00"), and the
# word with them, or dropped without a sound: Marathi's "ॲ", Assamese's "ৰ" and "ৱ", the
# avagraha, old Georgian (Asomtavruli and Nuskhuri), old and halfwidth Hangul jamo. A list of
# the letters read, so a letter newer than the measurement counts as garbled.
# tests/test_language.py measures it again, every letter (-m integration).
_SAID_LETTERS = """
    0905-0939 0950 0958-0961 0985-098C 098F-0990 0993-09A8 09AA-09B0 09B2 09B6-09B9 09CE
    09DC-09DD 09DF-09E1 0A05-0A0A 0A0F-0A10 0A13-0A28 0A2A-0A30 0A32-0A33 0A35-0A36
    0A38-0A39 0A59-0A5C 0A5E 0A72-0A73 0A85-0A8D 0A8F-0A91 0A93-0AA8 0AAA-0AB0 0AB2-0AB3
    0AB5-0AB9 0AD0 0AE0-0AE1 0B83 0B85-0B8A 0B8E-0B90 0B92-0B95 0B99-0B9A 0B9C 0B9E-0B9F
    0BA3-0BA4 0BA8-0BAA 0BAE-0BB9 0C85-0C8B 0C8E-0C90 0C92-0CA8 0CAA-0CB3 0CB5-0CB9 0CDE
    0CE0 0D05-0D0B 0D0E-0D10 0D12-0D28 0D2A-0D39 0D60-0D61 0D7A-0D7F 0D85-0D96 0D9A-0DB1
    0DB3-0DBB 0DBD 0DC0-0DC6 10D0-10F8 1100-1112 1161-1175 11A8-11C1 1C90-1CB8 3131-3163
    AC00-D7A3
"""
# And the Latin letters the Hindi voices' eSpeak reads as English, measured the same way, where
# the English it switches to must also read the word as one word: those of ASCII, Latin-1 and
# Latin Extended-A and most of B. Not Latin Extended Additional (the "ṛ ṣ ṇ" of transliterated
# Sanskrit, Vietnamese "ạ ế") or the later extensions, which it reads out by code, in Hindi
# ("akshar 1E5B"); nor "ª", "µ", "º" or the IPA letters, whose word its English spells out
# ("ʃip" is "esh, I, P").
_SAID_LETTERS_ALSO = {
    "hi": """
    0041-005A 0061-007A 00C0-00D6 00D8-00F6 00F8-0183 0186-0192 0195 0198-019B 019E 01A0-01A5
    01AA-01AD 01AF-01B0 01B3-01B6 01B8-01BB 01BF-01C4 01C6-01C7 01C9-01CA 01CC-01F1 01F3-0239
    023B-023D 023F-0240 0243 0246-025D 1E9E 2090-209C 2C6D 2C6F-2C70 2C7E-2C7F A7AB
""",
}
# Of the letters the Hindi voices spell out, those their English says by name: one on its own
# is read rightly, as "µ" is "micro" and "ʃ" is "esh" (and a Greek "β" "beta", see
# unreadable_runs). It reads the others out by code ("akshar 1E5B"), on their own too.
_NAMED_ALSO = {
    "hi": _ranges("""
    00AA 00B5 00BA 0184-0185 0193 0197 019C-019D 019F 01A6-01A9 01AE 01B2 01B7 01BC-01BE 01C5
    01C8 01CB 01F2 0244-0245 025F-0260 0262 0264-0268 026A-026F 0271-0276 0279-0289 028B-0296
    0299 029B-02A8 2C62 2C64 2C6E A78D A7AA A7AD-A7AE A7B0-A7B2
"""),
}
# The languages whose Kokoro voices read through eSpeak.
_ESPEAK_LANGUAGES = frozenset({"en", "es", "fr", "it", "pt", "hi"})
_SAID = {
    language: _ranges(f"{_SAID_LETTERS} {_SAID_LETTERS_ALSO.get(language, '')}")
    for language in _ESPEAK_LANGUAGES
}

# The same goes for combining marks: these are the ones eSpeak reads in a word of each of
# those scripts, after any letter of it on _SAID_LETTERS (code point ranges, hex): the vowel
# signs, virama, anusvara and visarga, and the usual accents (U+0300-036F), which it passes
# over. Measured like the letters, in every voice, after each letter at the start, in the
# middle and at the end of a word, written as text prep leaves it (NFC): the word had to keep
# one switch of language and back. Any other mark makes eSpeak spell the whole word out, letter
# by letter ("अ॒ग्निमी॑ळे" was "Hindi a, Hindi anudatta, Hindi ga, Hindi halant..."): the Vedic
# accents (U+0951-0954) and the other rare signs of each script (Bengali's sandhi mark,
# Gurmukhi's udaat and yakash, Malayalam's vocalic l, Sinhala's candrabindu...). So does a mark
# of another script, or of Unicode's extended combining blocks (the Vedic Extensions, U+1AB0,
# U+1DC0, U+20D0, U+FE20): the English, Spanish and Italian voices read some of those, and the
# French, Portuguese and Hindi voices spell the word out. A list of the marks read, so a mark
# newer than the measurement counts as spelled out too. tests/test_language.py measures it
# again, every mark after every letter (-m integration).
_ACCENTS = "0300-033F 0342 0345-036F"  # U+0340, 0341, 0343 and 0344 aren't NFC
_SAID_MARKS = {
    script: _ranges(table)
    for script, table in {
        "Hangul": _ACCENTS,
        "Devanagari": f"{_ACCENTS} 0901-0903 093E-094D 0962-0963",
        "Bengali": f"{_ACCENTS} 0981-0983 09BC 09BE-09C4 09C7-09C8 09CB-09CD 09E2-09E3",
        "Gujarati": f"{_ACCENTS} 0A81-0A83 0ABC 0ABE-0AC5 0AC7-0AC9 0ACB-0ACD 0AE2-0AE3",
        "Gurmukhi": f"{_ACCENTS} 0A02-0A03 0A3C 0A3E-0A42 0A47-0A48 0A4B-0A4D 0A70-0A71",
        "Kannada": f"{_ACCENTS} 0C82-0C83 0CBE-0CC4 0CC6-0CC8 0CCA-0CCD 0CD5-0CD6",
        "Malayalam": f"{_ACCENTS} 0D02-0D03 0D3E-0D44 0D46-0D48 0D4A-0D4D 0D57",
        "Sinhala": f"{_ACCENTS} 0D82-0D83 0DCA 0DCF-0DD4 0DD6 0DD8-0DDF 0DF2-0DF3",
        "Tamil": f"{_ACCENTS} 0B82 0BBE-0BC2 0BC6-0BC8 0BCA-0BCD 0BD7",
        # Not U+0345 (the Greek ypogegrammeni), which it reads after only some letters.
        "Georgian": "0300-033F 0342 0346-036F",
        # For the Hindi voices: the English their eSpeak switches to reads a word with the
        # usual accents after a letter it reads, but not U+0345 after a capital.
        LATIN: "0300-033F 0342 0346-036F",
    }.items()
}
# And the nuktas, which it reads only right after the letters that take them, with no other
# mark between: "क़ ख़ ग़ ज़ ड़ ढ़ फ़" (but not "य़", spelled out) and Kannada's "ಜ಼ ಫ಼". (After "न",
# "र" and "ळ", NFC makes it a letter of its own.)
_SAID_AFTER = {"\u093c": _ranges("0915-0917 091C 0921-0922 092B"), "\u0cbc": _ranges("0C9C 0CAB")}

# Whether eSpeak reads a word of those scripts whole also depends on what's next to it, which
# decides where eSpeak's word ends. A word that joins a letter of those scripts to a letter of any
# other script, with nothing between, is spelled out, and sometimes part of it dropped:
# "theनमस्ते" is "Hindi na, Hindi ma...", "BTS의" is "B T" and nothing more. Its other letters
# can be the voice's own Latin ones, Greek, or another Indic script. Only the Hindi voices read
# Devanagari and Latin letters in one word, each part in its own language ("Facebookपर").
_MIXED_OK = {"hi": frozenset({"Devanagari", LATIN})}
# The characters that always end eSpeak NG's word, whichever side of it they're on and whatever
# is past them: spaces, punctuation, digits, most symbols (code point ranges, hex; the ranges run
# over the letters and marks between them, which are part of a word anyway). Measured with eSpeak
# NG 1.52, in each Kokoro language's eSpeak voice, for every character that isn't a letter or a
# mark: right after and right before a word of each of those scripts (and a Latin and a Devanagari
# one for the Hindi voices), between it and a letter of another script, and between two of its
# words. The word had to keep its sounds, whole. Then again with a letter, "〇" or "゛" past the
# character, and with a word of another script. It's a list of the characters that end a word, so
# any other character next to such a word counts as one that may join it to more, and the word as
# spelled out: those eSpeak reads as letters ("김〇〇" is "Hangul giyeok, Hangul i, Hangul m,
# letter 3007, letter 3007", and so with "Ⅻ", Braille, circled letters...), and any character
# newer than the measurement. tests/test_language.py measures it again (-m integration).
_SPLITS = _ranges("""
    0001-0007 0009-0026 0028-003E 0040-0091 0093-00AC 00AE-00B3 00B6-0375 037E 0384-0387
    03F6-0482 055A 055D 055F-058A 058D-058F 05C3-05C6 05F3-05F4 0600-0604 0606-070D 070F
    07C0-07F9 07FE-07FF 0830-083E 085E 0888 0890-0891 08E2-0970 09E6-09FD 0A66-0A76 0AE6-0AF1
    0B66-0B77 0BE6-0BFA 0C66-0C6F 0C77-0C7F 0CE6-0CEF 0D66-0D79 0DE6-0DEF 0DF4 0E3F-0E5B
    0ED0-0ED9 0F01-0F3D 0FBE-0FCC 0FCE-0FDA 1040-109F 10FB 1360-137C 1390-1399 1400-169C
    16EB-16ED 1735-1736 17D4-17DB 17E0-17E9 17F0-17F9 1800-1819 1940 1944-194F 19D0-19DA
    19DE-19FF 1A1E-1A1F 1A80-1A89 1A90-1A99 1AA0-1AAD 1B50-1B7E 1BB0-1BB9 1BFC-1BFF 1C3B-1C49
    1C50-1C7F 1CC0-1CC7 1CD3 1FBD-1FC1 1FCD-1FCF 1FDD-1FEF 1FFD-1FFE 2000-200B 200D-2017
    201A-2031 2033-2064 2066-2070 2074-208E 20A0-20C0 2100-215F 2189-218B 2190-2426 2440-244A
    2460-24B5 24EA-2625 2627-27FF 2900-2B73 2B76-2B95 2B97-2CEA 2CF9-2CFF 2D70 2E00-2E5D
    2E80-2E99 2E9B-2EF3 2F00-2FD5 2FF0-3004 3008-3020 3030-3037 303D-303F FB29 FBB2-FBC2
    FD3E-FD4F FDCF FDFC-FE19 FE30-FE52 FE54-FE66 FE68-FE6B FEFF FF01-FF65 FFE0-FFE6 FFE8-FFEE
    FFF9-FFFD 10100-10102 10107-10133 10137-1013F 10175-1018E 10190-1019C 101A0 101D0-101FC
    102E1-102FB 10320-10323 1039F 103D0 104A0-104A9 1056F 10857-1087F 108A7-108AF 108FB-1091B
    1091F 1093F 109BC-109CF 109D2-109FF 10A40-10A48 10A50-10A58 10A7D-10A9F 10AC8 10AEB-10AF6
    10B39-10B3F 10B58-10B5F 10B78-10B7F 10B99-10B9C 10BA9-10BAF 10CFA-10CFF 10D30-10D39
    10E60-10E7E 10EAD 10F1D-10F26 10F51-10F59 10F86-10F89 10FC5-10FCB 11047-1104D 11052-1106F
    110BB-110C1 110CD 110F0-110F9 11136-11143 11174-11175 111C5-111DF 111E1-111F4 11238-1123D
    112A9 112F0-112F9 1144B-1145B 1145D 114C6 114D0-114D9 115C1-115D7 11641-11643 11650-11659
    11660-1166C 116B9 116C0-116C9 11730-1173F 1183B 118E0-118F2 11944-11946 11950-11959 119E2
    11A3F-11A46 11A9A-11AA2 11B00-11B09 11C41-11C45 11C50-11C6C 11C70-11C71 11D50-11D59
    11DA0-11DA9 11EF7-11EF8 11F43-11F59 11FC0-11FF1 11FFF 12470-12474 12FF1-12FF2 13430-1343F
    16A60-16A69 16A6E-16A6F 16AC0-16AC9 16AF5 16B37-16B45 16B50-16B59 16B5B-16B61 16E80-16E9A
    16FE2 1BC9C-1BCA3 1CF50-1CFC3 1D000-1D0F5 1D100-1D126 1D129-1D1EA 1D200-1D245 1D2C0-1D2D3
    1D2E0-1D2F3 1D300-1D356 1D360-1D378 1D6C1-1D7C3 1D7CE-1DA8B 1E140-1E149 1E14F 1E2F0-1E2F9
    1E2FF 1E4F0-1E4F9 1E8C7-1E8CF 1E950-1E959 1E95E-1E95F 1EC71-1ECB4 1ED01-1ED3D 1EEF0-1EEF1
    1F000-1F02B 1F030-1F093 1F0A0-1F0AE 1F0B1-1F0BF 1F0C1-1F0CF 1F0D1-1F0F5 1F100-1F12F
    1F14A-1F14F 1F16A-1F16F 1F18A-1F190 1F192-1F197 1F199-1F1AD 1F1E6-1F202 1F210-1F23B
    1F240-1F248 1F250-1F251 1F260-1F265 1F300-1F6D7 1F6DC-1F6EC 1F6F0-1F6FC 1F700-1F776
    1F77B-1F7D9 1F7E0-1F7EB 1F7F0 1F800-1F80B 1F810-1F847 1F850-1F859 1F860-1F887 1F890-1F8AD
    1F8B0-1F8B1 1F900-1FA53 1FA60-1FA6D 1FA70-1FA7C 1FA80-1FA88 1FA90-1FABD 1FABF-1FAC5
    1FACE-1FADB 1FAE0-1FAE8 1FAF0-1FAF8 1FB00-1FB92 1FB94-1FBCA 1FBF0-1FBF9 E0001 E0020-E007F
""")
# And the ones eSpeak keeps in a word between two letters, but leaves out at a word's edge: the
# apostrophes (' ’ ‘ ´ ′, and U+0092, a Windows apostrophe read as Latin-1), "?", the soft hyphen
# and the zero-width non-joiner. So "d’अहिंसा" and "नमस्ते's" are one word, spelled out, but
# "‘नमस्ते’" is read. A number before one joins it to the word too: "½'안녕" is "a half tick,
# Hangul a...". Measured the same way, and with every character of _SPLITS past one. (The
# backspace is one too, but it isn't here, so a word next to one counts as joined.)
_EDGES = frozenset("'?\x92\xad\xb4\u200c\u2018\u2019\u2032")
# But audio.cpp gives eSpeak its text a part at a time, between the punctuation it keeps itself
# (";:,.!?¡¿—…" and the quotes and brackets), so "?" ends a word there, whatever is past it.
_SPLIT_BY_ENGINE = frozenset("?")
_JOINING_EDGES = _EDGES - _SPLIT_BY_ENGINE
# Of those, the ones that don't show: the soft hyphen and the zero-width non-joiner.
_UNSEEN_EDGES = frozenset("\xad\u200c")
# The Hindi voices read Latin letters as English, a whole word at a time, so they keep what
# eSpeak's English keeps in a word: Latin letters joined by those characters, or joined to a
# number in the digits 0 to 9 ("CAN'T", "o’clock", "1990's"), are one English word, which they
# read as the English voices do. Not a number in other digits: "৩'hello" is spelled out.
_ENGLISH_WORDS = {"hi": LATIN}
# The Hangul syllables of a vowel alone, which eSpeak reads in a word but names on its own:
# "의" is "Hangul ui" (or "Korean ui"), in every voice. Measured for every syllable, alone, in
# each voice. One with no other letter in its word counts as named whatever is around it: in
# quotes ("‘의’"), before "?" or "’", or next to a number.
_SPELLED_ALONE = "아애야얘어에여예오와왜외요우워웨위유으의이"
# The Hindi voices' eSpeak spells out every Latin word of two or three capitals: rightly for
# "BBC", but not for these common English words, which the English voices read as words ("THE"
# is "T H E", not "the"). Not "UP" or "AM", which a Hindi book more often means as letters
# (Uttar Pradesh, a.m.). (eSpeak's English voices spell out other words in capitals too, "END"
# and "GOD" among them.) One counts unless it's part of a longer English word: in quotes
# ("‘THE’", "THE’") or next to a number ("THE'1") it's still spelled out, but not in "CAN'T"
# or "THEM".
# tests/test_language.py checks each word (-m integration).
_SPELLED_CAPITALS = {
    "hi": frozenset("""
    THE AND NOT OF TO IN FOR ON IS BE BY ALL HOW ARE HE MY HIS SIR ME AT WE YOU SHE HER HIM WAS
    HAS HAD BUT CAN MAY WHO WHY OUR NOW SO NO OR AS AN DO GO ONE TWO ITS SAY GET GOT DID ANY NOR
    PUT TEN SON USE ROW WAY DAY MAN THY YE MRS MR LTD ETC VIA PER
    """.split()),
}  # fmt: skip

# Scripts in which one character is a word (or a syllable), so one on its own counts.
_WORD_SCRIPTS = frozenset({HAN, RARE_HAN, "Hiragana", "Katakana", "Hangul"})

# Scripts named by the first word of their letters' names, whatever comes after it.
_ONE_WORD_SCRIPTS = frozenset({
    "LATIN", "GREEK", "CYRILLIC", "ARMENIAN", "HEBREW", "ARABIC", "SYRIAC", "THAANA", "NKO",
    "DEVANAGARI", "BENGALI", "GURMUKHI", "GUJARATI", "ORIYA", "TAMIL", "TELUGU", "KANNADA",
    "MALAYALAM", "SINHALA", "THAI", "LAO", "TIBETAN", "MYANMAR", "GEORGIAN", "HANGUL",
    "ETHIOPIC", "CHEROKEE", "MONGOLIAN", "KHMER", "HIRAGANA", "KATAKANA", "BOPOMOFO", "YI",
    "COPTIC", "GLAGOLITIC", "TIFINAGH", "RUNIC", "OGHAM", "JAVANESE", "BALINESE", "SUNDANESE",
    "ADLAM", "VAI", "BAMUM",
})  # fmt: skip
# Where a script's name ends in a letter's name: "OLD ITALIC LETTER A" is Old Italic.
_NAME_ENDS = frozenset({
    "LETTER", "CAPITAL", "SMALL", "SYLLABLE", "SYLLABICS", "CHARACTER", "IDEOGRAPH",
    "HIEROGLYPH", "LIGATURE", "LOGOGRAM", "VOWEL", "CONSONANT", "SIGN", "DIGIT", "NUMBER",
    "SYMBOL", "MARK", "COMPONENT",
})  # fmt: skip
# Letters that belong to no script in particular: modifier letters, maths letters, and the
# letter-like symbols (U+2100 to U+214F: the ohm sign, Planck's constant...).
_NO_SCRIPT = frozenset({"MODIFIER", "MATHEMATICAL"})
_LETTERLIKE = (0x2100, 0x214F)
_WIDTHS = ("FULLWIDTH ", "HALFWIDTH ")

_script_cache: dict[str, str | None] = {}


def script_of(character: str) -> str | None:
    """The script of a letter: ``"Latin"``, ``"Greek"``, ``"Han"``, ``"Hangul"``... ``None``
    for anything else (digits, punctuation, spaces, combining marks), and for letters that
    belong to no script in particular (modifier letters, maths letters, the ohm sign)."""
    if character < "ɐ":  # ASCII, Latin-1 and Latin Extended-A and B, the usual case
        return LATIN if character.isalpha() else None
    if character in _script_cache:
        return _script_cache[character]
    script = _script(character)
    _script_cache[character] = script
    return script


def _script(character: str) -> str | None:
    if not character.isalpha():
        return None
    code = ord(character)
    if any(first <= code <= last for first, last in _RARE_HAN):
        return RARE_HAN
    if _LETTERLIKE[0] <= code <= _LETTERLIKE[1]:
        return None
    name = unicodedata.name(character, "")
    for width in _WIDTHS:
        name = name.removeprefix(width)
    words = name.split()
    if not words or words[0] in _NO_SCRIPT:
        return None
    if words[0] in {"CJK", "IDEOGRAPHIC"}:
        return HAN
    if words[0] == "KATAKANA-HIRAGANA":  # the long-vowel mark of both
        return "Katakana"
    if words[0] in _ONE_WORD_SCRIPTS:
        return words[0].title()
    # "OLD ITALIC LETTER A", "TAI THAM LETTER HIGH KA": the words before the letter's name.
    named = words[:1]
    if len(words) > 2 and words[1] not in _NAME_ENDS:
        named = words[:2]
    return " ".join(named).title()


def reads(language: str | None, script: str) -> bool:
    """Whether a voice for ``language`` reads ``script``. A language without voices here
    (``None``, or one only Ming reads) reads everything, as far as this module can tell."""
    readable = _READS.get(language or "")
    return readable is None or script in readable


def garbles(language: str | None, script: str, *, espeak: bool) -> bool:
    """Whether a voice for ``language`` turns words in ``script`` into letter names or noise.

    Not if it reads the script (:func:`reads`). Nor, for a voice that reads through eSpeak NG
    (``espeak``, :func:`reads_through_espeak`), if eSpeak reads the script's words in their own
    language: a Korean word in an English book, said with an English accent. That holds only
    while the pinned engine build takes eSpeak's language tags out
    (``manifest.AUDIOCPP_STRIPS_LANGUAGE_TAGS``), and only for the script's usual letters: a
    word with one eSpeak spells out is garbled after all (:func:`spelled_out`). A premium voice
    doesn't read through eSpeak, and what it does with other scripts isn't measured, so it
    counts as garbling them."""
    if reads(language, script):
        return False
    if not (espeak and language in _ESPEAK_LANGUAGES and AUDIOCPP_STRIPS_LANGUAGE_TAGS):
        return True
    also = _ALSO_SAID_AS_WORDS.get(language or "", frozenset())
    return script not in _SAID_AS_WORDS and script not in also


def spelled_out(language: str | None, character: str) -> bool:
    """Whether an eSpeak NG voice for ``language`` spells out or drops ``character``, though
    it reads the words of its script in their own language (:func:`garbles`): Assamese's "ৰ"
    with an English voice, "ṛ" with a Hindi one. Or in the voice's own language, for the
    Hindi voices' Devanagari: Marathi's "ॲ". eSpeak then spells out the whole word it's in
    (:func:`unreadable_runs`). ``False`` for anything else: a letter the voice reads, one
    whose whole script it garbles, or something that isn't a letter."""
    script = script_of(character)
    if script is None or language not in _SAID or not _checked(language, script):
        return False
    if _own_checked(language, script) and _within(_OWN_SAID_ALSO[language], ord(character)):
        return False
    return not _within(_SAID[language], ord(character))


def _checked(language: str, script: str) -> bool:
    """Whether an eSpeak voice for ``language`` reads the words of ``script`` only if their
    letters and marks are on the tables (:data:`_SAID_LETTERS`, :data:`_SAID_MARKS`): a script
    it reads as words of their own language (:func:`garbles`), or the voice's own Devanagari
    for the Hindi voices (:data:`_OWN_CHECKED`)."""
    if script in _OWN_CHECKED.get(language, ()):
        return True
    return not reads(language, script) and not garbles(language, script, espeak=True)


def written_in(language: str) -> frozenset[str]:
    """The scripts ``language`` is written in, as far as this module knows: ``{"Latin"}`` for
    French, Chinese characters and kana for Japanese. Empty for a language it doesn't know."""
    return _READS.get(language, frozenset())


def reads_writing_of(reader: str, language: str) -> bool:
    """Whether a Kokoro voice for ``reader`` reads the script ``language`` is written in: an
    English voice reads French (with English sounds) and Hindi (each word with Hindi's rules,
    through eSpeak), but not Chinese. ``True`` when either language has no voices here, as
    far as this module can tell."""
    readable, written = _READS.get(reader), _READS.get(language)
    if readable is None or written is None:
        return True
    return any(not garbles(reader, script, espeak=True) for script in written)


def script_text(script: str) -> str:
    """How messages name text in ``script``: ``"Greek text"``, ``"Chinese characters
    (Han)"``."""
    special = {
        HAN: "Chinese characters (Han)",
        RARE_HAN: "rare Chinese characters (outside the main CJK block)",
        "Hiragana": "Japanese kana (Hiragana)",
        "Katakana": "Japanese kana (Katakana)",
        "Hangul": "Korean Hangul",
        LATIN: "Latin letters",
    }
    return special.get(script, f"{script} text")


def script_counts(text: str) -> Counter[str]:
    """How many letters of each script ``text`` has."""
    counts: Counter[str] = Counter()
    for character in text:
        script = script_of(character)
        if script is not None:
            counts[script] += 1
    return counts


@dataclass(frozen=True, slots=True)
class ScriptRun:
    """A stretch of text in a script the voice can't read: from its first such letter to its
    last, with the spaces and punctuation between."""

    script: str  # the script most of its letters are in
    text: str


def unreadable_runs(text: str, language: str, *, espeak: bool = False) -> list[ScriptRun]:
    """The stretches of ``text`` that a voice for ``language`` can't read: the ones it would
    garble (:func:`garbles`; ``espeak`` says whether it reads through eSpeak NG).

    A stretch ends at a letter the voice reads; spaces, punctuation, digits and marks don't
    end it, so a quoted Greek phrase is one stretch. A lone letter keeps its name: "the beta
    particle" written with the Greek letter, or "x" in a formula, is read rightly as the
    letter's name, so a stretch counts only if it has a word of two letters or more, or a
    character that is a word on its own (Chinese, Japanese kana, Korean). But eSpeak may drop a
    lone letter that an apostrophe joins to a letter or a number ("x'ж" is "ex"), so with it
    such a letter counts too (:func:`_joined_letters`).

    A word eSpeak would read in its own language, but with a letter it spells out or drops
    (:func:`spelled_out`), a combining mark it doesn't read there (the Vedic accents of
    "अ॒ग्निमी॑ळे", a mark before the word's first letter), a letter of another script joined
    to it ("d’अहिंसा", "BTS의"), or next to a character that may join it to more ("김〇〇"),
    is spelled out as a whole: every letter of it the voice doesn't read is garbled ("Kṛṣṇa"
    or "Ṛgveda" with a Hindi voice), and it counts even alone. So is a Hangul vowel syllable
    on its own ("‘의’"), a Devanagari word with such a letter or mark for the Hindi voices,
    though they read Devanagari, and one of the English words they spell out in capitals
    ("THE")."""
    runs: list[ScriptRun] = []
    start = end = -1
    scripts: Counter[str] = Counter()
    longest = word = 0  # letters in the longest word of the stretch, and in the current word
    spelled = False  # whether the stretch has a word eSpeak spells out

    def close() -> None:
        if start >= 0 and (spelled or longest >= 2 or not scripts.keys().isdisjoint(_WORD_SCRIPTS)):
            runs.append(ScriptRun(scripts.most_common(1)[0][0], text[start:end]))

    spelled_words = _spelled_words(text, language, espeak)
    starts = [start for start, _ in spelled_words]
    for index, character in enumerate(text):
        script = script_of(character)
        if script is None:
            if not unicodedata.category(character).startswith("M"):
                word = 0
            elif start >= 0 and word:  # a mark is part of its word (vowel signs, accents)
                end = index + 1
            continue
        in_spelled = bool(spelled_words) and _covers(spelled_words, starts, index)
        if not (
            garbles(language, script, espeak=espeak)
            or (in_spelled and (not reads(language, script) or _own_checked(language, script)))
        ):
            if start >= 0:
                close()
                start, scripts, longest, spelled = -1, Counter(), 0, False
            word = 0
            continue
        if start < 0:
            start = index
            while _stray_mark(text, start - 1):  # "ाकर", as a broken PDF leaves it
                start -= 1
        end = index + 1
        scripts[script] += 1
        word += 1
        longest = max(longest, word)
        spelled = spelled or in_spelled
    close()
    return runs


def unreadable_counts(text: str, language: str, *, espeak: bool = False) -> Counter[str]:
    """How many letters of each script in ``text`` a voice for ``language`` garbles: those of
    :func:`unreadable_runs`, a lone letter too (for whether a book is mostly unreadable). Not
    the letters of a script the voice reads: a Hindi book's Devanagari words with Vedic accents
    get a warning with a Hindi voice, but the book isn't refused for them."""
    counts: Counter[str] = Counter()
    spelled_words = _spelled_words(text, language, espeak)
    starts = [start for start, _ in spelled_words]
    for index, character in enumerate(text):
        script = script_of(character)
        if script is None or reads(language, script):
            continue
        if garbles(language, script, espeak=espeak) or _covers(spelled_words, starts, index):
            counts[script] += 1
    return counts


# Characters that join a word's letters without being letters or marks: eSpeak keeps the word
# whole across them (text prep takes them out of a word anyway, see marks.normalised).
_JOINERS = frozenset("\u200c\u200d")


def _spelled_words(text: str, language: str, espeak: bool) -> list[tuple[int, int]]:
    """The words of ``text`` (as ``(start, end)``, in order) that eSpeak spells out although it
    reads their script as words: those with a letter it spells out or drops
    (:func:`spelled_out`), or with a combining mark it doesn't read there (:func:`_mark_said`);
    those it may not read whole, whatever their letters and marks (:func:`_doubtful_words`);
    and those with a letter of a script it garbles that an apostrophe joins to more
    (:func:`_joined_letters`)."""
    if not (espeak and language in _ESPEAK_LANGUAGES):
        return []
    present = set(text)
    spelled = sorted(c for c in present if spelled_out(language, c))
    places = (
        [m.start() for m in re.finditer(f"[{re.escape(''.join(spelled))}]", text)]
        if spelled
        else []
    )
    places += _spelled_marks(text, language, present)
    found = _doubtful_words(text, language, present) + _joined_letters(text, language, present)
    if not (places or found):  # the usual case, found without going through every letter
        return []
    named = _NAMED_ALSO.get(language, [])
    starts: dict[int, int] = {}
    ends: dict[int, int] = {}
    last = -1
    for place in sorted(places):
        if place < last:
            continue  # in the word just looked at
        start, end = _word_around(text, place)
        last = end
        if (
            text[place].isalpha()
            and _within(named, ord(text[place]))
            and sum(c.isalpha() for c in text[start:end]) == 1
            and _widened_start(text, start, starts) == start
            and _widened_end(text, end, ends) == end
        ):
            continue  # a letter on its own, said by its name (but "x'µ" is "ex")
        found.append((start, end))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(_whole_words(text, found)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _doubtful_words(text: str, language: str, present: set[str]) -> list[tuple[int, int]]:
    """The words of ``text`` with a letter of a script an eSpeak voice for ``language`` reads
    only off its tables (:func:`_checked`) that eSpeak may not read whole, whatever their letters
    and marks: one with a letter of another script too (:func:`_mixed_words`), one next to a
    character that may join it to more (:func:`_joined_words`), a Hangul vowel syllable on its
    own (:func:`_alone`), and for the Hindi voices, a common English word in capitals
    (:func:`_capital_words`). A word here is a run of letters and marks (:func:`_in_word`)."""
    checked = {
        c
        for c in present
        if c.isalpha() and (script := script_of(c)) is not None and _checked(language, script)
    }
    if not checked:
        return []
    return [
        *_mixed_words(text, language, checked),
        *_joined_words(text, language, present, checked),
        *_alone(text, checked),
        *_capital_words(text, language, checked),
    ]


def _joined_letters(text: str, language: str, present: set[str]) -> list[tuple[int, int]]:
    """The words of ``text`` with a letter of a script an eSpeak voice for ``language`` garbles
    (:func:`garbles`) that an edge character (:data:`_JOINING_EDGES`) joins to a letter or a
    number. One such letter on its own is said by its name (:func:`unreadable_runs`), but
    eSpeak may drop it in a word like that: "x'ж" and "1'ж" are "ex" and "one" in English. It
    reads some ("α's" is "alpha's"), but they count too, to be safe. (Chinese characters, kana
    and Hangul count even alone.)"""
    letters = "".join(
        sorted(
            c
            for c in present
            if c.isalpha()
            and (script := script_of(c)) is not None
            and script not in _WORD_SCRIPTS
            and garbles(language, script, espeak=True)
        )
    )
    if not letters or present.isdisjoint(_JOINING_EDGES):
        return []
    found: list[tuple[int, int]] = []
    last = -1
    for letter in re.finditer(f"[{re.escape(letters)}]+", text):
        if letter.start() < last:
            continue  # in the word just looked at
        start, end = _word_around(text, letter.start())
        last = end
        if _joined_past(text, end, 1) or _joined_past(text, start - 1, -1):
            found.append((start, end))
    return found


def _joined_past(text: str, index: int, step: int) -> bool:
    """Whether edge characters (:data:`_JOINING_EDGES`) from ``text[index]``, going ``step`` (1
    or -1), join the word next to them to a letter or a number past them."""
    edges = 0
    while 0 <= index < len(text) and text[index] in _JOINING_EDGES and not _in_word(text[index]):
        index += step
        edges += 1
    return edges > 0 and _in_word_or_number(text, index)


def _whole_words(text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Each of ``spans`` of ``text`` widened to the whole word eSpeak reads it in: across edge
    characters (:data:`_JOINING_EDGES`) with letters or a number past them, so all of "London'z"
    is spelled out, not only the "z" next to a character that joins it to more."""
    starts: dict[int, int] = {}
    ends: dict[int, int] = {}
    return [(_widened_start(text, s, starts), _widened_end(text, e, ends)) for s, e in spans]


def _widened_start(text: str, start: int, known: dict[int, int]) -> int:
    """Where a word that starts at ``text[start]`` starts once widened (:func:`_whole_words`).
    ``known`` keeps where each start looked at ends up, so that a long chain of words joined by
    edge characters ("안'안'안'...") is walked once, not once for each of its words."""
    seen = []
    while start not in known:
        seen.append(start)
        edge = start
        while edge > 0 and text[edge - 1] in _JOINING_EDGES:
            edge -= 1
        if edge == start or not _in_word_or_number(text, edge - 1):
            break
        start = edge - 1
        joined = _in_word if _in_word(text[start]) else _is_number
        while start > 0 and joined(text[start - 1]):
            start -= 1
    else:
        start = known[start]
    for place in seen:
        known[place] = start
    return start


def _widened_end(text: str, end: int, known: dict[int, int]) -> int:
    """Where a word that ends right before ``text[end]`` ends once widened, as
    :func:`_widened_start` does it for the start."""
    seen = []
    while end not in known:
        seen.append(end)
        edge = end
        while edge < len(text) and text[edge] in _JOINING_EDGES:
            edge += 1
        if edge == end or not _in_word_or_number(text, edge):
            break
        end = edge + 1
        joined = _in_word if _in_word(text[edge]) else _is_number
        while end < len(text) and joined(text[end]):
            end += 1
    else:
        end = known[end]
    for place in seen:
        known[place] = end
    return end


def _in_word_or_number(text: str, index: int) -> bool:
    return 0 <= index < len(text) and (_in_word(text[index]) or _is_number(text[index]))


def _mixed_words(text: str, language: str, checked: set[str]) -> list[tuple[int, int]]:
    """The words of ``text`` with a letter of ``checked`` and a letter of another script (or of
    none, like a modifier letter), with nothing between them. eSpeak spells those out:
    "theनमस्ते", "BTS의", "नमस्तेಕನ್ನಡ". Not Devanagari and Latin letters for the Hindi voices,
    which read each part in its own language (:data:`_MIXED_OK`)."""
    counts = Counter(text)
    scripts = {c: script_of(c) or "" for c in counts if c.isalpha()}
    by_script: Counter[str] = Counter()
    for character, script in scripts.items():
        by_script[script] += counts[character]
    if len(by_script) < 2:
        return []
    # Such a word has a letter of a script other than the commonest one, so only those letters'
    # words are looked at.
    common = by_script.most_common(1)[0][0]
    rarer = "".join(sorted(c for c, script in scripts.items() if script != common))
    allowed = _MIXED_OK.get(language, frozenset())
    found: list[tuple[int, int]] = []
    last = -1
    for letter in re.finditer(f"[{re.escape(rarer)}]", text):
        if letter.start() < last:
            continue  # in the word just looked at
        start, end = _word_around(text, letter.start())
        last = end
        letters = {c for c in text[start:end] if c in scripts}
        its = {scripts[c] for c in letters}
        if not letters.isdisjoint(checked) and len(its) > 1 and not its <= allowed:
            found.append((start, end))
    return found


def _joined_words(
    text: str, language: str, present: set[str], checked: set[str]
) -> list[tuple[int, int]]:
    """The words of ``text`` with a letter of ``checked`` that may be joined to more for eSpeak,
    which may then spell them out: those next to a character that isn't on :data:`_SPLITS`
    ("김〇〇", "नमस्ते⠁"), or between the same two spaces as one, and those an edge character
    (:data:`_JOINING_EDGES`) joins to a letter or a number past it ("d’अहिंसा", "नमस्ते's",
    "½'안녕"), but not to a space or punctuation ("‘नमस्ते’"). The Hindi voices read a Latin
    word joined to Latin letters, or to a number in the digits 0 to 9, as the English voices
    do (:data:`_ENGLISH_WORDS`): "CAN'T", "o’clock", "1990's"."""
    near = "".join(
        sorted(
            c
            for c in present
            if not (_in_word(c) or _within(_SPLITS, ord(c)) or c in _SPLIT_BY_ENGINE)
        )
    )
    if not near:
        return []
    english = _ENGLISH_WORDS.get(language)

    def has_checked(word: tuple[int, int] | None) -> bool:
        return word is not None and not checked.isdisjoint(text[word[0] : word[1]])

    def is_english(word: tuple[int, int] | None) -> bool:
        return (
            english is not None
            and word is not None
            and all(script_of(c) == english for c in text[word[0] : word[1]] if c.isalpha())
        )

    found: list[tuple[int, int]] = []
    looked = 0  # how far the words between two spaces have been looked at
    for between in re.finditer(f"[{re.escape(near)}]+", text):
        start, end = between.span()
        before = _word_ending(text, start)
        after = _word_starting(text, end)
        if not all(c in _JOINING_EDGES for c in between.group()):
            # A character that may join them to more: each word next to it may be spelled out.
            # Some reach further: after "՞" (and two other Armenian marks), eSpeak reads the
            # next word with a virama wrong ("ಕನ್ನಡ" as "kana nada") across a digit or a
            # full stop, up to a space. So every word between the same two spaces counts.
            if start < looked:
                continue  # in the stretch just looked at
            index, last = start, end
            while index > 0 and not _space(text[index - 1]):
                index -= 1
            while last < len(text) and not _space(text[last]):
                last += 1
            looked = last
            while index < last:
                if not _in_word(text[index]):
                    index += 1
                    continue
                run = _word_around(text, index)
                if has_checked(run):
                    found.append(run)
                index = run[1]
        elif before and after:  # one word, across the edge characters
            if not (is_english(before) and is_english(after)) and (
                has_checked(before) or has_checked(after)
            ):
                found.append((before[0], after[1]))
        else:  # a word on one side at most, and past the edge characters maybe a number
            word, past, step = (before, end, 1) if before else (after, start - 1, -1)
            if (
                word
                and _number(text, past)
                and has_checked(word)
                and not (is_english(word) and _digits(text, past, step))
            ):
                found.append(word)
    return found


def _digits(text: str, index: int, step: int) -> bool:
    """Whether the number at ``text[index]``, read going ``step`` (1 or -1), is written in the
    digits 0 to 9 alone. English reads "1990's" as one word, but spells out "hello" in
    "৩'hello" ("Bengali three, tick, H, E, L, L, O"), and in "hello'Ⅻ"."""
    while 0 <= index < len(text) and _is_number(text[index]):
        if text[index] not in "0123456789":
            return False
        index += step
    return True


def _alone(text: str, checked: set[str]) -> list[tuple[int, int]]:
    """Where ``text`` has a Hangul vowel syllable (:data:`_SPELLED_ALONE`) with no other letter
    in its word. eSpeak names it ("Hangul ui"), whatever is around it: quotes, "?". (Its word
    ends at a zero-width joiner, which eSpeak splits a word at.)"""
    letters = "".join(c for c in _SPELLED_ALONE if c in checked)
    if not letters:
        return []
    found = []
    for letter in re.finditer(f"[{letters}]", text):
        start, end = letter.span()
        while start > 0 and _mark(text[start - 1]):
            start -= 1
        while end < len(text) and _mark(text[end]):
            end += 1
        if not (start > 0 and text[start - 1].isalpha()) and not (
            end < len(text) and text[end].isalpha()
        ):
            found.append((start, end))
    return found


def _capital_words(text: str, language: str, checked: set[str]) -> list[tuple[int, int]]:
    """Where ``text`` has a word of :data:`_SPELLED_CAPITALS` (for the Hindi voices) as an
    English word of its own: not in a longer word ("THEM", "THEनमस्ते"), nor joined to more
    letters by an edge character ("CAN'T"), though it may have quotes around it ("‘THE’",
    "THE’"), or a number ("THE'1")."""
    words = _SPELLED_CAPITALS.get(language)
    if not words or checked.isdisjoint("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        return []
    return [
        capitals.span()
        for capitals in re.finditer("[A-Z]{2,3}", text)
        if capitals.group() in words
        and not _goes_on(text, capitals.start() - 1, -1)
        and not _goes_on(text, capitals.end(), 1)
    ]


def _goes_on(text: str, index: int, step: int) -> bool:
    """Whether the English word eSpeak is given goes on at ``text[index]``, going ``step`` (1 or
    -1) from a word in capitals: a letter or mark there, or past one apostrophe (and any soft
    hyphens and zero-width non-joiners: :data:`_JOINING_EDGES`). Not past two apostrophes
    ("BE''S" is "B, E" and "S"), nor to a number past one, which isn't part of the word ("THE'1"
    is "T, H, E, one"), nor past a zero-width joiner, which eSpeak splits a word at."""
    apostrophes = 0
    while 0 <= index < len(text) and text[index] in _JOINING_EDGES:
        apostrophes += text[index] not in _UNSEEN_EDGES
        index += step
    return apostrophes <= 1 and 0 <= index < len(text) and _letter_or_mark(text[index])


def _number(text: str, index: int) -> bool:
    """Whether ``text[index]`` is a number (a digit, "½", "¹"...); ``False`` past either end."""
    return 0 <= index < len(text) and _is_number(text[index])


def _is_number(character: str) -> bool:
    return unicodedata.category(character).startswith("N")


def _space(character: str) -> bool:
    """Whether eSpeak's word ends at ``character`` whatever is before it: a space, a tab or a
    line break, but not the paragraph separator (U+2029), which it reads past."""
    return character.isspace() and character != "\u2029"


def _word_around(text: str, index: int) -> tuple[int, int]:
    """The run of letters, marks and joiners (:func:`_in_word`) around ``text[index]``."""
    start, end = index, index + 1
    while start > 0 and _in_word(text[start - 1]):
        start -= 1
    while end < len(text) and _in_word(text[end]):
        end += 1
    return start, end


def _word_ending(text: str, index: int) -> tuple[int, int] | None:
    """The run of letters and marks that ends right before ``text[index]``, if there is one."""
    if index > 0 and _in_word(text[index - 1]):
        return _word_around(text, index - 1)
    return None


def _word_starting(text: str, index: int) -> tuple[int, int] | None:
    """The run of letters and marks that starts at ``text[index]``, if there is one."""
    if index < len(text) and _in_word(text[index]):
        return _word_around(text, index)
    return None


def _own_checked(language: str, script: str) -> bool:
    return script in _OWN_CHECKED.get(language, ())


def _stray_mark(text: str, index: int) -> bool:
    """Whether ``text[index]`` is a combining mark with no letter before it in its word."""
    if index < 0 or not unicodedata.category(text[index]).startswith("M"):
        return False
    while index >= 0 and unicodedata.category(text[index]).startswith("M"):
        index -= 1
    return index < 0 or not text[index].isalpha()


def _mark_said(script: str, letter: str, mark: str, *, right_after: bool) -> bool:
    """Whether eSpeak reads the combining ``mark`` in a word of ``script`` it reads in its own
    language, after ``letter`` (the word's last letter before the mark); ``right_after`` says
    whether there's no other mark between them."""
    if mark in _SAID_AFTER:
        return right_after and _within(_SAID_AFTER[mark], ord(letter))
    return script in _SAID_MARKS and _within(_SAID_MARKS[script], ord(mark))


def _spelled_marks(text: str, language: str, present: set[str]) -> list[int]:
    """Where ``text`` has a combining mark that makes eSpeak spell its word out: one after a
    letter of a script the voice reads only off its tables (:func:`_checked`) that it isn't
    measured to read there (:data:`_SAID_MARKS`), or one with no letter before it in a word with
    a letter of a script it reads as words."""
    marks = "".join(sorted(c for c in present if unicodedata.category(c).startswith("M")))
    if not marks:
        return []
    checked: dict[str, list[str]] = {}  # the letters whose marks are checked, by script
    for letter in sorted(present):
        script = script_of(letter)
        if script is not None and _checked(language, script):
            checked.setdefault(script, []).append(letter)
    if not checked:
        return []
    joiners = "".join(sorted(_JOINERS))
    in_cluster = re.escape(marks + joiners)
    found: list[int] = []
    # The marks after a letter of those scripts: each must be read after it. Only the clusters
    # with a mark that isn't always read after the script's letters are looked at one by one.
    for script, its_letters in checked.items():
        doubtful = [m for m in marks if not _within(_SAID_MARKS.get(script, []), ord(m))]
        if not doubtful:
            continue
        clusters = re.compile(
            f"[{re.escape(''.join(its_letters))}]"
            f"(?=[{in_cluster}]*[{re.escape(''.join(doubtful))}])[{in_cluster}]+"
        )
        for cluster in clusters.finditer(text):
            letter, right_after = cluster.group()[0], True
            for offset, mark in enumerate(cluster.group()[1:], cluster.start() + 1):
                if mark in _JOINERS:
                    right_after = False
                    continue
                if not _mark_said(script, letter, mark, right_after=right_after):
                    found.append(offset)
                    break
                right_after = False
    # A mark with no letter before it (a vowel sign at the start of a word, as a broken PDF
    # leaves it): eSpeak reads most of them, but not all, so it counts as spelled out in a word
    # with a letter of those scripts. (Not in Devanagari for the Hindi voices, which read the
    # word in Hindi: "ाकर" is one word.)
    letters = {
        c for script, its in checked.items() if not _own_checked(language, script) for c in its
    }
    if not letters:
        return found
    alone = re.compile(f"(?<![^\\W\\d_])(?<![{in_cluster}])[{re.escape(marks)}]")
    for first in alone.finditer(text):
        end = first.end()
        while end < len(text) and _in_word(text[end]):
            end += 1
        if not letters.isdisjoint(text[first.start() : end]):
            found.append(first.start())
    return found


def _in_word(character: str) -> bool:
    return (
        character.isalpha()
        or character in _JOINERS
        or unicodedata.category(character).startswith("M")
    )


def _letter_or_mark(character: str) -> bool:
    return character.isalpha() or _mark(character)


def _mark(character: str) -> bool:
    return unicodedata.category(character).startswith("M")


def _covers(spans: list[tuple[int, int]], starts: list[int], index: int) -> bool:
    """Whether ``index`` is in one of ``spans`` (in order, apart), which start at ``starts``."""
    found = bisect.bisect_right(starts, index) - 1
    return found >= 0 and index < spans[found][1]


# --- Letters with no sound ------------------------------------------------------------------

# The letters and digits eSpeak NG 1.52 gives no phonemes for in every language Kokoro uses it
# for, as ranges of code points (hex). Fullwidth digits are left out: the Chinese voices, which
# don't use eSpeak, read them.
_SILENT_RANGES = """
    0660-0669 06F0-06F9 07C0-07C9 0870-0887 0889-088E 08B5 08BE-08C9 0B66-0B6F 0B72-0B77
    0C66-0C6F 0C78-0C7E 0E50-0E59 0E86 0E89 0E8C 0E8E-0E93 0E98 0EA0 0EA8-0EA9 0EAC 0EAF
    0ED0-0ED9 0F20-0F33 1040-1049 1090-1099 1369-137C 13A0-13EF 170D 171F 17E0-17E9 17F0-17F9
    1810-1819 1946-194F 19D0-19DA 1A80-1A89 1A90-1A99 1B4C 1B50-1B59 1BB0-1BB9 1C40-1C49
    1C50-1C59 1C89-1C8A 1CFA 2150-2152 2155-215F 2189 2460-249B 24EA-24FF 2776-2793 2C2F 2C5F
    2CFD A717-A71F A722-A77C A77E-A788 A78B-A78C A78E-A7A9 A7AF A7B3-A7CD A7D0-A7D1 A7D3
    A7D5-A7DC A7F2-A801 A803-A805 A807-A80A A80C-A822 A830-A835 A840-A873 A882-A8B3 A8D0-A8D9
    A8F2-A8F7 A8FB A8FD-A8FE A900-A925 A930-A946 A960-A97C A984-A9B2 A9CF-A9D9 A9E0-A9E4
    A9E6-A9FE AA00-AA28 AA40-AA42 AA44-AA4B AA50-AA59 AA60-AA76 AA7A AA7E-AAAF AAB1 AAB5-AAB6
    AAB9-AABD AAC0 AAC2 AADB-AADD AAE0-AAEA AAF2-AAF4 AB01-AB06 AB09-AB0E AB11-AB16 AB20-AB26
    AB28-AB2E AB30-AB5A AB5C-AB69 AB70-ABE2 ABF0-ABF9 D7B0-D7C6 D7CB-D7FB 10107-10133
    10175-10178 1018A-1018B 102E1-102FB 10320-10323 104A0-104A9 10570-1057A 1057C-1058A
    1058C-10592 10594-10595 10597-105A1 105A3-105B1 105B3-105B9 105BB-105BC 105C0-105F3
    10780-10785 10787-107B0 107B2-107BA 10858-1085F 10879-1087F 108A7-108AF 108FB-108FF
    10916-1091B 109BC-109BD 109C0-109CF 109D2-109FF 10A40-10A48 10A7D-10A7E 10A9D-10A9F
    10AEB-10AEF 10B58-10B5F 10B78-10B7F 10BA9-10BAF 10CFA-10CFF 10D30-10D39 10D40-10D65
    10D6F-10D85 10E60-10E7E 10E80-10EA9 10EB0-10EB1 10EC2-10EC4 10F1D-10F26 10F51-10F54
    10F70-10F81 10FB0-10FCB 10FE0-10FF6 11052-1106F 11071-11072 11075 110F0-110F9 11136-1113F
    11147 111D0-111D9 111E1-111F4 1123F-11240 112F0-112F9 11380-11389 1138B 1138E 11390-113B5
    113B7 113D1 113D3 11450-11459 1145F-11461 114D0-114D9 11650-11659 116B8 116C0-116C9
    116D0-116E3 11730-1173B 11740-11746 118E0-118F2 11900-11906 11909 1190C-11913 11915-11916
    11918-1192F 1193F 11941 11950-11959 119A0-119A7 119AA-119D0 119E1 119E3 11A84-11A85
    11AB0-11ABF 11BC0-11BE0 11BF0-11BF9 11C50-11C6C 11D50-11D59 11DA0-11DA9 11F02 11F04-11F10
    11F12-11F33 11F50-11F59 11FB0 11FC0-11FD4 12F90-12FF0 1342F 13441-13446 13460-143FA
    16100-1611D 16130-16139 16A60-16A69 16A70-16ABE 16AC0-16AC9 16B50-16B59 16B5B-16B61
    16D40-16D6C 16D70-16D79 16E80-16E96 16F45-16F4A 16FE3 187F2-187F7 18AF3-18CD5 18CFF-18D08
    1AFF0-1AFF3 1AFF5-1AFFB 1AFFD-1AFFE 1B11F-1B122 1B132 1B150-1B152 1B155 1B164-1B167
    1CCF0-1CCF9 1D2C0-1D2D3 1D2E0-1D2F3 1D360-1D378 1D7CE-1D7FF 1DF00-1DF1E 1DF25-1DF2A
    1E030-1E06D 1E100-1E12C 1E137-1E13D 1E140-1E149 1E14E 1E290-1E2AD 1E2C0-1E2EB 1E2F0-1E2F9
    1E4D0-1E4EB 1E4F0-1E4F9 1E5D0-1E5ED 1E5F0-1E5FA 1E7E0-1E7E6 1E7E8-1E7EB 1E7ED-1E7EE
    1E7F0-1E7FE 1E8C7-1E8CF 1E94B 1E950-1E959 1EC71-1ECAB 1ECAD-1ECAF 1ECB1-1ECB4 1ED01-1ED2D
    1ED2F-1ED3D 1F100-1F10C 1FBF0-1FBF9 2A6D7-2A6DF 2B735-2B739 2EBF0-2EE5D 30000-3134A
    31350-323AF
"""
# And the ones only some languages' voices have no sound for, measured the same way: alone,
# eSpeak's English says nothing for the okina (U+02BB), and Spanish and Hindi nothing for the
# three-quarters sign. Hindi reads Devanagari digits, and the other languages don't. The Chinese
# voices skip every rare Chinese character (they read only U+4E00 to U+9FFF).
_DEVANAGARI_DIGITS = "0966-096F"
_FULLWIDTH_DIGITS = "FF10-FF19"
_SILENT_ALSO = {
    "en": f"02BB {_DEVANAGARI_DIGITS} {_FULLWIDTH_DIGITS}",
    "es": f"00BE {_DEVANAGARI_DIGITS} {_FULLWIDTH_DIGITS}",
    "fr": f"{_DEVANAGARI_DIGITS} {_FULLWIDTH_DIGITS}",
    "it": f"{_DEVANAGARI_DIGITS} {_FULLWIDTH_DIGITS}",
    "pt": f"{_DEVANAGARI_DIGITS} {_FULLWIDTH_DIGITS}",
    "hi": f"00BE {_FULLWIDTH_DIGITS}",
    "zh": _RARE_HAN_TABLE,
}


_SILENT = _ranges(_SILENT_RANGES)
_SILENT_STARTS = [first for first, _ in _SILENT]
_SILENT_EXTRA = {language: _ranges(table) for language, table in _SILENT_ALSO.items()}


def silent_letters(language: str | None = None) -> list[tuple[int, int]]:
    """The code point ranges eSpeak NG has no sound for, for a voice reading ``language``
    (``None``: the ones no voice has a sound for)."""
    return sorted(_SILENT + _SILENT_EXTRA.get(language or "", []))


def _silent(character: str, language: str | None) -> bool:
    code = ord(character)
    index = bisect.bisect_right(_SILENT_STARTS, code) - 1
    if index >= 0 and code <= _SILENT[index][1]:
        return True
    return any(first <= code <= last for first, last in _SILENT_EXTRA.get(language or "", ()))


def has_no_sound(text: str, language: str | None = None) -> bool:
    """True if ``text`` has letters or digits but a voice reading ``language`` has no sound
    for any of them, so it would get nothing to say. ``None`` (the voice isn't known) counts
    only the letters no voice has a sound for."""
    found = False
    for character in text:
        if character.isalnum():
            if character < "¾" or not _silent(character, language):
                return False
            found = True
    return found
