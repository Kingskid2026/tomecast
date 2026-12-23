"""Marks and letters that eSpeak NG reads out by name or by code, made into ones it reads.

Names and transliterations use several letters that look like an apostrophe: U+02BC for a
glottal stop or as the apostrophe itself ("Kʼicheʼ", some ebooks' "donʼt"), U+02BE and
U+02BF for the hamza and ayin of transliterated Arabic ("Qurʾān", "ʿAli"), U+02B9 and U+02BA
for the Russian soft and hard signs ("Ilʹich", "obʺyom"), and a few more. eSpeak NG 1.52
reads each of these out by name, and spells the word it sits in letter by letter: "Hawaiʼi"
was "H A W A I ejective I", and "Ilʹich" "I L letter-two-B-nine I C H". The ʻokina (U+02BB)
and the ordinary and curly apostrophes are read as intended (all four give həwˈaɪiː).

So :func:`speakable` turns these marks into an ASCII apostrophe where they touch a letter
(inside a word or at its edge). Measured with eSpeak's own phonemes (no audio), an
apostrophe usually reads as well as dropping the mark or better: "Il'ich" gives ˈɪlɪtʃ where
"Ilich" gives ˈɪlɪx, "Mar'ya" mˈɑːɹjə where "Marya" gives mˈɛɹɪə, and Olga, Kazan or Gogol
read the same either way. It is worse after a single letter at the start of a word, which
eSpeak then reads as a letter name: "K'iche'" is kˈeɪˈɪtʃ ("kay-itch") where "Kiche" is
kˈɪtʃ, and "L'vov" ˈɛlvˈɑːv where "Lvov" is ləvˈɑːv. Dropping the mark there would break
the far commoner apostrophes of a book that uses U+02BC for them ("I'm" is aɪm but "Im" is
ˈɪm; "O'Brien" and "d'Artagnan" lose a letter name too), and a letter name is still far
better than the whole word spelled out, so it stays an apostrophe.

A mark standing on its own, as in a transliteration table ("ʾ  hamza"), is left as it is:
it is the only thing to say there, and an apostrophe would say nothing at all. So is a mark
after a lone capital letter at the end of a word, a label such as "Aʹ" (A prime) or
"Part Dʼ": as "D'" the English rules would read it as a Roman numeral ("five hundred").
Nothing else changes, and each mark becomes exactly one apostrophe, so the text keeps its
length.

Letters can be written in ways eSpeak doesn't follow either, measured the same way. A letter
eSpeak doesn't know is read out by its code, and the word it sits in is spelled out:
"Kṛṣṇa" was "K letter-1E5B letter-1E63 letter-1E47 a". :func:`normalised` evens out how a
letter is written, in every language:

* NFC: a base letter and a combining accent become the one letter. eSpeak skips a combining
  accent, so a decomposed "café" was read kˈeɪf where "café" is kæfˈeɪ.
* A zero-width space, non-joiner or joiner, a word joiner or a byte-order mark inside a word
  goes. eSpeak splits the word there: "la(U+200B)zy" was read "la zy" (lˌæ zˈaɪ). Elsewhere
  it says nothing for them, so they stay.
* Compatibility letters become plain ones (NFKC, for these only): fullwidth letters and digits
  ("ＡＢＣ"), mathematical letters and digits ("𝐀", "𝔄", "ℝ"), circled letters ("ⓐ"), Roman
  numeral signs ("Ⅻ" is "XII"), the ligatures ("ﬃ"), the long s "ſ", "ŉ", the one-letter
  digraphs ("ǅ", "ǈ") and the Greek letters of maths ("ϑ", "ϕ", "ϖ", "ϵ"). eSpeak reads each
  of these letters out by code, and says nothing at all for those digits. Others are left as
  written: fullwidth punctuation ends a sentence in Chinese, numbers in circles are the English
  rules' job, "µ" is read "micro" and "ℹ" "information".
* The letters of the Enclosed Alphanumeric Supplement (U+1F100 to U+1F1FF) become plain
  capitals too: squared ("🄰"), negative circled ("🅐") and negative squared ("🅰", "🅿")
  letters, and the squared, circled and raised abbreviations ("🅋" is "MV", "🄭" "CD"). A
  variation selector after one (as in "🅿️") goes with it. eSpeak NG 1.52 counts these as
  letters, so one joins the word it touches, and then it can crash: "पार्किंग🅿" makes the
  Hindi voice abort ("stack smashing detected"), and "🅱서울α" every voice. Away from a word
  they are read out by code ("letter 1F150"), or by an emoji name that rarely fits a book
  ("🅰" is "A button, blood type"). A run of them becomes one word ("🅷🅴🅻🅻🅾" is "HELLO"),
  set apart by a space from any letter or digit next to it ("पार्किंग P", "Park P here"), so
  it never joins a word: joined, eSpeak can crash on a word of another script, and a Latin
  word changes ("Park Phere" was read "park feer"). In a fuzz of every voice Tomecast ships,
  nothing crashed once they were written this way.

eSpeak NG 1.52 also crashes (a segmentation fault or an abort) on a hyphen-minus it doesn't
join to the character before it, when a word of another script follows in the same word:
every voice on '"-नमस्ते', "(-पार्किंग)", "★️-नमस्ते", '"(U+00A0)-नमस्ते' or "①-पार्किंग",
and the Hindi voice on "Hello. ★-かな", "€-北京" or "★-Ḁḁ". It joins a hyphen to an ASCII
letter or digit, a Devanagari letter or vowel sign, and a letter of Latin-1, Latin
Extended-A, Greek, Cyrillic, kana, CJK or Hangul. Anything else may crash it: a sign, a
variation selector or keycap, a zero-width character, a no-break space (which eSpeak doesn't
take for a space), a superscript digit, a digit of another script ("٠", "९"), a mark outside
Devanagari, and the letters of many other scripts. After the hyphen, no character of ASCII,
Latin-1, Latin Extended-A or General Punctuation ever crashed it, but those of most other
scripts did, in one voice or another. A space after the hyphen avoids it, and eSpeak reads
the hyphen the same ('"- नमस्ते').
:func:`hyphens_spaced` adds one after each such hyphen that has a character of another
script after it in the same word. English is left as written: curly quotes, dashes and the
byte-order mark don't count, so "“U.S.-led”" keeps its hyphen joined (with a space eSpeak
reads "U dot S dot led"). Text prep runs it last, on the text that goes to the voice.

:func:`folded` is for English text. eSpeak's English knows the accented letters of Latin-1
and Latin Extended-A (é ü ñ ç å ø ł ő š...): it reads them in a word, and names them on their
own. It doesn't know those of Latin Extended Additional, which transliterations and
Vietnamese use (ṛ ṣ ṇ ḥ ṭ ḍ ẓ ḷ ễ ạ), or polytonic Greek (ἀ ὁ ῥ ᾳ), and reads them out by code
wherever they are. The accented letters of Latin Extended-B (the pinyin ǎ ǐ ǒ ǔ ǚ, ǫ, ș ț, ơ
ư) it reads in a word, but by code on their own. Each of these becomes its base letter, with
the accents dropped: "Krsna" is kˌeɪˈɑːɹsnˈɑː, "Nguyen" nˈuːjɛn, "Muhammad" məhˈæmɪd. Greek
becomes plain Greek letters, which eSpeak reads by name. The letters it knows stay as they
are, since without the accent they would sound different ("café" is kæfˈeɪ, "cafe" kˈæfeɪ).
"Ǯ" and "ǯ" stay too: their base letter, ʒ, is read out by code as well.
"""

from __future__ import annotations

import re
import unicodedata

# Each of these is read out by name, and spells its word out, in eSpeak NG 1.52 (en-us).
APOSTROPHE_LIKE = (
    "ʹ"  # ʹ modifier letter prime: the Russian soft sign in transliteration
    "ʺ"  # ʺ modifier letter double prime: the Russian hard sign
    "ʼ"  # ʼ modifier letter apostrophe: a glottal stop or an ejective, or an apostrophe
    "ʽ"  # ʽ modifier letter reversed comma: rough breathing, Armenian aspiration
    "ʾ"  # ʾ modifier letter right half ring: the Arabic hamza or Hebrew aleph
    "ʿ"  # ʿ modifier letter left half ring: the Arabic ayin
    "ˮ"  # ˮ modifier letter double apostrophe (Nenets)
    "Ꞌ"  # Ꞌ latin capital letter saltillo: a glottal stop in some Mexican languages
    "ꞌ"  # ꞌ latin small letter saltillo
)

_MARKS = re.compile(f"[{APOSTROPHE_LIKE}]+")


def _is_letter(character: str) -> bool:
    return character.isalpha() and character not in APOSTROPHE_LIKE


def _lone_capital(text: str, index: int) -> bool:
    """True if ``text[index]`` is a capital letter that is a word on its own so far."""
    return text[index].isupper() and (index == 0 or not _is_letter(text[index - 1]))


def speakable(text: str) -> str:
    """``text`` with every apostrophe-like mark eSpeak would read out by name turned into an
    ASCII apostrophe where it touches a letter: ``"Qurʾān"`` -> ``"Qur'ān"``,
    ``"Siobhanʼs"`` -> ``"Siobhan's"``. A mark (or a run of them) with no letter on either
    side is left as it is, and so is one whose only letter is a lone capital before it
    (``"Aʹ"``); everything else is too. The result is as long as ``text``."""

    def replace(match: re.Match[str]) -> str:
        start, end = match.span()
        before = start > 0 and _is_letter(text[start - 1])
        after = end < len(text) and _is_letter(text[end])
        if not (before or after) or (not after and _lone_capital(text, start - 1)):
            return match.group()
        return "'" * (end - start)

    return _MARKS.sub(replace, text)


# Zero-width characters eSpeak NG splits a word at: zero-width space, non-joiner and joiner, the
# word joiner and the byte-order mark (once a zero-width no-break space).
ZERO_WIDTH = "\u200b\u200c\u200d\u2060\ufeff"
_ZERO_WIDTH = re.compile(f"[{ZERO_WIDTH}]+")

# Those of them that only ever say "no line break here": the word joiner, and the byte-order mark
# in its old use. The others also shape a script's letters or join an emoji, so they stay.
_WORD_JOINERS = re.compile("[\u2060\ufeff]+")


def without_word_joiners(text: str) -> str:
    """``text`` without U+2060 and U+FEFF, which have no width and no sound: Standard Ebooks put
    them around a dash ("1914\u2060\u2013\u20601918"). :func:`normalised` has taken out those
    between two letters, and eSpeak reads the rest the same without them, so no two words are
    joined that it reads apart. A text with nothing else in it is left as it is, so it stays a
    pause, and is not an empty paragraph."""
    found = _WORD_JOINERS.sub("", text)
    return found if found.strip() else text


# Compatibility letters and digits eSpeak NG reads out by code or not at all, made plain
# (NFKC): (decomposition kind, first, last). Only those whose plain form is letters or digits
# count, so fullwidth punctuation (！，？), which ends a sentence in Chinese, stays.
_COMPATIBILITY_RANGES = (
    ("<wide>", 0xFF10, 0xFF5A),  # fullwidth digits and letters: ０ ＡＢＣ ａ
    ("<font>", 0x1D400, 0x1D7FF),  # mathematical letters and digits: 𝐀 𝔄 𝒜 𝛂 𝟏
    ("<font>", 0x2100, 0x214F),  # letters in a font among the letterlike symbols: ℂ ℝ ℓ ℏ ⅅ
    ("<circle>", 0x24B6, 0x24E9),  # circled letters: Ⓐ ⓐ (numbers in circles are the rules')
    ("<compat>", 0x2160, 0x217F),  # Roman numeral signs: Ⅻ ⅻ
    ("<compat>", 0xFB00, 0xFB06),  # ligatures: ﬀ ﬁ ﬂ ﬃ ﬄ ﬅ ﬆ (ﬃ and ﬄ are read by code)
)
_COMPATIBILITY_LETTERS = (
    "ŉ"  # Afrikaans 'n, as ʼn: an apostrophe and n, once speakable() has run
    "ſ"  # the long s of old books
    "ǄǅǆǇǈǉǊǋǌǱǲǳ"  # one-letter digraphs (Croatian, Serbian): DŽ Lj Nj Dz
    "ϐϑϒϕϖϰϱϲϵϹ"  # Greek letters as maths symbols: β θ Υ φ π κ ρ ς ε Σ
)
_KEPT_AS_WRITTEN = "ℹ"  # the information sign, which eSpeak reads as "information"


def _compatibility_table() -> dict[int, str]:
    characters = [
        chr(code)
        for kind, first, last in _COMPATIBILITY_RANGES
        for code in range(first, last + 1)
        if unicodedata.decomposition(chr(code)).startswith(kind + " ")
    ]
    table = {}
    for character in [*characters, *_COMPATIBILITY_LETTERS]:
        plain = unicodedata.normalize("NFKC", character)
        if character not in _KEPT_AS_WRITTEN and all(c.isalnum() for c in plain):
            table[ord(character)] = plain  # "ŉ" is "ʼn", and ʼ is a modifier letter
    return table


_COMPATIBLE = _compatibility_table()

# The letters of the Enclosed Alphanumeric Supplement, as plain letters: those whose plain
# form (NFKC) is letters ("🄰" is "A", "🅋" "MV", "🄭" "CD"), and the negative circled and
# squared letters, which have none ("🅐", "🅰", "🅿", and "🆊", a crossed-out P).
_ENCLOSED_BLOCK = (0x1F100, 0x1F1FF)
_NEGATIVE_LETTER = re.compile(r"(?:CROSSED )?NEGATIVE (?:CIRCLED|SQUARED) LATIN CAPITAL LETTER (.)")
_VARIATION_SELECTORS = "\ufe0e\ufe0f"  # text and emoji presentation: "🅿️" is "🅿" and U+FE0F


def _enclosed_table() -> dict[str, str]:
    table = {}
    for code in range(_ENCLOSED_BLOCK[0], _ENCLOSED_BLOCK[1] + 1):
        character = chr(code)
        kind = unicodedata.decomposition(character).split(" ")[0]
        plain = unicodedata.normalize("NFKC", character)
        negative = _NEGATIVE_LETTER.fullmatch(unicodedata.name(character, ""))
        if kind in ("<circle>", "<square>", "<super>") and plain.isalnum():
            table[character] = plain
        elif negative:
            table[character] = negative[1]
    return table


ENCLOSED_LETTERS = _enclosed_table()
# A run of enclosed letters, each with the variation selector that may follow it.
_ENCLOSED = re.compile(f"(?:[{''.join(ENCLOSED_LETTERS)}][{_VARIATION_SELECTORS}]?)+")


def _set_apart(character: str, *, before: bool) -> bool:
    """True if a run of enclosed letters next to ``character`` needs a space between them: any
    letter or digit, or before the run, a mark (the "े" that ends "नमस्ते", or a variation
    selector). A mark after the run is its own accent, and stays on it."""
    return character.isalnum() or (before and unicodedata.category(character).startswith("M"))


def _plain_enclosed(text: str) -> str:
    """``text`` with each run of enclosed letters as their plain letters (see
    :data:`ENCLOSED_LETTERS`), set apart by a space from a letter or digit next to it, so no
    word it touches changes: ``"पार्किंग🅿️"`` -> ``"पार्किंग P"``, ``"Park 🅿️here"`` -> ``"Park
    P here"``, ``"🅷️🅴️🅻️🅻️🅾️"`` -> ``"HELLO"``."""

    def plain(match: re.Match[str]) -> str:
        start, end = match.span()
        before = " " if start > 0 and _set_apart(text[start - 1], before=True) else ""
        after = " " if end < len(text) and _set_apart(text[end], before=False) else ""
        letters = "".join(ENCLOSED_LETTERS.get(character, "") for character in match.group())
        return before + letters + after

    return _ENCLOSED.sub(plain, text)


# A run of text that eSpeak reads as one word: Python's whitespace splits it, except the
# no-break spaces (U+00A0, U+2007, U+202F) and the separators U+001C to U+001F, which eSpeak
# doesn't count as spaces.
_UNSPACED = re.compile(r"(?:[^\s]|[\x1c-\x1f\xa0\u2007\u202f])+")


# The blocks whose letters a hyphen-minus can follow (see _joins_hyphen): Latin-1 and Latin
# Extended-A, Greek, Cyrillic, Hiragana and Katakana, CJK ideographs and Hangul syllables.
_LETTERS_BEFORE_A_HYPHEN = (
    (0x00C0, 0x017F),
    (0x0370, 0x03FF),
    (0x0400, 0x04FF),
    (0x3041, 0x30FF),
    (0x4E00, 0x9FFF),
    (0xAC00, 0xD7A3),
)


def _joins_hyphen(character: str) -> bool:
    """True for a character that a hyphen-minus can follow without crashing eSpeak NG 1.52,
    whatever comes after it: an ASCII letter or digit, a Devanagari letter or vowel sign
    ("धीरे-धीरे"), or a letter of Latin-1, Latin Extended-A, Greek, Cyrillic, kana, CJK or
    Hangul. Anything else may crash it: a sign, a no-break space, a variation selector, a
    superscript digit, a digit of another script ("९", "٠"), a mark outside Devanagari
    ("x\u0301", the Cyrillic titlo), and the letters of many other scripts (Myanmar, Thai,
    Bengali...). Measured by fuzzing eSpeak's library in every voice Tomecast ships."""
    if character.isascii():
        return character.isalnum()
    code = ord(character)
    if 0x0900 <= code <= 0x097F:  # Devanagari, but not its digits or its full stops
        return character.isalpha() or unicodedata.category(character).startswith("M")
    return character.isalpha() and any(
        low <= code <= high for low, high in _LETTERS_BEFORE_A_HYPHEN
    )


def _harmless_after(character: str) -> bool:
    """True for a character that never made eSpeak NG 1.52 crash after such a hyphen: ASCII,
    Latin-1 and Latin Extended-A, the combining accents, General Punctuation (curly quotes,
    dashes, the zero-width characters), the byte-order mark, the variation selectors and the
    keycap. A letter or sign of any other script ("न", "か", "北", "Ω", "Ḁ", "😀") may."""
    code = ord(character)
    return (
        code < 0x180
        or 0x300 <= code <= 0x36F
        or 0x2000 <= code <= 0x206F
        or character in "\ufeff\ufe0e\ufe0f\u20e3"
    )


def hyphens_spaced(text: str) -> str:
    """``text`` with a space after each hyphen-minus that eSpeak NG 1.52 could crash on: one
    that doesn't come right after a plain letter or digit (see :func:`_joins_hyphen`) and
    comes before a character of another script later in the same word (up to the next
    space): ``'"-नमस्ते'`` -> ``'"- नमस्ते'``, ``"★️-中"`` -> ``"★️- 中"``, ``",-park-नमस्ते"``
    -> ``",- park-नमस्ते"``, while ``"धीरे-धीरे"`` stays as it is. eSpeak reads the hyphen
    the same either way. A word with nothing but ASCII, Latin-1, Latin Extended-A and punctuation
    after the hyphen is left as it is, so English reads as written (``"“U.S.-led”"``).
    Nothing else changes, and nothing is removed."""

    def spaced(match: re.Match[str]) -> str:
        word = match.group()
        if "-" not in word:
            return word
        # The last character that can make a hyphen before it crash.
        last = max(
            (i for i, character in enumerate(word) if not _harmless_after(character)), default=0
        )
        pieces = []
        for index, character in enumerate(word):
            pieces.append(character)
            if (
                character == "-"
                and 0 < index < last
                and word[index + 1] != "-"
                and not _joins_hyphen(word[index - 1])
            ):
                pieces.append(" ")
        return "".join(pieces)

    return _UNSPACED.sub(spaced, text)


# Where the accented letters that eSpeak NG's English reads out by code are (measured on their
# own, and at the start, in the middle and at the end of a word): Latin Extended-B from Ơ (ǎ ǐ
# ǒ ǔ ǚ ǫ ș ț ơ ư, by code on their own), Latin Extended Additional (ṛ ṣ ṇ ḥ ễ, by code
# anywhere) and Greek Extended (polytonic Greek: ἀ ὁ ῥ ᾳ). Of the Greek block's own accented
# letters, eSpeak reads all but these three.
_FOLDED_BLOCKS = ((0x01A0, 0x024F), (0x1E00, 0x1EFF), (0x1F00, 0x1FFF))
_FOLDED_LETTERS = "\u0390\u03d3\u03d4"  # ΐ, and ϓ ϔ (whose base letter ϒ is a symbol's)
# Their base letter, ʒ, is an IPA letter that eSpeak reads out by code too.
_NOT_FOLDED = "Ǯǯ"


def _base_letter(character: str) -> str:
    """``character`` without its accents, as a plain letter: "ṛ" -> "r", "ἄ" -> "α"."""
    decomposed = unicodedata.normalize("NFD", character)
    base = "".join(c for c in decomposed if not unicodedata.combining(c))
    return base.translate(_COMPATIBLE)  # "ẛ" is a long s with a dot: "ſ", which is "s"


def _folded_table() -> dict[int, str]:
    characters = [chr(code) for first, last in _FOLDED_BLOCKS for code in range(first, last + 1)]
    table = {}
    for character in [*characters, *_FOLDED_LETTERS]:
        if (
            unicodedata.category(character).startswith("L")
            and unicodedata.normalize("NFC", character) == character  # what normalised() leaves
            and unicodedata.normalize("NFD", character) != character  # a letter with accents
            and character not in _NOT_FOLDED
        ):
            table[ord(character)] = _base_letter(character)
    return table


_FOLDED = _folded_table()


def _in_word(character: str) -> bool:
    """True for a letter, a digit or a combining mark (an accent, or a Devanagari virama)."""
    return character.isalnum() or unicodedata.category(character).startswith("M")


def normalised(text: str) -> str:
    """``text`` with its letters written the way eSpeak NG reads them, in any language: in NFC
    (a letter and its combining accent as one letter), without zero-width characters inside
    a word (``"la\\u200bzy"`` -> ``"lazy"``), and with compatibility letters plain
    (``"ＡＢＣ"`` -> ``"ABC"``, ``"Ⅻ"`` -> ``"XII"``, ``"𝐀"`` -> ``"A"``), enclosed letters too
    (``"पार्किंग🅿"`` -> ``"पार्किंग P"``). Every letter and digit is kept: a compatibility or
    enclosed letter becomes one or more letters or digits."""
    text = unicodedata.normalize("NFC", text)

    def joined(match: re.Match[str]) -> str:
        start, end = match.span()
        inside = start > 0 and end < len(text) and _in_word(text[start - 1])
        return "" if inside and _in_word(text[end]) else match.group()

    text = _ZERO_WIDTH.sub(joined, text)
    # Again after the compatibility and enclosed letters, which may now take an accent that
    # follows them.
    return unicodedata.normalize("NFC", _plain_enclosed(text.translate(_COMPATIBLE)))


def folded(text: str) -> str:
    """``text`` (English, after :func:`normalised`) with every letter eSpeak NG's English reads
    out by code as its base letter: ``"Kṛṣṇa"`` -> ``"Krsna"``, ``"Nguyễn"`` -> ``"Nguyen"``,
    ``"ἀρετή"`` -> ``"αρετή"``. The letters it reads as letters (é ü ñ ç å ø...) stay. Each
    letter becomes one letter, so no word is lost, split or joined."""
    return text.translate(_FOLDED)
