"""The eSpeak NG measurements behind tomecast.marks.normalised and folded, re-checked.

Opt-in, like tests/test_espeak_marks.py (whose eSpeak it uses): run with ``uv run pytest -m
integration``. Phonemes only, through eSpeak's own C library: no audio, no network, no
graphics card. eSpeak reads a letter it doesn't know out by its code ("letter 1E5B"), which
shows in its phonemes as the word "letter". If the eSpeak pin moves, these say whether the
letters text prep changes are still the ones it can't read, and the ones it keeps still the
ones it can.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

import pytest
from test_espeak_marks import _espeak

from tomecast.marks import _COMPATIBLE, _FOLDED, ZERO_WIDTH, folded, normalised

pytestmark = pytest.mark.integration

_BY_CODE = re.compile(r"l[ˈˌ]?ɛɾɚ")  # "letter", as in "letter 1E5B"


@pytest.fixture
def phonemes() -> Callable[[str], str]:
    found = _espeak()
    if found is None:
        pytest.skip("Tomecast's eSpeak NG isn't installed (convert a book once to get it)")
    return found


def _read_by_code(phonemes: Callable[[str], str], letter: str) -> bool:
    """True if eSpeak reads ``letter`` out by code anywhere: on its own, or at the start, in
    the middle or at the end of a word."""
    places = (letter, f"{letter}ta", f"ka{letter}ta", f"ka{letter}", f"The {letter} was here.")
    return any(_BY_CODE.search(phonemes(text)) for text in places)


def test_every_folded_letter_is_read_by_code_and_its_base_letter_is_not(
    phonemes: Callable[[str], str],
) -> None:
    assert not [chr(code) for code in _FOLDED if not _read_by_code(phonemes, chr(code))]
    assert not [base for base in set(_FOLDED.values()) if _read_by_code(phonemes, base)]


def test_the_accented_letters_english_knows_are_not_folded(
    phonemes: Callable[[str], str],
) -> None:
    known = [
        chr(code)
        for code in range(0x00C0, 0x0180)
        if unicodedata.category(chr(code)).startswith("L")
        and unicodedata.normalize("NFD", chr(code)) != chr(code)
    ]
    assert not [letter for letter in known if _read_by_code(phonemes, letter)]
    assert folded("".join(known)) == "".join(known)
    assert phonemes("café") == "kæfˈeɪ"  # the accent says how it sounds: "cafe" is not that


def test_every_compatibility_letter_is_read_by_code_or_not_at_all(
    phonemes: Callable[[str], str],
) -> None:
    for code, plain in _COMPATIBLE.items():
        character = chr(code)
        if plain.isdigit():
            assert phonemes(f"Room {character}") == phonemes("Room"), character  # silent
        elif character not in "ﬀﬁﬂﬅﬆ":  # the ligatures eSpeak reads are made plain alike
            assert _read_by_code(phonemes, character), character
    unreadable_anyway = {"ı", "ȷ", "Ϝ", "ϝ"}  # from four rare maths letters: no worse
    assert not [
        plain
        for plain in set(_COMPATIBLE.values())
        if plain not in unreadable_anyway and _read_by_code(phonemes, plain)
    ]


def test_a_zero_width_character_inside_a_word_splits_it_until_it_goes(
    phonemes: Callable[[str], str],
) -> None:
    for mark in ZERO_WIDTH.replace("\u200c", ""):  # the non-joiner happens not to split it
        assert phonemes(f"la{mark}zy") == "lˌæ zˈaɪ"
        assert phonemes(normalised(f"la{mark}zy")) == "lˈeɪzi"
    for mark in ZERO_WIDTH:  # at the edge of a word it is silent, so it stays
        assert phonemes(f"lazy{mark} dog") == phonemes("lazy dog")


def test_a_decomposed_accent_is_skipped_until_it_is_composed(
    phonemes: Callable[[str], str],
) -> None:
    assert phonemes("cafe\u0301") == "kˈeɪf"
    assert phonemes(normalised("cafe\u0301")) == "kæfˈeɪ"
