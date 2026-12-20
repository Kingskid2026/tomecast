"""The eSpeak NG measurements behind tomecast.marks, the pronunciation lists and text prep's
spelled-out letters, re-checked.

Opt-in: run with ``uv run pytest -m integration``. It uses the eSpeak NG build Tomecast
downloads into its data folder, and is skipped when that isn't installed. Phonemes only,
through eSpeak's own C library: no audio, no network, no graphics card. If the eSpeak pin
moves, these say whether the choices made from these measurements still hold.
"""

from __future__ import annotations

import ctypes
import subprocess
import sys
from collections.abc import Callable
from functools import cache

import pytest

from tomecast.downloads import data_dir, local_path
from tomecast.manifest import ESPEAK_NG
from tomecast.marks import APOSTROPHE_LIKE, speakable
from tomecast.textprep import TextPrep

pytestmark = pytest.mark.integration

_SYNCHRONOUS = 0x02  # AUDIO_OUTPUT_SYNCHRONOUS: nothing is played
_UTF8 = 1  # espeakCHARS_UTF8
_IPA = 0x02  # phonemes as IPA


@cache
def _espeak() -> Callable[[str], str] | None:
    """eSpeak's phonemes for a text (American English), or None if it isn't installed."""
    folder = local_path(ESPEAK_NG, data_dir()) / "espeakng_loader"
    if not (folder / "libespeak-ng.so.1").is_file():
        return None
    library = ctypes.CDLL(str(folder / "libespeak-ng.so.1"))
    library.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    library.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
    library.espeak_TextToPhonemes.restype = ctypes.c_char_p
    library.espeak_TextToPhonemes.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_int,
        ctypes.c_int,
    ]
    if library.espeak_Initialize(_SYNCHRONOUS, 0, str(folder).encode(), 0) <= 0:
        return None
    if library.espeak_SetVoiceByName(b"en-us") != 0:
        return None

    def phonemes(text: str) -> str:
        buffer = ctypes.create_string_buffer(text.encode())
        pointer = ctypes.c_void_p(ctypes.addressof(buffer))
        clauses = []
        while pointer.value:  # one clause per call; eSpeak moves the pointer on
            clause = library.espeak_TextToPhonemes(ctypes.byref(pointer), _UTF8, _IPA)
            if clause:
                clauses.append(clause.decode())
        return " ".join(clauses)

    return phonemes


@pytest.fixture
def phonemes() -> Callable[[str], str]:
    found = _espeak()
    if found is None:
        pytest.skip("Tomecast's eSpeak NG isn't installed (convert a book once to get it)")
    return found


@pytest.mark.parametrize("mark", list(APOSTROPHE_LIKE))
def test_each_mark_spells_its_word_out_until_it_is_an_apostrophe(
    phonemes: Callable[[str], str], mark: str
) -> None:
    word = f"ka{mark}ta"
    assert " " in phonemes(word)  # read out letter by letter, the mark by name
    assert " " not in phonemes(speakable(word))  # one word again


def test_the_okina_and_real_apostrophes_are_read_as_intended(
    phonemes: Callable[[str], str],
) -> None:
    for word in ("Hawaiʻi", "Hawai'i", "Hawai‘i", "Hawai’i"):
        assert phonemes(word) == "həwˈaɪiː", word


def test_an_apostrophe_usually_reads_better_than_dropping_the_mark(
    phonemes: Callable[[str], str],
) -> None:
    assert phonemes(speakable("Ilʹich")) == "ˈɪlɪtʃ"
    assert phonemes("Ilich") == "ˈɪlɪx"
    assert phonemes(speakable("Iʼm")) == "aɪm"
    assert phonemes("Im") == "ˈɪm"
    # The known exception: after a lone first letter, that letter is said by name.
    assert phonemes(speakable("Kʼicheʼ")) == "kˈeɪˈɪtʃ"


def test_ipa_is_read_out_by_name_and_the_respelling_is_not(
    phonemes: Callable[[str], str],
) -> None:
    assert "stɹˈɛs" in phonemes("ʃɪˈvɔːn")  # "...stress..."
    assert phonemes("shi-vawn") == "ʃivˈɔːn"  # the example every message gives


def test_text_prep_spells_out_letters_that_espeak_reads_as_letters(
    phonemes: Callable[[str], str],
) -> None:
    # TP-03: "a.m." and "A.D." were respelled "ay em" and "ay dee", which eSpeak reads as
    # "eye em" and "eye dee". "eh" is the letter A's name.
    assert phonemes("ay") == "ˈaɪ"
    assert phonemes("eh") == "ˈeɪ"
    prep = TextPrep.for_language("en")
    assert phonemes(prep.body("We left at 10 a.m.")) == "wiː lˈɛft æt tˈɛn ˈeɪ ˈɛm"
    assert phonemes(prep.body("We left at 3 p.m.")) == "wiː lˈɛft æt θɹˈiː pˈiː ˈɛm"
    assert phonemes(prep.body("in 476 A.D.")).endswith("ˈeɪ dˈiː")
    assert phonemes(prep.body("in 44 B.C.")).endswith("bˈiː sˈiː")


# --- Text eSpeak NG 1.52 crashes on --------------------------------------------------------
#
# Each crasher is run in a child process of its own, since a crash ends the process: an abort
# ("stack smashing detected") or a segmentation fault. The child leaves no core dump.

_CHILD = """
import ctypes, sys
if sys.platform == "linux":
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE 0: a crash leaves no core dump
folder, voice, text = sys.argv[1:4]
library = ctypes.CDLL(folder + "/libespeak-ng.so.1")
library.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
library.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
library.espeak_TextToPhonemes.restype = ctypes.c_char_p
library.espeak_TextToPhonemes.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int
]
assert library.espeak_Initialize(0x02, 0, folder.encode(), 0) > 0
assert library.espeak_SetVoiceByName(voice.encode()) == 0, voice
for mode in (0x02, 0x02 | ord("^") << 8):  # IPA, and with the tie Kokoro's G2P asks for
    buffer = ctypes.create_string_buffer(text.encode())
    pointer = ctypes.c_void_p(ctypes.addressof(buffer))
    while pointer.value:
        library.espeak_TextToPhonemes(ctypes.byref(pointer), 1, mode)
print("read")
"""

# eSpeak's name for each voice language Tomecast ships, and the language text prep is given.
_VOICES = {
    "en-us": "en",
    "en": "en-GB",  # British English: eSpeak's "en" voice
    "hi": "hi",
    "ja": "ja",
    "cmn": "zh",
    "es": "es",
    "fr": "fr",
    "it": "it",
    "pt-br": "pt-BR",
}

# Each with a voice it crashed in, measured with eSpeak NG 1.52 on this text as written.
_CRASHERS = [
    ("यह पार्किंग🅿 है।", "hi"),
    ("안녕🅿 친구", "hi"),
    ("नमस्ते🅿️", "hi"),
    ("🅿नमस्तेα", "hi"),
    ("北京🅿P", "hi"),
    ("🅱서울α", "en-us"),
    ("🅰ලංකාα", "fr"),
    ("🅾हिंदीα", "es"),
    ('"-नमस्ते', "en-us"),
    ("(-पार्किंग)", "cmn"),
    ("★-पार्किंग है", "ja"),
    ("Hello. ★-かな", "hi"),
    ("He said. “-नमस्ते”", "pt-br"),
    ("€-北京", "hi"),
    ("x, ,-park-नमस्ते", "es"),
    ("①-पार्किंग", "it"),
    ("⑮-㈲", "hi"),
    # Between the sign and the hyphen, characters eSpeak doesn't take for a space.
    ("★️-नमस्ते", "en-us"),
    ("#\u20e3-नमस्ते", "fr"),
    ("★\u200b-नमस्ते", "en-us"),
    ('वह बोला, "\u00a0-नमस्ते"', "en-us"),
    ("«\u202f-かな", "hi"),
    ("Hello. \u2007-北京", "hi"),
    # Before the hyphen, a character eSpeak doesn't join to it; after it, a Latin letter it
    # doesn't know.
    ("x\u0301-नमस्ते", "ja"),
    ("\u0483-नमस्ते", "en-us"),
    ('"¹-नमस्ते', "en-us"),
    ("१-नमस्ते", "en-us"),
    ("٠-नमस्ते", "en-us"),
    ("★-Ḁḁ", "hi"),
]


def _reads(folder: str, voice: str, text: str) -> bool:
    """True if eSpeak reads ``text`` in ``voice`` to the end, in a child process."""
    child = subprocess.run(
        [sys.executable, "-c", _CHILD, folder, voice, text],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    return child.returncode == 0 and child.stdout.strip() == "read"


@pytest.fixture
def espeak_folder() -> str:
    if _espeak() is None:
        pytest.skip("Tomecast's eSpeak NG isn't installed (convert a book once to get it)")
    return str(local_path(ESPEAK_NG, data_dir()) / "espeakng_loader")


@pytest.mark.parametrize(("written", "voice"), _CRASHERS)
def test_espeak_still_crashes_on_the_text_as_written(
    espeak_folder: str, written: str, voice: str
) -> None:
    """If this fails, the pinned eSpeak no longer crashes here, and text prep's guard
    (tomecast.marks: enclosed letters, hyphens_spaced) may no longer be needed."""
    assert not _reads(espeak_folder, voice, written)


@pytest.mark.parametrize("voice", list(_VOICES))
@pytest.mark.parametrize(("written", "_crashed_in"), _CRASHERS)
def test_no_voice_crashes_on_the_text_as_prepared(
    espeak_folder: str, voice: str, written: str, _crashed_in: str
) -> None:
    prepared = TextPrep.for_language(_VOICES[voice]).body(written)
    assert _reads(espeak_folder, voice, prepared), (voice, prepared)


def test_english_hyphens_after_a_full_stop_still_read_as_written(
    phonemes: Callable[[str], str],
) -> None:
    """A space after these hyphens would make eSpeak read the dots ("U dot S dot led")."""
    prep = TextPrep.for_language("en")
    assert phonemes("They called it the “U.S.- led” war.").count("dˈɑːt") == 2
    for text in (
        "They called it the “U.S.-led” war.",
        "a U.S.-backed—some say U.S.-led—coup",
        "at the a.m.-shift’s end",
        "it was “U.S.-made.”",
    ):
        assert "dˈɑːt" not in phonemes(prep.body(text)), text


def test_a_word_next_to_an_enclosed_letter_is_still_read(
    phonemes: Callable[[str], str],
) -> None:
    """Joined to the plain letter, "here" was lost: "Park Phere" is read "park feer"."""
    prep = TextPrep.for_language("en")
    assert phonemes(prep.body("Park 🅿️here")) == "pˈɑːɹk pˈiː hˈɪɹ"
    assert phonemes(prep.body("🅿️Parking only")) == "pˈiː pˈɑːɹkɪŋ ˈoʊnli"
    assert phonemes(prep.body("🅷️🅴️🅻️🅻️🅾️ world")) == "həlˈoʊ wˈɜːld"
