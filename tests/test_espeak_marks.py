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

from tomecast.book import Book, Chapter
from tomecast.cleanup import clean
from tomecast.downloads import data_dir, local_path
from tomecast.manifest import ESPEAK_NG
from tomecast.marks import APOSTROPHE_LIKE, speakable
from tomecast.ocr_latex import _MULTI_WORD, _SYMBOLS, plain_text, raised_as_text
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


# The characters tomecast.ocr_latex writes for the OCR model's LaTeX that eSpeak says nothing
# for, on purpose: a book's marks for its notes and lists ("†", "‡", "•"), which are just as
# silent in a book typed as text, and the prime, written only after a number (text prep reads
# "5" with a prime as feet or minutes; elsewhere it's the word).
_SILENT_ON_PURPOSE = frozenset("†‡•′")


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name, value in _SYMBOLS.items()
        if not value.isascii() and value not in _SILENT_ON_PURPOSE
    ),
)
def test_each_symbol_written_for_the_ocr_models_latex_is_spoken(
    phonemes: Callable[[str], str], name: str
) -> None:
    prep = TextPrep.for_language("en")
    assert phonemes(prep.body(f"a {_SYMBOLS[name]} b")) != phonemes("a b")


@pytest.mark.parametrize(
    ("reply", "said"),
    [
        ("\\(\\sqrt[4]{2}\\)", "ɹˈuːt fˈɔːɹ ʌv tˈuː"),  # it was "two"
        ("\\(f^{\\prime}(x)\\)", "ˈɛf pɹˈaɪm ˈɛks"),  # it was "f x"
        ("\\(a \\mid b\\)", "bˈɑːɹ"),
        ("\\(\\|v\\|\\)", "dˈʌbəl bˈɑːɹ vˈiː dˈʌbəl bˈɑːɹ"),
        ("\\(f \\circ g\\)", "kəmpˈoʊzd wɪð"),
        ("we may class them among \\(\\hat{a}\\) priori", "ɐ pɹaɪˈɔːɹi"),
        ("at the Reverend's at 9.30\\(\\frac{1}{2}\\).", "nˈaɪn θˈɜːɾi ænd ɐ hˈæf"),
        # A minus, which a hyphen wasn't ("x two three x", "two to three", "n one").
        ("\\[ x^{3}+x^{2}-3x+9=0. \\]", "skwˈɛɹd mˈaɪnəs θɹˈiː ˈɛks"),
        ("\\(2-3=-1\\)", "tˈuː mˈaɪnəs θɹˈiː ˈiːkwəlz mˈaɪnəs wˌʌn"),
        ("\\(n - 1\\)", "ˈɛn mˈaɪnəs wˌʌn"),
        ("\\(x - \\alpha_{1}\\)", "ˈɛks mˈaɪnəs ˈælfə"),
        ("\\(a - bi\\)", "mˈaɪnəs bˈaɪ"),
        # A prime after a subscript, or written as an apostrophe, which was silent.
        ("\\(c_{1}^{\\prime}x^{n-2}\\)", "sˈiː wˈʌn pɹˈaɪm ˈɛks tə ðə pˈaʊɚɹ ʌv ˈɛn mˈaɪnəs tˈuː"),
        ("\\(a_{2}'\\) is", "pɹˈaɪm ɪz"),
        ("\\(f^{'}(x)\\)", "ˈɛf pɹˈaɪm ˈɛks"),
        ("the line \\(\\overline{A'B'}\\) is equal", "ɐ pɹˈaɪm bˈiː pɹˈaɪm"),
        # The fourth review: a root next to a bracket was "square" ("√(x+1)" "square x plus
        # one"), "<" and ">" were silent, and a prime in a math font after "\\alpha" or a
        # subscript was an apostrophe, also silent.
        ("\\(\\sqrt{x+1}\\)", "ðə skwˈɛɹ ɹˈuːt ʌv ˈɛks plˈʌs wˌʌn"),
        ("\\(\\frac{1}{\\sqrt{a}}\\)", "wˈʌn slˈæʃ skwˈɛɹ ɹˈuːt ɐ"),
        ("\\(\\sqrt[3]{x+1}\\)", "ðə kjˈuːb ɹˈuːt ʌv ˈɛks plˈʌs wˌʌn"),
        ("\\( x = \\sqrt{-p} \\)", "ðə skwˈɛɹ ɹˈuːt ʌv mˈaɪnəs pˈiː"),
        ("\\(x = \\pm 2\\)", "plˈʌs ɔːɹ mˈaɪnəs tˈuː"),
        ("\\(ac > b^2\\)", "ˌeɪsˈiː ɡɹˈeɪɾɚ ðɐn bˈiː skwˈɛɹd"),
        ("\\(ac < b^2\\)", "ˌeɪsˈiː lˈɛs ðɐn bˈiː skwˈɛɹd"),
        ("\\(a \\lt b\\)", "ɐ lˈɛs ðɐn bˈiː"),
        ("\\(a \\gt b\\)", "ɐ ɡɹˈeɪɾɚ ðɐn bˈiː"),
        ("\\(n!\\)", "ˈɛn fæktˈɔːɹɪəl"),
        ("\\(\\boldsymbol{\\alpha'}\\)", "ˈælfə pɹˈaɪm"),
        ("\\(\\mathbf{x_1'}\\)", "ˈɛks wˈʌn pɹˈaɪm"),
        # Prose after a "\\(" that never closes is read as written: it was "it prime s the
        # well minus known case of O prime Brien prime s men".
        (
            "We have \\(x + 1 and then it's the well-known case of O'Brien's men.",
            "ɪts ðə wˈɛlnˈoʊn kˈeɪs ʌv oʊbɹˈaɪənz mˈɛn",
        ),
    ],
)
def test_the_ocr_models_latex_is_said_in_words(
    phonemes: Callable[[str], str], reply: str, said: str
) -> None:
    assert said in phonemes(TextPrep.for_language("en").body(plain_text(reply).text))


# The fifth review: eSpeak says nothing for "^", and text prep reads only "^" and a whole number
# right after its base. So "x^(-1)" was "x minus one", "sin ^2 x" "sin two x", and the real
# fn-scan "\\coth^{-1}2" would have been "coth to the power of minus twelve" had the bracket just
# gone. Every power is said as one now, and the top of an integral or an evaluation bracket is
# its upper limit, not a power ("∫_4^5" was "integral four to the power of five").
@pytest.mark.parametrize(
    ("reply", "said"),
    [
        ("\\(x^{-1}\\)", "ˈɛks tə ðə pˈaʊɚɹ ʌv mˈaɪnəs wˌʌn"),  # it was "x minus one"
        ("\\(10^{-6}\\)", "tˈɛn tə ðə pˈaʊɚɹ ʌv mˈaɪnəs sˈɪks"),  # "ten minus six"
        # It was "sin two x plus cos two x".
        ("\\(\\sin^{2} x + \\cos^{2} x = 1\\)", "sˈɪn skwˈɛɹd ˈɛks plˈʌs kˈɑːs skwˈɛɹd ˈɛks"),
        ("\\(\\tan^{-1} x\\)", "tˈæn tə ðə pˈaʊɚɹ ʌv mˈaɪnəs wˈʌn ˈɛks"),
        # Real fn-scan replies: an inverse function before a number, and its integrals.
        (
            "\\(\\coth^{-1}2 - \\coth^{-1}3\\)",
            # "coth" is "hyperbolic cotangent": eSpeak read it as a word, "koth".
            "hˌaɪpɚbˈɑːlɪk kˈoʊtændʒənt tə ðə pˈaʊɚɹ ʌv mˈaɪnəs wˈʌn tˈuː mˈaɪnəs "
            "hˌaɪpɚbˈɑːlɪk kˈoʊtændʒənt tə ðə pˈaʊɚɹ ʌv mˈaɪnəs wˈʌn θɹˈiː",
        ),
        (
            "\\(\\int_{4}^{5} \\frac{dx}{x^{2} - 4x + 3} = -\\coth^{-1}(x - 2)\\big]_{4}^{5}\\)",
            "ˈɪntᵻɡɹəl fˈɔːɹ tə fˈaɪv",
        ),
        ("\\(\\coth^{-1}(x - 2)\\big]_{4}^{5}\\)", "ˈɛks mˈaɪnəs tˈuː fˈɔːɹ tə fˈaɪv"),
        # Real fn-scan replies: a letter or a sum raised, said "two h plus one"
        # and "two h minus one roots" as if they weren't.
        ("of the form \\(2^{h} + 1\\).", "tˈuː tə ðə pˈaʊɚɹ ʌv ˈeɪtʃ plˈʌs wˌʌn"),
        ("each of \\(2^{h-1}\\) roots", "tˈuː tə ðə pˈaʊɚɹ ʌv ˈeɪtʃ mˈaɪnəs wˈʌn ɹˈuːts"),
        ("\\(e^{-x^{2}}\\)", "ˈiː tə ðə pˈaʊɚɹ ʌv mˈaɪnəs ˈɛks skwˈɛɹd"),
        ("\\(\\sum_{i=1}^{n} a_{i}\\)", "sˈʌm sˈaɪn ˈaɪ ˈiːkwəlz wˈʌn tʊ ˈɛn"),
        ("a mass of \\(5\\,\\mathrm{kg}^{2}\\) here", "fˈaɪv kˈɪləɡɹˌæmz skwˈɛɹd hˈɪɹ"),
        # Not powers: a derivative's order and a star keep their text, and the star is said.
        ("\\(f^{(n)}(x)\\)", "ˈɛf ˈɛn ˈɛks"),
        ("\\(z^{*}\\)", "zˈiː ˈæstɚɹˌɪsk"),
    ],
)
def test_a_raised_part_is_said_as_a_power_or_a_limit(
    phonemes: Callable[[str], str], reply: str, said: str
) -> None:
    assert said in phonemes(TextPrep.for_language("en").body(plain_text(reply).text))


def _spoken(reply: str) -> str:
    """A reply as the voice gets it from the scanned reader: plain text with each raised part
    written as plain text (raised_as_text), through cleanup and text prep."""
    text = raised_as_text(plain_text(reply).text)
    book = clean(Book("B", (), "en", (Chapter("One", (text,)),))).book
    return TextPrep.for_language("en").body(book.chapters[0].paragraphs[0])


# The sixth and seventh reviews: a formula of nothing but a raised number was said as a power
# after a word a guess took for a unit ("lived in to the power of one", "et al squared"), taken
# out as a footnote marker ("120 cm"), or kept as printed, which lost digits ("(in his diary)¹²"
# was "two", "AB¹⁰" nothing). It's the number the model raised, said as the number. eSpeak
# said nothing for "∮", "∭" or "∐".
@pytest.mark.parametrize(
    ("reply", "said"),
    [
        ("The house he lived in\\(^{1}\\) is still there.", "lˈɪvd ɪn wˈʌn ɪz stˈɪl"),
        ("John Stuart Mill asserted\\(^{1}\\) that every", "ɐsˈɜːɾᵻd wˈʌn ðæt ˈɛvɹi"),
        ("There were 300 men\\(^{1}\\) in the army.", "hˈʌndɹɪd mˈɛn wˈʌn ɪnðɪ"),
        ("He died in 1859\\(^{1}\\), and was buried.", "fˈɪftinˈaɪn wˌʌn ænd"),
        ("by Smith et al\\(^{2}\\) in their paper", "ˈæl tˈuː ɪn"),
        ("a plate of 6 in\\(^{2}\\) is", "sˈɪks ɪn tˈuː ɪz"),
        ("a mass of 5 kg\\(^{2}\\) here", "fˈaɪv kˈɪləɡɹˌæmz tˈuː hˈɪɹ"),
        ("In 1859\\(^{2}\\) Darwin published", "fˈɪftinˈaɪn tˈuː dˈɑːɹwɪn"),
        ("10\\(^{6}\\) miles", "tˈɛn sˈɪks mˈaɪlz"),
        ("as he wrote (in his diary)\\(^{12}\\) that day", "dˈaɪɚɹi twˈɛlv ðæt"),
        ("born in Paris (1859)\\(^{14}\\) he", "fˈɪftinˈaɪn fˈɔːɹtiːn hiː"),
        ("the AB\\(^{10}\\) side", "ˌeɪbˈiː tˈɛn sˈaɪd"),
        ("the cos\\(^{12}\\) term", "kˈɑːs twˈɛlv tˈɜːm"),
        ("he wrote\\(^{1000}\\) that", "ɹˈoʊt wˈʌn θˈaʊzənd"),
        ("the meeting on the 14th\\(^{2}\\).", "fˈɔːɹtiːnθ tˈuː"),
        ("on May 2nd\\(^{3}\\) he", "sˈɛkənd θɹˈiː hiː"),
        ("the moment of inertia is 120 cm\\(^{4}\\).", "sˈɛntɪmˌiːɾɚz fˈɔːɹ"),
        ("so 2\\(^{1}\\) = 2 and", "tˈuː wˈʌn ˈiːkwəlz tˈuː"),
        ("\\(\\oint_{C} f\\)", "kˈɑːntʊɹ ˈɪntᵻɡɹəl"),
        ("\\(\\iiint h\\)", "tɹˈɪpəl ˈɪntᵻɡɹəl"),
        ("\\(\\coprod G\\)", "kˈoʊpɹədˌʌkt"),
        ("\\(\\int^{1}_{0} f\\)", "ˈɪntᵻɡɹəl zˈiəɹoʊ tə wˈʌn"),
        # A raised dot between two digits is the dot as printed, which eSpeak passes over.
        ("The weight was 2\\(\\cdot\\)5 lb.", "tˈuː fˈaɪv pˈaʊndz"),
    ],
)
def test_a_raised_number_in_prose_is_never_said_as_a_power_it_is_not(
    phonemes: Callable[[str], str], reply: str, said: str
) -> None:
    spoken = phonemes(_spoken(reply))
    assert said in spoken
    assert "pˈaʊɚ" not in spoken and "skwˈɛɹd" not in spoken


# The eighth review: a table's rule and "\\geqq" were unknown, and the halves read in their
# place said "minus nine" as "to nine". Every number of Dickson's table is said with its sign,
# a star after a letter is said, and a raised negative number after a letter with its sign.
@pytest.mark.parametrize(
    ("reply", "said"),
    [
        (
            "(14) \\(\\begin{array}{ccccc}1 & -9 & 24 & -23 & 15 \\\\ -1 & 6 & -6 & 5 & "
            "\\\\ \\hline 0 & -3 & 18 & -18 & \\end{array}\\) \\(\\begin{array}{c}3 "
            "\\\\ (\\text{divisor})\\end{array}\\)",
            "fˈɔːɹtiːn wˈʌn mˈaɪnəs nˈaɪn twˈɛntifˈɔːɹ mˈaɪnəs twˈɛntiθɹˈiː fˈɪftiːn mˈaɪnəs "
            "wˈʌn sˈɪks mˈaɪnəs sˈɪks fˈaɪv zˈiəɹoʊ mˈaɪnəs θɹˈiː ˈeɪtiːn mˈaɪnəs ˈeɪtiːn θɹˈiː",
        ),
        ("if \\(\\rho \\geqq P\\)", "ɡɹˈeɪɾɚ ðɐn ɔːɹ ˈiːkwəl tə pˈiː"),
        ("The optimum \\(x^{*}\\) is", "ˈɛks ˈæstɚɹˌɪsk ɪz"),
        ("the value x\\(^{-1}\\) here", "ˈɛks mˈaɪnəs wˈʌn hˈɪɹ"),
    ],
)
def test_tables_relations_and_stars_are_said_with_every_sign(
    phonemes: Callable[[str], str], reply: str, said: str
) -> None:
    assert said in phonemes(_spoken(reply))


# The ninth review: a raised range with nothing to raise ("^{1-3}", notes one to three) was
# said as a subtraction, "one minus three". It's a range, as text prep reads one in prose.
@pytest.mark.parametrize(
    ("reply", "said"),
    [
        ("as shown by many\\(^{1-3}\\) that", "wˈʌn tə θɹˈiː"),
        ("as shown by many\\(^{12-14}\\) that", "twˈɛlv tə fˈɔːɹtiːn"),
        ("as \\(\\text{Smith}^{1-3}\\) said", "wˈʌn tə θɹˈiː"),
    ],
)
def test_a_raised_range_is_said_as_a_range(
    phonemes: Callable[[str], str], reply: str, said: str
) -> None:
    spoken = phonemes(_spoken(reply))
    assert said in spoken and "mˈaɪnəs" not in spoken


def test_a_minus_in_a_formula_is_said_each_time(phonemes: Callable[[str], str]) -> None:
    said = phonemes(
        TextPrep.for_language("en").body(plain_text("\\(y^{3}+12y^{2}-32y-256=0\\)").text)
    )
    assert said.count("mˈaɪnəs") == 2


@pytest.mark.parametrize(
    "reply",
    [
        "A = B, \\quad B = C, \\qquad A < C.",
        "(1) \\( 1 + 1 = 2; \\quad (2) \\quad 2 + 1 = 3; la,",
        "(1) \\( 1 + 1 = 2; \\",
        "a \\left[ x \\right] b",
    ],
)
def test_the_ocr_models_spacing_and_cut_off_markup_are_never_said_backslash(
    phonemes: Callable[[str], str], reply: str
) -> None:
    said = phonemes(TextPrep.for_language("en").body(plain_text(reply).text))
    assert "bˈækslæʃ" not in said and "kwˈɑːd" not in said


def test_a_root_is_said_each_time_in_a_real_formula(phonemes: Callable[[str], str]) -> None:
    """A real MiniCPM reply (fn-scan page 9). Each root was "square" ("slash square a")."""
    reply = (
        "\\(\\int \\frac{dx}{\\sqrt{ax^2 + 2bx + c}} = \\frac{1}{\\sqrt{a}}\\sinh^{-1}"
        "\\frac{ax + b}{\\sqrt{ac - b^2}}, a\\)"
    )
    said = phonemes(TextPrep.for_language("en").body(plain_text(reply).text))
    assert said.count("skwˈɛɹ ɹˈuːt") == 3


def _bare(word: str) -> str:
    """A word's phonemes without stress marks, and without the last sounds eSpeak changes with
    the next word (it says "to" and "greater" two ways each)."""
    return word.replace("ˈ", "").replace("ˌ", "").rstrip("əʊɹ")


@pytest.mark.parametrize(
    "name",
    sorted(
        name
        for name, value in _SYMBOLS.items()
        if not value.isascii() and value not in _SILENT_ON_PURPOSE
    ),
)
def test_each_symbol_named_in_more_than_one_word_is_kept_apart(
    phonemes: Callable[[str], str], name: str
) -> None:
    """eSpeak says a symbol's whole name ("√" is "square root", "≤" "less or equal to") only
    with a letter, a digit or a space on each side: next to a bracket or a sign it says the
    first word. So each one named in more than one word is in _MULTI_WORD, which plain_text
    keeps a space apart from brackets and signs."""
    value = _SYMBOLS[name]
    words = phonemes(TextPrep.for_language("en").body(f"a {value} b")).split()[1:-1]
    assert (len(words) > 1) == (value in _MULTI_WORD)


@pytest.mark.parametrize(
    "name", sorted(name for name, value in _SYMBOLS.items() if value in _MULTI_WORD)
)
def test_a_symbol_named_in_words_is_said_in_full_next_to_brackets_and_signs(
    phonemes: Callable[[str], str], name: str
) -> None:
    prep = TextPrep.for_language("en")
    words = [_bare(word) for word in phonemes(prep.body(f"a {_SYMBOLS[name]} b")).split()[1:-1]]
    for formula in (
        f"\\(x=\\{name} 2\\)",
        f"\\((\\{name} x)\\)",
        f"\\(x^{{\\{name} 1}}\\)",
        f"\\(\\frac{{1}}{{\\{name} a}}\\)",
        f"\\(a\\{name}(b)\\)",
        f"\\(-\\{name} a\\)",
        f"x\\(\\{name}\\)(y)",
    ):
        said = [_bare(word) for word in phonemes(prep.body(plain_text(formula).text)).split()]
        rest = iter(said)
        assert all(word in rest for word in words), (formula, said)


def test_every_symbol_kept_apart_is_named_in_more_than_one_word(
    phonemes: Callable[[str], str],
) -> None:
    prep = TextPrep.for_language("en")
    for symbol in _MULTI_WORD:  # "∛" too, which \\sqrt[3] writes
        assert len(phonemes(prep.body(f"a {symbol} b")).split()) > 3, symbol


@pytest.mark.parametrize("sign", "<>!=+*/")
def test_each_sign_in_a_formula_is_spoken(phonemes: Callable[[str], str], sign: str) -> None:
    """The ASCII signs a formula can hold, as plain_text writes them, are spoken: "<", ">" and
    "!" were silent ("ac < b^2" was "ac b squared"). Punctuation (",", ".", ";", ":", brackets)
    is silent as in prose; "'", "-", "|", "^" and "_" have their own tests."""
    prep = TextPrep.for_language("en")
    said = phonemes(prep.body(plain_text(f"\\(a {sign} b\\)").text))
    assert said != phonemes(prep.body("a b"))
