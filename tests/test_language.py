"""Book languages, voices' languages, scripts, and the letters no voice has a sound for."""

from __future__ import annotations

import ctypes
import unicodedata
from collections.abc import Callable
from functools import cache

import pytest

from tomecast import language
from tomecast.engines import ming
from tomecast.engines.audiocpp import VOICES
from tomecast.language import (
    ScriptRun,
    has_no_sound,
    normalize_language,
    reads,
    reads_writing_of,
    script_counts,
    script_of,
    unreadable_runs,
    voice_language,
    voice_reads,
    voices_for,
    written_in,
)

# --- Language tags ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("tag", "code"),
    [
        ("en", "en"), ("en-GB", "en"), ("EN_us", "en"), (" en", "en"), ("en ", "en"),
        ("eng", "en"), ("ENG", "en"), ("English", "en"), ("english", "en"),
        ("English (US)", "en"), ("en;q=0.9", "en"),
        ("fr", "fr"), ("fre", "fr"), ("fra", "fr"), ("French", "fr"), ("fr-CA", "fr"),
        ("spa", "es"), ("Spanish", "es"), ("ita", "it"), ("Italian", "it"),
        ("por", "pt"), ("pt-BR", "pt"), ("Portuguese", "pt"), ("hin", "hi"), ("Hindi", "hi"),
        ("jpn", "ja"), ("Japanese", "ja"), ("chi", "zh"), ("zho", "zh"), ("zh-Hans-CN", "zh"),
        ("Chinese", "zh"), ("ger", "de"), ("deu", "de"), ("German", "de"), ("kor", "ko"),
        ("Korean", "ko"),
        ("grc", "grc"), ("ru-RU", "ru"), ("Swahili", "swahili"),
        (None, None), ("", None), ("   ", None), ("und", None), ("UND", None), ("mul", None),
        ("zxx", None), ("mis", None), ("und-Latn", None),
    ],
)  # fmt: skip
def test_a_book_language_is_normalised_however_it_is_written(
    tag: str | None, code: str | None
) -> None:
    assert normalize_language(tag) == code


@pytest.mark.parametrize(
    ("voice", "code", "what"),
    [
        ("af_heart", "en", "American English"), ("bm_george", "en", "British English"),
        ("ef_dora", "es", "Spanish"), ("ff_siwis", "fr", "French"), ("hf_alpha", "hi", "Hindi"),
        ("if_sara", "it", "Italian"),
        ("pm_alex", "pt", "Brazilian Portuguese"), ("zf_xiaobei", "zh", "Mandarin Chinese"),
    ],
)  # fmt: skip
def test_a_kokoro_voices_first_letter_is_its_language(voice: str, code: str, what: str) -> None:
    assert voice_language(voice) == code
    assert voice_reads(voice) == what


def test_every_kokoro_voice_has_a_language() -> None:
    assert all(voice_language(voice) is not None for voice in VOICES)


# jf_alpha: Kokoro's Japanese voices aren't offered (audiocpp.VOICES).
@pytest.mark.parametrize("voice", ["xf_nobody", "af", "", "UK_george", "GB_George", "jf_alpha"])
def test_a_voice_whose_name_doesnt_say_has_no_language(voice: str) -> None:
    assert voice_language(voice) is None
    assert voice_reads(voice) == "another language"


def test_the_premium_voices_read_english_while_it_is_the_only_language_checked() -> None:
    """The check takes a premium voice as English: the only language Tomecast tells it to
    read, and its Kokoro stand-in's. When another language is checked, this has to change."""
    assert {"en"} == ming.CHECKED_LANGUAGES
    assert {voice_language(voice) for voice in ming.VOICES} == {"en"}
    assert voice_reads("UK_George") == "British English"
    assert voice_reads("US_Emma") == "American English"


def test_the_voices_for_a_language_are_named_for_messages() -> None:
    assert voices_for("fr") == "the French voices"
    assert voices_for("en") == "the American English and British English voices"
    assert voices_for("de") is None
    assert voices_for("zh", "ja", "de") == "the Mandarin Chinese voices"
    assert voices_for("ja") is None  # Kokoro's Japanese voices aren't offered
    assert voices_for("en", "es", "pt") == (
        "the American English, British English, Spanish and Brazilian Portuguese voices"
    )


# --- Scripts ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("character", "script"),
    [
        ("a", "Latin"), ("Z", "Latin"), ("é", "Latin"), ("ß", "Latin"), ("ặ", "Latin"),
        ("ŋ", "Latin"), ("ａ", "Latin"),
        ("λ", "Greek"), ("\u03a9", "Greek"), ("ἐ", "Greek"), ("ϑ", "Greek"),
        ("Ж", "Cyrillic"), ("ש", "Hebrew"), ("س", "Arabic"), ("ܐ", "Syriac"),
        ("न", "Devanagari"), ("অ", "Bengali"), ("க", "Tamil"), ("ก", "Thai"), ("ກ", "Lao"),
        ("ა", "Georgian"), ("Ა", "Georgian"), ("Ա", "Armenian"), ("ሰ", "Ethiopic"),
        ("Ꮳ", "Cherokee"), ("ꮳ", "Cherokee"), ("ᐁ", "Canadian"), ("ᚠ", "Runic"),
        ("你", "Han"), ("說", "Han"), ("々", "Han"), ("鿿", "Han"),
        # Outside the main block (U+4E00 to U+9FFF): Extension A, the compatibility ideographs,
        # Extension B and on.
        ("㐀", "Rare Han"), ("\uf900", "Rare Han"), ("\ufa0e", "Rare Han"),
        ("\U00020000", "Rare Han"), ("\U0002f800", "Rare Han"), ("\U00031350", "Rare Han"),
        ("あ", "Hiragana"), ("カ", "Katakana"), ("ｶ", "Katakana"), ("ー", "Katakana"),
        ("안", "Hangul"), ("ᄀ", "Hangul"), ("ꀀ", "Yi"), ("𐌀", "Old Italic"),
    ],
)  # fmt: skip
def test_a_letters_script_comes_from_its_unicode_name(character: str, script: str) -> None:
    assert script_of(character) == script


@pytest.mark.parametrize(
    "character",
    ["1", " ", ".", "-", "\ue000", "\u2460", "\u00bd",  # a digit, punctuation, a number
     "\u094d", "\u0301",  # a virama and a combining accent: marks
     "\u02b0", "\U0001d400", "\u2126", "\u2135"],  # a modifier letter, a maths letter, ohm, alef
)  # fmt: skip
def test_digits_marks_and_letters_of_no_script_have_none(character: str) -> None:
    assert script_of(character) is None


def test_which_scripts_each_languages_voices_read() -> None:
    assert reads("en", "Latin") and not reads("en", "Greek") and not reads("en", "Han")
    assert reads("fr", "Latin") and not reads("fr", "Cyrillic")
    assert reads("hi", "Devanagari") and not reads("hi", "Latin")
    assert reads("ja", "Han") and reads("ja", "Hiragana") and reads("ja", "Katakana")
    assert not reads("ja", "Latin")
    assert reads("zh", "Han") and not reads("zh", "Rare Han") and not reads("zh", "Latin")
    # A language without voices here, or none at all: nothing to say against any script.
    assert reads(None, "Greek") and reads("de", "Greek")


def test_whether_a_voice_reads_another_languages_writing() -> None:
    assert reads_writing_of("en", "fr") and reads_writing_of("fr", "en")
    assert not reads_writing_of("en", "zh") and not reads_writing_of("zh", "fr")
    assert not reads_writing_of("hi", "en") and reads_writing_of("ja", "zh")
    assert reads_writing_of("en", "de") and reads_writing_of("en", "pl")  # not known here
    assert written_in("fr") == {"Latin"} and "Hiragana" in written_in("ja")
    assert written_in("pl") == frozenset()


def test_letters_are_counted_by_script() -> None:
    assert script_counts("He said 你好, 1 time: «λόγος».") == {"Latin": 10, "Han": 2, "Greek": 5}


# --- Stretches of text a voice can't read -------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "runs"),
    [
        # A Greek quotation is one stretch, spaces and punctuation and all.
        ("He quoted ἐπὶ οἴνοπα πόντον, the wine-dark sea, and smiled.",
         [ScriptRun("Greek", "ἐπὶ οἴνοπα πόντον")]),
        ("Then שלום came.", [ScriptRun("Hebrew", "שלום")]),
        ("He said سلام عليكم and left.", [ScriptRun("Arabic", "سلام عليكم")]),
        ("Then 你好 and 道.", [ScriptRun("Han", "你好"), ScriptRun("Han", "道")]),
        ("She wrote สวัสดี there.", [ScriptRun("Thai", "สวัสดี")]),  # with its vowel mark
        ("He said 안녕하세요 to me.", [ScriptRun("Hangul", "안녕하세요")]),
        ("Then नमस्ते to her.", [ScriptRun("Devanagari", "नमस्ते")]),  # with its last sign
        ("The Cherokee wrote ᏣᎳᎩ.", [ScriptRun("Cherokee", "ᏣᎳᎩ")]),
        ("Slovo Москва (Moscow) and Ἀθῆναι.",
         [ScriptRun("Cyrillic", "Москва"), ScriptRun("Greek", "Ἀθῆναι")]),
        ("Both: Москва, Ἀθῆναι, Москва.", [ScriptRun("Cyrillic", "Москва, Ἀθῆναι, Москва")]),
        # A lone letter keeps its name: "the beta particle", "pi", "delta x".
        ("The β particle and π were fine; so was Δx, and α, β and γ.", []),
        ("The αβ pair.", [ScriptRun("Greek", "αβ")]),
        ("Plain English, all of it: café, naïve, Ærø.", []),
    ],
)  # fmt: skip
def test_stretches_an_english_voice_cant_read_are_found(text: str, runs: list[ScriptRun]) -> None:
    assert unreadable_runs(text, "en") == runs


def test_what_the_chinese_and_japanese_voices_cant_read_is_found() -> None:
    text = "他今天去了北京。㐀㐁他买了一部iPhone手机。"
    assert unreadable_runs(text, "zh") == [
        ScriptRun("Rare Han", "㐀㐁"),
        ScriptRun("Latin", "iPhone"),
    ]
    # Extension B and the compatibility ideographs too: the G2P knows only U+4E00 to U+9FFF.
    assert unreadable_runs("天\U00020000地", "zh") == [ScriptRun("Rare Han", "\U00020000")]
    assert unreadable_runs("天\ufa0e地", "zh") == [ScriptRun("Rare Han", "\ufa0e")]
    assert unreadable_runs("こんにちは、世界。カタカナ。", "ja") == []
    assert unreadable_runs("東京でiPhoneを買った。", "ja") == [ScriptRun("Latin", "iPhone")]


def test_a_language_without_voices_here_finds_nothing() -> None:
    assert unreadable_runs("Ἀθῆναι and Москва", "de") == []


# --- Letters with no sound ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "language", "silent"),
    [
        ("ᏣᎳᎩ", None, True), ("ᏣᎳᎩ", "en", True), ("ᏣᎳᎩ.", "fr", True),
        ("ᏣᎳᎩ ᎦᏬᏂᎯᏍᏗ", "en", True), ("“ᏣᎳᎩ”", "en", True),
        ("①", "en", True), ("① ②", "fr", True), ("⅙", "en", True), ("❶", None, True),
        ("ᏣᎳᎩ is Cherokee", "en", False), ("ᏣᎳᎩ 1", "en", False), ("a", "en", False),
        ("...", "en", False), ("", None, False), ("* * *", None, False),
        # Devanagari digits: the Hindi voices read them; eSpeak's other languages don't.
        ("१२", "en", True), ("१२", "hi", False), ("१२", None, False),
        # Fullwidth digits: the Japanese and Chinese voices read them; eSpeak doesn't.
        ("１２", "en", True), ("１２", "ja", False), ("１２", "zh", False), ("１２", None, False),
        # The Chinese voices skip every Chinese character outside the main block; eSpeak
        # reads them ("Chinese letter"), apart from the newest extensions.
        ("㐀㐁", "zh", True), ("㐀㐁", "en", False), ("㐀㐁", None, False),
        ("\U00020000", "zh", True), ("\U00020000", "en", False), ("\U00020000", None, False),
        ("\uf900\ufa0e", "zh", True), ("\U0002f800", "zh", True), ("\U00031350", "zh", True),
        ("\U00031350", None, True), ("鿿", "zh", False), ("天\U00020000", "zh", False),
        # Alone, eSpeak's English says nothing for the okina; its French does.
        ("ʻ", "en", True), ("ʻ", "fr", False), ("Hawaiʻi", "en", False),
        ("¾", "es", True), ("¾", "en", False),
    ],
)  # fmt: skip
def test_text_with_no_sound_for_any_letter_is_found(
    text: str, language: str | None, silent: bool
) -> None:
    assert has_no_sound(text, language) is silent


def test_the_letters_no_voice_has_a_sound_for_are_in_every_languages_table() -> None:
    shared = set(language.silent_letters())
    for code in ("en", "es", "fr", "it", "pt", "hi", "ja", "zh", "de"):
        assert shared <= set(language.silent_letters(code))


# --- The measurements, against the installed eSpeak NG (opt-in) ---------------------------------

_SYNCHRONOUS = 0x02  # AUDIO_OUTPUT_SYNCHRONOUS: nothing is played
_UTF8 = 1  # espeakCHARS_UTF8
_IPA = 0x02  # phonemes as IPA
# The eSpeak voice each language's Kokoro voices use (audio.cpp's g2p_multilingual.cpp).
_ESPEAK_VOICES = {"en": ("en-us", "en"), "es": ("es",), "fr": ("fr",), "hi": ("hi",),
                  "it": ("it",), "pt": ("pt-br",)}  # fmt: skip


@cache
def _espeak() -> tuple[ctypes.CDLL, Callable[[str], str]] | None:
    """eSpeak NG's library and a function giving its phonemes for a text, or None if it isn't
    installed."""
    from tomecast.downloads import data_dir, local_path
    from tomecast.manifest import ESPEAK_NG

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

    def phonemes(text: str) -> str:
        buffer = ctypes.create_string_buffer(text.encode())
        pointer = ctypes.c_void_p(ctypes.addressof(buffer))
        clauses = []
        while pointer.value:  # one clause per call; eSpeak moves the pointer on
            clause = library.espeak_TextToPhonemes(ctypes.byref(pointer), _UTF8, _IPA)
            if clause:
                clauses.append(clause.decode())
        return " ".join(clauses).strip()

    return library, phonemes


def _measured(voice: str) -> set[int]:
    """The letters and digits eSpeak NG gives no phonemes for, one at a time, in ``voice``."""
    found = _espeak()
    if found is None:
        pytest.skip("eSpeak NG isn't installed (tomecast convert downloads it)")
    library, phonemes = found
    assert library.espeak_SetVoiceByName(voice.encode()) == 0
    return {
        code
        for code in range(0x110000)
        if chr(code).isalnum() and unicodedata.category(chr(code)) not in {"Co", "Cs"}
        and not phonemes(chr(code))
    }  # fmt: skip


def _table(code: str) -> set[int]:
    return {
        point
        for first, last in language.silent_letters(code)
        for point in range(first, last + 1)
        if chr(point).isalnum()  # the table holds letters newer than this Python knows
    }


@pytest.mark.integration
@pytest.mark.parametrize("code", sorted(_ESPEAK_VOICES))
def test_the_silent_letters_are_what_espeak_says_nothing_for(code: str) -> None:
    """language.py's table, measured again: for each Kokoro language that goes through eSpeak
    NG, the letters and digits it has no phonemes for. If the eSpeak pin moves, this says
    whether the table still holds (and what changed)."""
    expected = _table(code)
    for voice in _ESPEAK_VOICES[code]:
        measured = _measured(voice)
        assert measured == expected, (
            f"{voice}: newly silent {sorted(hex(c) for c in measured - expected)[:40]}, "
            f"no longer silent {sorted(hex(c) for c in expected - measured)[:40]}"
        )
