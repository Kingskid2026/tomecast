"""Book languages, voices' languages, scripts, and the letters no voice has a sound for."""

from __future__ import annotations

import ctypes
import re
import unicodedata
from collections import Counter
from collections.abc import Callable
from functools import cache

import pytest

from tomecast import language
from tomecast.engines import ming
from tomecast.engines.audiocpp import VOICES
from tomecast.language import (
    ScriptRun,
    garbles,
    has_no_sound,
    normalize_language,
    reads,
    reads_through_espeak,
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
    assert reads_writing_of("ja", "zh") and not reads_writing_of("en", "ja")
    # eSpeak reads Hindi words as Hindi in an English voice, and English ones as English in a
    # Hindi voice, now that the engine build takes its language tags out.
    assert reads_writing_of("en", "hi") and reads_writing_of("hi", "en")
    assert reads_writing_of("fr", "hi") and not reads_writing_of("zh", "hi")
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


def test_only_the_kokoro_voices_but_chinese_read_through_espeak() -> None:
    for voice in ("af_heart", "bm_george", "ef_dora", "ff_siwis", "hf_alpha", "if_sara",
                  "pm_alex"):  # fmt: skip
        assert reads_through_espeak(voice), voice
    for voice in ("zf_xiaobei", "zm_yunxi", "UK_George", "US_Emma", "jf_alpha", "x"):
        assert not reads_through_espeak(voice), voice


@pytest.mark.parametrize(
    ("text", "runs"),
    [
        # eSpeak reads these words in their own language, so they aren't garbled...
        ("He said 안녕하세요 to me.", []),
        ("Then नमस्ते to her, ধন্যবাদ, ਪੰਜਾਬੀ, ગુજરાતી.", []),
        ("Then வணக்கம், ಕನ್ನಡ, മലയാളം, සිංහල and გამარჯობა.", []),
        # ...but these come out letter by letter, or as letter names.
        ("He quoted ἐπὶ οἴνοπα πόντον there.", [ScriptRun("Greek", "ἐπὶ οἴνοπα πόντον")]),
        ("Slovo Москва.", [ScriptRun("Cyrillic", "Москва")]),
        ("Then Երևան, and తెలుగు.", [ScriptRun("Armenian", "Երևան"),
                                     ScriptRun("Telugu", "తెలుగు")]),
        ("Then שלום or 你好 and สวัสดี.", [ScriptRun("Hebrew", "שלום"), ScriptRun("Han", "你好"),
                                         ScriptRun("Thai", "สวัสดี")]),
        # A Korean word between two Greek ones ends the stretch.
        ("Both: λόγος 안녕 λόγος.", [ScriptRun("Greek", "λόγος"), ScriptRun("Greek", "λόγος")]),
    ],
)  # fmt: skip
def test_what_an_espeak_voice_reads_in_another_language_isnt_a_stretch(
    text: str, runs: list[ScriptRun]
) -> None:
    assert unreadable_runs(text, "en", espeak=True) == runs


def test_the_hindi_voices_read_english_words_and_other_indic_scripts() -> None:
    assert unreadable_runs("मैंने कहा hello world, Shakespeare, NASA.", "hi", espeak=True) == []
    assert not garbles("hi", "Latin", espeak=True) and not garbles("hi", "Tamil", espeak=True)
    # Without eSpeak (or unmeasured), Latin letters are still the Hindi voice's problem.
    assert unreadable_runs("मैंने कहा hello.", "hi") == [ScriptRun("Latin", "hello")]
    # The other voices don't read Latin letters as English: they're their own script.
    assert not garbles("fr", "Latin", espeak=True) and garbles("fr", "Greek", espeak=True)


def test_a_voice_that_doesnt_read_through_espeak_still_garbles_them() -> None:
    """A premium voice reads text itself, and what it does with Korean isn't measured; the
    Chinese voices' own G2P knows only Chinese characters."""
    assert garbles("en", "Hangul", espeak=False) and garbles("zh", "Hangul", espeak=True)
    assert unreadable_runs("He said 안녕하세요.", "en") == [ScriptRun("Hangul", "안녕하세요")]
    assert unreadable_runs("他说안녕하세요。", "zh", espeak=True) == [
        ScriptRun("Hangul", "안녕하세요")
    ]


def test_without_the_engine_builds_tag_fix_every_other_script_garbles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An engine build that leaves eSpeak's language tags in says their letters, so the words
    eSpeak reads in another language are garbled after all."""
    monkeypatch.setattr(language, "AUDIOCPP_STRIPS_LANGUAGE_TAGS", False)
    assert garbles("en", "Hangul", espeak=True) and garbles("hi", "Latin", espeak=True)
    assert unreadable_runs("He said 안녕하세요.", "en", espeak=True) == [
        ScriptRun("Hangul", "안녕하세요")
    ]
    assert not reads_writing_of("en", "hi") and not reads_writing_of("hi", "en")


@pytest.mark.parametrize(
    ("text", "code", "runs"),
    [
        # Assamese's ৰ and ৱ: eSpeak spells out every letter of a word with them ("Bengali
        # letter..."), though it reads other Bengali words as Bengali.
        ("The city of গুৱাহাটী is in অসমৰ ভাৰত.", "en",
         [ScriptRun("Bengali", "গুৱাহাটী"), ScriptRun("Bengali", "অসমৰ ভাৰত")]),
        ("ধন্যবাদ and গুৱাহাটী.", "fr", [ScriptRun("Bengali", "গুৱাহাটী")]),
        # Marathi's ॲ is dropped without a sound: ॲक्शन was read "kshan".
        ("The film ॲक्शन was नमस्ते.", "en", [ScriptRun("Devanagari", "ॲक्शन")]),
        # Old Georgian (Asomtavruli, Nuskhuri) is read out by code, a letter at a time.
        ("He wrote ႫႺႾႤႧႠ and ⴀⴁⴂ, not გამარჯობა.", "es",
         [ScriptRun("Georgian", "ႫႺႾႤႧႠ"), ScriptRun("Georgian", "ⴀⴁⴂ")]),
        # Old and halfwidth Hangul jamo too; a lone one counts, as a lone Korean syllable does.
        ("Old ᄓ and ﾡﾢ, but 안녕.", "it", [ScriptRun("Hangul", "ᄓ"), ScriptRun("Hangul", "ﾡﾢ")]),
        # One such letter spells out the whole word, even in a word of one letter.
        ("The word ঀ.", "pt", [ScriptRun("Bengali", "ঀ")]),
    ],
)  # fmt: skip
def test_a_word_with_a_letter_espeak_spells_out_is_still_a_stretch(
    text: str, code: str, runs: list[ScriptRun]
) -> None:
    assert unreadable_runs(text, code, espeak=True) == runs


@pytest.mark.parametrize(
    ("text", "code", "runs"),
    [
        # The Vedic accents: अ॒ग्निमी॑ळे was "Hindi a, Hindi anudatta, Hindi ga, Hindi halant...".
        ("The Rigveda opens with अ॒ग्निमी॑ळे, praise.", "en",
         [ScriptRun("Devanagari", "अ॒ग्निमी॑ळे")]),
        ("one शिव॑ two", "en", [ScriptRun("Devanagari", "शिव॑")]),
        ("un शिव॑ deux", "fr", [ScriptRun("Devanagari", "शिव॑")]),
        # One rare sign of each script, which eSpeak names: a word of one letter and it counts.
        ("one न\u0900म two", "en", [ScriptRun("Devanagari", "न\u0900म")]),
        ("one ক\u09fe two", "es", [ScriptRun("Bengali", "ক\u09fe")]),
        ("one ਕ\u0a51ਰ two", "en", [ScriptRun("Gurmukhi", "ਕ\u0a51ਰ")]),
        ("one ક\u0afbર two", "it", [ScriptRun("Gujarati", "ક\u0afbર")]),
        ("one ಕ\u0cf3ರ two", "pt", [ScriptRun("Kannada", "ಕ\u0cf3ರ")]),
        ("one മ\u0d62 two", "en", [ScriptRun("Malayalam", "മ\u0d62")]),
        ("one ක\u0d81ර two", "en", [ScriptRun("Sinhala", "ක\u0d81ර")]),
        # A mark of the Vedic Extensions, or of another script.
        ("un न\u1cd0मस्ते deux", "fr", [ScriptRun("Devanagari", "न\u1cd0मस्ते")]),
        ("one நம\u093fஸ் two", "en", [ScriptRun("Tamil", "நம\u093fஸ்")]),
        # The nukta, right after a letter that takes it: क़ ज़ फ़, not य़ (or after a vowel sign).
        ("He saw the क़िला and ज़मीन, with फ़ौज.", "en", []),
        ("one य़ा two", "en", [ScriptRun("Devanagari", "य\u093c\u093e")]),
        ("one क\u093f\u093c two", "en", [ScriptRun("Devanagari", "क\u093f\u093c")]),
        ("one ज़\u0951मीन two", "en", [ScriptRun("Devanagari", "ज\u093c\u0951मीन")]),
        ("one ಜ಼ಮ ಫ಼ಮ two ಕ಼ಮ", "en", [ScriptRun("Kannada", "ಕ಼ಮ")]),
        # A mark before any letter of its word (as a broken PDF leaves a vowel sign).
        ("one \u093eनम two", "en", [ScriptRun("Devanagari", "नम")]),
        # The usual signs are read: vowel signs, virama, anusvara, candrabindu, visarga, nukta.
        ("हिंदी, हिन्दी, दुःख, चाँद, ধন্যবাদ, ড়, ਖ਼ਾਲਸਾ, ગુજરાતી, ಕನ್ನಡ, മലയാളം, සිංහල, தமிழ்", "en",
         []),
        # The Hindi voices, in a Latin word: the usual accents are read, but not U+0345 after a
        # capital, which its English spells out ("en, a, es, ei").
        ("एक n̈ q\u0307 ŋ\u0308a Zürich दो", "hi", []),
        ("एक NA\u0345SA दो", "hi", [ScriptRun("Latin", "NA\u0345SA")]),
    ],
)  # fmt: skip
def test_a_word_with_a_mark_espeak_spells_out_is_still_a_stretch(
    text: str, code: str, runs: list[ScriptRun]
) -> None:
    assert unreadable_runs(text, code, espeak=True) == runs


def test_a_book_mostly_in_words_with_a_mark_espeak_spells_out_counts_as_unreadable() -> None:
    text = "अ॒ग्निमी॑ळे पु॒रोहि॑तं य॒ज्ञस्य॑ दे॒वमृ॒त्विज॑म् । होता॑रं रत्न॒धात॑मम् ॥"
    assert language.unreadable_counts(text, "en", espeak=True) == {"Devanagari": 31}
    plain = "".join(c for c in text if c not in "\u0951\u0952")
    assert language.unreadable_counts(plain, "en", espeak=True) == {}
    # A Hindi voice reads Devanagari itself, accents and all.
    assert language.unreadable_counts(text, "hi", espeak=True) == {}


def test_without_the_engine_builds_tag_fix_marks_change_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(language, "AUDIOCPP_STRIPS_LANGUAGE_TAGS", False)
    assert unreadable_runs("one शिव॑ two हिंदी", "en", espeak=True) == [
        ScriptRun("Devanagari", "शिव॑"),
        ScriptRun("Devanagari", "हिंदी"),
    ]


def test_the_hindi_voices_spell_out_a_latin_word_with_a_letter_english_doesnt_know() -> None:
    """Hindi text prep keeps transliterated Sanskrit's accents, and eSpeak's Hindi reads "ṛ"
    out by code ("akshar 1E5B"): a word with one isn't read as English at all."""
    text = "अर्जुन ने कृष्ण (Kṛṣṇa) से पूछा, और ऋग्वेद (Ṛgveda) की बात की, Zürich में।"
    assert unreadable_runs(text, "hi", espeak=True) == [
        ScriptRun("Latin", "Kṛṣṇa"),
        ScriptRun("Latin", "Ṛgveda"),
    ]
    assert language.unreadable_counts(text, "hi", espeak=True) == {"Latin": 11}
    # Vietnamese too, and IPA letters, whose word its English spells out ("esh, I, P").
    assert unreadable_runs("एक Việt Nam दो ɣa ʃip", "hi", espeak=True) == [
        ScriptRun("Latin", "Việt"),
        ScriptRun("Latin", "ɣa ʃip"),
    ]


def test_the_hindi_voices_say_a_lone_ipa_letter_by_its_name() -> None:
    """Their English spells out a word with "µ" or "ʃ" ("micro T", "esh, I, P"), but one on
    its own is said by its name, rightly. A letter it reads out by code is wrong alone too."""
    assert unreadable_runs("एक गुणांक µ है, और ʃ, और 1.º दो", "hi", espeak=True) == []
    assert unreadable_runs("एक µt और ʃip दो", "hi", espeak=True) == [
        ScriptRun("Latin", "µt"),
        ScriptRun("Latin", "ʃip"),
    ]
    assert unreadable_runs("एक ṛ दो", "hi", espeak=True) == [ScriptRun("Latin", "ṛ")]
    assert language.unreadable_counts("एक µ और ʃip दो", "hi", espeak=True) == {"Latin": 3}


@pytest.mark.parametrize(
    ("code", "character", "spelled"),
    [
        ("en", "ৰ", True), ("en", "ৱ", True), ("en", "র", False), ("en", "ॲ", True),
        ("en", "क", False), ("en", "Ⴀ", True), ("en", "ⴀ", True), ("en", "ა", False),
        ("en", "Ა", False), ("en", "ᄓ", True), ("en", "ㆍ", True), ("en", "ﾡ", True),
        ("en", "ㄱ", False), ("en", "한", False), ("hi", "ṛ", True), ("hi", "ạ", True),
        ("hi", "a", False), ("hi", "ü", False), ("hi", "क", False), ("hi", "ৰ", True),
        ("hi", "ʃ", True), ("hi", "µ", True), ("hi", "ŋ", False),
        # Not letters eSpeak spells out: ones the voice reads, ones of a script it garbles
        # whole, and what isn't a letter.
        ("en", "ṛ", False), ("en", "λ", False), ("en", "1", False), ("en", " ", False),
        ("zh", "ৰ", False), (None, "ৰ", False), ("de", "ৰ", False),
    ],
)  # fmt: skip
def test_the_letters_espeak_spells_out_in_scripts_it_reads_as_words(
    code: str | None, character: str, spelled: bool
) -> None:
    assert language.spelled_out(code, character) is spelled


def test_the_letters_espeak_reads_are_the_same_for_every_voice_but_hindis_latin() -> None:
    """Every Kokoro language's eSpeak voice read the same letters of these scripts; only the
    Hindi voices read Latin letters (as English)."""
    shared = set(language._SAID["en"])
    for code in ("es", "fr", "it", "pt"):
        assert set(language._SAID[code]) == shared
    latin = set(language._SAID["hi"]) - shared
    assert latin and all(script_of(chr(first)) == "Latin" for first, _ in latin)


def test_a_book_mostly_in_words_espeak_spells_out_counts_as_unreadable() -> None:
    text = "গুৱাহাটী অসমৰ ৰাজধানী।"
    assert language.unreadable_counts(text, "en", espeak=True) == {"Bengali": 12}
    assert language.unreadable_counts("ধন্যবাদ", "en", espeak=True) == {}
    # Without eSpeak, or with an engine build that leaves the tags in, every letter counts.
    assert language.unreadable_counts("ধন্যবাদ", "en") == {"Bengali": 5}


def test_without_the_engine_builds_tag_fix_no_letter_is_spelled_out_on_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the tags left in, the whole script garbles, so the word is a stretch anyway."""
    monkeypatch.setattr(language, "AUDIOCPP_STRIPS_LANGUAGE_TAGS", False)
    assert not language.spelled_out("en", "ৰ")
    assert unreadable_runs("The city of গুৱাহাটী.", "en", espeak=True) == [
        ScriptRun("Bengali", "গুৱাহাটী")
    ]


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


# Real words in each script eSpeak reads in its own language (language._SAID_AS_WORDS), with
# the eSpeak language it switches to; and words from the scripts left out of it, which some
# voice still reads letter by letter.
_SAID_AS = {
    "Hangul": ("ko", ("안녕하세요", "대한민국은", "세종대왕", "한")),
    "Devanagari": ("hi", ("नमस्ते", "हिन्दी", "क़िला", "श्री")),
    "Bengali": ("bn", ("নমস্কার", "উৎসব", "রবীন্দ্রনাথ")),
    "Gujarati": ("gu", ("ગુજરાતી", "સત્યાગ્રહ")),
    "Gurmukhi": ("pa", ("ਪੰਜਾਬੀ", "ਵਾਹਿਗੁਰੂ")),
    "Kannada": ("kn", ("ಕನ್ನಡ", "ಬೆಂಗಳೂರು")),
    "Malayalam": ("ml", ("മലയാളം", "കേരളത്തിൽ")),
    "Sinhala": ("si", ("සිංහල", "ශ්‍රී")),
    "Tamil": ("ta", ("தமிழ்", "திருக்குறள்", "ஸ்ரீ")),
    "Georgian": ("ka", ("გამარჯობა", "საქართველო", "ᲡᲐᲥᲐᲠᲗᲕᲔᲚᲝ")),
}
_LATIN_IN_HINDI = ("hello", "Shakespeare", "NASA", "iPhone", "Zürich", "x")
_SPELLED_OUT = {"Armenian": "Երևան", "Telugu": "తెలుగు", "Greek": "Ἀθῆναι"}
# A word of each voice's own language on either side, so eSpeak reads the sentence in it.
_AROUND = {"en": ("one", "two"), "es": ("uno", "dos"), "fr": ("un", "deux"),
           "hi": ("एक", "दो"), "it": ("uno", "due"), "pt": ("um", "dois")}  # fmt: skip
_TAG = re.compile(r"\(([a-z-]+)\)")


def _switches(voice: str, word: str, code: str) -> list[str]:
    """The languages eSpeak switches to and back from for ``word``, in ``voice``."""
    found = _espeak()
    if found is None:
        pytest.skip("eSpeak NG isn't installed (tomecast convert downloads it)")
    library, phonemes = found
    assert library.espeak_SetVoiceByName(voice.encode()) == 0
    before, after = _AROUND[code]
    return _TAG.findall(phonemes(f"{before} {word} {after}"))


@pytest.mark.integration
@pytest.mark.parametrize("code", sorted(_ESPEAK_VOICES))
def test_the_scripts_said_as_words_are_what_espeak_reads_in_their_own_language(
    code: str,
) -> None:
    """language.py's table, measured again: in each Kokoro language that goes through eSpeak
    NG, a word in each of these scripts is read whole in its own language, so it switches
    language once and back (the tags the engine build takes out), and not letter by letter.
    If the eSpeak pin moves, this says whether the table still holds."""
    for voice in _ESPEAK_VOICES[code]:
        words = {s: said for s, said in _SAID_AS.items() if not reads(code, s)}
        if code == "hi":
            words["Latin"] = ("en", _LATIN_IN_HINDI)
        for script, (into, examples) in words.items():
            assert not garbles(code, script, espeak=True), (voice, script)
            for word in examples:
                switches = _switches(voice, word, code)
                assert switches.count(into) == 1 and len(set(switches)) == 2, (voice, word)
        for script in _SPELLED_OUT:
            assert garbles(code, script, espeak=True)
    # Each script left out is spelled out letter by letter in at least one voice.
    for script, word in _SPELLED_OUT.items():
        assert any(
            len(_switches(voice, word, code)) != 2
            for code, voices in _ESPEAK_VOICES.items()
            for voice in voices
        ), script


# A word eSpeak reads whole in each script of language._SAID_AS_WORDS (and Latin, for the Hindi
# voices): each letter is tried in it, in the middle, at the start and at the end.
_WORD_OF = {
    "Hangul": "안녕하세요", "Devanagari": "नमस्ते", "Bengali": "নমস্কার", "Gujarati": "ગુજરાતી",
    "Gurmukhi": "ਪੰਜਾਬੀ", "Kannada": "ಕನ್ನಡ", "Malayalam": "മലയാളം", "Sinhala": "සිංහල",
    "Tamil": "தமிழ்", "Georgian": "საქართველო", "Latin": "hello",
}  # fmt: skip


def _said_in_a_word(phonemes: Callable[[str], str], code: str, character: str) -> bool:
    """Whether eSpeak, in the voice set now, reads ``character`` as part of a word in its own
    language: it has a sound alone, and each word with it is one switch of language and back
    (not spelled out), and sounds different from the word without it (not dropped)."""
    if not _TAG.sub("", phonemes(character)).strip():
        return False
    before, after = _AROUND[code]
    word = _WORD_OF[script_of(character) or ""]
    if character.isupper():  # in a word of capitals (Georgian Mtavruli, Latin)
        word = word.upper()
    plain = phonemes(f"{before} {word} {after}")
    assert _read_whole(plain), (code, plain)
    middle = len(word) // 2
    for tried in (word[:middle] + character + word[middle:], character + word, word + character):
        said = phonemes(f"{before} {tried} {after}")
        if not _read_whole(said) or said == plain:
            return False
    return True


def _read_whole(said: str) -> bool:
    """Whether ``said``, eSpeak's phonemes for a word between two of the voice's own words,
    reads it whole in another language: one switch of language and back, with one word
    between. Not spelled out, which makes a switch for each letter, or (in the English the
    Hindi voices switch to) many words in one: "heʃllo" is "aitch ee esh el el oh"."""
    tags = list(_TAG.finditer(said))
    return len(tags) == 2 and len(said[tags[0].end() : tags[1].start()].split()) == 1


@pytest.mark.integration
@pytest.mark.parametrize("code", sorted(_ESPEAK_VOICES))
def test_the_letters_said_as_words_are_every_letter_espeak_reads_in_its_own_language(
    code: str,
) -> None:
    """language.py's letter table, measured again for every letter of the scripts eSpeak reads
    as words: the letters each voice reads in a word of its own language are exactly the ones
    language.spelled_out doesn't flag. If the eSpeak pin moves, this says what changed."""
    found = _espeak()
    if found is None:
        pytest.skip("eSpeak NG isn't installed (tomecast convert downloads it)")
    library, phonemes = found
    letters = [
        chr(point)
        for point in range(0x110000)
        if unicodedata.category(chr(point)) not in {"Co", "Cs"}
        and (script := script_of(chr(point))) in _WORD_OF
        and not reads(code, script)
        and not garbles(code, script, espeak=True)
    ]
    assert letters
    for voice in _ESPEAK_VOICES[code]:
        assert library.espeak_SetVoiceByName(voice.encode()) == 0
        wrong = [
            f"{ord(letter):04X}"
            for letter in letters
            if _said_in_a_word(phonemes, code, letter) == language.spelled_out(code, letter)
        ]
        assert not wrong, f"{voice}: {len(wrong)} letters differ from the table: {wrong[:40]}"


# The combining marks measured in a word of each script of language._SAID_MARKS: the marks of
# the script's own block, and the usual accents. Those of Unicode's extended combining blocks
# (the Vedic Extensions, U+1AB0, U+1DC0, U+20D0, U+FE20) are left off the table to be safe: the
# English, Spanish and Italian voices read some of them, the French, Portuguese and Hindi
# voices spell the word out.
_MARK_BLOCKS = {
    "Hangul": (), "Georgian": (), "Latin": (),
    "Devanagari": ((0x0900, 0x097F),), "Bengali": ((0x0980, 0x09FF),),
    "Gurmukhi": ((0x0A00, 0x0A7F),), "Gujarati": ((0x0A80, 0x0AFF),),
    "Tamil": ((0x0B80, 0x0BFF),), "Kannada": ((0x0C80, 0x0CFF),),
    "Malayalam": ((0x0D00, 0x0D7F),), "Sinhala": ((0x0D80, 0x0DFF),),
}  # fmt: skip
_ACCENTS = (0x0300, 0x036F)
# A letter of each script to put two marks on: one that takes a nukta, where there's one.
_TWO_MARKS_ON = {
    "Hangul": "한", "Devanagari": "ज", "Bengali": "ড", "Gujarati": "ક", "Gurmukhi": "ਜ",
    "Kannada": "ಜ", "Malayalam": "ക", "Sinhala": "ක", "Tamil": "க", "Georgian": "ა", "Latin": "q",
}  # fmt: skip


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _letters_said(code: str, script: str) -> list[str]:
    """The letters of ``script`` an eSpeak voice for ``code`` reads in a word of their own
    language, as text prep leaves them (NFC: "क़" is "क" and a nukta). For Hangul, the jamo and
    every 97th syllable, which are all made the same way."""
    letters = [
        chr(point)
        for point in range(0x110000)
        if script_of(chr(point)) == script
        and not language.spelled_out(code, chr(point))
        and _nfc(chr(point)) == chr(point)
    ]
    if script == "Hangul":
        syllables = [letter for letter in letters if "\uac00" <= letter <= "\ud7a3"]
        letters = [letter for letter in letters if letter not in syllables] + syllables[::97]
    return letters


@pytest.mark.integration
@pytest.mark.parametrize("code", sorted(_ESPEAK_VOICES))
def test_the_marks_said_in_words_are_every_mark_espeak_reads_there(code: str) -> None:
    """language.py's mark tables, measured again: each mark after each letter of the scripts
    eSpeak reads as words, at the start, in the middle and at the end of a word. A mark the
    tables say is read there must be read (a word with it isn't spelled out), and a mark read
    after every letter must be in the tables. The nuktas must be read after exactly the letters
    listed. And two marks on one letter must be read wherever the tables say so."""
    found = _espeak()
    if found is None:
        pytest.skip("eSpeak NG isn't installed (tomecast convert downloads it)")
    library, phonemes = found
    before, after = _AROUND[code]

    def tried(cluster: str, word: str) -> list[str]:
        if cluster[0].isupper():  # in a word of capitals (Georgian Mtavruli, Latin)
            word = word.upper()
        middle = len(word) // 2
        return [
            _nfc(f"{before} {text} {after}")
            for text in (cluster + word, word[:middle] + cluster + word[middle:], word + cluster)
        ]

    def said(cluster: str, word: str) -> bool:  # by eSpeak
        return all(_read_whole(phonemes(text)) for text in tried(cluster, word))

    def listed(cluster: str, word: str) -> bool:  # by language.py
        return not any(language._spelled_words(text, code, True) for text in tried(cluster, word))

    scripts = [s for s in _WORD_OF if not reads(code, s) and not garbles(code, s, espeak=True)]
    assert scripts
    for voice in _ESPEAK_VOICES[code]:
        assert library.espeak_SetVoiceByName(voice.encode()) == 0
        wrong: list[str] = []
        for script in scripts:
            word = _WORD_OF[script]
            letters = _letters_said(code, script)[::-1]  # the rarer letters first
            marks = [
                chr(point)
                for first, last in (_ACCENTS, *_MARK_BLOCKS[script])
                for point in range(first, last + 1)
                if unicodedata.category(chr(point)).startswith("M")
            ]
            for mark in marks:
                # Not where NFC makes the letter and the mark one letter (the letter tables').
                clusters = [_nfc(letter + mark) for letter in letters]
                clusters = [cluster for cluster in clusters if mark in cluster]
                if not clusters:
                    continue
                expected = [listed(cluster, word) for cluster in clusters]
                if mark in language._SAID_AFTER or any(expected):
                    for cluster, read in zip(clusters, expected, strict=True):
                        if said(cluster, word) != read and (read or mark in language._SAID_AFTER):
                            wrong.append(f"{script} {ord(cluster[0]):04X}+{ord(mark):04X}")
                elif all(said(cluster, word) for cluster in clusters):
                    wrong.append(f"{script} {ord(mark):04X} (read after every letter)")
            on = _TWO_MARKS_ON[script]
            two = [m for m in marks if m > "\u036f" or m <= "\u0308"]  # the block's, a few accents
            two = [m for m in two if listed(_nfc(on + m), word)]
            for first in two:
                for second in two:
                    cluster = _nfc(on + first + second)
                    if listed(cluster, word) and not said(cluster, word):
                        wrong.append(f"{script} {ord(on):04X}+{ord(first):04X}+{ord(second):04X}")
        by_script = Counter(place.split()[0] for place in wrong)
        assert not wrong, (
            f"{voice}: {len(wrong)} marks differ from the tables, {by_script}: {wrong[:40]}"
        )


@pytest.mark.integration
def test_the_latin_letters_the_hindi_voices_say_by_name_are_the_ones_read_alone() -> None:
    """Of the Latin letters the Hindi voices spell out in a word, the ones their English reads
    on their own (one switch to English, one word: "µ" is "micro") are exactly
    language._NAMED_ALSO's; the rest it reads out by code, alone too."""
    found = _espeak()
    if found is None:
        pytest.skip("eSpeak NG isn't installed (tomecast convert downloads it)")
    library, phonemes = found
    assert library.espeak_SetVoiceByName(b"hi") == 0
    before, after = _AROUND["hi"]
    spelled = [
        chr(point)
        for point in range(0x110000)
        if script_of(chr(point)) == "Latin" and language.spelled_out("hi", chr(point))
    ]
    named = {letter for letter in spelled if _read_whole(phonemes(f"{before} {letter} {after}"))}
    expected = {letter for letter in spelled if _within_named(letter)}
    assert named == expected, (sorted(named - expected), sorted(expected - named))


def _within_named(letter: str) -> bool:
    return language._within(language._NAMED_ALSO["hi"], ord(letter))
