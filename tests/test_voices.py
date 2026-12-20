"""Choosing between Kokoro and the premium voice (Ming): language routing, the files and
self-checks each needs, the work folder's key, and the hardware scan's recommendation."""

from pathlib import Path

import pytest

from tomecast import machine, voices
from tomecast.downloads import Asset
from tomecast.engines import audiocpp, ming
from tomecast.hardware import GpuDevice
from tomecast.machine import Machine, Memory, Power, recommend
from tomecast.manifest import AUDIOCPP_VULKAN, ESPEAK_NG, KOKORO_Q8, MING_Q8, RECOGNISER
from tomecast.workdirs import work_folder

GiB = 2**30


def test_every_voice_belongs_to_one_engine() -> None:
    assert set(audiocpp.VOICES).isdisjoint(ming.VOICES)
    assert voices.ALL_VOICES == audiocpp.VOICES + ming.VOICES
    assert {voices.engine_of(v) for v in ming.VOICES} == {"ming"}
    assert {voices.engine_of(v) for v in audiocpp.VOICES} == {"kokoro"}


def test_the_default_premium_voice_is_uk_george() -> None:
    assert ming.DEFAULT_VOICE == "UK_George"  # the maintainer's choice (#11)
    assert ming.DEFAULT_VOICE in ming.VOICES


@pytest.mark.parametrize(
    ("language", "code"),
    [
        ("en-GB", "en"), ("de_DE", "de"), ("FR", "fr"), (None, "en"), ("", "en"),
        ("ko", "ko"), ("eng", "en"), ("deu", "de"), ("ger", "de"), ("fre", "fr"),
        ("zho", "zh"), ("jpn", "ja"),
        # However the book writes it: the same reading as text prep's (language.py).
        ("English", "en"), (" en", "en"), ("und", "en"), ("mul", "en"), ("German", "de"),
        ("French", "fr"), ("Chinese", "zh"),
    ],
)  # fmt: skip
def test_language_codes(language: str | None, code: str) -> None:
    assert voices.language_code(language) == code


@pytest.mark.parametrize("language", ["English", "eng", " en", "und", "en-GB", None])
def test_english_however_the_book_writes_it_stays_with_no_note(language: str | None) -> None:
    """Not "No voice speaks english yet" for a book whose language is "English", or "und"."""
    for voice in ("af_heart", "UK_George"):
        assert voices.route(voice, language, premium_ok=_never) == voices.Route(voice, "en")


def _never() -> bool:
    raise AssertionError("asked whether the premium voice may take the book, needlessly")


def test_english_stays_with_the_chosen_voice() -> None:
    for voice in ("af_heart", "UK_George"):
        assert voices.route(voice, "en-US", premium_ok=_never) == voices.Route(voice, "en")


@pytest.mark.parametrize("language", ["fr", "zh", "ja", "de", "ko", "it"])
def test_the_premium_voice_reads_only_languages_it_is_checked_for(language: str) -> None:
    """Its 200-character pieces were measured on English only: a CJK piece could be cut short
    and nothing would notice. So another language goes to the closest Kokoro voice."""
    route = voices.route("UK_Charlotte", language, premium_ok=_never)
    assert route.voice == "bf_emma"
    assert route.language == "en"
    assert route.note is not None
    assert "hasn't been checked for" in route.note
    assert "Kokoro's Emma (similar British voice)" in route.note
    assert {"en"} == ming.CHECKED_LANGUAGES


@pytest.mark.parametrize(
    ("language", "name"),
    [("it", "Italian"), ("pt-BR", "Portuguese"), ("es", "Spanish"), ("fr", "French")],
)
def test_kokoros_other_languages_stay_with_the_chosen_voice_and_say_so(
    language: str, name: str
) -> None:
    """No automatic routing to if_sara, pf_dora or hf_alpha yet: one note, saying what the
    voice will do with the book. (Their voices work with the pinned model file.)"""
    route = voices.route("af_heart", language, premium_ok=_never)
    assert route.voice == "af_heart"
    code = language[:2]
    assert route.note == (
        f"This book's language is {name} ({code}), but the voice af_heart reads American "
        f"English, so it will read the {name} words with English sounds, and number and date "
        "rules are English only."
    )


@pytest.mark.parametrize(("language", "name"), [("zh", "Chinese"), ("ja", "Japanese")])
def test_a_language_in_another_script_says_the_voice_cant_read_it(language: str, name: str) -> None:
    route = voices.route("bf_emma", language, premium_ok=_never)
    assert route.voice == "bf_emma"
    japanese = (
        " Kokoro's Japanese voices need a larger voice file and a dictionary that Tomecast "
        "doesn't download yet."
    )
    assert route.note == (
        f"This book's language is {name} ({language}), but the voice bf_emma reads British "
        f"English, so it can't read the {name} words: they'd come out as letter names or noise."
        f"{japanese if language == 'ja' else ''}"
    )


@pytest.mark.parametrize(
    ("voice", "language"),
    [("ff_siwis", "fr-CA"), ("zf_xiaobei", "Chinese"), ("hf_alpha", "hin"), ("pf_dora", "pt"),
     ("ef_dora", "spa"), ("if_sara", "it"), ("bm_george", "en-GB")],
)  # fmt: skip
def test_a_voice_in_the_books_language_has_no_note(voice: str, language: str) -> None:
    assert voices.route(voice, language, premium_ok=_never) == voices.Route(voice, "en")


def test_a_script_espeak_reads_as_words_is_read_with_the_voices_sounds() -> None:
    """eSpeak reads a Hindi word as Hindi in an English voice, and an English word as English
    in a Hindi voice, now that the engine build takes its language tags out."""
    assert voices.route("bf_emma", "hi", premium_ok=_never).note == (
        "This book's language is Hindi (hi), but the voice bf_emma reads British English, so it "
        "will read the Hindi words with English sounds, and number and date rules are English "
        "only."
    )
    assert voices.route("hf_alpha", "en", premium_ok=_never).note == (
        "This book's language is English (en), but the voice hf_alpha reads Hindi, so it will "
        "read the English words with Hindi sounds."
    )


def test_an_english_book_with_a_voice_for_another_language_says_so() -> None:
    assert voices.route("ff_siwis", "en", premium_ok=_never).note == (
        "This book's language is English (en), but the voice ff_siwis reads French, so it will "
        "read the English words with French sounds."
    )
    # A book that doesn't say is read as English, with no note here: the command line has
    # its own, suggesting --language.
    assert voices.route("ff_siwis", None, premium_ok=_never).note is None


@pytest.mark.parametrize("language", ["de", "ko-KR"])
def test_german_and_korean_stay_with_kokoro_while_the_premium_voice_isnt_checked_for_them(
    language: str,
) -> None:
    route = voices.route("af_heart", language, premium_ok=lambda: True)
    assert route.voice == "af_heart"
    assert route.note is not None
    assert "Kokoro doesn't speak" in route.note


def test_routing_to_the_premium_voice_needs_its_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once German is checked: a Kokoro book goes to the premium voice only if premium_ok()."""
    monkeypatch.setattr(ming, "CHECKED_LANGUAGES", frozenset({"en", "de"}))
    taken = voices.route("af_heart", "de", premium_ok=lambda: True)
    assert taken == voices.Route(ming.DEFAULT_VOICE, "de", taken.note)
    assert taken.note is not None and "premium voice" in taken.note
    kept = voices.route("af_heart", "de", premium_ok=lambda: False)
    assert kept.voice == "af_heart"
    # Korean isn't checked, so it never asks.
    assert voices.route("af_heart", "ko", premium_ok=_never).voice == "af_heart"


def test_a_language_neither_speaks_says_so() -> None:
    for voice in ("af_heart",):
        route = voices.route(voice, "pl", premium_ok=_never)
        assert route.voice == voice
        assert route.note is not None
        assert "No voice speaks pl" in route.note


# --- Routing never downloads the premium voice on its own ---------------------------------------


@pytest.fixture
def room_on_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        voices, "scan_recommendation", lambda root: machine.Recommendation("ming", 8, 8)
    )


def _installed(monkeypatch: pytest.MonkeyPatch, *assets: Asset) -> None:
    there = set(assets)
    monkeypatch.setattr(
        voices, "needs_download", lambda asset, root, verify=True: asset not in there
    )


EVERYTHING_PREMIUM = (AUDIOCPP_VULKAN, MING_Q8, RECOGNISER, ESPEAK_NG, KOKORO_Q8)


def test_the_premium_voice_may_take_a_book_only_when_installed_and_fitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, room_on_the_card: None
) -> None:
    root = tmp_path / "data"
    _installed(monkeypatch, *EVERYTHING_PREMIUM)
    assert voices.premium_can_take(root, use_gpu=True)
    assert not voices.premium_can_take(root, use_gpu=False)  # the card isn't in use


@pytest.mark.parametrize("missing", [MING_Q8, RECOGNISER, KOKORO_Q8], ids=lambda a: a.id)
def test_routing_never_downloads_the_premium_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, room_on_the_card: None, missing: Asset
) -> None:
    """Not the 1.74 GB model, nor what its check needs (the recogniser, and Kokoro)."""
    _installed(monkeypatch, *(asset for asset in EVERYTHING_PREMIUM if asset != missing))
    assert not voices.premium_can_take(tmp_path / "data", use_gpu=True)


def test_the_premium_voice_takes_a_book_only_on_a_card_with_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _installed(monkeypatch, *EVERYTHING_PREMIUM)
    monkeypatch.setattr(
        voices, "scan_recommendation", lambda root: machine.Recommendation("kokoro", 8, 8)
    )
    assert not voices.premium_can_take(tmp_path / "data", use_gpu=True)


def test_the_scan_recommends_the_premium_voice_on_a_card_with_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    folder = root / AUDIOCPP_VULKAN.path / AUDIOCPP_VULKAN.sha256[:12]
    monkeypatch.setattr(voices, "build_in_use", lambda asset, root: folder)
    monkeypatch.setattr(voices, "vulkan_possible", lambda: True)
    big = GpuDevice(0, "Vulkan0", "A big card", "gpu", 6 * GiB, 8 * GiB)
    monkeypatch.setattr(voices, "list_devices", lambda executable: [big])
    assert voices.scan_recommendation(root).voice == "ming"
    small = GpuDevice(0, "Vulkan0", "A small card", "gpu", 2 * GiB, 3 * GiB)
    monkeypatch.setattr(voices, "list_devices", lambda executable: [small])
    assert voices.scan_recommendation(root).voice == "kokoro"


def test_each_voice_needs_its_own_files() -> None:
    assert voices.required_assets("af_heart", True) == audiocpp.required_assets(True)
    # The recogniser for its check, and always Kokoro's files: Kokoro reads the chunks the
    # premium voice keeps skipping words in, and takes over if the card fails, whatever
    # --if-card-fails says, so neither downloads anything partway through a book.
    assert voices.required_assets("UK_George", True) == EVERYTHING_PREMIUM


def test_the_premium_download_says_its_size_and_that_it_needs_a_card() -> None:
    assert voices.premium_note([ESPEAK_NG, KOKORO_Q8]) is None
    note = voices.premium_note([AUDIOCPP_VULKAN, MING_Q8, RECOGNISER])
    assert note == "The premium voice is about 1.9 GB to download and needs a graphics card."
    # The voice alone, on a computer that already has the engine and Kokoro: 60 MB more for
    # the recogniser.
    note = voices.premium_note([MING_Q8, RECOGNISER])
    assert note == "The premium voice is about 1.8 GB to download and needs a graphics card."


def test_new_engine_builds_are_checked_by_every_installed_voice_on_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    installed: set[Asset] = set()
    monkeypatch.setattr(
        voices, "needs_download", lambda asset, root, verify=True: asset not in installed
    )

    def names(voice: str, use_gpu: bool = True) -> list[str]:
        return [check.name for check in voices.voice_checks(root, voice, use_gpu)]

    assert names("af_heart") == ["Kokoro"]  # Ming isn't installed
    assert names("UK_George") == ["Ming"]  # nor is Kokoro: its check isn't run without it
    installed.update({KOKORO_Q8, ESPEAK_NG, MING_Q8})
    # Ming's check runs its recogniser too, so a Kokoro run needs that file to check Ming.
    assert names("af_heart") == ["Kokoro"]
    installed.add(RECOGNISER)
    assert names("af_heart") == ["Kokoro", "Ming"]
    assert names("UK_George") == ["Kokoro", "Ming"]
    # Ming runs only on the graphics-card build, so the CPU build is Kokoro's alone.
    assert names("af_heart", use_gpu=False) == ["Kokoro"]


def test_the_work_folder_tells_the_two_voices_apart(tmp_path: Path) -> None:
    book = tmp_path / "book.epub"
    book.write_bytes(b"a book")
    root = tmp_path / "data"
    kokoro = work_folder(root, book, "af_heart", 1.0, use_gpu=True)
    premium = work_folder(root, book, "UK_George", 1.0, use_gpu=True)
    assert kokoro != premium
    assert premium != work_folder(root, book, "US_Emma", 1.0, use_gpu=True)
    # Kokoro voices at the speed asked; the premium voice always at 1.0, then the whole book
    # is stretched, so its pieces fit any speed and a book resumes at another one.
    assert kokoro != work_folder(root, book, "af_heart", 1.25, use_gpu=True)
    assert premium == work_folder(root, book, "UK_George", 1.75, use_gpu=True)


def test_pieces_made_before_the_spoken_check_are_never_reused_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preview keyed its unchecked pieces "spoken-check=off": another work folder."""
    book = tmp_path / "book.epub"
    book.write_bytes(b"a book")
    root = tmp_path / "data"
    checked = work_folder(root, book, "UK_George", 1.0, use_gpu=True)
    old_key = ming.work_key("UK_George").replace("spoken-check=on", "spoken-check=off")
    monkeypatch.setattr(ming, "work_key", lambda voice: old_key)
    assert work_folder(root, book, "UK_George", 1.0, use_gpu=True) != checked


# --- The recommendation ----------------------------------------------------------------------


def _machine() -> Machine:
    return Machine(16, Memory(32 * GiB, 16 * GiB), Power(on_battery=False))


def _card(total: int, free: int) -> GpuDevice:
    return GpuDevice(0, "Vulkan0", "NVIDIA RTX PRO 1000", "gpu", free, total)


def test_kokoro_is_recommended_without_a_graphics_card() -> None:
    assert recommend(_machine()).voice == "kokoro"
    assert recommend(_machine(), None).voice == "kokoro"


def test_the_premium_voice_is_recommended_on_a_card_with_room_for_it() -> None:
    assert recommend(_machine(), _card(8 * GiB, 6 * GiB)).voice == "ming"
    # Too small a card, or one another program has nearly filled.
    assert recommend(_machine(), _card(2 * GiB, 2 * GiB)).voice == "kokoro"
    assert recommend(_machine(), _card(8 * GiB, GiB)).voice == "kokoro"
    assert 4 * GiB == machine.PREMIUM_MIN_GPU_BYTES


# --- Which build a lost graphics card counts against (#86) --------------------------------------


def test_a_lost_card_counts_against_the_engine_build_alone(tmp_path: Path) -> None:
    builds = {AUDIOCPP_VULKAN.slot: tmp_path / "engine", ESPEAK_NG.slot: tmp_path / "espeak"}
    engine = audiocpp.AutoKokoro(tmp_path, use_gpu=True)
    assert voices.lost_card_on(engine, builds) == {}  # the card was fine

    engine.fell_back = engine.device_lost = True  # lost, and carried on on the CPU

    assert voices.lost_card_on(engine, builds) == {AUDIOCPP_VULKAN.slot: tmp_path / "engine"}


def test_a_lost_card_isnt_counted_after_running_out_of_memory_or_without_one(
    tmp_path: Path,
) -> None:
    builds = {AUDIOCPP_VULKAN.slot: tmp_path / "engine", ESPEAK_NG.slot: tmp_path / "espeak"}
    short_of_memory = audiocpp.AutoKokoro(tmp_path, use_gpu=True)
    short_of_memory.fell_back = short_of_memory.device_lost = short_of_memory.out_of_memory = True
    card_off = audiocpp.AutoKokoro(tmp_path, use_gpu=False)

    assert voices.lost_card_on(short_of_memory, builds) == {}
    assert voices.lost_card_on(card_off, builds) == {}


def test_a_lost_card_under_the_premium_voice_is_never_counted(tmp_path: Path) -> None:
    builds = {AUDIOCPP_VULKAN.slot: tmp_path / "engine"}
    engine = ming.AutoMing(tmp_path, use_gpu=True, if_card_fails="cpu")
    engine.fell_back = engine.device_lost = True  # as the premium voice on the CPU leaves it

    assert voices.lost_card_on(engine, builds) == {}
