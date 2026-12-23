"""The command line with the premium voice (Ming, issue #11): choosing it, refusing it without
a graphics card, asking before its download, routing a book's language to it, and listening
back to every piece it voices (#65's check, with a fake recogniser and a fake Kokoro)."""

from pathlib import Path
from typing import Any, ClassVar

import pytest
from epub_factory import NavPoint, Page, build_epub
from fake_ocr import FakeReader, no_real_ocr
from fake_speech import FakeKokoroServer, FakeRecogniserServer, skipping, write_speech
from pdf_factory import PAGE_HEIGHT, PAGE_WIDTH, PageBuilder, build_pdf
from test_cli import FakeKokoro

from tomecast import cli, listen_back, machine, spoken_check, voices
from tomecast.book import Book
from tomecast.downloads import Asset, Prepared
from tomecast.engines import audiocpp, ming, recogniser
from tomecast.hardware import GpuDevice
from tomecast.speed import Speeds

# The real file lists, before the fixture below replaces them for most tests.
real_premium_assets = ming.required_assets
real_kokoro_assets = audiocpp.required_assets


def skipped_words(text: str) -> spoken_check.WordsSkippedError:
    """What spoken_check raises when the premium voice keeps leaving words out of ``text``."""
    comparison = spoken_check.compare(text, " ".join(text.split()[:1]))
    return spoken_check.WordsSkippedError("c001-p0001-s01", text, text, comparison, 6)


class FakeMing(FakeKokoro):
    """Stands in for AutoMing: records the language it was told to speak and what to do if
    the card fails, and can have the card fail: Kokoro takes over at the ``switch_at``th
    voicing (as AutoMing does by default), or it stops there (``"stop"``). It asks for the
    listen-back check, and says what :func:`fake_speech.skipping` says it does (it never gets
    a Jabberwock sentence right), as fake speech the fake recogniser reads back."""

    languages: ClassVar[list[str]] = []
    policies: ClassVar[list[str]] = []
    speeds: ClassVar[list[float]] = []
    models: ClassVar[list[str]] = []  # which voice voiced each piece: "ming" or "kokoro"
    fail_at: int | None = None  # the card fails on this voicing (1 is the first)
    seed = 42
    threads = 4

    def __init__(
        self,
        root: Path,
        *,
        voice: str,
        language: str,
        if_card_fails: str = ming.DEFAULT_CARD_POLICY,
        **kwargs: object,
    ) -> None:
        super().__init__(root, voice=voice, **kwargs)  # type: ignore[arg-type]
        FakeMing.speeds.append(float(kwargs["speed"]))  # type: ignore[arg-type]
        self.label = f"Ming ({voice})"
        self.premium = voice
        self.if_card_fails = if_card_fails
        self.sample_rate = ming.SAMPLE_RATE
        self.switched = False  # Kokoro took over
        self.executable = root / "engine" / "audiocpp_server"
        self.builds: dict[str, Path] = {}
        FakeMing.languages.append(language)
        FakeMing.policies.append(if_card_fails)

    @property
    def voice_speed(self) -> float:
        return 1.0  # all of its speed is the stretch

    @property
    def tempo(self) -> float:
        return FakeMing.speeds[-1] if FakeMing.speeds else 1.0

    @property
    def listen_back(self) -> bool:
        return not self.switched

    @property
    def fallback_voice(self) -> str:
        return ming.KOKORO_MATCH[self.premium][0]

    def resume_from(self, workdir: Path) -> None:
        if ming.kokoro_took_over(workdir):
            self._switch(ming.resumed_note(self.premium))

    def _switch(self, note: str) -> None:
        self.warning = note
        self.fell_back = self.out_of_memory = self.switched = True
        self.sample_rate = audiocpp.SAMPLE_RATE
        self.label = f"Ming ({self.premium}) and Kokoro ({self.fallback_voice})"

    def synthesize(self, text: str, output: Path) -> None:
        if FakeMing.fail_at == self.calls + 1 and not self.switched:
            if self.if_card_fails == "stop":
                raise ming.CardStopped(ming.STOPPED_NOTE)
            self._switch(ming.switch_note(self.premium, chapters_done=1, partway=True))
        super().synthesize(text, output)
        FakeMing.models.append("kokoro" if self.switched else "ming")
        said = text if self.switched else skipping(text, self.seed)
        write_speech(output, said, self.sample_rate)


@pytest.fixture(autouse=True)
def no_real_engine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "AutoKokoro", FakeKokoro)
    monkeypatch.setattr(cli, "AutoMing", FakeMing)
    monkeypatch.setattr(cli, "check_system", lambda: None)
    monkeypatch.setattr(audiocpp, "required_assets", lambda use_gpu: ())
    monkeypatch.setattr(ming, "required_assets", lambda use_gpu: ())
    monkeypatch.setattr(cli, "engine_speed", lambda root, engine, measuring=None: None)
    monkeypatch.setattr(cli, "known_cpu_speed", lambda root, engine: None)
    monkeypatch.setattr(cli, "known_card_speed", lambda root, engine: None)
    monkeypatch.setattr(cli, "vulkan_possible", lambda: True)
    monkeypatch.setattr(cli, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(listen_back, "RecogniserServer", FakeRecogniserServer)
    monkeypatch.setattr(listen_back, "KokoroServer", FakeKokoroServer)
    FakeRecogniserServer.made = []
    FakeKokoroServer.made = []
    FakeKokoro.fail_with = None
    FakeKokoro.fail_after = None
    FakeKokoro.voiced = 0
    FakeKokoro.made = []
    FakeKokoro.texts = []
    FakeKokoro.gpu_warning = None
    FakeKokoro.oom_at = None
    FakeKokoro.on_card = []
    FakeKokoro.on_exit = None
    FakeMing.languages = []
    FakeMing.policies = []
    FakeMing.speeds = []
    FakeMing.models = []
    FakeMing.fail_at = None


def _book(tmp_path: Path, language: str = "en") -> Path:
    return build_epub(
        tmp_path / "story.epub",
        [Page("one.xhtml", "<h1>Chapter One</h1><p>It began. It ended without a period</p>")],
        toc=[NavPoint("Chapter One", "one.xhtml")],
        title="A Story",
        language=language,
    )


def test_voices_lists_the_premium_voices(capsys: pytest.CaptureFixture[str]) -> None:
    """Offered to everyone now the listen-back check is plugged in: no opt-in."""
    assert cli.main(["voices"]) == 0
    out = capsys.readouterr().out
    assert "Premium (Ming, needs a graphics card): UK_George, US_Emma" in out
    assert "preview" not in out.lower()


def test_convert_with_a_premium_voice_uses_ming_on_the_card_and_listens_to_every_piece(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _book(tmp_path)
    assert cli.main(["convert", str(book), "--voice", "US_James"]) == 0
    (engine,) = FakeKokoro.made
    assert isinstance(engine, FakeMing)
    assert engine.use_gpu
    assert FakeMing.languages == ["en"]
    out = capsys.readouterr().out
    assert "voice US_James" in out
    assert cli.LISTENING_LINE in out
    assert "preview" not in out.lower()
    assert " ".join(FakeKokoro.texts).endswith("It ended without a period")
    # The recogniser: the voice's own build, started and stopped with the book.
    (ears,) = FakeRecogniserServer.made
    assert ears.started and ears.closed
    assert ears.kwargs["executable"] == engine.executable
    assert FakeKokoroServer.made == []  # nothing needed Kokoro


def test_the_premium_voice_needs_a_graphics_card(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _book(tmp_path)
    assert cli.main(["convert", str(book), "--voice", "UK_George", "--no-gpu"]) == 1
    assert voices.NEEDS_GPU in capsys.readouterr().err
    assert FakeKokoro.made == []


SCANNED = ["One dollar and eighty-seven cents.", "Three times Della counted it."]


def _scan(tmp_path: Path) -> Path:
    pages = [PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page for _ in SCANNED]
    return build_pdf(tmp_path / "scan.pdf", pages, title="A Scan")


@pytest.mark.parametrize("language", [[], ["--language", "en"]])
def test_a_premium_voice_with_no_card_is_refused_before_ocr_reads_a_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    language: list[str],
) -> None:
    reader = FakeReader(SCANNED)
    no_real_ocr(monkeypatch, reader)
    arguments = ["convert", str(_scan(tmp_path)), "--ocr", "--voice", "UK_George", "--no-gpu"]

    assert cli.main([*arguments, *language]) == 1

    captured = capsys.readouterr()
    assert voices.NEEDS_GPU in captured.err
    assert reader.calls == 0
    assert "with OCR" not in captured.out


def test_a_scan_in_another_language_isnt_refused_with_a_premium_voice_and_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A French book goes to Kokoro whatever premium voice was chosen, so it needs no card."""
    french = ["Il était une fois un prince.", "Il vivait dans un château."]
    no_real_ocr(monkeypatch, FakeReader(french))
    arguments = ["convert", str(_scan(tmp_path)), "--ocr", "--voice", "UK_George", "--no-gpu"]

    assert cli.main([*arguments, "--language", "fr"]) == 0

    (engine,) = FakeKokoro.made
    assert not isinstance(engine, FakeMing)
    assert " ".join(FakeKokoro.texts).split() == " ".join(french).split()
    assert "hasn't been checked for French books yet" in capsys.readouterr().out


def test_a_premium_voice_with_no_card_is_refused_before_the_ai_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tomecast.ai import cleanup_pass

    ran: list[str] = []

    def layout(*args: object, **kwargs: object) -> Book:
        ran.append("layout")
        return Book("A Book", (), None, ())

    def tidy(book: Book, root: Path, **kwargs: object) -> cleanup_pass.PassResult:
        ran.append("cleanup")
        return cleanup_pass.PassResult(book, None)

    monkeypatch.setattr(cli, "_read_with_layout", layout)
    monkeypatch.setattr(cleanup_pass, "run_pass", tidy)
    text = PageBuilder().paragraph(["One dollar and eighty-seven cents."]).page
    pdf = build_pdf(tmp_path / "text.pdf", [text], title="A Book")
    no_card = ["--voice", "UK_George", "--no-gpu", "--ai-layout", "--ai-cleanup"]

    for book in (pdf, _book(tmp_path)):
        assert cli.main(["convert", str(book), *no_card]) == 1
        assert voices.NEEDS_GPU in capsys.readouterr().err
    assert ran == []

    # The book says it's in French, so Kokoro reads it, and the pass runs.
    assert cli.main(["convert", str(_book(tmp_path, language="fr")), *no_card]) == 0
    assert ran == ["cleanup"]


def test_the_early_refusal_with_gpu_says_why_there_is_no_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "vulkan_possible", lambda: False)
    assert cli.main(["convert", str(_book(tmp_path)), "--voice", "UK_George", "--gpu"]) == 1
    captured = capsys.readouterr()
    assert captured.out.count(cli.NO_VULKAN_NOTE) == 1
    assert voices.NEEDS_GPU in captured.err


def test_the_premium_voice_goes_up_to_twice_the_speed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _book(tmp_path)
    assert cli.main(["convert", str(book), "--voice", "UK_George", "--speed", "2.5"]) == 0
    assert FakeMing.speeds == [2.0]
    assert ming.CAPPED_NOTE in capsys.readouterr().out


def test_a_german_book_stays_with_kokoro_until_the_premium_voice_is_checked_for_german(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _book(tmp_path, language="de")
    assert cli.main(["convert", str(book), "--yes"]) == 0
    (engine,) = FakeKokoro.made
    assert not isinstance(engine, FakeMing)
    assert "Kokoro doesn't speak German" in capsys.readouterr().out


@pytest.fixture
def german_checked(monkeypatch: pytest.MonkeyPatch) -> None:
    """German measured for the premium voice, and a recogniser that hears it."""
    monkeypatch.setattr(ming, "CHECKED_LANGUAGES", frozenset({"en", "de"}))
    monkeypatch.setattr(recogniser, "LANGUAGES", frozenset({"en", "de"}))


def test_a_german_book_goes_to_the_premium_voice_only_if_it_may(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    german_checked: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    book = _book(tmp_path, language="de")
    asked: list[bool] = []

    def may(root: Path, use_gpu: bool) -> bool:
        asked.append(use_gpu)
        return allowed

    monkeypatch.setattr(voices, "premium_can_take", may)
    allowed = False  # not installed, or no room on the card
    assert cli.main(["convert", str(book), "--yes"]) == 0
    assert not isinstance(FakeKokoro.made[-1], FakeMing)
    allowed = True
    assert cli.main(["convert", str(book), "--yes", "--force"]) == 0
    assert isinstance(FakeKokoro.made[-1], FakeMing)
    assert FakeMing.languages == ["de"]
    assert asked == [True, True]
    assert "Kokoro doesn't speak German, so Tomecast used the premium voice" in (
        capsys.readouterr().out
    )


def test_routing_never_downloads_the_premium_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, german_checked: None
) -> None:
    """A card with room, -y given: still no 1.74 GB download for a German book."""
    monkeypatch.setattr(ming, "required_assets", real_premium_assets)  # really not installed
    monkeypatch.setattr(
        voices, "scan_recommendation", lambda root: machine.Recommendation("ming", 8, 8)
    )
    downloads: list[str] = []
    real = voices.prepare_voice

    def recording(root: Path, voice: str, *args: object, **kwargs: object) -> object:
        downloads.append(voice)
        return real(root, voice, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(voices, "prepare_voice", recording)
    book = _book(tmp_path, language="de")
    assert cli.main(["convert", str(book), "--yes"]) == 0  # Ming isn't installed here
    assert downloads == ["af_heart"]
    assert not isinstance(FakeKokoro.made[-1], FakeMing)


def test_a_kokoro_user_routed_to_the_premium_voice_is_never_refused_for_speed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    german_checked: None,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(voices, "premium_can_take", lambda root, use_gpu: True)
    book = _book(tmp_path, language="de")
    assert cli.main(["convert", str(book), "--speed", "2.5", "--yes"]) == 0
    assert FakeMing.speeds == [2.0]  # made at the premium voice's 2x, and said
    assert ming.CAPPED_NOTE in capsys.readouterr().out


def test_an_italian_book_with_a_premium_voice_goes_to_the_closest_kokoro_voice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    book = _book(tmp_path, language="it")
    assert cli.main(["convert", str(book), "--voice", "UK_George"]) == 0
    (engine,) = FakeKokoro.made
    assert not isinstance(engine, FakeMing)
    assert engine.label == "Fake (bm_george)"  # not if_sara: no routing to it yet
    assert "hasn't been checked for Italian books" in capsys.readouterr().out


def test_the_premium_download_is_asked_for_with_its_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = Asset(
        name="Ming-3.0-tts premium voice model",
        url="https://example.invalid/ming.gguf",
        sha256="0" * 64,
        size=1_742_280_896,
        path="models/ming.gguf",
        opt_in=True,
    )
    monkeypatch.setattr(ming, "required_assets", lambda use_gpu: (model,))
    book = _book(tmp_path)
    # Not a terminal, and no --yes: nothing is downloaded.
    assert cli.main(["convert", str(book), "--voice", "UK_George"]) == 1
    out = capsys.readouterr().out
    assert "Ming-3.0-tts premium voice model" in out
    assert "The premium voice is about 1.7 GB to download and needs a graphics card." in out
    assert FakeKokoro.made == []


def test_scan_recommends_the_premium_voice_on_a_card_with_room(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tomecast.machine import Recommendation

    monkeypatch.setattr(
        cli,
        "probe",
        lambda root, gpu, cancelled=None: Speeds(cpu=4.6, gpu=19.0, gpu_description="A card"),
    )
    monkeypatch.setattr(voices, "scan_recommendation", lambda root: Recommendation("ming", 8, 8))
    assert cli.main(["scan"]) == 0
    assert cli.PREMIUM_RECOMMENDED in capsys.readouterr().out


# --- If the graphics card fails --------------------------------------------------------------


def _book_of_three(tmp_path: Path) -> Path:
    pages = [
        Page(f"c{i}.xhtml", f"<h1>Chapter {i}</h1><p>It began. It went on. It ended.</p>")
        for i in (1, 2, 3)
    ]
    toc = [NavPoint(f"Chapter {i}", f"c{i}.xhtml") for i in (1, 2, 3)]
    return build_epub(tmp_path / "three.epub", pages, toc=toc, title="Three")


def test_kokoro_takes_over_by_default_and_the_run_proves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proven: list[dict[str, Path]] = []
    monkeypatch.setattr(cli, "mark_proven", lambda root, builds: proven.append(builds))
    engine_build, espeak = tmp_path / "engine", tmp_path / "espeak"
    builds = {audiocpp.AUDIOCPP_VULKAN.slot: engine_build, audiocpp.ESPEAK_NG.slot: espeak}
    monkeypatch.setattr(cli, "_prepare", lambda *args, **kwargs: Prepared(builds=builds))
    FakeMing.fail_at = 4
    assert cli.main(["convert", str(_book_of_three(tmp_path)), "--voice", "UK_George"]) == 0
    assert FakeMing.policies == ["kokoro"]
    out = capsys.readouterr().out
    assert "Note: The graphics card stopped working, so the rest of this book uses Kokoro's " in out
    assert "Chapter 1 and the start of chapter 2 are in the premium voice." in out
    # A run where the card failed says nothing about the engine build on the card (#66's
    # proves(): everything else it used is proven as usual).
    assert proven == [{audiocpp.ESPEAK_NG.slot: espeak}]
    # Every piece voiced once, in order, whichever voice made it.
    assert FakeKokoro.texts[0] == "Chapter one" and FakeKokoro.texts[-1] == "It ended."
    assert len(FakeKokoro.texts) == 12


def test_if_card_fails_is_passed_on(tmp_path: Path) -> None:
    book = _book(tmp_path)
    for policy in ("cpu", "stop", "kokoro"):
        assert (
            cli.main(
                ["convert", str(book), "--voice", "UK_George", "--if-card-fails", policy, "--force"]
            )
            == 0
        )
    assert FakeMing.policies == ["cpu", "stop", "kokoro"]


@pytest.mark.parametrize("policy", ["kokoro", "cpu", "stop"])
def test_kokoros_files_come_with_the_premium_voice_whatever_happens_if_the_card_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, policy: str
) -> None:
    """Kokoro reads any piece the premium voice keeps skipping words in, so its files are
    installed with it even when it won't take over from a failing card."""
    asked: list[tuple[Asset, ...]] = []

    def recording(assets: tuple[Asset, ...], *args: object, **kwargs: object) -> Prepared:
        asked.append(assets)
        return Prepared(builds={})

    monkeypatch.setattr(voices, "prepare", recording)
    monkeypatch.setattr(audiocpp, "required_assets", real_kokoro_assets)
    book = _book(tmp_path)
    assert cli.main(["convert", str(book), "--voice", "UK_George", "--if-card-fails", policy]) == 0
    (assets,) = asked
    assert audiocpp.KOKORO_Q8 in assets and audiocpp.ESPEAK_NG in assets


def test_with_stop_the_book_stops_keeps_its_audio_and_blames_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_rollback(*args: object) -> bool:
        raise AssertionError("a card that stopped working must not roll a build back")

    monkeypatch.setattr(cli, "roll_back", no_rollback)
    FakeMing.fail_at = 3
    book = _book_of_three(tmp_path)
    args = ["convert", str(book), "--voice", "UK_George", "--if-card-fails", "stop"]
    assert cli.main(args) == 1
    err = capsys.readouterr().err
    assert ming.STOPPED_NOTE in err
    assert "The audio made so far is saved. Run the same command again to continue." in err
    assert not (tmp_path / "three.m4b").exists()

    FakeMing.fail_at = None  # a working card: the same command finishes it
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "Picked up where the last run stopped (2 pieces)." in out
    assert len(FakeKokoro.texts) == 12  # 2, then the other 10: nothing voiced twice


def _jabberwock(tmp_path: Path) -> Path:
    return build_epub(
        tmp_path / "poem.epub",
        [Page("c1.xhtml", "<p>It began. Beware the Jabberwock, my son. It ended.</p>")],
        toc=[NavPoint("Chapter 1", "c1.xhtml")],
        title="A Poem",
    )


def test_kokoro_reads_a_piece_the_premium_voice_keeps_skipping_words_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["convert", str(_jabberwock(tmp_path)), "--voice", "UK_George"]) == 0
    stubborn = "Beware the Jabberwock, my son."
    # The premium voice tried twice (a new seed; too short to split), then Kokoro read it.
    assert FakeKokoro.texts.count(stubborn) == 2
    (kokoro,) = FakeKokoroServer.made
    assert (kokoro.texts, kokoro.voice, kokoro.backend) == ([stubborn], "bm_george", "cpu")
    assert kokoro.closed
    out = capsys.readouterr().out
    assert (
        "Note: Kokoro's George (similar British voice) read 1 piece of text that the premium "
        "voice kept leaving words out of."
    ) in out


def test_words_the_premium_voice_keeps_skipping_never_roll_the_engine_build_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the check set to stop: WordsSkippedError is the voice's problem, not the build's."""

    def no_rollback(*args: object) -> bool:
        raise AssertionError("words left out must not roll a build back")

    monkeypatch.setattr(cli, "roll_back", no_rollback)
    real = listen_back.for_engine

    def stopping(*args: Any, **kwargs: Any) -> listen_back.SpokenTextCheck | None:
        return real(*args, **{**kwargs, "on_unfixable": "stop"})

    monkeypatch.setattr(listen_back, "for_engine", stopping)
    assert cli.main(["convert", str(_jabberwock(tmp_path)), "--voice", "UK_George"]) == 1
    err = capsys.readouterr().err
    assert "Jabberwock" in err and "words were missing" in err
    assert "The audio made so far is saved" in err
    assert FakeRecogniserServer.made[-1].closed


def test_a_kokoro_failure_can_still_roll_the_engine_build_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rolled: list[object] = []

    def recording(*args: object) -> bool:
        rolled.append(args)
        return False

    monkeypatch.setattr(cli, "roll_back", recording)
    FakeKokoro.fail_with = "the voice engine failed (HTTP 500): broken"
    assert cli.main(["convert", str(_book(tmp_path))]) == 1
    assert len(rolled) == 1


# --- The listen-back check's failures never count against the engine build ------------------


def _never_rolled_back(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_rollback(*args: object) -> bool:
        raise AssertionError("the listen-back check's failures must not roll a build back")

    monkeypatch.setattr(cli, "roll_back", no_rollback)


@pytest.mark.parametrize("kind", ["skipped", "uncheckable"])
def test_the_listen_back_checks_failures_never_roll_the_build_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    kind: str,
) -> None:
    """By their type, whatever engine raised them (here a Kokoro one, where the premium-voice
    rule wouldn't apply): WordsSkippedError, and text the check can't read."""
    _never_rolled_back(monkeypatch)

    class Failing(FakeKokoro):
        def synthesize(self, text: str, output: Path) -> None:
            if kind == "skipped":
                raise skipped_words(text)
            try:
                raise spoken_check.UncheckableTextError("only Latin-script text so far")
            except spoken_check.UncheckableTextError as error:
                raise listen_back.UncheckablePiece(f"can't be checked: {error}") from error

    monkeypatch.setattr(cli, "AutoKokoro", Failing)
    assert cli.main(["convert", str(_book(tmp_path))]) == 1
    err = capsys.readouterr().err
    assert ("words were missing" if kind == "skipped" else "can't be checked") in err


def test_a_book_the_check_cant_read_is_refused_before_anything_is_voiced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _never_rolled_back(monkeypatch)
    # Mostly English, so the voice check only warns about the Greek; but the listen-back check
    # can't read the piece that's all Greek.
    book = build_epub(
        tmp_path / "greek.epub",
        [
            Page(
                "c1.xhtml",
                "<p>In the beginning was the Word, and the Word was with God, and the Word was "
                "God. The same was in the beginning with God.</p>"
                "<p>Ἐν ἀρχῇ ἦν ὁ λόγος, καὶ ὁ λόγος ἦν πρὸς τὸν θεόν.</p>",
            )
        ],
        toc=[NavPoint("Chapter 1", "c1.xhtml")],
        title="Greek",
    )
    assert cli.main(["convert", str(book), "--voice", "UK_George"]) == 1
    assert "this book can't be checked for skipped words" in capsys.readouterr().err
    assert FakeKokoro.texts == []  # nothing voiced
    assert not any(ears.started for ears in FakeRecogniserServer.made)


_ANALECTS = "學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？人不知而不慍，不亦君子乎？"


def _premium_download(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Asset(
        name="Ming-3.0-tts premium voice model",
        url="https://example.invalid/ming.gguf",
        sha256="0" * 64,
        size=1_742_280_896,
        path="models/ming.gguf",
        opt_in=True,
    )
    monkeypatch.setattr(ming, "required_assets", lambda use_gpu: (model,))


def test_a_book_the_premium_voice_cant_read_is_refused_before_its_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The premium voice reads English: a book in Chinese characters that doesn't say its
    language stays with it, and is refused before 1.8 GB is downloaded for it."""
    _premium_download(monkeypatch)
    book = build_epub(
        tmp_path / "lunyu.epub",
        [Page("c1.xhtml", f"<h1>學而</h1><p>{_ANALECTS}</p>")],
        toc=[NavPoint("學而", "c1.xhtml")],
        language=None,
    )
    assert cli.main(["convert", str(book), "--voice", "UK_George", "--yes"]) == 1
    captured = capsys.readouterr()
    assert (
        "tomecast: error: this book is mostly Chinese characters (Han), but the voice UK_George "
        "reads British English, so it can't read the words"
    ) in captured.err
    assert "premium voice" not in captured.out  # no download asked for, or made
    assert FakeKokoro.made == []


def test_a_book_routed_from_the_premium_voice_is_checked_against_the_kokoro_voice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Chinese book with UK_George goes to Kokoro's George (bm_george), which can't read
    it: the check names the voice that would read it, not the one chosen."""
    _premium_download(monkeypatch)
    book = build_epub(
        tmp_path / "lunyu.epub",
        [Page("c1.xhtml", f"<h1>學而</h1><p>{_ANALECTS}</p>")],
        toc=[NavPoint("學而", "c1.xhtml")],
        language="zh",
    )
    assert cli.main(["convert", str(book), "--voice", "UK_George", "--yes"]) == 1
    captured = capsys.readouterr()
    assert (
        "tomecast: error: this book (Chinese, zh) is mostly Chinese characters (Han), but the "
        "voice bm_george reads British English, so it can't read the words: they'd come out as "
        "letter names or noise. The Mandarin Chinese voices read it (see `tomecast voices`).\n"
    ) in captured.err
    assert "hasn't been checked for" not in captured.out  # the reason, said once
    assert FakeKokoro.made == []

    # An Italian book is read by bm_george, and its Greek is checked against bm_george.
    book = build_epub(
        tmp_path / "dante.epub",
        [Page("c1.xhtml", "<h1>Canto</h1><p>Nel mezzo del cammin, disse: ἐπὶ οἴνοπα πόντον.</p>")],
        toc=[NavPoint("Canto", "c1.xhtml")],
        language="it",
    )
    assert cli.main(["convert", str(book), "--voice", "UK_George", "--yes"]) == 0
    captured = capsys.readouterr()
    (engine,) = FakeKokoro.made
    assert engine.label == "Fake (bm_george)"
    assert (
        "Note: The premium voice hasn't been checked for Italian books yet, so this one uses "
        "Kokoro's George (similar British voice), read with English rules. See `tomecast "
        "voices` for the Italian voices; use --language if the book's language is wrong.\n"
    ) in captured.out
    assert "has Greek text that the voice bm_george can't read" in captured.err


# --- Starting a book again after Kokoro took over ------------------------------------------


def test_a_book_kokoro_took_over_finishes_in_kokoro_when_run_again(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first run: the card fails on the 4th piece, Kokoro takes over, and the run is cut
    short after 6. The second, on a card that works again, keeps all 6 and finishes in
    Kokoro, so the book changes voice once."""
    book = _book_of_three(tmp_path)
    FakeMing.fail_at = 4
    FakeKokoro.fail_after = 6
    args = ["convert", str(book), "--voice", "UK_George"]
    assert cli.main(args) == 1
    assert FakeMing.models == ["ming"] * 3 + ["kokoro"] * 3
    capsys.readouterr()

    FakeMing.fail_at = FakeKokoro.fail_after = None
    recognisers = len(FakeRecogniserServer.made)
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert f"Note: {ming.resumed_note('UK_George')}" in out
    assert "Picked up where the last run stopped (6 pieces)." in out
    assert FakeMing.models == ["ming"] * 3 + ["kokoro"] * 9  # each piece once, in order
    assert len(FakeKokoro.texts) == 12
    assert len(FakeRecogniserServer.made) == recognisers  # Kokoro isn't listened to


# --- tomecast doctor --------------------------------------------------------------------------


def _doctor_sees(monkeypatch: pytest.MonkeyPatch, cards: list[GpuDevice] | None) -> None:
    """The graphics-card build is installed, and sees ``cards`` (None: it didn't answer)."""
    monkeypatch.setattr(ming, "required_assets", real_premium_assets)
    monkeypatch.setattr(audiocpp, "required_assets", real_kokoro_assets)
    monkeypatch.setattr(
        cli,
        "build_in_use",
        lambda asset, root: root / "vulkan" if asset == audiocpp.AUDIOCPP_VULKAN else None,
    )
    monkeypatch.setattr(cli, "list_devices", lambda executable, **_: cards)


def _premium_line(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["doctor"]) == 0
    (line,) = [line for line in capsys.readouterr().out.splitlines() if "Premium voice" in line]
    return line


def test_doctor_says_whether_the_premium_voice_is_installed_and_fits_the_card(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    roomy = GpuDevice(0, "Vulkan0", "NVIDIA RTX PRO 1000", "gpu", 6 * 2**30, 8 * 2**30)
    _doctor_sees(monkeypatch, [roomy])
    # Nothing installed: what choosing it downloads (the engine and Kokoro's files too).
    assert _premium_line(capsys) == (
        "Premium voice: not installed (opt-in, about 2.1 GB); the NVIDIA RTX PRO 1000 has room "
        "for it"
    )
    monkeypatch.setattr(cli, "needs_download", lambda asset, root, verify=True: False)
    assert _premium_line(capsys) == (
        "Premium voice: installed; the NVIDIA RTX PRO 1000 has room for it"
    )
    full = GpuDevice(0, "Vulkan0", "NVIDIA RTX PRO 1000", "gpu", 1 * 2**30, 8 * 2**30)
    _doctor_sees(monkeypatch, [full])
    assert _premium_line(capsys) == (
        "Premium voice: installed; the NVIDIA RTX PRO 1000 hasn't room for it (it needs 4 GiB "
        "in all and 2 GB free)"
    )
    _doctor_sees(monkeypatch, [])
    assert _premium_line(capsys).endswith("; no graphics card to run it on")
    _doctor_sees(monkeypatch, None)
    assert _premium_line(capsys).endswith("; the graphics cards weren't checked")
