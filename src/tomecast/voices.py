"""Which voice a run uses: Kokoro's voices and the premium Ming voices in one list, the
files and engine each needs, and the language routing between them (docs/architecture.md,
section 4).

A voice name says which engine it belongs to: Kokoro's are ``af_heart`` and the like, Ming's
are ``UK_George`` and the like (:func:`tomecast.engines.ming.is_ming_voice`). So the command
line's ``--voice`` and the window's voice list take either, and everything else follows from
the name: what to download, which engine to start, how the work folder is keyed and which
self-checks a new engine build must pass.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from tomecast import listen_back
from tomecast.downloads import (
    Asset,
    Consent,
    DownloadReporter,
    IsCancelled,
    Prepared,
    VoiceCheck,
    build_in_use,
    needs_download,
    prepare,
)
from tomecast.engines import audiocpp, ming
from tomecast.engines.audiocpp import EXECUTABLE, AutoKokoro
from tomecast.hardware import list_devices, pick_device, vulkan_possible
from tomecast.language import (
    language_name,
    normalize_language,
    reads_writing_of,
    voice_language,
    voice_reads,
)
from tomecast.machine import Recommendation, recommend, scan_machine
from tomecast.manifest import AUDIOCPP_VULKAN, ESPEAK_NG, KOKORO_Q8, MING_Q8, RECOGNISER
from tomecast.textprep import TextPrep

Engine = Literal["kokoro", "ming"]

ALL_VOICES: tuple[str, ...] = audiocpp.VOICES + ming.VOICES

# Primary language subtags Kokoro speaks. All but Japanese work with the pinned model file
# (manifest.KOKORO_Q8): Spanish, French, Italian, Portuguese and Hindi go through eSpeak, and
# Chinese uses the tables in the file. Japanese also needs the UniDic dictionary, which isn't.
KOKORO_LANGUAGES = frozenset({"en", "es", "fr", "it", "pt", "hi", "ja", "zh"})

PREMIUM_NOTE = "The premium voice is about {size} to download and needs a graphics card."
NEEDS_GPU = (
    "The premium voice (Ming) needs a graphics card, and Tomecast isn't using one here. "
    "Choose a Kokoro voice instead (see `tomecast voices`)."
)


def engine_of(voice: str) -> Engine:
    """Which engine ``voice`` belongs to."""
    return "ming" if ming.is_ming_voice(voice) else "kokoro"


def language_code(language: str | None) -> str:
    """A book's language as a two-letter code, however the book writes it
    (:func:`tomecast.language.normalize_language`): ``"en-GB"``, ``"eng"`` and ``"English"``
    are ``"en"``, ``"deu"`` and ``"ger"`` are ``"de"``. A book that doesn't say (no language,
    or ``"und"``) is English, as text prep treats it."""
    return normalize_language(language) or "en"


@dataclass(frozen=True, slots=True)
class Route:
    """The voice a book is read in, and a sentence for the user if it isn't the chosen one
    (or if the voice doesn't speak the book's language)."""

    voice: str
    language: str  # the primary subtag the voice is told to speak
    note: str | None = None


def route(
    voice: str, language: str | None, *, premium_ok: Callable[[], bool] = lambda: False
) -> Route:
    """The voice for a book in ``language`` when ``voice`` was chosen.

    * A premium voice reads only the languages it has been checked for
      (:data:`tomecast.engines.ming.CHECKED_LANGUAGES`: English so far). A book in another
      language goes to the Kokoro voice closest to it (:data:`~tomecast.engines.ming.KOKORO_MATCH`),
      read with English rules, and the note says so.
    * A Kokoro book goes to the premium voice only in a language Kokoro doesn't speak and the
      premium voice is checked for, and only if ``premium_ok()`` says so (asked only then):
      the premium voice is already installed (routing never downloads it), and the card in
      use has room for it (:func:`premium_can_take`). With English the only language checked
      so far, that never happens yet.
    * Otherwise a Kokoro book stays with the chosen voice: Tomecast doesn't pick a voice in
      the book's language yet. If the book says it's in another language than the voice's,
      the note says the voice reads it with its own sounds (:func:`_kokoro_note`). A book that
      doesn't say is read as English, with no note.
    """
    said = normalize_language(language)
    code = said or "en"
    name = language_name(code)
    if engine_of(voice) == "ming":
        if code in ming.CHECKED_LANGUAGES:
            return Route(voice, code)
        kokoro, kokoro_name, accent = ming.KOKORO_MATCH[voice]
        return Route(
            kokoro,
            "en",
            f"The premium voice hasn't been checked for {name} books yet, so this one uses "
            f"Kokoro's {kokoro_name} (similar {accent} voice), read with English rules.",
        )
    if code in ming.CHECKED_LANGUAGES and code not in KOKORO_LANGUAGES and premium_ok():
        return Route(
            ming.DEFAULT_VOICE,
            code,
            f"Kokoro doesn't speak {name}, so Tomecast used the premium voice "
            f"({ming.DEFAULT_VOICE}).",
        )
    return Route(voice, "en", None if said is None else _kokoro_note(voice, said))


def _kokoro_note(voice: str, language: str) -> str | None:
    """The note for a book in ``language`` (a two-letter code) read by the Kokoro voice
    ``voice``, or ``None`` if that's the voice's own language. It reads the words with its own
    language's sounds ("This book's language is French (fr), but the voice af_heart reads
    American English, so it will read the French words with English sounds, and number and
    date rules are English only."). The voices of Kokoro's other languages work with the
    pinned model file, but a book isn't sent to them on its own yet: the command line points
    to them (``tomecast voices``)."""
    reads = voice_language(voice) or "en"
    if language == reads:
        return None
    name, sounds = language_name(language), language_name(reads)
    rules = "" if language == "en" else ", and number and date rules are English only"
    if language in KOKORO_LANGUAGES:
        if not reads_writing_of(reads, language):  # a Chinese book with an English voice
            # Japanese also needs UniDic and MeCab, which the engine doesn't bundle, so its
            # voices aren't offered (audiocpp.VOICES).
            japanese = (
                " Kokoro's Japanese voices need a larger voice file and a dictionary that "
                "Tomecast doesn't download yet."
                if language == "ja"
                else ""
            )
            return (
                f"This book's language is {name} ({language}), but the voice {voice} reads "
                f"{voice_reads(voice)}, so it can't read the {name} words: they'd come out as "
                f"letter names or noise.{japanese}"
            )
        return (
            f"This book's language is {name} ({language}), but the voice {voice} reads "
            f"{voice_reads(voice)}, so it will read the {name} words with {sounds} "
            f"sounds{rules}."
        )
    if language in ming.LANGUAGES:
        why = f"Kokoro doesn't speak {name}"
    else:
        why = f"No voice speaks {name} yet"
    return f"{why}, so the voice {voice} will read it with {sounds} sounds{rules}."


def premium_can_take(root: Path, use_gpu: bool) -> bool:
    """Whether a book may go to the premium voice without the user choosing it (language
    routing): the card is in use, everything the premium voice needs is already installed
    (so routing never downloads 1.8 GB on its own), and the card has room for it, by the
    hardware scan's own rule (:func:`scan_recommendation`). It lists the cards, so it's only
    asked when a book needs it."""
    if not use_gpu:
        return False
    if any(
        needs_download(asset, root, verify=False)
        for asset in required_assets(ming.DEFAULT_VOICE, True)
    ):
        return False
    return scan_recommendation(root).voice == "ming"


def required_assets(voice: str, use_gpu: bool) -> tuple[Asset, ...]:
    """Everything a run with ``voice`` needs installed. For a premium voice that's its own
    files (with the listen-back check's recogniser) and always Kokoro's too (eSpeak and its
    model), whatever ``--if-card-fails`` says: Kokoro reads any chunk the premium voice keeps
    leaving words out of, and takes over if the graphics card fails, so neither ever has to
    download anything partway through a book."""
    kokoro = audiocpp.required_assets(use_gpu)
    if engine_of(voice) == "ming":
        premium = ming.required_assets(use_gpu)
        return (*premium, *(asset for asset in kokoro if asset not in premium))
    return kokoro


def work_key(voice: str) -> str:
    """What the work folder is keyed by for ``voice`` (see :func:`ming.work_key`)."""
    return ming.work_key(voice) if engine_of(voice) == "ming" else voice


def listen_back_check(
    root: Path,
    engine: object,
    voice: str,
    *,
    prep: TextPrep,
    language: str | None,
    builds: Mapping[str, Path] | None = None,
) -> listen_back.SpokenTextCheck | None:
    """The listen-back check for a book voiced by ``engine`` (already started) in ``voice``
    (:func:`tomecast.listen_back.for_engine`), or ``None`` when the engine doesn't ask for
    one (Kokoro doesn't). For a premium voice, the note names it "the premium voice" and the
    Kokoro voice that reads the chunks it kept skipping as "Kokoro's George (similar British
    voice)". ``builds`` are the run's builds as prepared (``None``: the engine's): the
    premium voice's own leave out eSpeak, which that Kokoro voice needs."""
    if not ming.is_ming_voice(voice):
        return listen_back.for_engine(root, engine, prep=prep, language=language, builds=builds)
    return listen_back.for_engine(
        root, engine, prep=prep, language=language, voice_name=ming.VOICE_NAME,
        fallback_name=ming.kokoro_name(voice), builds=builds,
    )  # fmt: skip


class CardRun(Protocol):
    """What a run's engine says, once the book is done or has failed, about how the graphics
    card went (:class:`~tomecast.engines.audiocpp.AutoKokoro`'s attributes)."""

    @property
    def device_lost(self) -> bool: ...

    @property
    def out_of_memory(self) -> bool: ...

    def proves(self, builds: Mapping[str, Path]) -> dict[str, Path]: ...


def lost_card_on(engine: CardRun, builds: Mapping[str, Path]) -> dict[str, Path]:
    """The builds of ``builds`` (``Prepared.builds``) that a run with ``engine`` lost the
    graphics card on, for :func:`tomecast.downloads.lost_card` to count (#86): the engine
    build, which the run doesn't prove because it moved to the CPU. None if the card wasn't
    lost, or if it ran out of memory (other programs did that), or under the premium voice
    (what happens to the card under it is never blamed on the shared build)."""
    if not engine.device_lost or engine.out_of_memory or isinstance(engine, ming.MingServer):
        return {}
    proven = engine.proves(builds)
    return {slot: folder for slot, folder in builds.items() if slot not in proven}


def premium_note(missing: Sequence[Asset]) -> str | None:
    """The one sentence to show before downloading the premium voice, if it's among
    ``missing``: "The premium voice is about 1.8 GB to download and needs a graphics card."
    """
    if not any(asset.opt_in for asset in missing):
        return None
    total = sum(asset.size for asset in missing)
    return PREMIUM_NOTE.format(size=f"{total / 1e9:.1f} GB")


def voice_checks(
    root: Path, voice: str, use_gpu: bool, cancelled: IsCancelled | None = None
) -> list[VoiceCheck]:
    """The self-checks a new engine build must pass before a run with ``voice`` switches to
    it: the voice's own, plus every other installed voice that runs on that build (Ming runs
    only on the graphics-card build), so a build that works for one voice never breaks the
    other."""
    engine = engine_of(voice)
    checks = []

    def installed(*assets: Asset) -> bool:  # without hashing a 1.7 GB model here
        return not any(needs_download(asset, root, verify=False) for asset in assets)

    if engine == "kokoro" or installed(KOKORO_Q8, ESPEAK_NG):
        checks.append(audiocpp.kokoro_check(root, use_gpu, cancelled))
    # Ming's check also runs the recogniser, so it needs that file too (it comes with Ming).
    if use_gpu and (engine == "ming" or installed(MING_Q8, RECOGNISER)):
        checks.append(ming.ming_check(root, use_gpu, cancelled))
    return checks


def prepare_voice(
    root: Path,
    voice: str,
    use_gpu: bool,
    *,
    consent: Consent = lambda missing, updates: True,
    on_download: DownloadReporter | None = None,
    on_check: Callable[[], None] | None = None,
    cancelled: IsCancelled | None = None,
    take_over: bool = False,
    on_wait: Callable[[], None] | None = None,
) -> Prepared:
    """Install what a run with ``voice`` needs (:func:`required_assets`), switching to new
    engine builds only once they pass :func:`voice_checks` (see
    :func:`tomecast.downloads.prepare`)."""
    return prepare(
        required_assets(voice, use_gpu),
        root,
        check=voice_checks(root, voice, use_gpu, cancelled),
        consent=consent,
        on_download=on_download,
        on_check=on_check,
        cancelled=cancelled,
        take_over=take_over,
        on_wait=on_wait,
    )


def make_engine(
    root: Path,
    voice: str,
    *,
    speed: float = 1.0,
    use_gpu: bool = True,
    language: str = "en",
    builds: Mapping[str, Path] | None = None,
    threads: int | None = None,
    if_card_fails: ming.CardPolicy = ming.DEFAULT_CARD_POLICY,
    kokoro: Callable[..., AutoKokoro] = AutoKokoro,
    premium: Callable[..., AutoKokoro] = ming.AutoMing,
) -> AutoKokoro:
    """The engine for ``voice``, not started: the one place an engine is made, so a premium
    voice always gets the speed cap and the language it may read. (Its listen-back check
    isn't part of the engine: the conversion loop runs it, from :func:`listen_back_check`.)
    :class:`~tomecast.engines.ming.AutoMing`
    for a premium voice (told to speak ``language``, doing ``if_card_fails`` if the card
    fails), else :class:`~tomecast.engines.audiocpp.AutoKokoro`. ``kokoro`` and ``premium``
    are the classes to make (the command line passes its own names, which its tests replace).
    """
    if engine_of(voice) == "ming":
        return premium(
            root,
            voice=voice,
            speed=ming.capped_speed(speed),
            use_gpu=use_gpu,
            language=language if language in ming.CHECKED_LANGUAGES else "en",
            builds=builds,
            threads=threads,
            if_card_fails=if_card_fails,
        )
    return kokoro(root, voice=voice, speed=speed, use_gpu=use_gpu, builds=builds, threads=threads)


def scan_recommendation(root: Path) -> Recommendation:
    """The hardware scan's recommendation, with the graphics card the engine would use: the
    premium voice when the installed graphics-card build sees a card with room for it
    (:func:`tomecast.machine.recommend`). Never downloads; without that build it's Kokoro."""
    vulkan = build_in_use(AUDIOCPP_VULKAN, root)
    devices = None
    if vulkan is not None and vulkan_possible():
        devices = list_devices(vulkan / EXECUTABLE)
    return recommend(scan_machine(), pick_device(devices or []))
