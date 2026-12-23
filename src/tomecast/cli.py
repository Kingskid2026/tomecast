"""Command-line interface for Tomecast."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import errno
import io
import math
import os
import platform
import re
import shutil
import signal
import stat
import sys
import tempfile
import time
import uuid
import wave
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Literal, TextIO, cast

from tomecast import __version__, layout_pass, listen_back, manifest, ocr, pronunciations, voices
from tomecast import speed as speed_tests
from tomecast.audio import concatenate_wavs
from tomecast.book import Book, Chapter
from tomecast.chunking import Chunk, CoverageError, chunk_paragraphs
from tomecast.cleanup import RULES, CleanupOptions, Matter, Removal, clean
from tomecast.convert import (
    ConversionProgress,
    MissingAudioError,
    UnreadableTextError,
    VoiceEngine,
    audio_problem,
    convert_book,
    plan_chunks,
)
from tomecast.downloads import (
    FAILURE_DAYS,
    PROVE_WAIT,
    ROLL_BACK_WAIT,
    UPDATE_FAILED_NOTE,
    AddOn,
    Asset,
    Consent,
    DownloadDeclined,
    DownloadError,
    Prepared,
    ProgressCallback,
    build_in_use,
    data_dir,
    failure,
    file_state,
    forget_failures,
    installed_sha256,
    lost_card,
    mark_proven,
    needs_download,
    roll_back,
    waiting_check,
)
from tomecast.engines import ming
from tomecast.engines.audiocpp import (
    AUDIOCPP_VULKAN,
    DEFAULT_VOICE,
    EXECUTABLE,
    MAX_CHARS,
    MAX_SPEED,
    MIN_SPEED,
    VOICES,
    AutoKokoro,
    EngineError,
    check_system,
    glibc_version,
    too_slow_on_the_cpu,
)
from tomecast.engines.llamacpp import LlamaServerError
from tomecast.engines.ming import AutoMing
from tomecast.hardware import GpuDevice, list_devices, pick_device, vulkan_possible
from tomecast.language import (
    language_name,
    normalize_language,
    voice_language,
    voice_reads,
    voices_for,
)
from tomecast.machine import (
    LOW_MEMORY,
    ON_BATTERY,
    PREMIUM_MIN_FREE_GPU_BYTES,
    PREMIUM_MIN_GPU_BYTES,
    Machine,
    Recommendation,
    memory_note,
    premium_fits,
    recommend,
    scan_machine,
)
from tomecast.manifest import ADDONS, ASSETS, LFM3_QAD_Q4_0
from tomecast.names import DEFAULT_MIN_COUNT, find_book_names
from tomecast.packaging import OutputExistsError, PackagingError, stretch_wav
from tomecast.playback import PLAYERS, find_player, play
from tomecast.readers import FORMATS, InvalidEbookError, ScannedPdfError, naming_the_book, read_book
from tomecast.readers.heron import LayoutUnavailable
from tomecast.readers.scanned import OcrUnavailable, ScannedText, Survey
from tomecast.speed import (
    audio_minutes,
    audiobook_bytes,
    engine_speed,
    forget_speeds,
    known_card_speed,
    known_cpu_speed,
    make_minutes,
    pieces_bytes,
    probe,
    spoken_words,
    words_in,
)
from tomecast.spoken_check import not_the_builds_fault
from tomecast.textprep import TextPrep
from tomecast.workdirs import (
    WorkFolderBusy,
    exclusive,
    lost_progress_note,
    lost_progress_told,
    work_folder,
)


class CliError(Exception):
    """A problem to report to the user as ``tomecast: error: …``."""


# Unfinished conversions are kept so they can be resumed; after this long they're removed.


def _speed(value: str) -> float:
    try:
        speed = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} isn't a number") from None
    if not MIN_SPEED <= speed <= MAX_SPEED:
        raise argparse.ArgumentTypeError(f"must be between {MIN_SPEED} and {MAX_SPEED}")
    return speed


def _language(value: str) -> str:
    """``--language``: a language code or name (``fr``, ``en-GB``, ``eng``, ``French``), as a
    two-letter code where there is one."""
    code = normalize_language(value)
    if code is None or not (code.isascii() and code.isalpha() and 2 <= len(code) <= 3):
        raise argparse.ArgumentTypeError(f"{value!r} isn't a language code, like en, fr or zh")
    return code


_LANGUAGE_HELP = (
    "the book's language, as a code like fr or en-GB, when the book doesn't say or says it "
    "wrong (most TXT books don't say): it picks the number and date rules, and is checked "
    "against the voice"
)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level ``tomecast`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="tomecast",
        description="Turn ebooks into audiobooks with local, human-sounding voices.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    convert = commands.add_parser(
        "convert",
        help="turn an ebook into an M4B audiobook, or MP3s",
        description="Turn an ebook into an M4B audiobook with chapters, or into one MP3 per "
        "chapter (--format mp3).",
    )
    convert.add_argument("book", type=Path, help=f"the ebook to convert ({', '.join(FORMATS)})")
    convert.add_argument(
        "-o", "--output",
        help="where to write the audiobook: a file, or a folder to put BOOK.m4b in (default: "
        "BOOK.m4b, or a BOOK folder with --format mp3)",
    )  # fmt: skip
    convert.add_argument(
        "--format", choices=("m4b", "mp3"), default="m4b",
        help="m4b: one audiobook file with chapters (default); mp3: a folder, one MP3 per chapter",
    )  # fmt: skip
    convert.add_argument(
        "--voice", default=DEFAULT_VOICE, choices=voices.ALL_VOICES, metavar="VOICE",
        help=f"voice (default: {DEFAULT_VOICE}; see `tomecast voices`). The premium voices, "
        f"such as {ming.DEFAULT_VOICE}, need a graphics card",
    )  # fmt: skip
    convert.add_argument(
        "--speed",
        type=_speed,
        default=1.0,
        help=f"speaking speed, {MIN_SPEED} to {MAX_SPEED} (default: 1.0)",
    )
    convert.add_argument("--language", type=_language, metavar="LANG", help=_LANGUAGE_HELP)
    convert.add_argument(
        "-y", "--yes", action="store_true",
        help="download what's needed (the voice engine, an add-on's model) without asking",
    )  # fmt: skip
    convert.add_argument("-f", "--force", action="store_true", help="overwrite the output")
    convert.add_argument(
        "--gpu", action=argparse.BooleanOptionalAction, default=None,
        help="use the graphics card through the driver already installed "
        "(default: on when one is found); --no-gpu uses the CPU",
    )  # fmt: skip
    convert.add_argument(
        "--if-card-fails", choices=ming.CARD_POLICIES, default=ming.DEFAULT_CARD_POLICY,
        help="with a premium voice, what to do if the graphics card stops working: kokoro "
        "finishes the book with the closest Kokoro voice (default), cpu carries on with the "
        "premium voice on the CPU (much slower), stop stops and keeps what's made, so running "
        "the same command again on a working card finishes it",
    )  # fmt: skip
    convert.add_argument(
        "--ocr", action="store_true",
        help="read a scanned PDF's pages (pictures of text) with OCR, right on this computer. "
        f"{ocr.MODEL} is downloaded the first time, after asking (about "
        f"{_gigabytes(sum(asset.size for asset in manifest.OCR_ASSETS))})",
    )  # fmt: skip
    convert.add_argument(
        "--redo-ocr", action="store_true",
        help="like --ocr, and also read again the pages of a scanned PDF that have text from an "
        "earlier OCR, instead of using that text (most scans from the Internet Archive have "
        "one, often with mistakes)",
    )  # fmt: skip
    cleanup = convert.add_argument_group(
        "cleanup", "What to leave out. By default Tomecast reads the book, not the page."
    )
    cleanup.add_argument(
        "--keep-page-numbers",
        action="store_true",
        help="read page numbers and running headers and footers (PDF; on pages read with "
        "--ocr, only the ones the layout model isn't sure of)",
    )
    cleanup.add_argument(
        "--keep-front-matter",
        action="store_true",
        help="read the front and back matter too: title page, copyright, contents, index, "
        '"Also by" lists and previews of other books',
    )
    cleanup.add_argument(
        "--footnotes",
        choices=("drop", "end"),
        default="drop",
        help="leave footnotes out (drop, the default) or read them at the end of their chapter",
    )
    _add_ons(convert, ai_cleanup=True)

    commands.add_parser("voices", help="list the available voices")

    commands.add_parser(
        "doctor",
        help="print what Tomecast sees on this computer (for bug reports)",
        description="Print the system, graphics and installed-file details a bug report needs.",
    )
    scan = commands.add_parser(
        "scan",
        help="check this computer again: engine updates and speed",
        description=(
            "Check this computer again: try any voice engine update that didn't work here "
            "before (after installing a graphics driver, say), and measure how fast it voices "
            "on the CPU and the graphics card."
        ),
    )
    scan.add_argument(
        "--gpu", action=argparse.BooleanOptionalAction, default=None,
        help="check the graphics card too (default: on when one is found); --no-gpu skips it",
    )  # fmt: skip
    scan.add_argument(
        "-y", "--yes", action="store_true", help="download the voice engine without asking"
    )
    names = commands.add_parser(
        "names",
        help="list the names and unusual words in a book",
        description=(
            "List the capitalised words a book uses often that aren't ordinary English, "
            "with how many times. Names and places are the ones a voice most often gets "
            "wrong: check them with `tomecast preview`, then add fixes to a pronunciation "
            "list (see the README)."
        ),
    )
    names.add_argument("book", type=Path, help=f"the ebook to look through ({', '.join(FORMATS)})")
    names.add_argument(
        "--min-count", type=int, default=DEFAULT_MIN_COUNT, metavar="N",
        help=f"only words used at least N times (default: {DEFAULT_MIN_COUNT})",
    )  # fmt: skip
    names.add_argument(
        "--limit", type=int, default=100, metavar="N",
        help="show at most N words, most frequent first (default: 100; 0 shows all)",
    )  # fmt: skip
    names.add_argument(
        "-y", "--yes", action="store_true", help="download an add-on's model without asking"
    )
    _add_ons(names)

    preview = commands.add_parser(
        "preview",
        help="hear how a word or sentence sounds",
        description=(
            "Voice some text and play it (or save it with -o). Your pronunciation lists "
            "and the number and abbreviation rules are applied first, so you hear what the "
            "book would sound like; --raw skips them."
        ),
    )
    preview.add_argument("text", nargs="+", help="the word or sentence to say")
    preview.add_argument(
        "--voice", default=DEFAULT_VOICE, choices=voices.ALL_VOICES, metavar="VOICE",
        help=f"voice (default: {DEFAULT_VOICE}; see `tomecast voices`). The premium voices, "
        f"such as {ming.DEFAULT_VOICE}, need a graphics card",
    )  # fmt: skip
    preview.add_argument(
        "--speed", type=_speed, default=1.0,
        help=f"speaking speed, {MIN_SPEED} to {MAX_SPEED} (default: 1.0)",
    )  # fmt: skip
    preview.add_argument(
        "-o", "--output", type=Path, help="write a WAV file instead of playing the sound"
    )
    preview.add_argument(
        "--book",
        type=Path,
        help="also use this book's pronunciation list (BOOK.pronunciations.txt), and its "
        "language's rules",
    )
    preview.add_argument(
        "--language", type=_language, metavar="LANG",
        help="the language whose number and date rules to use (default: the book's, or English)",
    )  # fmt: skip
    preview.add_argument(
        "--raw", action="store_true",
        help="say the text exactly as typed: no pronunciation lists, no number rules",
    )  # fmt: skip
    preview.add_argument(
        "-y", "--yes", action="store_true", help="download the voice engine without asking"
    )
    preview.add_argument("-f", "--force", action="store_true", help="overwrite the output file")
    preview.add_argument(
        "--gpu", action=argparse.BooleanOptionalAction, default=None,
        help="use the graphics card (default: on when one is found); --no-gpu uses the CPU",
    )  # fmt: skip

    gui = commands.add_parser(
        "gui",
        help="open the desktop window",
        description="Open the Tomecast desktop window, optionally with a book already loaded.",
    )
    gui.add_argument("book", nargs="?", type=Path, help="a book to open in the window")

    entry = commands.add_parser(
        "desktop-entry",
        help="add or remove Tomecast in your app launcher",
        description="Add Tomecast to (or remove it from) your app launcher and EPUB 'Open with'.",
    )
    entry.add_argument("action", choices=("install", "uninstall"), help="what to do")
    return parser


def _add_ons(command: argparse.ArgumentParser, *, ai_cleanup: bool = False) -> None:
    """The optional AI add-ons a command that reads a book can use (``ai_cleanup``: the AI
    cleanup pass too, for ``convert``). Each is off by default and downloads its model once,
    after asking."""
    group = command.add_argument_group(
        "AI add-ons",
        "Optional, and off by default. Each downloads its model once, after asking (--yes "
        "skips the question).",
    )
    addon = layout_pass.ADDON
    group.add_argument(
        addon.switch, dest="ai_layout", action="store_true",
        help="PDFs only: read the page layout with an AI model, for columns, side boxes and "
        f"footnotes (Docling Heron, {_megabytes(addon.size)}, {addon.licence}). The words "
        f"still come from the PDF. Needs the {addon.extra} extra: {addon.install_extra}",
    )  # fmt: skip
    if ai_cleanup:
        group.add_argument(
            "--ai-cleanup",
            action="store_true",
            help="also have a small AI model on this computer leave out stray lines the rules "
            "miss, like leftover headers and picture labels. It never changes a word. "
            "Downloads LFM3-1.7B by Liquid AI once (1.07 GB; LFM Open License v1.0, free for "
            "personal use and for companies under US$10M a year in revenue)",
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``tomecast`` command and return its exit code."""
    with _terminal_output():
        parser = build_parser()
        args = parser.parse_args(argv)
        # Treat `kill` and a hang-up (the terminal closed, ssh dropped) like Ctrl-C, so the
        # voice engine is stopped, work is saved for resuming and a half-written audiobook is
        # removed. Not a hang-up under `nohup`, which ignores it, nor in the window, which
        # handles its own signals.
        stops = [signal.SIGTERM]
        if sys.platform != "win32" and args.command != "gui":
            if signal.getsignal(signal.SIGHUP) is not signal.SIG_IGN:
                stops.append(signal.SIGHUP)
        previous = {sig: signal.signal(sig, _interrupt) for sig in stops}
        try:
            if args.command == "convert":
                return _convert(args)
            if args.command == "voices":
                return _voices()
            if args.command == "doctor":
                return _doctor()
            if args.command == "scan":
                return _scan(args)
            if args.command == "names":
                return _names(args)
            if args.command == "preview":
                return _preview(args)
            if args.command == "gui":
                return _gui(args)
            if args.command == "desktop-entry":
                return _desktop_entry(args)
        except CliError as error:
            print(f"tomecast: error: {error}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\ntomecast: stopped.", file=sys.stderr)
            return 130
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, signal.SIG_DFL if handler is None else handler)
        parser.print_help()
        return 0


# What is never written to the terminal as it is. Text from a book (its title, its sections'
# names, the file names inside a damaged EPUB) could otherwise send the terminal escape
# sequences: write to the clipboard (OSC 52), change the window's title, move the cursor.
_UNSAFE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"  # control characters but \t, \n and \r; DEL
    r"\u202a-\u202e\u2066-\u2069"  # bidirectional overrides and isolates
    r"\ud800-\udfff]"  # lone surrogates: a file name's undecodable bytes
)


class _TerminalText:
    """``sys.stdout`` or ``sys.stderr`` while a command runs (see :func:`_terminal_output`).

    Unsafe characters are written as visible escapes (``\\x1b``, ``\\u202e``). Each stream
    flushes the other before it writes, so a log of both (``> log 2>&1``) reads in the order
    things happened. Writing to a reader that's gone is skipped: a terminal after a hang-up,
    or a pipe nobody reads any more (``tomecast names book.epub | head``)."""

    def __init__(self, stream: TextIO) -> None:
        self.stream = stream
        self.other: _TerminalText | None = None
        self.hung_up = False  # set on SIGHUP: the terminal may be gone, and writing to it fail

    def write(self, text: str) -> int:
        self.write_unfiltered(_UNSAFE.sub(lambda match: ascii(match[0])[1:-1], text))
        return len(text)

    def write_unfiltered(self, text: str) -> int:
        """Write Tomecast's own escape sequences (the progress line's "clear the rest")."""
        if self.other is not None:
            self.other.flush()
        with self._unless_gone():
            self.stream.write(text)
        return len(text)

    def flush(self) -> None:
        with self._unless_gone():
            self.stream.flush()

    def isatty(self) -> bool:
        return self.stream.isatty()

    def fileno(self) -> int:
        return self.stream.fileno()

    def __getattr__(self, name: str) -> object:  # encoding, errors and the rest
        return getattr(self.stream, name)

    @contextlib.contextmanager
    def _unless_gone(self) -> Iterator[None]:
        try:
            yield
        except OSError as error:
            if not (self.hung_up or isinstance(error, BrokenPipeError)):
                raise
            # What's still to be written goes nowhere, so that Python's own flush as it exits
            # doesn't fail too.
            with contextlib.suppress(OSError, ValueError):
                nowhere = os.open(os.devnull, os.O_WRONLY)
                try:
                    os.dup2(nowhere, self.stream.fileno())
                finally:
                    os.close(nowhere)


@contextlib.contextmanager
def _terminal_output() -> Iterator[None]:
    """Make ``sys.stdout`` and ``sys.stderr`` :class:`_TerminalText` for the ``with`` block, and
    stdout line-buffered (it's block-buffered when redirected), then put them back."""
    stdout, stderr = sys.stdout, sys.stderr
    # No console (pythonw on Windows), or already done (main() called from within main()).
    if stdout is None or stderr is None or isinstance(stdout, _TerminalText):
        yield
        return
    buffered = isinstance(stdout, io.TextIOWrapper) and not stdout.line_buffering
    if buffered and isinstance(stdout, io.TextIOWrapper):
        with contextlib.suppress(OSError, ValueError):
            stdout.reconfigure(line_buffering=True)
    out, err = _TerminalText(stdout), _TerminalText(stderr)
    out.other, err.other = err, out
    sys.stdout, sys.stderr = cast(TextIO, out), cast(TextIO, err)
    try:
        yield
    finally:
        sys.stdout, sys.stderr = stdout, stderr
        if buffered and isinstance(stdout, io.TextIOWrapper):
            with contextlib.suppress(OSError, ValueError):
                stdout.reconfigure(line_buffering=False)


def _voices() -> int:
    # No Japanese: the voice model Tomecast downloads can't speak it (engines.audiocpp.VOICES).
    languages = {
        "a": "American English", "b": "British English", "e": "Spanish", "f": "French",
        "h": "Hindi", "i": "Italian", "p": "Brazilian Portuguese", "z": "Mandarin Chinese",
    }  # fmt: skip
    for code, language in languages.items():
        names = [v for v in VOICES if v.startswith(code)]
        print(f"{language}: {', '.join(names)}")
    print(f"\nPremium (Ming, needs a graphics card): {', '.join(ming.VOICES)}")
    print(f"\nDefault: {DEFAULT_VOICE}. Use one with `tomecast convert BOOK --voice NAME`.")
    print("The premium voice is downloaded the first time it's used, after asking.")
    return 0


def _gui(args: argparse.Namespace) -> int:
    book: Path | None = args.book
    try:
        # Imported here so the other commands never load Qt.
        from tomecast.gui import run

        return run([str(book)] if book else [])
    except ImportError as error:
        raise CliError(
            f"the desktop window can't start: {error}. The window needs the graphics libraries "
            "every Linux desktop has (libEGL, libxkbcommon, fontconfig). On a machine without "
            "a desktop, use 'tomecast convert' instead."
        ) from error


def _desktop_entry(args: argparse.Namespace) -> int:
    from tomecast import desktop

    try:
        messages = desktop.install() if args.action == "install" else desktop.uninstall()
    except (OSError, desktop.ForeignEntryError) as error:
        raise CliError(str(error)) from error
    print("\n".join(messages))
    return 0


def _convert(args: argparse.Namespace) -> int:
    book_path: Path = args.book
    _check_book(book_path)
    output_format: Literal["m4b", "mp3"] = args.format
    output = _output_path(args.output, output_format, book_path)
    _check_output(output, output_format, book_path, force=args.force)

    root = data_dir()
    use_ocr: bool = args.ocr or args.redo_ocr
    answers = _Answers()  # about the downloads: nothing is asked twice
    pages = Survey(0, (), ())
    old_text: tuple[int, ...] = ()  # with --redo-ocr, the pages an earlier OCR left text on
    scan: ScannedPdfError | None = None
    try:
        # The system first: the AI layout pass can take minutes, and a computer the voice
        # can't run on shouldn't be found out after it.
        check_system()
        # With --ocr the usual reader reads the book first (in moments), for pages that are
        # pictures: then the AI layout pass, if it's asked for too, reads the book once, with
        # the pages OCR read. A premium voice with no graphics card to run on also has the book
        # read first, for its language: it's refused before anything slow starts, not after.
        no_card = ming.is_ming_voice(args.voice) and not _addon_gpu(args.gpu)
        look_first = use_ocr or no_card
        book = _read_book(
            book_path, root, ai_layout=args.ai_layout and not look_first, assume_yes=args.yes
        )
        if no_card:
            _voice_ahead(args, book.language, root)
        pages = ocr.look_through(book_path)
        if args.redo_ocr:
            old_text = pages.hidden_text
        reads_pages = use_ocr and bool(book.picture_pages or old_text)
        if args.ai_layout and look_first and not reads_pages:
            book = _read_book(book_path, root, ai_layout=True, assume_yes=args.yes)
    except ScannedPdfError as error:
        if not use_ocr:
            raise CliError(f"{error}. {_ocr_hint(book_path, error)}") from error
        scan = error
        if args.redo_ocr:
            old_text = ocr.look_through(book_path).hidden_text
            every = sorted({*error.pages, *old_text})
            scan = ScannedPdfError(str(error), every, error.page_count)
    except InvalidEbookError as error:
        # The text an earlier OCR left can be what makes a PDF unreadable (letters that mean
        # nothing, say): with --redo-ocr its pages are read from their pictures instead.
        if args.redo_ocr:
            pages = ocr.look_through(book_path)
            old_text = pages.hidden_text
        if not old_text:
            raise CliError(naming_the_book(str(error), book_path.name)) from error
        scan = ScannedPdfError(str(error), sorted({*pages.scanned, *old_text}), pages.pages)
    except EngineError as error:
        raise CliError(str(error)) from error
    except OSError as error:
        raise CliError(_os_problem(error, book_path, "open")) from error
    if args.redo_ocr and not old_text:
        print(
            f"Note: --redo-ocr found no pages in {book_path.name} with text from an earlier OCR, "
            "so the pages that have text are read as they are.",
            file=sys.stderr,
        )
    if scan is not None:  # with --ocr: the whole scan, read with OCR
        voice = _voice_ahead(args, None, root)  # no language: a PDF's reader gives none
        book, _ = _read_scan(
            args, book_path, scan.pages, scan.page_count,
            voice=voice, answers=answers, old_text=old_text,
        )  # fmt: skip
        _furniture_note(args)
        if args.ai_layout:
            print(
                f"Note: {layout_pass.ADDON.switch} changes nothing on a scan: OCR reads each "
                "page by its layout already.",
                file=sys.stderr,
            )
    elif reads_pages:  # a few pages that are pictures, or have an earlier OCR's text
        voice = _voice_ahead(args, book.language, root)
        read: ocr.ScanResult | None = None
        wanted = sorted({*book.picture_pages, *old_text})
        try:
            book, read = _read_scan(
                args, book_path, wanted, len(wanted),
                voice=voice, answers=answers, old_text=old_text, ai_layout=args.ai_layout,
            )  # fmt: skip
        except _OcrFailed as error:
            # The pages with text don't need OCR: the book is read without the picture pages,
            # which stay named, as they would be without --ocr (and as --ai-layout falls back
            # to the usual reader), and an earlier OCR's text is read as it is.
            _without_ocr_note(book_path, book.picture_pages, error, old_text)
        else:
            _furniture_note(args)
        scanned = read.scanned if read is not None else None
        if args.ai_layout:  # the pages with text, with the AI layout pass
            try:
                book = _read_with_layout(
                    book_path, root, assume_yes=args.yes, scanned=scanned, answers=answers
                )
            except InvalidEbookError as error:
                raise CliError(str(error)) from error
            except OSError as error:
                raise CliError(_os_problem(error, book_path, "open")) from error
            if read is not None and scanned is not None:
                book = ocr.with_scan_warnings(book, scanned, read.kept)
    if args.language is not None:  # for the rules, routing, the voice check and the tags
        book = dataclasses.replace(book, language=args.language)
    if args.ai_cleanup:
        book = _ai_cleanup(
            book, root, assume_yes=args.yes, use_gpu=_addon_gpu(args.gpu), answers=answers
        )
    cleaned = clean(book, _cleanup_options(args))
    book = cleaned.book
    chapters = cleaned.kept
    if not chapters:
        raise CliError(_nothing_to_read(book_path, cleaned.removed, book.chapters))
    for line in _cleanup_notes(cleaned.removed, book.chapters):
        print(line)
    # What the reader couldn't read (sideways text, a damaged page), said now rather than only
    # after hours of speech; the notes at the end repeat it.
    for warning in book.warnings:
        print(f"Note: {warning}")
    if book.picture_pages and not use_ocr:  # named in the warnings: say how to read them
        print(f"Note: run again with --ocr to read {ocr.page_list(book.picture_pages)} with OCR.")
    if not args.redo_ocr and 2 * len(pages.hidden_text) > pages.pages:  # most of the book
        print(f"Note: {_redo_hint(book_path, pages)}")

    use_gpu = _wants_gpu(args.gpu)
    route, speed, route_notes = _route(args.voice, book.language, args.speed, use_gpu, root)
    voice = route.voice
    prep, warnings = _text_prep(book, book_path, root)
    for warning in warnings:
        print(f"Note: {warning}", file=sys.stderr)
    # Checked against the voice that reads the book (the routed one) before anything is
    # downloaded or voiced: text it can't say stops the run now, not hours in. A book that's
    # refused gets the reason once, without the notes on its language before it.
    script_notes: list[str] = []
    try:
        chunked = plan_chunks(
            book, MAX_CHARS, chapters, prep=prep, voice=voice, warn=script_notes.append
        )
    except UnreadableTextError as error:
        raise CliError(str(error)) from error
    for line in route_notes:
        print(f"Note: {line}")
    for warning in script_notes:
        print(f"Note: {warning}", file=sys.stderr)
    try:
        builds = _prepare(use_gpu, root, assume_yes=args.yes, voice=voice, answers=answers).builds
        workdir = work_folder(root, book_path, voice, speed, use_gpu=use_gpu, builds=builds)
    except OSError as error:
        raise CliError(_os_problem(error, root, "write to", "Tomecast's data folder")) from error
    # "Run the same command again to continue" can't keep its promise after an update, a
    # rollback or the card switched the other way (the audio is keyed by them): say so.
    if unusable := lost_progress_note(workdir):
        print(f"Note: {unusable}", file=sys.stderr)
        lost_progress_told(workdir)

    plan = [chunk for chapter in chunked for chunk in chapter]
    print(
        f"Converting “{book.title}”: {_plural(len(chapters), 'chapter')}, "
        f"{_plural(len(plan), 'piece')} of text, voice {voice}."
    )
    if prep.pronunciations:
        count = len(prep.pronunciations)
        print(f"Using {count} pronunciation {'fix' if count == 1 else 'fixes'}.")
    machine = scan_machine()
    choice = recommend(machine)
    if note := memory_note(machine):
        print(f"Note: {note}")
    for note in _space_notes(plan, voice, speed, workdir, root, output):
        print(f"Note: {note}")
    progress = _ProgressPrinter(sys.stderr)
    started = time.monotonic()
    engine: AutoKokoro | None = None
    check: listen_back.SpokenTextCheck | None = None
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(exclusive(workdir))
        except WorkFolderBusy as error:
            raise CliError(str(error)) from None
        try:
            engine = _engine(
                root,
                voice,
                route.language,
                speed=speed,
                use_gpu=use_gpu,
                builds=builds,
                threads=choice.threads,
                if_card_fails=args.if_card_fails,
            )
            position = ming.BookPosition(plan)  # which chapters a premium-voice note names
            if isinstance(engine, AutoMing):
                engine.where = position.where
                engine.resume_from(workdir)  # a book Kokoro took over finishes in Kokoro
            with engine as running:
                print(_hardware_line(running, args.gpu))

                def threads_line() -> None:  # on the CPU with fewer threads than usual
                    if not running.gpu_description and choice.fewer_because:
                        threads = _plural(choice.threads, "CPU thread")
                        print(f"Using {threads}{_fewer_text(choice)}.")

                threads_line()
                notes = _EngineNotes(running)
                notes.say()
                speedup = engine_speed(root, running, measuring=_measuring)
                if notes.pending:  # the card ran out of memory during the speed test
                    notes.say()
                    threads_line()
                if speedup is not None:
                    words = words_in(book, chapters)
                    voice_speed = running.voice_speed  # the premium voice's is always 1.0
                    checking = getattr(running, "listen_back", False)  # the premium voice
                    print(
                        _estimate_line(
                            words, speed, speedup, voice_speed=voice_speed, listen_back=checking
                        )
                    )
                # The listen-back check, for a voice that asks for it (not Kokoro): a speech
                # recogniser on the CPU hears every piece, until the book is made.
                check = voices.listen_back_check(
                    root, running, voice, prep=prep, language=book.language, builds=builds
                )
                if check is not None:
                    if reason := check.uncheckable(c.text for c in plan if c.speakable):
                        raise CliError(f"this book can't be checked for skipped words: {reason}")
                    stack.enter_context(check)
                    print(LISTENING_LINE)

                def update(report: ConversionProgress) -> None:
                    position.update(report.chunks_done)
                    # Partway through, the card ran out of memory and the engine carried on
                    # on the CPU (or Kokoro took over from the premium voice): say so on its
                    # own line, with a new estimate for the rest if the speed is known.
                    if notes.pending:
                        progress.finish()
                        notes.say()
                        threads_line()
                        on_cpu = running.backend == "cpu"
                        known = (
                            known_cpu_speed(root, running)
                            if on_cpu
                            else known_card_speed(root, running)
                        )
                        if known is not None:
                            rest = plan[report.chunks_done :]
                            words = sum(len(chunk.text.split()) for chunk in rest)
                            print(
                                _rest_line(
                                    words, speed, known,
                                    on_cpu=on_cpu, voice_speed=running.voice_speed,
                                    listen_back=getattr(running, "listen_back", False),
                                )
                            )  # fmt: skip
                        progress.restart(report.chunks_done)
                    progress.update(report)

                result = convert_book(
                    book,
                    running,
                    output,
                    workdir=workdir,
                    progress=update,
                    format=output_format,
                    prep=prep,
                    chapters=chapters,
                    # Without --force, a file that appears at the output while the book is
                    # made (another run's, say) is never replaced: the run stops instead.
                    overwrite=args.force,
                    rename=False,
                    checked=check,
                )
        except KeyboardInterrupt:
            progress.finish()
            if note := _saved_note(workdir):
                print(note)
            raise
        except ming.CardStopped as error:
            # The user's choice (--if-card-fails stop): nothing is blamed on the build, and
            # the pieces made so far are kept for the same command to finish on a working card.
            progress.finish()
            raise CliError(_stopped(error, workdir, root, output)) from error
        except (EngineError, MissingAudioError) as error:
            progress.finish()
            # A switched-to update that crashes (or makes no usable audio) on the book, before
            # it has finished one: the next run uses the build that worked, in a new work
            # folder, so nothing is mixed. Not after the card ran out of memory: other
            # programs using it did that, not the build, and what failed after it on the CPU
            # is most likely short of memory too (on a graphics chip built into the processor,
            # the card's memory is the computer's).
            # Nor after the card was lost (reset by its driver, or the driver crashed).
            # Nor for words the listen-back check kept hearing missing, or text it can't read:
            # those are the voice's, not the build's. Nor after a premium-voice run: what fails
            # under the premium voice (an error its model answers with) is that voice's, not the
            # engine build's, which Kokoro's own check judges; and when the card failed it fell
            # back anyway. Nor when a piece took too long on the CPU: a busy computer did that,
            # and rolling back would start the book over in a new work folder.
            blameless = (
                not_the_builds_fault(error)
                or too_slow_on_the_cpu(error)
                or (
                    engine is not None
                    and (engine.out_of_memory or engine.device_lost or isinstance(engine, AutoMing))
                )
            )
            # But losing the card counts towards rolling a just-switched build back (#86).
            lost = _lost_card(root, engine, builds)
            if lost or (not blameless and roll_back(root, builds, str(error))):
                raise CliError(f"{error}\nNote: {UPDATE_FAILED_NOTE} {AGAIN_NOTE}") from error
            raise CliError(_stopped(error, workdir, root, output)) from error
        except OutputExistsError as error:
            progress.finish()
            raise CliError(
                f"{error}: it appeared while this book was being made, so it wasn't replaced. "
                "The audio made so far is saved: run the command again with -o to save the "
                "audiobook under another name, or with --force to replace it."
            ) from error
        except (PackagingError, CoverageError, OSError, wave.Error) as error:
            progress.finish()
            raise CliError(_stopped(error, workdir, root, output)) from error
        progress.finish()
    shutil.rmtree(workdir, ignore_errors=True)

    for warning in result.warnings:
        print(f"Note: {warning}")
    if check is not None and check.note:  # Kokoro read pieces the voice kept skipping words in
        print(f"Note: {check.note}")
    if result.reused_chunks:
        print(f"Picked up where the last run stopped ({_plural(result.reused_chunks, 'piece')}).")
    length = result.chapters[-1].end_seconds if result.chapters else 0.0
    print(
        f"Done: {result.output} ({_duration(length)} of audio, "
        f"{_plural(len(result.chapters), 'chapter')}, "
        f"made in {_duration(time.monotonic() - started)})."
    )
    sys.stdout.flush()
    # After "Done", and never waiting long on another Tomecast's install. A finished book that
    # lost the card on a just-switched build counts too (#86); if that rolls it back, it's
    # said just after "Done". A run that fell back to the CPU (as it started, or partway) says
    # nothing about how the engine build does on the card, so it proves only the others
    # (eSpeak NG). The book is made either way, so a disk that won't take installed.json
    # isn't an error.
    if _lost_card(root, engine, builds, wait=PROVE_WAIT):
        print(f"Note: {UPDATE_FAILED_NOTE}")
        sys.stdout.flush()
    if engine is not None:
        with contextlib.suppress(OSError):
            mark_proven(root, engine.proves(builds))
    return 0


def _lost_card(
    root: Path,
    engine: AutoKokoro | None,
    builds: Mapping[str, Path],
    *,
    wait: float = ROLL_BACK_WAIT,
) -> bool:
    """If the run lost the graphics card on a just-switched engine build, count it, and roll
    that build back once it has lost the card on 3 books (:func:`tomecast.downloads.lost_card`,
    #86). True if it was rolled back. A data folder that can't be written to isn't an error
    here: the run's own outcome is what to report."""
    if engine is None:
        return False
    try:
        return lost_card(root, voices.lost_card_on(engine, builds), wait=wait)
    except OSError:
        return False


_SLASHES = tuple(sep for sep in (os.sep, os.altsep) if sep)


def _check_book(path: Path) -> None:
    """Refuse a book path that isn't a file, saying what it is."""
    if path.is_dir():
        raise CliError(f"{path} is a folder, not a book file")
    if not path.exists():
        raise CliError(f"{path} doesn't exist")
    if not path.is_file():
        raise CliError(f"{path} isn't a file")


def _output_path(given: str | None, output_format: Literal["m4b", "mp3"], book: Path) -> Path:
    """Where to write the audiobook: ``-o`` as typed, or next to the book. For an M4B, a
    folder (one that exists, or a name ending in a slash) means the book's own name inside
    it: ``-o Audiobooks/`` writes ``Audiobooks/BOOK.m4b``. An MP3 folder is named as typed."""
    if given is None:
        return book.with_suffix("") if output_format == "mp3" else book.with_suffix(".m4b")
    output = Path(given)
    if output_format == "m4b":
        folder = given.endswith(_SLASHES)
        # Not Path.is_dir: from Python 3.14 it says False for a name longer than the disk
        # allows, or one in a folder that can't be looked in, so -o Audiobooks/ would be
        # called a folder that doesn't exist.
        try:
            is_folder = stat.S_ISDIR(output.stat().st_mode)
        except (FileNotFoundError, NotADirectoryError):
            is_folder = False
        except OSError as error:
            raise CliError(_unwritable(error, output.parent, output.name)) from None
        if folder and not is_folder:
            raise CliError(f"the folder {given} doesn't exist")
        if folder or is_folder:
            return output / book.with_suffix(".m4b").name
    return output


def _os_problem(
    error: OSError, path: Path, action: Literal["open", "write to"], what: str = ""
) -> str:
    """A plain sentence for a file error, as the window gives one: "couldn't open
    locked.txt: permission denied", "couldn't write to /…/tomecast (Tomecast's data folder):
    permission denied", "the disk holding /… is full: …". ``path`` is what was being opened or
    written to, and ``what`` what it is, if its name doesn't say."""
    if error.errno in _DISK_FULL:
        return f"the disk holding {path} is full: free some space, then run the same command again"
    why = (error.strerror or str(error)).rstrip(".")
    why = why[:1].lower() + why[1:]
    name = path.name if action == "open" else str(path)
    return f"couldn't {action} {name}{f' ({what})' if what else ''}: {why}"


def _language_note(route: voices.Route, book_language: str | None) -> str | None:
    """Routing's note on the book's language (:func:`tomecast.voices.route`), with what can be
    done about it from here: the voices in the book's language, and ``--language`` if the book
    says its language wrong. A book that doesn't say its language, read by a voice that isn't
    English, gets a note suggesting ``--language``."""
    reads = voice_language(route.voice)
    said = normalize_language(book_language)
    if reads is None or said == reads:
        return route.note
    if said is None:
        if route.note or reads == "en":
            return route.note
        return (
            f"This book doesn't say what language it's in, so its numbers and dates are read "
            f"as English, but the voice {route.voice} reads {voice_reads(route.voice)}. If the "
            f"book is in {language_name(reads)}, add --language {reads}."
        )
    if route.note is None:
        return None
    others = voices_for(said)
    hint = f"See `tomecast voices` for {others}; use" if others else "Use"
    return f"{route.note} {hint} --language if the book's language is wrong."


class _EngineNotes:
    """Prints the engine's note (why it uses the CPU although the card was wanted) once,
    and again if it changes: when the card runs out of memory partway through."""

    def __init__(self, engine: AutoKokoro) -> None:
        self._engine = engine
        self._said: str | None = None

    @property
    def pending(self) -> bool:
        return self._engine.warning is not None and self._engine.warning != self._said

    def say(self, stream: TextIO | None = None) -> None:
        if self.pending:
            self._said = self._engine.warning
            print(f"Note: {self._said}", file=stream or sys.stdout)


AGAIN_NOTE = "Run the same command again to make the book with it."
LISTENING_LINE = "Listening back to every piece for skipped words (speech recogniser, CPU)."
WRITING_LINE = "Writing the audiobook… (this can take a few minutes for a long book)"

NO_VULKAN_NOTE = (
    "No usable Vulkan graphics driver was found, so Tomecast will use the CPU. To use the "
    "graphics card, install your distro's Vulkan loader (vulkan-icd-loader, libvulkan1 or "
    "vulkan-loader); Tomecast never installs drivers."
)


def _wants_gpu(requested: bool | None) -> bool:
    """``--gpu`` / ``--no-gpu``, else on when a Vulkan driver and graphics device are there."""
    possible = vulkan_possible()
    if requested and not possible:
        print(f"Note: {NO_VULKAN_NOTE}")
        return False
    return possible if requested is None else requested


def _route(
    voice: str,
    language: str | None,
    speed: float,
    use_gpu: bool,
    root: Path,
    *,
    book: bool = True,
) -> tuple[voices.Route, float, list[str]]:
    """The voice for a book in ``language`` (see :func:`tomecast.voices.route`), the speed
    it's made at, and the notes saying why if either isn't what was asked for, for the caller
    to print. A premium voice is refused without a graphics card; above 2x it's made at 2x. A
    Kokoro voice is never refused. ``book``: there's a book, whose language the note is about
    (:func:`_language_note`); a preview has none."""
    route = voices.route(voice, language, premium_ok=lambda: voices.premium_can_take(root, use_gpu))
    note = _language_note(route, language) if book else route.note
    notes = [note] if note else []
    if not ming.is_ming_voice(route.voice):
        return route, speed, notes
    if not use_gpu:
        raise CliError(voices.NEEDS_GPU)
    if speed > ming.MAX_SPEED:
        notes.append(ming.CAPPED_NOTE)
    return route, ming.capped_speed(speed), notes


def _voice_ahead(args: argparse.Namespace, book_language: str | None, root: Path) -> str:
    """The voice that will read the book, by the same rule (:func:`_route`), worked out before
    OCR and the AI passes, which can take hours. ``book_language`` is what the book says
    (``--language`` goes before it). The route's notes are printed later, with the others.

    Raises:
        CliError: for a premium voice with no graphics card to run it, if the book's language
            wouldn't send it to a Kokoro voice.
    """
    language = args.language or book_language
    try:
        route, _speed, _notes = _route(args.voice, language, args.speed, _addon_gpu(args.gpu), root)
    except CliError:
        _wants_gpu(args.gpu)  # with --gpu, say why there's no card
        raise
    return route.voice


def _engine(
    root: Path,
    voice: str,
    language: str,
    *,
    speed: float,
    use_gpu: bool,
    builds: Mapping[str, Path],
    threads: int | None = None,
    if_card_fails: ming.CardPolicy = ming.DEFAULT_CARD_POLICY,
) -> AutoKokoro:
    """The engine for ``voice`` (:func:`tomecast.voices.make_engine`, with this module's
    engine classes), not started. If the card is slow to say what it is, it says so."""
    engine = voices.make_engine(
        root,
        voice,
        speed=speed,
        use_gpu=use_gpu,
        language=language,
        builds=builds,
        threads=threads,
        if_card_fails=if_card_fails,
        kokoro=AutoKokoro,
        premium=AutoMing,
    )
    engine.on_slow_listing = _slow_listing
    return engine


def _slow_listing() -> None:
    """The graphics card is slow to say what it is (a busy computer): say why nothing moves."""
    print(
        "Waiting for the graphics card to answer (a busy computer can take a minute)…", flush=True
    )


def _hardware_line(engine: AutoKokoro, requested: bool | None) -> str:
    if engine.gpu_description:
        return f"Using the graphics card: {engine.gpu_description}."
    if not engine.use_gpu:
        why = "turned off with --no-gpu" if requested is False else "no graphics card found"
        return f"Using the CPU ({why})."
    return "Using the CPU."


def _measuring() -> None:
    print("Measuring how fast this computer voices (once, a few seconds)…")


def _estimate_line(
    words: int,
    speed: float,
    speedup: float,
    *,
    voice_speed: float | None = None,
    listen_back: bool = False,
) -> str:
    """``"About 2 h 47 min of audio, about 9 min to make here (19.8x real time)."``
    ``voice_speed`` is the engine's own, and ``listen_back`` whether its pieces are listened
    back to (see :func:`tomecast.speed.make_minutes`)."""
    audio = _rough_minutes(audio_minutes(words, speed))
    make = _rough_minutes(
        make_minutes(words, speed, speedup, voice_speed=voice_speed, listen_back=listen_back)
    )
    return f"{audio.capitalize()} of audio, {make} to make here ({speedup:.1f}\u00d7 real time)."


def _rest_line(
    words: int,
    speed: float,
    speedup: float,
    *,
    on_cpu: bool = True,
    voice_speed: float | None = None,
    listen_back: bool = False,
) -> str:
    """``"About 25 min more to make on the CPU (3.1x real time)."``: after the graphics card
    ran out of memory partway (or Kokoro took over from the premium voice, maybe still on
    the card: "… more to make (19.4x real time)."), for the text that's left."""
    make = _rough_minutes(
        make_minutes(words, speed, speedup, voice_speed=voice_speed, listen_back=listen_back)
    )
    where = " on the CPU" if on_cpu else ""
    return f"{make.capitalize()} more to make{where} ({speedup:.1f}\u00d7 real time)."


def _rough_minutes(minutes: float) -> str:
    """``"under 1 min"``, ``"about 9 min"`` or ``"about 2 h 47 min"`` (rounded as the
    window rounds)."""
    whole = math.floor(minutes + 0.5)
    if whole < 1:
        return "under 1 min"
    hours, rest = divmod(whole, 60)
    return f"about {hours} h {rest:02d} min" if hours else f"about {rest} min"


def _doctor() -> int:
    """Print what a bug report needs: system, graphics and installed files."""
    root = data_dir()
    print(f"Tomecast {__version__}")
    print(f"Distro: {_distro()}")
    glibc = glibc_version()
    print(f"glibc: {f'{glibc[0]}.{glibc[1]}' if glibc else 'not found'}")
    machine = scan_machine()
    choice = recommend(machine)
    print(f"CPU threads: {machine.cpus}")
    print(f"Memory: {_memory_text(machine)}")
    print(f"Power: {_power_text(machine)}")
    print(f"Voice threads: {choice.threads}{_fewer_text(choice)}")
    print(f"Python: {platform.python_version()}")
    print(f"Vulkan possible: {'yes' if vulkan_possible() else 'no'}")
    vulkan = build_in_use(AUDIOCPP_VULKAN, root)
    devices: list[GpuDevice] | None = None
    if vulkan is not None:
        devices = list_devices(vulkan / EXECUTABLE, slow=_slow_listing)
        if devices is None:
            print("Vulkan devices: couldn't tell (the graphics-card engine didn't answer)")
        elif devices:
            print("Vulkan devices:")
            for device in devices:
                free = (
                    f"{device.free_bytes / 2**30:.1f} of {device.total_bytes / 2**30:.1f} GiB free"
                )
                print(f"  {device.index}: {device.description} ({device.kind}, {free})")
        else:
            print("Vulkan devices: none found")
    else:
        print("Vulkan devices: not checked (the graphics-card engine isn't installed yet)")
    print(f"Premium voice: {_premium_state(root, devices)}")
    _print_speed_tests(root)
    print(f"Data folder: {root}")
    print("Installed:")
    for asset in ASSETS:
        print(f"  {asset.name}{' (opt-in)' if asset.opt_in else ''}: {_install_state(asset, root)}")
    print("Add-ons (off by default; each downloads its files only once it's turned on):")
    for addon in ADDONS:
        print(f"  {addon.switch}, {addon.name}: {_addon_state(addon, root)}")
    return 0


def _print_speed_tests(root: Path) -> None:
    """For ``tomecast doctor``: each speed kept in speeds.json, and each failed speed test with
    its reason (``tomecast scan`` and the window point here when one fails). Nothing is
    measured."""
    kept = speed_tests.remembered(root)
    if not kept:
        print("Speed tests: none kept yet (a conversion or `tomecast scan` measures them)")
        return
    print("Speed tests:")
    for entry in kept:
        what = speed_tests.describe_key(entry.key)
        what = what[:1].upper() + what[1:]
        if entry.speedup is not None:
            when = f", measured {entry.measured}" if entry.measured else ""
            print(f"  {what}: {entry.speedup:.1f}\u00d7 real time{when}")
        elif entry.failed_at is not None:
            reason = entry.why or "no reason was kept"
            again = (
                f"; not tried again until {_local_time(entry.failed_at + FAILURE_DAYS * 86400)} "
                "or `tomecast scan`"
                if entry.held_back
                else "; tried again next time"
            )
            print(f"  {what}: failed {_local_time(entry.failed_at)} ({reason}){again}")


def _local_time(seconds: float) -> str:
    """``"2026-12-20 14:13"`` in this computer's time zone."""
    return datetime.datetime.fromtimestamp(seconds).strftime("%Y-%m-%d %H:%M")


# A pinned file that's there but whose size or SHA-256 is wrong (changed on disk, or cut
# short): it isn't used, and it's downloaded again the next time it's needed.
DAMAGED_AGAIN = "will be downloaded again when it's next needed"
DAMAGED_STATE = f"damaged (the size or checksum is wrong), {DAMAGED_AGAIN}"


def _addon_state(addon: AddOn, root: Path) -> str:
    """For ``tomecast doctor``: ``"installed"``, or what an add-on still needs: its files
    (``"not installed (171 MB, Apache 2.0; …)"``, and which of them are damaged) and its
    Python extra, if any."""
    states = {asset: file_state(asset, root) for asset in addon.assets}
    missing = [asset for asset, state in states.items() if state == "missing"]
    damaged = [asset for asset, state in states.items() if state == "damaged"]
    needs_extra = f"the {addon.extra} extra: {addon.install_extra}"
    if not missing and not damaged:
        return "installed" if addon.extra_installed() else f"downloaded, but needs {needs_extra}"
    size = _megabytes(sum(asset.size for asset in (*missing, *damaged)))
    if damaged:
        names = ", ".join(asset.name for asset in damaged)
        again = _megabytes(sum(asset.size for asset in damaged))
        state = (
            f"damaged ({names}: the size or checksum is wrong), so {again} will be downloaded again"
        )
        if missing:
            state += f" and {_megabytes(sum(asset.size for asset in missing))} downloaded"
        state += f" when it's next used, after asking ({size} in all, {addon.licence})"
    else:
        state = f"not installed ({size}, {addon.licence}; downloaded when first used, after asking)"
    return state if addon.extra_installed() else f"{state}; also needs {needs_extra}"


def _premium_state(root: Path, devices: list[GpuDevice] | None) -> str:
    """For ``tomecast doctor``: whether the premium voice is installed, and whether the card
    the engine would use has room for it (the scan's rule, :func:`tomecast.machine.recommend`):
    ``"installed; the NVIDIA RTX PRO 1000 has room for it"``. ``devices`` are the cards the
    installed graphics-card build sees (``None``: not known)."""
    assets = voices.required_assets(ming.DEFAULT_VOICE, True)
    missing = [asset for asset in assets if needs_download(asset, root, verify=False)]
    # A file of the right size isn't hashed by needs_download(verify=False): the Installed
    # list hashes them all (file_state), so this row must too, or a damaged model would be
    # "installed" here and "damaged" there.
    damaged = [
        asset
        for asset in assets
        if asset not in missing and not asset.archive and file_state(asset, root) == "damaged"
    ]
    if damaged:
        names = ", ".join(asset.name for asset in damaged)
        installed = f"damaged ({names}: the size or checksum is wrong), {DAMAGED_AGAIN}"
    elif not missing:
        installed = "installed"
    elif any(asset.opt_in for asset in missing):
        size = sum(asset.size for asset in missing) / 1e9
        installed = f"not installed (opt-in, about {size:.1f} GB)"
    else:
        installed = "installed, but the voice engine's own files aren't yet"
    if devices is None:
        return f"{installed}; the graphics cards weren't checked"
    card = pick_device(devices)
    if card is None:
        return f"{installed}; no graphics card to run it on"
    if premium_fits(card):
        return f"{installed}; the {card.description} has room for it"
    return (
        f"{installed}; the {card.description} hasn't room for it "
        f"(it needs {PREMIUM_MIN_GPU_BYTES / 2**30:.0f} GiB in all and "
        f"{PREMIUM_MIN_FREE_GPU_BYTES / 1e9:.0f} GB free)"
    )


def _install_state(asset: Asset, root: Path) -> str:
    """``yes``, ``no``, damaged (a file that's there but isn't the pinned one), or which older
    build is in use and why."""
    state = file_state(asset, root)
    if state == "installed":
        return "yes"
    if state == "damaged":
        return DAMAGED_STATE
    if not asset.archive or build_in_use(asset, root) is None:
        return "no"
    older = f"an older build ({(installed_sha256(asset, root) or '?')[:12]})"
    if (reason := failure(asset, root)) is not None:
        first_line = reason.strip().splitlines()[0] if reason.strip() else "no reason given"
        return f"{older}; the update failed its check here: {first_line}"
    if waiting_check(asset, root):
        return f"{older}; the update is downloaded and will be checked on the next run"
    return f"{older}; the update isn't downloaded yet"


def _scan(args: argparse.Namespace) -> int:
    """Try failed engine updates again, and measure the speed on the CPU and the card."""
    try:
        check_system()
    except EngineError as error:
        raise CliError(str(error)) from error
    root = data_dir()
    use_gpu = _wants_gpu(args.gpu)
    machine = scan_machine()
    print(f"This computer: {_machine_summary(machine)}.")
    if note := memory_note(machine):
        print(f"Note: {note}")
    try:
        forget_failures(root, on_wait=_waiting_for_install)
        forget_speeds(root)
        _prepare(use_gpu, root, assume_yes=args.yes, take_over=True)
        print("Measuring how fast this computer voices (a few seconds each)…")
        speeds = probe(root, gpu=use_gpu)  # which writes what it measured to the data folder
    except OSError as error:
        raise CliError(_os_problem(error, root, "write to", "Tomecast's data folder")) from error
    choice = recommend(scan_machine())
    # The count the CPU was measured with (a charger pulled meanwhile changes today's).
    measured_with = speeds.cpu_threads or choice.threads
    why = _fewer_text(choice) if measured_with == choice.threads else ""
    threads = f"{_plural(measured_with, 'thread')}{why}"
    if speeds.cpu is not None:
        print(f"CPU, {threads}: about {speeds.cpu:.1f}\u00d7 real time.")
    else:
        print("CPU: the speed test didn't work (see `tomecast doctor`).")
    if use_gpu:
        if speeds.gpu is None:
            print("Graphics card: not usable, so Tomecast uses the CPU.")
        else:
            faster = (
                f", {speeds.gpu / speeds.cpu:.1f}\u00d7 as fast as the CPU" if speeds.cpu else ""
            )
            print(f"{speeds.gpu_description}: about {speeds.gpu:.1f}\u00d7 real time{faster}.")
            if voices.scan_recommendation(root).voice == "ming":
                print(PREMIUM_RECOMMENDED)
    return 0


PREMIUM_RECOMMENDED = (
    "This graphics card can run the premium voice (Ming): try `tomecast convert BOOK "
    f"--voice {ming.DEFAULT_VOICE}` (about 1.8 GB to download, asked first)."
)


_FEWER = {ON_BATTERY: "on battery", LOW_MEMORY: "with little memory"}


def _fewer_text(choice: Recommendation) -> str:
    """``" (usually 8; fewer on battery)"`` if the scan picked fewer threads than usual."""
    if not choice.fewer_because:
        return ""
    why = " and ".join(_FEWER.get(reason, reason) for reason in choice.fewer_because)
    return f" (usually {choice.usual_threads}; fewer {why})"


def _memory_text(machine: Machine) -> str:
    """For ``tomecast doctor``: ``"31.0 GiB, 8.1 GiB available"`` (or what's known)."""
    total, free = machine.memory.total_bytes, machine.memory.available_bytes
    if total is None:
        return "unknown"
    available = "unknown" if free is None else f"{free / 2**30:.1f} GiB"
    return f"{total / 2**30:.1f} GiB, {available} available"


def _power_text(machine: Machine) -> str:
    """For ``tomecast doctor``: ``"on battery (a laptop)"``, ``"no battery (a desktop)"``…"""
    power = machine.power
    if power.battery is None:
        return "unknown"
    if not power.battery:
        return "no battery (a desktop)"
    if power.on_battery is None:
        return "a laptop; couldn't tell whether it's plugged in"
    return "on battery (a laptop)" if power.on_battery else "plugged in (a laptop)"


def _machine_summary(machine: Machine) -> str:
    """``"16 CPU threads, 32.8 GB of memory (8.7 GB free), plugged in"``."""
    parts = [_plural(machine.cpus, "CPU thread")]
    total, free = machine.memory.total_bytes, machine.memory.available_bytes
    if total is not None:
        parts.append(
            f"{total / 1e9:.1f} GB of memory"
            + (f" ({free / 1e9:.1f} GB free)" if free is not None else "")
        )
    power = machine.power
    if power.battery is False:
        parts.append("no battery")
    elif power.on_battery is not None:
        parts.append("on battery" if power.on_battery else "plugged in")
    return ", ".join(parts)


def _distro() -> str:
    try:
        text = Path("/etc/os-release").read_text(errors="replace")
    except OSError:
        return "unknown"
    match = re.search(r'^PRETTY_NAME=(?:"([^"]*)"|(\S*))\s*$', text, re.MULTILINE)
    return (match.group(1) or match.group(2)) if match else "unknown"


def _read_book(path: Path, root: Path, *, ai_layout: bool, assume_yes: bool) -> Book:
    """Read the book: with the AI layout pass if it was asked for and the book is a PDF (after
    asking to download its model), else as usual.

    Raises:
        InvalidEbookError: if the book can't be read.
        OSError: if the file can't be opened.
        CliError: if the pass can't be offered (its extra is missing, or the download of its
            model wasn't allowed). A model that fails to download or load doesn't stop it:
            the book is read as usual, with a note.
    """
    if ai_layout:
        if layout_pass.is_pdf(path):
            return _read_with_layout(path, root, assume_yes=assume_yes)
        print(
            f"Note: {layout_pass.ADDON.switch} only changes how PDFs are read, so {path.name} "
            "is read as usual.",
            file=sys.stderr,
        )
    return read_book(path)


def _read_with_layout(
    path: Path,
    root: Path,
    *,
    assume_yes: bool,
    scanned: ScannedText | None = None,
    answers: _Answers | None = None,
) -> Book:
    """Read a PDF with the AI layout pass, and say what it found and which pages (if any) the
    usual reader read instead. Everything it prints goes to stderr, the download's question
    too, so ``tomecast names`` prints only the names on stdout. ``scanned`` holds the pages
    OCR read (``convert --ocr``), which are taken as it read them, and ``answers`` what was
    asked before OCR started.

    If the model can't be downloaded (no connection, a full disk, a file that fails its
    checksum) or loaded (a damaged file, a processor ONNX Runtime can't run on), the usual
    reader reads the whole book instead, as the window does, with a note that says why.
    """
    addon = layout_pass.ADDON
    if not addon.extra_installed():
        raise CliError(
            f"{addon.switch} needs Tomecast's {addon.extra} extra (ONNX Runtime). Add it with: "
            f"{addon.install_extra}"
        )
    printer = _DownloadPrinter()
    consent = _consent(
        root,
        assume_yes,
        needed=f"the AI layout model needs downloading; run again with --yes to allow "
        f"it, or without {addon.switch}",
        refused=f"nothing was downloaded, so the book can't be read with {addon.switch}",
        note=lambda missing: f"Licence: {addon.licence}.",
        on_stderr=True,
    )
    try:
        layout_pass.download(
            root,
            consent=consent if answers is None else answers.before(consent),
            on_download=printer,
            on_wait=lambda: print(_WAITING_FOR_INSTALL, file=sys.stderr, flush=True),
        )
    except DownloadDeclined as error:  # a "no" stops, as it says (it's not a failure)
        raise CliError(str(error)) from error
    except DownloadError as error:
        printer.end_line()  # a download stopped partway: the note goes on a line of its own
        return _read_without_layout(path, error, scanned)
    pages = _PagePrinter(sys.stderr)
    try:
        result = layout_pass.read_with_layout(
            path, root, threads=layout_pass.threads(), on_page=pages.update, scanned=scanned
        )
    except LayoutUnavailable as error:
        pages.finish()  # the note goes on a line of its own
        return _read_without_layout(path, error, scanned)
    finally:
        pages.finish()  # (once is enough: it ends the line only if one is open)
    found = layout_pass.found_text(result.found)
    print(
        f"Read the layout with AI: {_plural(result.pages, 'page')} in "
        f"{_duration(result.seconds)}{f'; found {found}' if found else ''}.",
        file=sys.stderr,
    )
    if result.fallbacks:
        them = "it" if len(result.fallbacks) == 1 else "them"
        print(
            "Note: the layout model's boxes couldn't be trusted on "
            f"{layout_pass.fallback_pages(result.fallbacks)}, so the usual reader read {them}:",
            file=sys.stderr,
        )
        for page, why in result.fallbacks[:FALLBACKS_SHOWN]:
            print(f"  page {page + 1}: {why}", file=sys.stderr)
        if len(result.fallbacks) > FALLBACKS_SHOWN:
            print(f"  …and {len(result.fallbacks) - FALLBACKS_SHOWN} more.", file=sys.stderr)
    return result.book


FALLBACKS_SHOWN = 5  # the pages whose reasons are printed (they're listed in full above)


def _read_without_layout(path: Path, error: Exception, scanned: ScannedText | None = None) -> Book:
    """Read the book as usual (with the pages OCR read, if any), because the AI layout model
    couldn't be downloaded or loaded, and say so (with why): the pass is an add-on, and the
    book can be read without it."""
    print(
        f"Note: the AI layout model couldn't be used, so {path.name} is read as usual:",
        file=sys.stderr,
    )
    print(f"  {error}", file=sys.stderr)
    return read_book(path, scanned=scanned)


class _PagePrinter:
    """Shows how far the AI layout pass has got, on one updating line (or a line every tenth
    of the book in logs)."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        # Its own escape sequence gets past the filter that keeps the book's off the terminal.
        self._control = (
            stream.write_unfiltered if isinstance(stream, _TerminalText) else stream.write
        )
        self._interactive = stream.isatty()
        self._shown = False
        self._tenth = -1

    def update(self, done: int, total: int, seconds_left: float | None) -> None:
        if not 0 <= done < total:
            return  # the last page is read: the summary comes next
        line = f"Reading the layout with AI: page {done + 1:,} of {total:,}"
        if seconds_left is not None:
            line += f", about {_duration(seconds_left)} left"
        if self._interactive:
            self._stream.write(f"\r{line}")
            self._control("\033[K")  # clear the rest of the line
            self._stream.flush()
            self._shown = True
        elif (tenth := 10 * done // total) > self._tenth:
            self._tenth = tenth
            self._stream.write(line + "\n")

    def finish(self) -> None:
        if self._shown:
            self._stream.write("\n")
            self._shown = False


def _text_prep(book: Book, book_path: Path | None, root: Path) -> tuple[TextPrep, list[str]]:
    """The text prep for ``book``: its language's rules plus the pronunciation lists (the
    global one, then the one next to the book file), and warnings about any bad list lines."""
    fixes, warnings = pronunciations.load_for_book(root, book_path)
    return TextPrep.for_language(book.language, fixes), warnings


def _addon_gpu(requested: bool | None) -> bool:
    """Whether OCR and the AI cleanup pass may use the graphics card: as ``--gpu`` /
    ``--no-gpu`` say, else when a Vulkan driver and a graphics device are there (quietly: the
    voice's own check says why not)."""
    return requested is not False and vulkan_possible()


def _ocr_hint(book_path: Path, error: ScannedPdfError) -> str:
    """How to read a refused scan: "Run again with --ocr to read its 10 pages with OCR (about
    3 min here, after a 1.9 GB download, once)."."""
    takes = _ocr_takes(book_path, error.pages, error.page_count)
    if takes is None:
        return "Run again with --ocr to read it with OCR."
    pages = _plural(len(error.pages), "page")
    return f"Run again with --ocr to read its {pages} with OCR ({takes})."


def _redo_hint(book_path: Path, pages: Survey) -> str:
    """That most of a PDF's pages have an earlier OCR's text, and how to read them again:
    "275 of the 284 pages are scans with text from an earlier OCR, which can have mistakes. To
    read them again with OCR, run again with --redo-ocr (about 14 min here)."."""
    old = pages.hidden_text
    takes = _ocr_takes(book_path, old, pages.pages)
    one = len(old) == 1
    return (
        f"{len(old):,} of the {_plural(pages.pages, 'page')} {'is a scan' if one else 'are scans'} "
        f"with text from an earlier OCR, which can have mistakes. To read {'it' if one else 'them'}"
        f" again with OCR, run again with --redo-ocr{f' ({takes})' if takes else ''}."
    )


def _ocr_takes(book_path: Path, pages: Sequence[int], page_count: int) -> str | None:
    """What reading ``pages`` with OCR takes here: "about 3 min here, after a 1.9 GB download,
    once". ``None`` if the PDF can't be opened."""
    root = data_dir()
    use_gpu = _addon_gpu(None)
    try:
        offer = ocr.make_offer(
            book_path,
            pages,
            page_count,
            root=root,
            use_gpu=use_gpu,
            threads=recommend(scan_machine()).threads,
        )
    except OSError:
        return None
    takes = f"{_rough_minutes(offer.seconds / 60)} here"
    if offer.download:
        takes += f", after a {_gigabytes(offer.download)} download, once"
    return takes


def _without_ocr_note(
    book_path: Path, pages: Sequence[int], error: Exception, old_text: Sequence[int] = ()
) -> None:
    """Say that OCR failed on a PDF's few picture pages (``pages``), so the book is read
    without them, and on the pages that have an earlier OCR's text (``old_text``), so that
    text is read."""
    so = []
    if old_text:
        so.append(f"the old text on {ocr.page_list(old_text)} is read")
    if pages:
        so.append(f"{ocr.page_list(pages)} {'is' if len(pages) == 1 else 'are'} left out")
    print(
        f"Note: OCR couldn't be used, so {', '.join(so)} and the rest of "
        f"{book_path.name} is read as usual (run again to try OCR again):",
        file=sys.stderr,
    )
    for line in str(error).splitlines():
        print(f"  {line}", file=sys.stderr)


def _furniture_note(args: argparse.Namespace) -> None:
    """With ``--keep-page-numbers``, say what it can't bring back on pages OCR read: the
    running heads and page numbers the layout model is sure of are never sent to the OCR
    model (docs/architecture.md, "Layout first")."""
    if args.keep_page_numbers:
        print(
            "Note: on the scanned pages, the running heads and page numbers the layout model is "
            "sure of aren't read, so --keep-page-numbers keeps only the others there.",
            file=sys.stderr,
        )


class _OcrFailed(CliError):
    """The OCR add-on couldn't read the pages: a download or llama-server failed, say (not the
    user's "no", which is a plain :class:`CliError`). A PDF that isn't a scan is read without
    them instead."""


class _Answers:
    """What the user has already said yes or no to downloading in this run. OCR can take hours,
    so everything the run needs is asked about before it starts (:func:`_ask_ahead`), and the
    later steps, which download their own files, don't ask again."""

    def __init__(self) -> None:
        self._agreed: set[Asset] = set()
        self._declined: set[Asset] = set()

    def ask(self, consent: Consent, missing: Sequence[Asset], updates: bool) -> None:
        """Ask ``consent`` about ``missing`` now, and keep the answer."""
        (self._agreed if consent(missing, updates) else self._declined).update(missing)

    def before(self, consent: Consent) -> Consent:
        """``consent``, asked only about what hasn't been answered yet."""

        def answered(missing: Sequence[Asset], updates: bool) -> bool:
            new = [asset for asset in missing if asset not in self._agreed]
            if not new:
                return True
            if all(asset in self._declined for asset in new):
                return False
            return consent(new, updates)

        return answered


def _ask_ahead(
    args: argparse.Namespace,
    root: Path,
    *,
    voice: str,
    use_gpu: bool,
    ai_layout: bool,
    answers: _Answers,
) -> None:
    """Ask, once, about everything a run with OCR has to download: OCR's files, the voice's and
    the AI add-ons' (``ai_layout``: the layout pass will read the book too). A no stops the run
    before any page is read, and so does having nobody to ask.

    What the run can go on without keeps its own question, when nothing else is missing: an
    engine's update (the build in use stays) and the AI cleanup pass (the rules clean the book).
    """
    for_ocr = ocr.missing(root, use_gpu, verify=True)
    for_voice = [a for a in voices.required_assets(voice, use_gpu) if needs_download(a, root)]
    layout = [layout_pass.MODEL] if ai_layout and needs_download(layout_pass.MODEL, root) else []
    cleanup = [LFM3_QAD_Q4_0] if args.ai_cleanup and needs_download(LFM3_QAD_Q4_0, root) else []
    missing = list(dict.fromkeys((*for_ocr, *layout, *for_voice)))
    needed = [a for a in missing if not a.archive or build_in_use(a, root) is None]

    def note(listed: Sequence[Asset]) -> str:
        notes = [
            f"Licences: {ocr.LICENCES}." if for_ocr else None,
            voices.premium_note(for_voice),
            _cleanup_licence() if LFM3_QAD_Q4_0 in listed else None,
        ]
        return "\n".join(said for said in notes if said)

    consent = _consent(
        root,
        args.yes,
        needed="the OCR add-on needs downloading; run again with --yes to allow it"
        if for_ocr
        else "downloads are needed; run again with --yes to allow them",
        refused="nothing was downloaded, so the scanned pages can't be read"
        if for_ocr
        else "nothing was downloaded, so the book can't be converted",
        note=note,
    )
    if needed:
        answers.ask(consent, [*missing, *cleanup], False)
        return
    if missing:
        answers.ask(consent, missing, True)
    if cleanup:
        answers.ask(_cleanup_consent(root, args.yes), cleanup, False)


def _read_scan(
    args: argparse.Namespace,
    book_path: Path,
    pages: Sequence[int],
    page_count: int,
    *,
    voice: str,
    answers: _Answers,
    old_text: Sequence[int] = (),
    ai_layout: bool = False,
) -> tuple[Book, ocr.ScanResult]:
    """Read ``pages`` of the PDF with the OCR add-on (``--ocr``), downloading it first after
    asking (about everything the run needs, ``voice``'s files too: :func:`_ask_ahead`), and
    return the book and what was read. The pages are saved as they're read, so a run stopped
    with Ctrl-C carries on where it was. ``old_text`` are the pages that have an earlier OCR's
    text (``--redo-ocr``).

    Raises:
        CliError: if the ``layout`` extra isn't installed, or the user said no to the
            download; :class:`_OcrFailed` if reading failed.
    """
    if (why := ocr.layout_extra_missing()) is not None:
        raise CliError(why)
    root = data_dir()
    use_gpu = _addon_gpu(args.gpu)
    threads = recommend(scan_machine()).threads
    try:
        offer = ocr.make_offer(
            book_path, pages, page_count, root=root, use_gpu=use_gpu, threads=threads
        )
    except OSError as error:
        raise CliError(str(error)) from error
    already = f" ({_plural(offer.done, 'page')} read already)" if offer.done else ""
    print(
        f"Reading {_plural(len(pages), 'scanned page')} with OCR{already}: "
        f"{_rough_minutes(offer.seconds / 60)} here. {ocr.ABOUT}."
    )

    _ask_ahead(args, root, voice=voice, use_gpu=use_gpu, ai_layout=ai_layout, answers=answers)
    downloads = _DownloadPrinter()
    consent = _consent(
        root,
        args.yes,
        needed="the OCR add-on needs downloading; run again with --yes to allow it",
        refused="nothing was downloaded, so the scanned pages can't be read",
        note=lambda missing: f"Licences: {ocr.LICENCES}.",
    )
    try:
        ocr.prepare(
            root,
            use_gpu,
            consent=answers.before(consent),
            on_download=downloads,
            on_wait=_waiting_for_install,
        )
    except DownloadDeclined as error:  # a "no" stops, as it says (it's not a failure)
        downloads.end_line()
        raise CliError(str(error)) from error
    except (DownloadError, OcrUnavailable) as error:
        downloads.end_line()  # a download stopped partway: the error goes on a line of its own
        raise _OcrFailed(str(error)) from error
    downloads.end_line()
    printer = _OcrPagePrinter(sys.stderr)

    said: list[str] = []

    def reading(where: ocr.Reading) -> None:
        if where.card:
            print(f"Reading the pages on the graphics card: {where.card}.", flush=True)
            return
        cpu = f"the CPU ({_plural(threads, 'thread')})"
        if where.warning is None:
            print(f"Reading the pages on {cpu}.", flush=True)
            return
        # The card was wanted, and the time said above was the card's: say why, and the CPU's.
        said.append(where.warning)
        print(where.warning)
        print(
            f"Reading the pages on {cpu}: {_rough_minutes(where.seconds / 60)} here.",
            flush=True,
        )

    try:
        result = ocr.read_scan(
            book_path,
            pages,
            root=root,
            use_gpu=use_gpu,
            threads=threads,
            progress=printer.update,
            on_reading=reading,
            old_text=old_text,
        )
    except KeyboardInterrupt:
        printer.finish()
        print("The pages read so far are saved. Run the same command again to continue.")
        raise
    except (OcrUnavailable, LlamaServerError, InvalidEbookError, OSError) as error:
        printer.finish()
        message = str(error)
        if isinstance(error, LlamaServerError):
            message = f"OCR failed: {message}\nThe pages read so far are saved."
        raise _OcrFailed(message) from error
    printer.finish()
    if result.warning and result.warning not in said:
        print(f"Note: {result.warning}")
    if result.book is None or result.scanned is None:  # not stopped from here, but to be safe
        raise _OcrFailed("reading the scanned pages stopped before the end")
    # Pages read only in part are in the book's warnings, said before the voice starts.
    print(f"Read {_plural(len(pages), 'scanned page')} in {_duration(result.seconds)}.")
    return result.book, result


class _OcrPagePrinter:
    """Shows OCR progress on one updating line (or a line every tenth of the way in logs)."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        # Its own escape sequence gets past the filter that keeps the book's off the terminal.
        self._control = (
            stream.write_unfiltered if isinstance(stream, _TerminalText) else stream.write
        )
        self._interactive = stream.isatty()
        self._shown = False
        self._tenth = -1

    def update(self, progress: ocr.Progress) -> None:
        if progress.done >= progress.total:
            return
        line = (
            f"Reading page {progress.done + 1:,} of {progress.total:,} · "
            f"about {_duration(progress.seconds_left)} left"
        )
        if progress.unread:
            line += f" · {_plural(len(progress.unread), 'page')} not read in full"
        if self._interactive:
            self._stream.write(f"\r{line}")
            self._control("\033[K")  # clear the rest of the line
            self._stream.flush()
            self._shown = True
        elif (tenth := 10 * progress.done // max(1, progress.total)) > self._tenth:
            self._tenth = tenth
            self._stream.write(line + "\n")
            self._stream.flush()

    def finish(self) -> None:
        if self._shown:
            self._stream.write("\n")
            self._shown = False


def _names(args: argparse.Namespace) -> int:
    book_path: Path = args.book
    _check_book(book_path)
    root = data_dir()
    try:
        book = _read_book(book_path, root, ai_layout=args.ai_layout, assume_yes=args.yes)
    except InvalidEbookError as error:
        raise CliError(naming_the_book(str(error), book_path.name)) from error
    except OSError as error:
        raise CliError(_os_problem(error, book_path, "open")) from error
    if not book.chapters:
        raise CliError(f"no readable text found in {book_path.name}")

    fixes, warnings = pronunciations.load_for_book(root, book_path)
    for warning in warnings:
        print(f"Note: {warning}", file=sys.stderr)
    found = find_book_names(book, min_count=max(1, args.min_count), skip=fixes.written_words())
    if not found:
        print("No unusual names found.")
        return 0
    shown = found if args.limit <= 0 else found[: args.limit]
    width = max(len(name.word) for name in shown)
    for name in shown:
        print(f"{name.word:<{width}}  {name.count:>5}")
    if len(shown) < len(found):
        print(f"\n…and {len(found) - len(shown)} more (use --limit 0 to see them all).")
    print(
        f"\nHear one with `tomecast preview NAME`. To fix one, add a line like "
        f"`Name → say-it-like-this` to {pronunciations.book_list_path(book_path)} "
        f"(this book) or {pronunciations.global_list_path(root)} (every book)."
    )
    return 0


def _preview(args: argparse.Namespace) -> int:
    text = " ".join(args.text).strip()
    output: Path | None = args.output
    if output is not None:
        if output.is_dir():
            raise CliError(f"{output} is a folder: give the preview a file name ending in .wav")
        if output.suffix.lower() != ".wav":  # it's WAV audio, whatever the name says
            raise CliError(
                f"{output} doesn't end in .wav: the preview is a WAV file, so give it a name "
                f"like {output.with_suffix('.wav').name}"
            )
        if output.exists() and not args.force:
            raise CliError(f"{output} already exists (use --force to overwrite it)")
        if not output.parent.is_dir():
            raise CliError(f"the folder {output.parent} doesn't exist")
    elif find_player() is None:
        raise CliError(
            f"no audio player found ({', '.join(PLAYERS)}). Use -o FILE.wav to save the sound "
            "instead."
        )
    book_path: Path | None = args.book
    if book_path is not None:
        _check_book(book_path)
    try:
        check_system()
    except EngineError as error:
        raise CliError(str(error)) from error

    root = data_dir()
    spoken = text
    if not args.raw:
        fixes, warnings = pronunciations.load_for_book(root, book_path)
        for warning in warnings:
            print(f"Note: {warning}", file=sys.stderr)
        language = args.language
        if language is None and book_path is not None:
            language = _book_language(book_path)
        spoken = TextPrep.for_language(language, fixes).body(text)
    if not any(character.isalnum() for character in spoken):
        raise CliError("there's nothing to say: give it a word or a sentence")
    if spoken != text:
        print(f"Saying: {spoken}")

    use_gpu = _wants_gpu(args.gpu)
    _unused, speed, route_notes = _route(args.voice, None, args.speed, use_gpu, root, book=False)
    for line in route_notes:
        print(f"Note: {line}")
    try:
        builds = _prepare(use_gpu, root, assume_yes=args.yes, voice=args.voice).builds
    except OSError as error:
        raise CliError(_os_problem(error, root, "write to", "Tomecast's data folder")) from error
    with tempfile.TemporaryDirectory(prefix="tomecast-preview-") as folder:
        wav = Path(folder) / "preview.wav"
        try:
            # A premium preview never quietly turns into Kokoro: if the card fails, it stops.
            with _engine(
                root, args.voice, "en", speed=speed, use_gpu=use_gpu, builds=builds,
                if_card_fails="stop",
            ) as engine:  # fmt: skip
                notes = _EngineNotes(engine)
                notes.say(sys.stderr)
                _voice_text(engine, spoken, wav)
                notes.say(sys.stderr)  # the card ran out of memory partway
            if problem := audio_problem(wav, spoken):
                raise CliError(f"the voice made no usable audio: {problem}")
            # Above 1.5x the voice speaks at 1.5x and the rest is a time-stretch, which the
            # book gets when it's packaged: the preview gets it too, so it sounds the same.
            if engine.tempo != 1.0:
                stretched = Path(folder) / "stretched.wav"
                stretch_wav(wav, stretched, engine.tempo)
                wav = stretched
            if output is not None:
                _save_preview(wav, output)
                print(f"Saved {output}")
            else:
                play(wav)
        except (EngineError, OSError, wave.Error, RuntimeError, ming.CardStopped) as error:
            if isinstance(error, OSError) and error.errno in _DISK_FULL:
                # The preview is made in a temporary folder, unless the error names a file.
                named = error.filename
                where = (
                    Path(os.fsdecode(named)).parent
                    if isinstance(named, str | bytes | os.PathLike)
                    else Path(folder).parent
                )
                raise CliError(_os_problem(error, where, "write to")) from error
            raise CliError(str(error)) from error
    return 0


def _book_language(book: Path) -> str | None:
    """The language a book says it's in, for ``preview --book``. A book Tomecast can't read
    gets a note, and English."""
    try:
        return read_book(book).language
    except InvalidEbookError as error:
        print(
            f"Note: couldn't read {book.name} ({error}), so the English rules are used.",
            file=sys.stderr,
        )
        return None
    except OSError as error:
        raise CliError(_os_problem(error, book, "open")) from error


def _save_preview(wav: Path, output: Path) -> None:
    try:
        shutil.copyfile(wav, output)
    except OSError as error:
        raise CliError(_os_problem(error, output, "write to")) from error


def _voice_text(engine: VoiceEngine, text: str, output: Path) -> None:
    """Voice ``text`` into ``output``, in pieces if it is longer than the engine takes."""
    pieces = [c.text for c in chunk_paragraphs(0, [text], engine.max_chars) if c.speakable]
    if len(pieces) == 1:
        engine.synthesize(pieces[0], output)
        return
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pieces-") as folder:
        parts = []
        for index, piece in enumerate(pieces):
            part = Path(folder) / f"{index}.wav"
            engine.synthesize(piece, part)
            parts.append(part)
        concatenate_wavs(parts, output, gap_seconds=0.2)


def _cleanup_licence() -> str:
    """The AI cleanup model's licence, shown before the model is downloaded."""
    licence = manifest.LFM3_LICENCE
    return f"Licence: {licence.name}. {licence.summary}\nRead it at {licence.url}"


def _cleanup_consent(root: Path, assume_yes: bool) -> Consent:
    """Ask before downloading the AI cleanup pass's files. The book can be made without the
    pass, so a no, or nobody to ask, doesn't stop the run."""
    from tomecast.ai import cleanup_pass  # only loaded when the pass is asked for

    def consent(missing: Sequence[Asset], updates: bool) -> bool:
        total = sum(asset.size for asset in missing)
        print(
            "The AI cleanup pass has an update to download:"
            if updates
            else "The AI cleanup pass needs to download these once:"
        )
        for asset in missing:
            print(f"  • {asset.name} ({_megabytes(asset.size)})")
        print(f"Total: {cleanup_pass.gigabytes(total)}, saved in {root}")
        if LFM3_QAD_Q4_0 in missing:  # the model's licence, before the model is downloaded
            print(_cleanup_licence())
        if assume_yes:
            return True
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            print("Note: run again with --yes to allow the download.")
            return False
        try:
            answer = input("Download now? [y/N] ")
        except EOFError:  # Ctrl-D: no
            print()
            answer = ""
        return answer.strip().lower() in {"y", "yes"}

    return consent


def _ai_cleanup(
    book: Book, root: Path, *, assume_yes: bool, use_gpu: bool, answers: _Answers
) -> Book:
    """Run the AI cleanup pass (``--ai-cleanup``) and say what it did, and where: on the
    graphics card when ``use_gpu`` and there's one to use, else on the CPU. It never stops the
    conversion: if it can't run, the book is cleaned by the rules alone, with a note."""
    from tomecast.ai import cleanup_pass  # only loaded when the pass is asked for

    stream: TextIO = sys.stderr
    printer = _DownloadPrinter()

    def started() -> None:
        printer.end_line()
        print(f"Tidying up with AI ({cleanup_pass.MODEL_NAME}, on this computer)…")

    said: list[str] = []

    def running(where: cleanup_pass.Running) -> None:
        if where.card:
            print(f"Tidying up on the graphics card: {where.card}.", flush=True)
            return
        if where.warning is not None:  # the card was wanted: why it isn't used
            said.append(where.warning)
            print(where.warning)
        print(f"Tidying up on the CPU ({_plural(where.threads, 'thread')}).", flush=True)

    def chapter_done(done: int, total: int) -> None:
        if stream.isatty():
            stream.write(f"\r  AI pass: chapter {done:,} of {total:,}")
            if done >= total:
                stream.write("\n")
            stream.flush()

    result = cleanup_pass.run_pass(
        book,
        root,
        consent=answers.before(_cleanup_consent(root, assume_yes)),
        on_download=printer,
        progress=chapter_done,
        on_start=started,
        use_gpu=use_gpu,
        on_running=running,
    )
    printer.end_line()  # a download that stopped partway: the note goes on a line of its own
    if result.judged is not None:
        left_out = result.judged.dropped
        print(f"The AI pass left out {_plural(left_out, 'line')}.")
    if result.warning and result.warning not in said:  # the card stopped working part way
        print(f"Note: {result.warning}", file=sys.stderr)
    if result.note:
        print(f"Note: {result.note}", file=sys.stderr)
    return result.book


def _cleanup_options(args: argparse.Namespace) -> CleanupOptions:
    return CleanupOptions(
        page_numbers=not args.keep_page_numbers,
        footnotes="end" if args.footnotes == "end" else "drop",
        skip=frozenset() if args.keep_front_matter else frozenset(Matter),
    )


def _cleanup_notes(removed: Sequence[Removal], chapters: Sequence[Chapter]) -> list[str]:
    """What cleanup left out, in a few lines: sections skipped, then counts per rule."""
    sections = [r for r in removed if r.rule in set(Matter)]
    counts: dict[str, int] = {}
    for removal in removed:
        if removal.rule not in set(Matter):
            counts[removal.rule] = counts.get(removal.rule, 0) + 1
    lines = []
    if sections:
        names = ", ".join(f"“{_display_name(r, chapters)}”" for r in sections)
        lines.append(f"Skipping {_plural(len(sections), 'section')}: {names}.")
    if counts:
        parts = ", ".join(f"{RULES[rule]} ({count:,})" for rule, count in counts.items())
        lines.append(f"Left out: {parts}.")
    return lines


def _nothing_to_read(book: Path, removed: Sequence[Removal], chapters: Sequence[Chapter]) -> str:
    """Why there's nothing to voice: the book has no text, or cleanup left all of it out
    (then say what it left out, rather than that there's no text)."""
    if not removed:
        return f"no readable text found in {book.name}"
    notes = " ".join(_cleanup_notes(removed, chapters))
    return f"nothing is left to read in {book.name}: cleanup left all of its text out. {notes}"


def _display_name(removal: Removal, chapters: Sequence[Chapter]) -> str:
    if removal.chapter is not None and chapters[removal.chapter].title:
        return chapters[removal.chapter].title
    return removal.text


def _interrupt(signum: int, frame: object) -> None:
    if signum != signal.SIGTERM:  # a hang-up: what's said from now on mustn't stop the cleanup
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, _TerminalText):
                stream.hung_up = True
    raise KeyboardInterrupt


def _check_output(
    output: Path, output_format: Literal["m4b", "mp3"], book: Path, *, force: bool
) -> None:
    """Refuse an output path that can't work, before anything is voiced: the book itself, one
    that exists (without ``force``), is the wrong kind for the format (``force`` doesn't change
    that), is in a folder that doesn't exist, or can't be written there."""
    try:
        taken = output.exists() or output.is_symlink()
        folder = output.is_dir()
        parent_is_folder = output.parent.is_dir()
    except OSError as error:  # a name longer than the disk allows, or a folder it can't look in
        raise CliError(_unwritable(error, output.parent, output.name)) from None
    if _same_file(output, book):
        raise CliError(
            f"the audiobook would replace the book itself ({output}); choose another name with -o"
        )
    if output_format == "m4b" and folder:
        raise CliError(
            f"{output} is a folder. Give the audiobook a file name, like "
            f"-o {output / book.with_suffix('.m4b').name}"
        )
    if output_format == "m4b" and output.suffix.lower() == ".mp3":
        raise CliError(
            f"{output} ends in .mp3, but the audiobook is an M4B file. Use --format mp3 for "
            "MP3s (one per chapter, in a folder), or a name ending in .m4b"
        )
    if output_format == "m4b" and not output.name.lower().endswith((".m4b", ".m4a", ".mp4")):
        raise CliError(
            f"{output} doesn't end in .m4b, but the audiobook is an M4B file. "
            "Choose a name ending in .m4b with -o"
        )
    if output_format == "mp3" and taken and not folder:
        raise CliError(
            f"{output} is a file, but --format mp3 makes a folder of MP3s. "
            "Choose a folder name with -o"
        )
    if taken and not force:
        raise CliError(f"{output} already exists (use --force to overwrite it)")
    if not parent_is_folder:
        raise CliError(f"the folder {output.parent} doesn't exist")
    # Make, then remove, what packaging writes next to the output under a hidden name (with a
    # byte in it), so a folder Tomecast can't write to, a full disk or a name the disk doesn't
    # allow is found now, not after the whole book is voiced, when ffmpeg can only fail with
    # its own log and running it again fails the same way.
    tag = uuid.uuid4().hex[:8]
    if output_format == "m4b":
        _try_writing(output.parent / f".{output.stem}.{tag}.partial.m4b", output)
    else:
        _try_writing(output.parent / f".{output.name}.{tag}.partial", output, folder=True)
        if folder:  # --force: the new MP3s are moved into it
            _try_writing(output / f".{tag}.partial.mp3", output)


def _same_file(output: Path, book: Path) -> bool:
    try:
        return os.path.samefile(output, book)
    except OSError:  # nothing there (or a dangling link): not the book
        return False


def _try_writing(path: Path, output: Path, *, folder: bool = False) -> None:
    """Make a file at ``path`` (or a folder, with a file in it), write a byte, and remove it.
    Raise :class:`CliError` saying plainly why the audiobook can't be saved at ``output``."""
    made = False
    try:
        if folder:
            os.mkdir(path)
            made = True
        handle = os.open(
            path / "01.mp3" if folder else path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644
        )
        made = True
        try:
            os.write(handle, b"\0")  # a disk with no room left fails here
        finally:
            os.close(handle)
    except FileExistsError:  # somebody else's, so not ours to remove; the name works
        pass
    except OSError as error:
        raise CliError(_unwritable(error, path.parent, output.name)) from None
    finally:
        if made:
            with contextlib.suppress(OSError):
                if folder:
                    shutil.rmtree(path)
                else:
                    path.unlink()


def _unwritable(error: OSError, folder: Path, name: str) -> str:
    where = os.path.abspath(folder)
    if error.errno in _DISK_FULL:
        return (
            f"the disk holding {where} is full: free some space on it, or use -o to save the "
            "audiobook somewhere else"
        )
    if error.errno == errno.ENAMETOOLONG:
        return (
            f"the name “{name}” is too long for the disk holding {where}: choose a shorter one "
            "with -o"
        )
    if error.errno in {errno.EINVAL, errno.EILSEQ}:
        return (
            f"the name “{name}” isn't allowed on the disk holding {where}: choose another with -o"
        )
    if error.errno in {errno.EACCES, errno.EPERM, errno.EROFS}:
        return f"can't save the audiobook in {where}: use -o to save it somewhere else"
    return (
        f"can't save the audiobook in {where} ({error.strerror or error}): use -o to save it "
        "somewhere else"
    )


def _saved_note(workdir: Path) -> str:
    if any((workdir / "chunks").glob("*.wav")):
        return "The audio made so far is saved. Run the same command again to continue."
    return ""


# errno values that mean the disk (or the user's share of it) is full.
_DISK_FULL = frozenset({errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)})
# What ffmpeg says for those (its log is all Tomecast gets from it).
_FFMPEG_DISK_FULL = ("No space left on device", "Disk quota exceeded")


def _stopped(error: BaseException, workdir: Path, root: Path, output: Path) -> str:
    """What a run that stopped with ``error`` while voicing or packaging says: the error, and
    that the audio made so far is saved. A disk that filled up is said plainly, naming its
    folder, instead of "[Errno 28] No space left on device" or ffmpeg's log, and says to free
    some space first: running the same command again before that fails the same way."""
    saved = _saved_note(workdir)
    folder = _full_disk(error, root, output.parent)
    if folder is None:
        return f"{error}\n{saved}".rstrip()
    message = f"the disk holding {folder} is full: free some space, then run the same command again"
    if saved:
        message += " to continue (the audio made so far is saved)"
    if folder == os.path.abspath(output.parent) and folder != os.path.abspath(root):
        message += ". Or use -o to save the audiobook somewhere else"
    return message


def _full_disk(error: BaseException, root: Path, output_folder: Path) -> str | None:
    """The folder whose disk filled up, if that's what stopped the run (``error``, or what
    caused it): the data folder or the audiobook's, whichever holds the file the error names
    (else that file's own folder). With no file named, the audiobook's folder if ffmpeg said
    so (it writes only the audiobook), and otherwise the data folder (the voiced pieces and
    packaging's scratch files go there)."""
    data, books = os.path.abspath(root), os.path.abspath(output_folder)
    seen: set[int] = set()
    link: BaseException | None = error
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        if (
            isinstance(link, PackagingError)
            and link.exit_code is not None  # ffmpeg failed: its last lines say why
            and any(words in (link.log_tail or "") for words in _FFMPEG_DISK_FULL)
        ):
            return books
        if isinstance(link, OSError) and link.errno in _DISK_FULL:
            for name in (link.filename, link.filename2):
                if isinstance(name, str | bytes | os.PathLike):
                    path = Path(os.path.abspath(os.fsdecode(name)))
                    # The deeper folder first, if one is inside the other.
                    for folder in sorted((data, books), key=len, reverse=True):
                        if path.is_relative_to(folder):
                            return folder
                    return str(path.parent)
            return data
        suppressed = link.__cause__ is not None or link.__suppress_context__
        link = link.__cause__ if suppressed else link.__context__
    return None


# The disk-space estimate is rough (a voice's pace varies, and the audiobook's pauses between
# pieces aren't words), so it's taken a quarter higher.
_SPACE_MARGIN = 1.25
_PIECES = "the voiced pieces"


def _space_notes(
    plan: Sequence[Chunk], voice: str, speed: float, workdir: Path, root: Path, output: Path
) -> list[str]:
    """A note for each disk that looks too full for this run, said before anything is voiced:
    the voiced pieces go into the work folder (:func:`~tomecast.speed.pieces_bytes`) and the
    audiobook next to ``output`` (:func:`~tomecast.speed.audiobook_bytes`), and a disk that
    holds both needs room for both. Pieces already voiced (a run that picks up where one
    stopped) are counted as done. Only notes: the estimate can be wrong, so the run goes on.
    A disk whose free space can't be read isn't checked."""
    words = sum(spoken_words(chunk.text) for chunk in plan if chunk.speakable)
    try:
        done = sum(wav.stat().st_size for wav in (workdir / "chunks").glob("*.wav"))
    except OSError:
        done = 0
    pieces = pieces_bytes(words, speed, premium=ming.is_ming_voice(voice)) * _SPACE_MARGIN - done
    audiobook = audiobook_bytes(words, speed) * _SPACE_MARGIN
    # Each disk's needs: the folder to look at, the folder to name, the bytes, and what for.
    disks: dict[int, list[tuple[Path, Path, float, str]]] = {}
    for need in (
        (workdir, root, pieces, _PIECES),
        (output.parent, output.parent, audiobook, "the audiobook"),
    ):
        if need[2] > 0 and (disk := _disk_of(need[0])) is not None:
            disks.setdefault(disk, []).append(need)
    notes = []
    for needs in disks.values():
        needed = sum(size for _, _, size, _ in needs)
        try:
            free = shutil.disk_usage(needs[0][0]).free
        except OSError:
            continue
        if free >= needed:
            continue
        where = " and ".join(dict.fromkeys(os.path.abspath(named) for _, named, _, _ in needs))
        what = " and ".join(what for _, _, _, what in needs)
        advice = (
            "the run will stop when the disk is full"
            if needs[0][3] == _PIECES
            else "use -o to save the audiobook somewhere else"
        )
        notes.append(
            f"Tomecast needs about {math.ceil(needed / 1_000_000):,} MB free in {where} for "
            f"{what}, and that disk has {free // 1_000_000:,} MB free. Free some space, or "
            f"{advice}."
        )
    return notes


def _disk_of(path: Path) -> int | None:
    """The disk ``path`` is on (its device number), or ``None`` if that can't be read."""
    try:
        return path.stat().st_dev
    except OSError:
        return None


def _prepare(
    use_gpu: bool,
    root: Path,
    *,
    assume_yes: bool,
    take_over: bool = False,
    voice: str = DEFAULT_VOICE,
    answers: _Answers | None = None,
) -> Prepared:
    """Download what a run needs (after asking), and switch to new engine builds only once
    they pass their self-check. Prints a note when an update was kept back. ``take_over``
    (``tomecast scan``) checks this Tomecast's own builds even where a newer one chose.
    ``answers`` holds what was asked before OCR started, which isn't asked again."""
    printer = _DownloadPrinter()

    consent = _consent(
        root,
        assume_yes,
        needed="downloads are needed; run again with --yes to allow them",
        refused="nothing was downloaded, so the book can't be converted",
    )

    def checking() -> None:
        printer.end_line()
        print("Checking the new voice engine on this computer (a few seconds)…")

    try:
        prepared = voices.prepare_voice(
            root,
            voice,
            use_gpu,
            consent=consent if answers is None else answers.before(consent),
            on_download=printer,
            on_check=checking,
            take_over=take_over,
            on_wait=_waiting_for_install,
        )
    except DownloadError as error:
        printer.end_line()  # a download stopped partway: the error goes on a line of its own
        raise CliError(str(error)) from error
    printer.end_line()  # an update whose download stopped partway, which a note explains
    for note in prepared.notes:
        print(f"Note: {note}")
    return prepared


def _consent(
    root: Path,
    assume_yes: bool,
    *,
    needed: str,
    refused: str,
    note: Callable[[Sequence[Asset]], str | None] = voices.premium_note,
    on_stderr: bool = False,
) -> Consent:
    """Ask before downloading (:data:`tomecast.downloads.Consent`): list what and how big,
    then ``note(missing)`` (the premium voice's, an add-on's licence) if there is one. With
    ``assume_yes`` it goes ahead. Where nobody can see the question (no terminal, or the
    output going to a file), a needed download stops with ``needed`` (what to do), and an
    update is skipped. Saying no skips an update, or stops with ``refused``.

    It all goes to stdout, or to stderr with ``on_stderr`` (an add-on's download, which
    ``tomecast names`` asks about: its stdout is the names)."""

    def consent(missing: Sequence[Asset], updates: bool) -> bool:
        out = sys.stderr if on_stderr else sys.stdout

        def say(text: str = "") -> None:
            print(text, file=out)

        total = sum(asset.size for asset in missing)
        on_disk = sum(asset.installed_size for asset in missing)
        say(
            "Tomecast has an update to download:"
            if updates
            else "Tomecast needs to download these once:"
        )
        for asset in missing:
            say(f"  • {asset.name} ({_megabytes(asset.size)})")
        say(
            f"Total: {_megabytes(total)} to download, about {_megabytes(on_disk)} on disk, "
            f"saved in {root}"
        )
        if said := note(missing):
            say(said)
        if assume_yes:
            return True
        # Only asked where the question can be seen: with the output going to a file, it
        # would end up in the file, and the command would seem to hang.
        if not (sys.stdin.isatty() and out.isatty()):
            if updates:
                say(
                    "Note: Tomecast will keep using the version it has; run again with --yes "
                    "to download the update."
                )
                return False
            raise CliError(needed)
        try:
            if on_stderr:
                out.write(_DOWNLOAD_QUESTION)
                out.flush()
                answer = input()
            else:
                answer = input(_DOWNLOAD_QUESTION)
        except EOFError:  # Ctrl-D: no
            say()
            answer = ""
        if answer.strip().lower() in {"y", "yes"}:
            return True
        if updates:
            say("Tomecast will keep using the version it has.")
            return False
        raise CliError(refused)

    return consent


_DOWNLOAD_QUESTION = "Download now? [y/N] "


_WAITING_FOR_INSTALL = "Waiting for another Tomecast to finish installing…"


def _waiting_for_install() -> None:
    print(_WAITING_FOR_INSTALL, flush=True)


class _DownloadPrinter:
    """Shows each download's progress on one updating line, on stderr. A download that stops
    partway leaves its line open: :meth:`end_line` ends it, so what comes next (the error, a
    note, the next download) starts on a line of its own."""

    def __init__(self) -> None:
        self._open: TextIO | None = None  # the stream with a line left open

    def __call__(self, asset: Asset, number: int, count: int) -> ProgressCallback:
        self.end_line()
        stream: TextIO = sys.stderr
        shown = -1

        def show(done: int, total: int) -> None:
            nonlocal shown
            percent = 100 * done // total if total else 100
            if percent == shown:
                return  # progress comes in small pieces; the line changes once per percent
            shown = percent
            stream.write(f"\r  Downloading {asset.name}: {percent}% of {_megabytes(total)}")
            self._open = stream
            if done >= total:
                self.end_line()
            stream.flush()

        return show

    def end_line(self) -> None:
        if self._open is not None:
            self._open.write("\n")
            self._open.flush()
            self._open = None


class _ProgressPrinter:
    """Shows conversion progress on one updating line (or occasional lines in logs).

    The time left is measured on the pieces voiced in this run, from the time between
    reports: the engine's start and the speed test (before the first report) don't count,
    and neither do pieces an earlier run made (reused in a moment, on a resumed book)."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        # Its own escape sequence gets past the filter that keeps the book's off the terminal.
        self._control = (
            stream.write_unfiltered if isinstance(stream, _TerminalText) else stream.write
        )
        self._interactive = stream.isatty()
        self._last: float | None = None  # when the last report came
        self._done = self._reused = 0  # as of the last report
        self._voiced = 0  # pieces voiced since the time left was last measured from scratch
        self._voicing = 0.0  # the seconds they took
        self._last_percent = -1
        self._shown = False
        self._packaging = False

    def restart(self, done: int) -> None:
        """Measure the time left again from the next piece on (the engine moved to the
        CPU while voicing piece ``done``, so the card's speed and that piece don't count)."""
        self._last = time.monotonic()
        self._done = done
        self._voiced = 0
        self._voicing = 0.0

    def update(self, progress: ConversionProgress) -> None:
        now = time.monotonic()
        finished = progress.chunks_done - self._done
        voiced = finished - (progress.chunks_reused - self._reused)
        if self._last is not None and voiced > 0:
            self._voiced += voiced
            self._voicing += now - self._last
        self._last, self._done, self._reused = now, progress.chunks_done, progress.chunks_reused
        if progress.stage == "packaging":
            # After "100% · about 0s left", the audiobook is written: minutes for a long book.
            if not self._packaging:
                self._packaging = True
                self.finish()
                self._stream.write(WRITING_LINE + "\n")
                self._stream.flush()
            return
        if self._voiced <= 0:
            return
        percent = 100 * progress.chunks_done // max(1, progress.chunks_total)
        remaining = self._voicing / self._voiced * (progress.chunks_total - progress.chunks_done)
        line = (
            f"Chapter {progress.chapter_index + 1}/{progress.chapter_count} · "
            f"{progress.chunks_done:,}/{progress.chunks_total:,} pieces · {percent}% · "
            f"about {_duration(remaining)} left"
        )
        if self._interactive:
            self._stream.write(f"\r{line}")
            self._control("\033[K")  # clear the rest of the line
            self._stream.flush()
            self._shown = True
        elif percent // 10 > self._last_percent // 10:
            self._stream.write(line + "\n")
        self._last_percent = percent

    def finish(self) -> None:
        if self._shown:
            self._stream.write("\n")
            self._shown = False


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _megabytes(size: int) -> str:
    return f"{size / 1_000_000:,.0f} MB"


def _gigabytes(size: int) -> str:
    return f"{size / 1_000_000_000:,.1f} GB"


def _duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"
