"""Work folders for resumable conversions, shared by the terminal command and the window.

Each conversion keeps its chunk audio in ``<data folder>/cache/convert-<key>/``. The key is a
hash of the book file, the voice, the speed, the seed, and the engine build in use (CPU or
graphics card, and which build of it) and model versions, so the same book with the same
settings resumes in the same folder, and a resumed book never mixes two voices, models or
engine builds.
Folders left unused for :data:`STALE_WORK_DAYS` are removed.

Each folder also holds a small note, :data:`BOOK_NOTE`, naming the book (its SHA-256 and the
path it was read from), the voice and the settings it was made with. A run whose own folder is
new uses it to see that an older folder holds pieces of the same book in the same voice that
it can't reuse (made by another engine build, at another speed, or with the graphics card
switched the other way), and says so (:func:`lost_progress_note`) rather than starting from
the first piece without a word. Folders from Tomecast 0.2.0 and 0.1.x have no note: they're
recognised by their key, which is made again with those versions' pins.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from tomecast import __version__, oslayer
from tomecast.downloads import Asset, build_sha256, installed_sha256
from tomecast.engines import ming
from tomecast.engines.audiocpp import AUDIOCPP_VERSION, DEFAULT_SEED, required_assets
from tomecast.manifest import AUDIOCPP_CPU, AUDIOCPP_VULKAN, ESPEAK_NG, KOKORO_Q8
from tomecast.voices import work_key

# Unfinished conversions are kept so they can be resumed; after this long they're removed.
STALE_WORK_DAYS = 14

# The note in each work folder that names the book, the voice and the settings.
BOOK_NOTE = "book.json"
_NOTE_FORMAT = 1

# The note left in a run's own folder when it found saved audio it couldn't reuse, until the
# user has been told (see :func:`lost_progress_note` and :func:`lost_progress_told`).
UNTOLD_NOTE = "earlier-work.json"

# What Tomecast 0.2.0 and 0.1.x keyed their work folders by (besides the book, the voice and
# the speed), so a folder they left can be recognised though it has no note: the audio.cpp
# version and the SHA-256s they pinned. Both used audio.cpp 0.9.4, eSpeak NG 1.52 and the
# same Kokoro model, and the same key, so only the engine build tells them apart. Builds of
# the engine and of eSpeak NG found in the data folder are tried too (0.2.0 kept 0.1.x's
# build in use after an upgrade, and when its own failed its check), in case it ran another
# build than its own.
_V020 = "0.2.0"
_V01X = "0.2.0 or earlier"  # 0.1.x's builds: 0.1.x, or 0.2.0 still using them
_OLD_AUDIOCPP = "audiocpp-0.9.4"
_OLD_ENGINES = {  # SHA-256: (on the graphics card, the version it says made the folder)
    "fb4465a856fbae3843ef506706b5dc145300b95f55dc2b2ae068196f570200db": (False, _V020),
    "8466f9c628d1635e52ccf30e9a8f98dfc1cb7b76093252d762c22f87a0664742": (True, _V020),
    "13529ee5366daeb13546190ba25e8118f46bece9c8811e7eb113c41bd121a41a": (False, _V01X),
    "e5d8af8eb6500d87eb2ef94c1bc52be7dfc63b26012ff9abf0adce6f1f960208": (True, _V01X),
}
_OLD_ESPEAK = "08721baf27d13d461f6be6eed9a65277e70d68234ff484fd8b9897b222cdcb6d"
_OLD_KOKORO = "9a4ca6176460cdc8c7845b804c0bbe85a4791ee3ffff568a3fdadbb708c63f47"


class WorkFolderBusy(RuntimeError):
    """Raised when another run is already converting the same book with the same settings."""


def work_folder(
    root: Path,
    book_path: Path,
    voice: str,
    speed: float,
    *,
    use_gpu: bool = False,
    builds: Mapping[str, Path] | None = None,
) -> Path:
    """The folder for this book's chunk audio: the same book and settings resume in it.

    ``builds`` are the engine builds the run uses (``Prepared.builds``, which the engine is
    also given), so the key names exactly what voices the book. Without them, the builds in
    use now. Also removes work folders that haven't been used for :data:`STALE_WORK_DAYS`.
    """
    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    cutoff = time.time() - STALE_WORK_DAYS * 86400
    for old in cache.glob("convert-*"):
        if old.is_dir() and old.stat().st_mtime < cutoff:
            shutil.rmtree(old, ignore_errors=True)
    digest = hashlib.sha256()
    with book_path.open("rb") as f:
        while block := f.read(1024 * 1024):
            digest.update(block)
    book_sha256 = digest.hexdigest()
    book_digest = digest.copy()
    # Anything that changes how the audio sounds goes in the key, so a resumed book never
    # mixes two voices, speeds or model versions. The builds are the ones in use, which are
    # the pinned ones unless an update didn't work on this computer (or isn't installed yet).
    # A Kokoro voice is keyed by its name alone (as before), and by the files it needs. A
    # premium voice is also keyed by its flow steps, and by Ming's files *and* Kokoro's: if
    # the graphics card fails, Kokoro voices the rest of the book into this same folder
    # (whatever --if-card-fails says this time, so a stopped book resumes here either way).
    # The speed isn't in a premium voice's key: it always speaks at 1.0 (so does Kokoro when
    # it takes over), and the whole book is stretched afterwards, so its pieces fit any speed.
    voiced_at = "stretched" if ming.is_ming_voice(voice) else str(speed)
    settings = [work_key(voice), voiced_at, f"seed={DEFAULT_SEED}", f"audiocpp-{AUDIOCPP_VERSION}"]
    if ming.is_ming_voice(voice):
        assets = (*ming.required_assets(use_gpu), ESPEAK_NG, KOKORO_Q8)
    else:
        assets = required_assets(use_gpu)
    settings += [_sha256_in_use(a, root, builds or {}) for a in assets]
    digest.update("|".join(settings).encode())
    folder = cache / f"convert-{digest.hexdigest()[:16]}"
    folder.mkdir(exist_ok=True)
    folder.touch()  # counts as recently used
    note = {
        "format": _NOTE_FORMAT,
        "book_sha256": book_sha256,
        "book": str(book_path.absolute()),
        "voice": voice,
        "voiced_at": voiced_at,
        "use_gpu": use_gpu,
        "tomecast": __version__,
        "settings": settings,
    }
    # The note only helps say why older audio can't be reused: a folder it can't be written
    # in still converts (and fails loudly there if it can't be written to at all).
    with contextlib.suppress(OSError):
        if _read_note(folder) != note:
            _write_note(folder, note)
        _recognise_older(cache, book_digest, book_sha256, voice, str(speed))
    return folder


@dataclass(frozen=True)
class EarlierWork:
    """An older work folder with pieces of the same book in the same voice, which this run
    can't reuse."""

    folder: Path
    pieces: int  # pieces of the book with audio in it
    tomecast: str | None  # the version that made it, if known
    why: str  # how it was made differently: "with a different engine build", ...


def earlier_work(folder: Path) -> list[EarlierWork]:
    """The older work folders beside ``folder`` holding pieces of the same book (the same
    SHA-256) in the same voice, most pieces first; none if ``folder`` has pieces of its own
    (that run resumes) or has no note. Never raises: it only helps say what happened."""
    try:
        mine = _read_note(folder)
        if mine is None or _pieces(folder):
            return []
        found = []
        for other in folder.parent.glob("convert-*"):
            if other == folder or not other.is_dir():
                continue
            theirs = _read_note(other)
            if (
                theirs is None
                or theirs.get("book_sha256") != mine["book_sha256"]
                or theirs.get("voice") != mine["voice"]
            ):
                continue
            pieces = _pieces(other)
            if pieces:
                version = theirs.get("tomecast")
                found.append(
                    EarlierWork(
                        other,
                        pieces,
                        version if isinstance(version, str) else None,
                        _what_differs(mine, theirs),
                    )
                )
    except OSError:
        return []
    return sorted(found, key=lambda work: work.pieces, reverse=True)


def lost_progress_note(folder: Path) -> str | None:
    """A sentence for the user when an older work folder holds pieces of this book, in this
    voice, that this run can't reuse (:func:`earlier_work`), or ``None``. The old audio stays
    where it is (it's used again if the old build or setting comes back) until it's been
    unused for :data:`STALE_WORK_DAYS`; it's never mixed into this run.

    The sentence is kept in ``folder`` (:data:`UNTOLD_NOTE`) until :func:`lost_progress_told`
    says the user has seen it, so a run that's stopped before it could show it (the window
    shows it with the finished book, or with the error) says it again when it resumes, in
    the past tense. Never raises: it only helps say what happened."""
    try:
        if not _pieces(folder):
            found = earlier_work(folder)
            if not found:
                with contextlib.suppress(OSError):
                    (folder / UNTOLD_NOTE).unlink(missing_ok=True)
                return None
            work = found[0]
            pieces = f"{work.pieces} piece{'' if work.pieces == 1 else 's'}"
            by = f", by Tomecast {work.tomecast}"
            if not work.tomecast or work.tomecast == __version__:
                by = ""
            said = f"This book was partly voiced before ({pieces}{by}), but that audio was made "
            said += f"{work.why} and can't be reused"
            with contextlib.suppress(OSError):
                _write_note(folder, {"format": _NOTE_FORMAT, "said": said}, UNTOLD_NOTE)
            return f"{said}, so the book starts again from the first piece."
        untold = json.loads((folder / UNTOLD_NOTE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    kept = untold.get("said") if isinstance(untold, dict) else None
    if not isinstance(kept, str) or not kept:
        return None
    return f"{kept}, so this book was started again from the first piece."


def lost_progress_told(folder: Path) -> None:
    """The user has seen :func:`lost_progress_note`'s sentence: it isn't said again when the
    run in ``folder`` resumes. Never raises."""
    with contextlib.suppress(OSError):
        (folder / UNTOLD_NOTE).unlink(missing_ok=True)


def _what_differs(mine: Mapping[str, object], theirs: Mapping[str, object]) -> str:
    """How the audio in ``theirs`` was made differently, to follow "that audio was made".
    Another Tomecast version may have changed the engine build or a model's pin, or both, so
    a version alone gets the wording that covers both."""
    if theirs.get("voiced_at") != mine.get("voiced_at"):
        return "at a different speed"
    if theirs.get("use_gpu") != mine.get("use_gpu"):
        return f"with the graphics card switched {'on' if theirs.get('use_gpu') else 'off'}"
    return "with a different build of the voice engine or its models"


def _pieces(folder: Path) -> int:
    """How many pieces of the book have audio in ``folder``. A chunk's file is named by its
    ID and a hash of its text, and a chunk voiced again after its text changed leaves its old
    file beside the new one, so each ID counts once."""
    return len({wav.stem.rsplit("-", 1)[0] for wav in (folder / "chunks").glob("*.wav")})


def _read_note(folder: Path) -> dict[str, object] | None:
    try:
        note = json.loads((folder / BOOK_NOTE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (
        not isinstance(note, dict)
        or note.get("format") != _NOTE_FORMAT
        or not isinstance(note.get("book_sha256"), str)
        or not isinstance(note.get("voice"), str)
    ):
        return None
    return note


def _write_note(folder: Path, note: Mapping[str, object], name: str = BOOK_NOTE) -> None:
    """Write the note all at once, keeping the folder's modification time (which says when it
    was last used, for the clean-up of :data:`STALE_WORK_DAYS`)."""
    times = folder.stat()
    with tempfile.NamedTemporaryFile(
        "w", dir=folder, prefix=f".{name}.", delete=False, encoding="utf-8"
    ) as f:
        try:
            json.dump(note, f, indent=2)
            f.write("\n")
        except BaseException:
            Path(f.name).unlink(missing_ok=True)
            raise
    try:
        os.replace(f.name, folder / name)
    except OSError:
        Path(f.name).unlink(missing_ok=True)
        raise
    os.utime(folder, ns=(times.st_atime_ns, times.st_mtime_ns))


def _recognise_older(
    cache: Path,
    book_digest: hashlib._Hash,
    book_sha256: str,
    voice: str,
    speed: str,
) -> None:
    """Give a work folder Tomecast 0.2.0 or 0.1.x left for this book, in this voice, at this
    speed its note, so :func:`earlier_work` finds it. They wrote no note, but their key is
    made again here from their pins (and any engine or eSpeak NG build in the data folder,
    including the folders 0.1.x installed them in): only a folder whose name is exactly that
    key is taken, so no other book's folder can be. They had Kokoro voices only, keyed by
    name and speed."""
    if ming.is_ming_voice(voice):
        return
    root = cache.parent
    engines = dict(_OLD_ENGINES)
    for asset, on_card in ((AUDIOCPP_CPU, False), (AUDIOCPP_VULKAN, True)):
        for build in (root / asset.path).glob("*"):
            if (sha := build_sha256(build)) is not None:
                engines.setdefault(sha, (on_card, _V020))
        for legacy in asset.replaces:  # 0.1.x's own folder, which 0.2.0 kept using
            if (sha := build_sha256(root / legacy)) is not None:
                engines.setdefault(sha, (on_card, _V01X))
    espeaks = {_OLD_ESPEAK}
    builds = [*(root / ESPEAK_NG.path).glob("*"), *(root / p for p in ESPEAK_NG.replaces)]
    espeaks.update(sha for build in builds if (sha := build_sha256(build)))
    for engine, (on_card, version) in engines.items():
        for espeak in espeaks:
            settings = [voice, speed, f"seed={DEFAULT_SEED}", _OLD_AUDIOCPP]
            settings += [engine, espeak, _OLD_KOKORO]
            digest = book_digest.copy()
            digest.update("|".join(settings).encode())
            old = cache / f"convert-{digest.hexdigest()[:16]}"
            if old.is_dir() and _read_note(old) is None:
                note = {
                    "format": _NOTE_FORMAT,
                    "book_sha256": book_sha256,
                    "book": None,  # where it was read from isn't known
                    "voice": voice,
                    "voiced_at": speed,
                    "use_gpu": on_card,
                    "tomecast": version,
                    "settings": settings,
                }
                _write_note(old, note)


def _sha256_in_use(asset: Asset, root: Path, builds: Mapping[str, Path]) -> str:
    if asset.slot in builds:
        return build_sha256(builds[asset.slot]) or asset.sha256
    return installed_sha256(asset, root) or asset.sha256


@contextlib.contextmanager
def exclusive(folder: Path) -> Iterator[None]:
    """Hold a lock on ``folder`` so two runs can't convert the same book at once.

    Raises:
        WorkFolderBusy: if another run (in this process or another one) holds the lock.
    """
    lock = oslayer.FileLock(folder / ".lock")
    if not lock.acquire():
        raise WorkFolderBusy(
            "this book is already being converted with the same settings "
            "(in another window or terminal?)"
        )
    try:
        yield
    finally:
        lock.release()
