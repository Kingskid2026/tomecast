import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from tomecast import __version__, workdirs
from tomecast.workdirs import (
    BOOK_NOTE,
    STALE_WORK_DAYS,
    WorkFolderBusy,
    earlier_work,
    exclusive,
    lost_progress_note,
    work_folder,
)


def _book(tmp_path: Path, name: str = "book.epub", data: bytes = b"book bytes") -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_the_same_book_and_settings_share_a_folder(tmp_path: Path) -> None:
    root = tmp_path / "data"
    book = _book(tmp_path)

    first = work_folder(root, book, "af_heart", 1.0)
    second = work_folder(root, book, "af_heart", 1.0)

    assert first == second
    assert first.is_dir()
    assert first.parent == root / "cache"
    assert first.name.startswith("convert-")


def test_a_copy_of_the_book_elsewhere_resumes_in_the_same_folder(tmp_path: Path) -> None:
    root = tmp_path / "data"
    original = _book(tmp_path)
    (tmp_path / "copy").mkdir()
    copy = _book(tmp_path / "copy", "renamed.epub")

    assert work_folder(root, original, "af_heart", 1.0) == work_folder(root, copy, "af_heart", 1.0)


@pytest.mark.parametrize(
    ("voice", "speed", "data"),
    [("bm_george", 1.0, b"book bytes"), ("af_heart", 1.1, b"book bytes"),
     ("af_heart", 1.0, b"another book")],
)  # fmt: skip
def test_anything_that_changes_the_audio_changes_the_folder(
    tmp_path: Path, voice: str, speed: float, data: bytes
) -> None:
    root = tmp_path / "data"
    baseline = work_folder(root, _book(tmp_path), "af_heart", 1.0)
    other = work_folder(root, _book(tmp_path, "other.epub", data), voice, speed)

    assert other != baseline


def test_stale_folders_are_removed_and_used_ones_kept(tmp_path: Path) -> None:
    root = tmp_path / "data"
    stale = root / "cache" / "convert-0000000000000000"
    (stale / "chunks").mkdir(parents=True)
    recent = root / "cache" / "convert-1111111111111111"
    recent.mkdir()
    unrelated = root / "cache" / "audiocpp-tmp"
    unrelated.mkdir()
    old = time.time() - (STALE_WORK_DAYS + 1) * 86400
    for folder in (stale, unrelated):
        os.utime(folder, (old, old))

    folder = work_folder(root, _book(tmp_path), "af_heart", 1.0)

    assert not stale.exists()
    assert recent.is_dir()
    assert unrelated.is_dir()  # only conversion folders are cleaned up
    assert folder.stat().st_mtime > old


def test_using_a_folder_again_marks_it_recently_used(tmp_path: Path) -> None:
    root = tmp_path / "data"
    book = _book(tmp_path)
    folder = work_folder(root, book, "af_heart", 1.0)
    old = time.time() - (STALE_WORK_DAYS - 1) * 86400
    os.utime(folder, (old, old))

    assert work_folder(root, book, "af_heart", 1.0) == folder
    assert folder.stat().st_mtime > old + 86400


def test_only_one_run_holds_a_folder_at_a_time(tmp_path: Path) -> None:
    folder = work_folder(tmp_path / "data", _book(tmp_path), "af_heart", 1.0)

    with (
        exclusive(folder),
        pytest.raises(WorkFolderBusy, match="already being converted"),
        exclusive(folder),
    ):
        pass  # pragma: no cover

    with exclusive(folder):  # free again once the first run is done
        pass


def _voiced(folder: Path, pieces: int) -> None:
    """Pieces of audio in a work folder, as a stopped run leaves them."""
    (folder / "chunks").mkdir(parents=True, exist_ok=True)
    for number in range(pieces):
        (folder / "chunks" / f"c0000-{number:04d}-abc.wav").write_bytes(b"RIFF")


def test_each_folder_names_its_book_and_voice(tmp_path: Path) -> None:
    root = tmp_path / "data"
    book = _book(tmp_path)

    folder = work_folder(root, book, "af_heart", 1.25, use_gpu=True)

    note = json.loads((folder / BOOK_NOTE).read_text())
    assert note["book_sha256"] == hashlib.sha256(b"book bytes").hexdigest()
    assert note["book"] == str(book.absolute())
    assert note["voice"] == "af_heart"
    assert note["voiced_at"] == "1.25"
    assert note["use_gpu"] is True
    assert note["tomecast"] == __version__
    assert lost_progress_note(folder) is None  # nothing voiced before


def test_an_older_folder_of_the_same_book_is_found_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An update to the engine changes the key: the new run's folder is new, and the old one
    with the pieces a stopped run made is named, not passed over without a word."""
    root = tmp_path / "data"
    book = _book(tmp_path)
    old = work_folder(root, book, "af_heart", 1.0)
    _voiced(old, 32)
    monkeypatch.setattr(workdirs, "AUDIOCPP_VERSION", "9.9.9")  # an upgrade

    new = work_folder(root, book, "af_heart", 1.0)

    assert new != old
    [found] = earlier_work(new)
    assert (found.folder, found.pieces) == (old, 32)
    assert lost_progress_note(new) == (
        "This book was partly voiced before (32 pieces), but that audio was made with a "
        "different build of the voice engine or its models and can't be reused, so the book "
        "starts again from the first piece."
    )
    assert len(list((old / "chunks").iterdir())) == 32  # the old audio is left alone

    _voiced(new, 1)  # once this run has audio of its own, it resumes: no note
    assert lost_progress_note(new) is None


@pytest.mark.parametrize(
    ("then", "now", "why"),
    [
        ((1.0, True), (1.0, False), "with the graphics card switched on"),
        ((1.0, False), (1.0, True), "with the graphics card switched off"),
        ((1.0, False), (1.5, False), "at a different speed"),
    ],
)
def test_the_note_says_which_setting_changed(
    tmp_path: Path, then: tuple[float, bool], now: tuple[float, bool], why: str
) -> None:
    root = tmp_path / "data"
    book = _book(tmp_path)
    old = work_folder(root, book, "af_heart", then[0], use_gpu=then[1])
    _voiced(old, 1)

    new = work_folder(root, book, "af_heart", now[0], use_gpu=now[1])

    note = lost_progress_note(new)
    assert note is not None
    assert f"(1 piece), but that audio was made {why} and can't be reused" in note


def test_other_books_voices_and_empty_folders_are_not_named(tmp_path: Path) -> None:
    root = tmp_path / "data"
    book = _book(tmp_path)
    _voiced(work_folder(root, _book(tmp_path, "other.epub", b"another book"), "af_heart", 1.5), 5)
    _voiced(work_folder(root, book, "bm_george", 1.5), 5)  # another voice: another audiobook
    work_folder(root, book, "af_heart", 1.5)  # no pieces in it
    unnamed = root / "cache" / "convert-0123456789abcdef"  # a folder with no note
    _voiced(unnamed, 5)

    folder = work_folder(root, book, "af_heart", 1.0)

    assert earlier_work(folder) == []
    assert lost_progress_note(folder) is None


def test_the_note_keeps_the_folder_due_for_clean_up(tmp_path: Path) -> None:
    """Writing the note doesn't count as using the folder."""
    root = tmp_path / "data"
    book = _book(tmp_path)
    folder = work_folder(root, book, "af_heart", 1.0)
    (folder / BOOK_NOTE).unlink()
    old = time.time() - (STALE_WORK_DAYS - 1) * 86400
    os.utime(folder, (old, old))

    workdirs._write_note(folder, {"format": 1, "book_sha256": "x", "voice": "af_heart"})

    assert folder.stat().st_mtime == pytest.approx(old)


def _v020_folder(root: Path, book: Path, voice: str, speed: str, engine: str) -> Path:
    """The folder Tomecast 0.2.0 made for a book: its key, worked out as 0.2.0 did (the book's
    bytes, then the voice, speed, seed, audio.cpp version and the three pinned SHA-256s)."""
    digest = hashlib.sha256(book.read_bytes())
    settings = [
        voice, speed, "seed=42", "audiocpp-0.9.4", engine,
        "08721baf27d13d461f6be6eed9a65277e70d68234ff484fd8b9897b222cdcb6d",
        "9a4ca6176460cdc8c7845b804c0bbe85a4791ee3ffff568a3fdadbb708c63f47",
    ]  # fmt: skip
    digest.update("|".join(settings).encode())
    folder = root / "cache" / f"convert-{digest.hexdigest()[:16]}"
    folder.mkdir(parents=True)
    return folder


V020_VULKAN = "8466f9c628d1635e52ccf30e9a8f98dfc1cb7b76093252d762c22f87a0664742"
V020_CPU = "fb4465a856fbae3843ef506706b5dc145300b95f55dc2b2ae068196f570200db"


def test_a_folder_tomecast_0_2_0_left_is_recognised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0.2.0 wrote no note, but its folder's name is its key: made again from 0.2.0's pins,
    the folder it left for this book is found (the fresh-install run's case: stopped at 32 of
    156 pieces on the card, then upgraded)."""
    monkeypatch.setattr(workdirs, "__version__", "0.3.0")  # the upgraded Tomecast
    root = tmp_path / "data"
    book = _book(tmp_path)
    old = _v020_folder(root, book, "af_heart", "1.0", V020_VULKAN)
    _voiced(old, 32)
    old_time = time.time() - 86400
    os.utime(old, (old_time, old_time))

    new = work_folder(root, book, "af_heart", 1.0, use_gpu=True)

    [found] = earlier_work(new)
    assert (found.folder, found.pieces, found.tomecast) == (old, 32, "0.2.0")
    assert lost_progress_note(new) == (
        "This book was partly voiced before (32 pieces, by Tomecast 0.2.0), but that audio was "
        "made with a different engine build and can't be reused, so the book starts again "
        "from the first piece."
    )
    assert old.stat().st_mtime == pytest.approx(old_time)  # still cleaned up in time


def test_a_0_2_0_folder_on_the_cpu_with_an_engine_build_found_on_disk(tmp_path: Path) -> None:
    """0.2.0 may have run another build than its own (one an update left, say): the builds in
    the data folder are tried too."""
    root = tmp_path / "data"
    book = _book(tmp_path)
    other_build = "ab" * 32
    build = root / "engines" / "audiocpp-cpu" / other_build[:12]
    build.mkdir(parents=True)
    (build / ".tomecast-sha256").write_text(other_build + "\n")
    old = _v020_folder(root, book, "af_heart", "1.0", other_build)
    _voiced(old, 3)

    new = work_folder(root, book, "af_heart", 1.0, use_gpu=False)

    [found] = earlier_work(new)
    assert (found.folder, found.tomecast) == (old, "0.2.0")


def test_a_0_2_0_folder_of_another_book_or_speed_is_not_claimed(tmp_path: Path) -> None:
    root = tmp_path / "data"
    book = _book(tmp_path)
    other_book = _v020_folder(
        root, _book(tmp_path, "other.epub", b"another book"), "af_heart", "1.0", V020_CPU
    )
    _voiced(other_book, 3)
    other_speed = _v020_folder(root, book, "af_heart", "1.5", V020_CPU)
    _voiced(other_speed, 3)

    new = work_folder(root, book, "af_heart", 1.0)

    assert earlier_work(new) == []
    assert not (other_book / BOOK_NOTE).exists()
    assert not (other_speed / BOOK_NOTE).exists()
