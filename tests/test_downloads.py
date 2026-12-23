import contextlib
import dataclasses
import errno
import hashlib
import http.client
import io
import json
import os
import re
import shutil
import socket
import struct
import sys
import tarfile
import threading
import time
import types
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import IO, Any, Literal

import pytest

from tomecast import __version__, downloads
from tomecast.downloads import (
    FAILURE_DAYS,
    LOST_CARD_BOOKS,
    LOST_CARD_REASON,
    UPDATE_FAILED_NOTE,
    UPDATE_NO_SPACE_NOTE,
    UPDATE_NOT_DOWNLOADED_NOTE,
    AddOn,
    Asset,
    Cancelled,
    CheckResult,
    DiskFull,
    DownloadDeclined,
    DownloadError,
    Inconclusive,
    Prepared,
    ProgressCallback,
    VoiceCheck,
    build_folder,
    build_in_use,
    build_sha256,
    data_dir,
    ensure,
    failure,
    file_state,
    forget_failures,
    installed_sha256,
    is_installed,
    is_usable,
    lost_card,
    mark_proven,
    needs_download,
    prepare,
    roll_back,
    version_key,
    waiting_check,
)
from tomecast.manifest import AUDIOCPP_CPU, AUDIOCPP_VULKAN, ESPEAK_NG
from tomecast.oslayer import FileLock


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _source(asset: Asset) -> Path:
    """The local file a test asset's ``file://`` URL points at (``file:///C:/...`` on Windows)."""
    return Path(urllib.request.url2pathname(urllib.parse.urlparse(asset.url).path))


def _install_lock_held(root: Path) -> FileLock:
    """The install lock, held as another Tomecast would hold it (release it when done)."""
    lock = FileLock(root / ".install.lock")
    assert lock.acquire()
    return lock


@contextlib.contextmanager
def _another_tomecast_installing(root: Path) -> Iterator[None]:
    lock = _install_lock_held(root)
    try:
        yield
    finally:
        lock.release()


def _file_asset(
    source: Path, *, path: str = "models/thing.bin", archive: Literal["tar.gz", "zip"] | None = None
) -> Asset:
    data = source.read_bytes()
    return Asset(
        name="test asset",
        url=source.as_uri(),
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
        path=path,
        archive=archive,
    )


def _make_tar(path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_downloads_verifies_and_installs_a_file(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"model weights")
    asset = _file_asset(source)
    root = tmp_path / "data"
    progress: list[tuple[int, int]] = []

    installed = ensure(asset, root, progress=lambda done, total: progress.append((done, total)))

    assert installed == root / "models" / "thing.bin"
    assert installed.read_bytes() == b"model weights"
    assert is_installed(asset, root)
    assert progress[-1] == (13, 13)


def test_a_file_that_is_there_but_wrong_is_damaged_not_missing(tmp_path: Path) -> None:
    """``tomecast doctor`` tells a damaged model from a missing one: a file cut short, or one
    of the pinned size whose bytes changed after it was verified, is "damaged"; is_installed
    still says False for both, so it's downloaded again."""
    source = tmp_path / "source.bin"
    source.write_bytes(b"model weights")
    asset = _file_asset(source)
    root = tmp_path / "data"
    assert file_state(asset, root) == "missing"

    target = ensure(asset, root)
    assert file_state(asset, root) == "installed"

    target.write_bytes(b"model weigh")  # cut short
    assert file_state(asset, root) == "damaged"
    assert not is_installed(asset, root)

    target.write_bytes(b"model weightz")  # the pinned size, one byte changed
    os.utime(target, ns=(1, 1))  # a new modification time, so the verified mark doesn't fit
    assert file_state(asset, root) == "damaged"
    assert not is_installed(asset, root)
    assert needs_download(asset, root)

    ensure(asset, root)  # downloaded again
    assert file_state(asset, root) == "installed"
    assert target.read_bytes() == b"model weights"

    target.unlink()
    assert file_state(asset, root) == "missing"


def test_an_archive_is_never_called_damaged(tmp_path: Path) -> None:
    """An archive's build folder that isn't whole has no marker: it counts as not there."""
    archive = tmp_path / "engine.tar.gz"
    _make_tar(archive, {"bin/engine": b"engine"})
    asset = _file_asset(archive, path="engines/thing", archive="tar.gz")
    root = tmp_path / "data"
    build_folder(asset, root).mkdir(parents=True)

    assert file_state(asset, root) == "missing"
    ensure(asset, root)
    assert file_state(asset, root) == "installed"


def test_a_checksum_mismatch_is_rejected_and_nothing_is_installed(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"tampered")
    asset = Asset("test asset", source.as_uri(), "0" * 64, 8, "models/thing.bin")
    root = tmp_path / "data"

    with pytest.raises(DownloadError, match="checksum"):
        ensure(asset, root)

    assert not (root / "models" / "thing.bin").exists()
    assert list((root / "models").iterdir()) == []  # no temp files left behind


def test_insecure_urls_are_refused(tmp_path: Path) -> None:
    asset = Asset("test asset", "http://example.com/x", "0" * 64, 1, "x")
    with pytest.raises(DownloadError, match="insecure"):
        ensure(asset, tmp_path)


def test_installed_files_are_not_downloaded_again(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"weights")
    asset = _file_asset(source)
    root = tmp_path / "data"
    ensure(asset, root)
    source.unlink()  # a second download would fail now

    assert ensure(asset, root).read_bytes() == b"weights"


def test_archives_are_extracted_into_their_folder(tmp_path: Path) -> None:
    archive = tmp_path / "engine.tar.gz"
    _make_tar(archive, {"engine/bin/tts": b"binary", "engine/README": b"hi"})
    asset = _file_asset(archive, path="engines/audiocpp", archive="tar.gz")
    root = tmp_path / "data"

    folder = ensure(asset, root)

    assert (folder / "engine" / "bin" / "tts").read_bytes() == b"binary"
    assert is_installed(asset, root)


def test_archives_that_escape_their_folder_are_refused(tmp_path: Path) -> None:
    archive = tmp_path / "evil.tar.gz"
    _make_tar(archive, {"../../escaped": b"gotcha"})
    asset = _file_asset(archive, path="engines/evil", archive="tar.gz")
    root = tmp_path / "data"

    with pytest.raises(DownloadError, match="extract"):
        ensure(asset, root)

    assert not (tmp_path / "escaped").exists()
    assert not (root / "engines" / "evil").exists()


@pytest.mark.posix_only  # XDG is Linux's; tests/test_oslayer.py covers Windows
def test_data_dir_follows_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert data_dir() == tmp_path / "tomecast"
    monkeypatch.delenv("XDG_DATA_HOME")
    assert data_dir() == Path.home() / ".local" / "share" / "tomecast"


def test_zip_archives_like_wheels_are_extracted(tmp_path: Path) -> None:
    archive = tmp_path / "lib.whl"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("espeakng_loader/libespeak-ng.so.1", b"library")
        zf.writestr("espeakng_loader/espeak-ng-data/phontab", b"data")
    asset = _file_asset(archive, path="engines/espeak", archive="zip")

    folder = ensure(asset, tmp_path / "data")

    assert (folder / "espeakng_loader" / "libespeak-ng.so.1").read_bytes() == b"library"
    assert (folder / "espeakng_loader" / "espeak-ng-data" / "phontab").is_file()


def test_zip_archives_that_escape_their_folder_are_refused(tmp_path: Path) -> None:
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escaped", b"gotcha")
    asset = _file_asset(archive, path="engines/evil", archive="zip")

    with pytest.raises(DownloadError, match="unsafe path"):
        ensure(asset, tmp_path / "data")
    assert not (tmp_path / "escaped").exists()


# --- Switching to a new build only once it has worked ---------------------------------------


def _build(tmp_path: Path, name: str, server: bytes = b"#!/bin/sh\n", **fields: object) -> Asset:
    """An engine build: a tarball holding ``bin/server``, pinned like the real ones."""
    archive = tmp_path / "sources" / f"{name}.tar.gz"
    archive.parent.mkdir(exist_ok=True)
    _make_tar(archive, {"bin/server": server, "VERSION": name.encode()})
    data = archive.read_bytes()
    return Asset(
        **{  # type: ignore[arg-type]
            "id": "engine",
            "name": "test engine",
            "url": archive.as_uri(),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size": len(data),
            "path": "engines/engine",
            "archive": "tar.gz",
            "replaces": ("engines/engine-0.1",),
            **fields,
        }
    )


class Check:
    """A self-check that records what it was asked to check, and gives these results in turn
    (the last one from then on)."""

    def __init__(self, *results: CheckResult) -> None:
        self.results = list(results) or [None]
        self.calls: list[tuple[dict[str, Path], dict[str, Path]]] = []
        self.during: Callable[[], None] | None = None  # runs while "checking"

    def __call__(self, new: Mapping[str, Path], old: Mapping[str, Path]) -> CheckResult:
        self.calls.append((dict(new), dict(old)))
        if self.during:
            self.during()
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def _version(root: Path, asset: Asset) -> str:
    """Which build is in use, by the VERSION file inside it."""
    folder = build_in_use(asset, root)
    assert folder is not None
    return (folder / "VERSION").read_text()


def _builds(root: Path) -> set[str]:
    """Every folder under engines/ (and engines/engine/), relative to the data folder."""
    found = set()
    for path in (root / "engines").rglob("*"):
        if path.is_dir() and path.name not in ("bin",):
            found.add(path.relative_to(root).as_posix())
    return found - {"engines/engine"}


def test_a_first_install_is_used_without_a_check(tmp_path: Path) -> None:
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    check = Check()

    prepared = prepare([asset], root, check=check)

    assert check.calls == []  # nothing to fall back to, so nothing to protect
    assert build_in_use(asset, root) == build_folder(asset, root)
    assert _version(root, asset) == "v1"
    assert is_installed(asset, root)
    assert prepared == Prepared(builds={"engine": build_folder(asset, root)})


def test_a_new_build_goes_beside_the_old_one_and_is_used_once_it_passes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    old_folder = build_folder(old, root)
    check = Check()

    def while_checking() -> None:  # the old build is still the one in use, untouched
        assert build_in_use(new, root) == old_folder
        assert (old_folder / "bin" / "server").is_file()
        assert (build_folder(new, root) / "VERSION").read_text() == "v2"

    check.during = while_checking

    prepared = prepare([new], root, check=check)

    assert check.calls == [
        ({"engine": build_folder(new, root)}, {"engine": old_folder}),
    ]
    assert prepared.switched == (new,)
    assert prepared.notes == ()
    assert _version(root, new) == "v2"
    assert (old_folder / "VERSION").read_text() == "v1"  # kept, to go back to


def test_a_new_build_that_fails_its_check_is_not_used(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())

    prepared = prepare([new], root, check=Check("illegal instruction"))

    assert _version(root, new) == "v1"
    assert not is_installed(new, root) and is_usable(new, root)
    assert prepared.notes == (UPDATE_FAILED_NOTE,)
    assert prepared.held_back == (new,)
    assert failure(new, root) == "illegal instruction"
    assert UPDATE_FAILED_NOTE == (
        "The voice engine update didn't work on this computer, so Tomecast kept using the "
        "previous version."
    )


def test_a_failed_build_is_not_downloaded_or_checked_again_by_this_version(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    prepare([new], root, check=Check("broken"))
    _source(new).unlink()  # a second download would fail now
    check = Check()

    prepared = prepare([new], root, check=check)

    assert check.calls == []
    assert not needs_download(new, root)
    assert _version(root, new) == "v1"
    assert prepared.notes == ()  # said once, when it happened


def test_a_failed_build_is_tried_again_by_a_new_version_or_a_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    prepare([new], root, check=Check("broken"))

    monkeypatch.setattr(downloads, "__version__", "99.0.0")  # Tomecast was updated
    assert waiting_check(new, root)
    assert prepare([new], root, check=Check()).switched == (new,)

    third = _build(tmp_path, "v3")
    prepare([third], root, check=Check("broken"))
    forget_failures(root)  # `tomecast scan`
    check = Check()
    assert prepare([third], root, check=check).switched == (third,)
    assert len(check.calls) == 1


def test_an_interrupted_download_leaves_the_old_build_in_use(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())

    def stop(asset: Asset, number: int, count: int) -> ProgressCallback:
        def show(done: int, total: int) -> None:
            raise KeyboardInterrupt  # Ctrl-C mid-download

        return show

    with pytest.raises(KeyboardInterrupt):
        prepare([new], root, check=Check(), on_download=stop)

    assert _version(root, new) == "v1"
    assert not any((root / "engines").glob(".download-*"))
    assert build_sha256(build_folder(new, root)) is None
    assert prepare([new], root, check=Check()).switched == (new,)  # the next run finishes it


def test_leftovers_of_a_killed_download_are_removed(tmp_path: Path) -> None:
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    prepare([asset], root, check=Check())
    leftover = root / "engines" / ".download-x1y2z3"  # what `kill -9` mid-download leaves
    (leftover / "extracted").mkdir(parents=True)

    prepare([asset], root, check=Check())

    assert not leftover.exists()
    assert _version(root, asset) == "v1"


def test_a_corrupted_download_keeps_the_old_build_and_says_so(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old = _build(tmp_path, "v1")
    prepare([old], root, check=Check())
    tampered = dataclasses.replace(_build(tmp_path, "v2"), sha256="f" * 64)

    prepared = prepare([tampered], root, check=Check())

    assert _version(root, old) == "v1"
    assert prepared.notes == (UPDATE_NOT_DOWNLOADED_NOTE,)
    assert prepared.held_back == (tampered,)
    assert not (root / "engines" / "engine" / ("f" * 12)).exists()


def test_an_archive_that_wont_extract_keeps_the_old_build(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old = _build(tmp_path, "v1")
    prepare([old], root, check=Check())
    broken = tmp_path / "sources" / "broken.tar.gz"
    broken.write_bytes(b"not a tarball at all")
    data = broken.read_bytes()
    bad = dataclasses.replace(
        old, url=broken.as_uri(), sha256=hashlib.sha256(data).hexdigest(), size=len(data)
    )

    prepared = prepare([bad], root, check=Check())

    assert _version(root, old) == "v1"
    assert prepared.notes == (UPDATE_NOT_DOWNLOADED_NOTE,)
    assert _builds(root) == {_relative(build_folder(old, root), root)}


def test_a_broken_first_install_is_an_error(tmp_path: Path) -> None:
    root = tmp_path / "data"
    tampered = dataclasses.replace(_build(tmp_path, "v1"), sha256="f" * 64)

    with pytest.raises(DownloadError, match="checksum"):
        prepare([tampered], root, check=Check())  # nothing older to fall back to


def test_a_half_written_build_folder_is_replaced(tmp_path: Path) -> None:
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    half = build_folder(asset, root)
    (half / "bin").mkdir(parents=True)  # no marker: it never finished
    (half / "bin" / "server").write_bytes(b"trunc")

    prepare([asset], root, check=Check())

    assert _version(root, asset) == "v1"
    assert (half / "bin" / "server").read_bytes() == b"#!/bin/sh\n"


def test_an_update_the_user_declines_keeps_the_old_build(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    asked: list[tuple[list[Asset], bool]] = []

    def decline(missing: Sequence[Asset], updates: bool) -> bool:
        asked.append((list(missing), updates))
        return False

    prepared = prepare([new], root, check=Check(), consent=decline)

    assert asked == [([new], True)]
    assert _version(root, new) == "v1"
    assert prepared.held_back == (new,)


def test_declining_what_a_run_cant_do_without_stops_it(tmp_path: Path) -> None:
    asset = _build(tmp_path, "v1")
    with pytest.raises(DownloadDeclined):
        prepare([asset], tmp_path / "data", check=Check(), consent=lambda m, u: False)


def _book_finished(root: Path, prepared: Prepared) -> None:
    """A book was made with the builds ``prepared`` chose: they're proven."""
    assert mark_proven(root, prepared.builds)


def test_each_engine_keeps_at_most_two_builds(tmp_path: Path) -> None:
    root = tmp_path / "data"
    v1, v2, v3, v4 = (_build(tmp_path, f"v{n}") for n in range(1, 5))
    prepare([v1], root, check=Check())
    _book_finished(root, prepare([v2], root, check=Check()))
    assert _builds(root) == {_relative(build_folder(a, root), root) for a in (v1, v2)}

    _book_finished(root, prepare([v3], root, check=Check()))  # v1 is no longer needed
    assert _builds(root) == {_relative(build_folder(a, root), root) for a in (v2, v3)}

    prepare([v4], root, check=Check("broken"))  # v3 in use, v4 kept for a retry, v2 goes
    assert _builds(root) == {_relative(build_folder(a, root), root) for a in (v3, v4)}
    assert _version(root, v4) == "v3"


def test_new_builds_of_several_archives_are_checked_together(tmp_path: Path) -> None:
    root = tmp_path / "data"
    engine_1, engine_2 = _build(tmp_path, "e1"), _build(tmp_path, "e2")
    rules_1 = _build(tmp_path, "r1", id="rules", path="engines/rules", replaces=())
    rules_2 = _build(tmp_path, "r2", id="rules", path="engines/rules", replaces=())
    prepare([engine_1, rules_1], root, check=Check())
    check = Check("broken")

    prepare([engine_2, rules_2], root, check=check)

    together = (
        {"engine": build_folder(engine_2, root), "rules": build_folder(rules_2, root)},
        {"engine": build_folder(engine_1, root), "rules": build_folder(rules_1, root)},
    )
    assert check.calls == [together, together]  # failed, so tried once more
    assert (_version(root, engine_2), _version(root, rules_2)) == ("e1", "r1")


def test_only_new_builds_are_swapped_in_for_the_check(tmp_path: Path) -> None:
    root = tmp_path / "data"
    engine_1, engine_2 = _build(tmp_path, "e1"), _build(tmp_path, "e2")
    rules = _build(tmp_path, "r1", id="rules", path="engines/rules", replaces=())
    prepare([engine_1, rules], root, check=Check())
    check = Check()

    prepare([engine_2, rules], root, check=check)

    new, old = check.calls[0]
    assert new == {"engine": build_folder(engine_2, root), "rules": build_folder(rules, root)}
    assert old["rules"] == new["rules"]


def test_files_switch_on_their_checksum_alone(tmp_path: Path) -> None:
    root = tmp_path / "data"
    first, second = tmp_path / "m1.bin", tmp_path / "m2.bin"
    first.write_bytes(b"model one")
    second.write_bytes(b"model two")
    check = Check()

    prepare([_file_asset(first)], root, check=check)
    prepare([_file_asset(second)], root, check=check)

    assert (root / "models" / "thing.bin").read_bytes() == b"model two"
    assert check.calls == []  # models are data: the checksum is the check


def test_a_lost_state_file_finds_the_builds_on_disk(tmp_path: Path) -> None:
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    prepare([asset], root, check=Check())
    (root / "installed.json").unlink()

    assert _version(root, asset) == "v1"
    assert is_installed(asset, root)


def test_without_a_record_an_unchecked_new_build_is_checked_before_use(tmp_path: Path) -> None:
    root = tmp_path / "data"
    legacy = root / "engines" / "engine-0.1"
    legacy.mkdir(parents=True)
    (legacy / ".tomecast-sha256").write_text("e" * 64)
    new = _build(tmp_path, "v2")
    ensure(new, root)  # on disk beside the old one, with no record of it ever being checked
    assert not (root / "installed.json").exists()
    assert build_in_use(new, root) == legacy  # the old build is the safer guess

    prepared = prepare([new], root, check=Check("broken"))

    assert build_in_use(new, root) == legacy
    assert prepared.notes == (UPDATE_FAILED_NOTE,)


def test_paths_in_the_state_file_cant_leave_the_data_folder(tmp_path: Path) -> None:
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / ".tomecast-sha256").write_text(asset.sha256)
    root.mkdir()
    (root / "installed.json").write_text(
        json.dumps({"format": 1, "slots": {"engine": {"current": "../elsewhere"}}})
    )

    assert build_in_use(asset, root) is None
    prepare([asset], root, check=Check())
    assert build_in_use(asset, root) == build_folder(asset, root)
    assert outside.is_dir()  # never touched


# --- The upgrade from Tomecast 0.1.2 ---------------------------------------------------------

# What 0.1.2 left: upstream's audio.cpp 0.9.4 Vulkan build, and the same eSpeak wheel as now.
UPSTREAM_VULKAN_SHA = "e5d8af8eb6500d87eb2ef94c1bc52be7dfc63b26012ff9abf0adce6f1f960208"


def _tomecast_0_1_2(root: Path) -> Path:
    legacy = root / "engines" / "audiocpp-0.9.4-vulkan"
    (legacy / "model_specs").mkdir(parents=True)
    (legacy / "audiocpp_server").write_bytes(b"upstream's build")
    (legacy / ".tomecast-sha256").write_text(UPSTREAM_VULKAN_SHA + "\n")
    espeak = root / "engines" / "espeak-ng-1.52"
    (espeak / "espeakng_loader").mkdir(parents=True)
    (espeak / ".tomecast-sha256").write_text(ESPEAK_NG.sha256 + "\n")
    return legacy


def _ours(tmp_path: Path) -> Asset:
    """The pinned Vulkan build (#27's), but downloaded from a local tarball."""
    archive = tmp_path / "ours.tar.gz"
    _make_tar(archive, {"audiocpp_server": b"our build", "BUILD-INFO.txt": b"tc1"})
    data = archive.read_bytes()
    return dataclasses.replace(
        AUDIOCPP_VULKAN,
        url=archive.as_uri(),
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
    )


def test_upgrading_from_0_1_2_keeps_upstreams_build_until_ours_passes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    legacy = _tomecast_0_1_2(root)
    ours = _ours(tmp_path)
    # Before anything runs, the old build is the one in use, and only ours needs downloading
    # (eSpeak is already there: its URL is real, so a download would fail in this test).
    assert build_in_use(ours, root) == legacy
    assert needs_download(ours, root) and not needs_download(ESPEAK_NG, root)
    check = Check()

    def while_checking() -> None:  # upstream's build is still there, and still in use
        assert (legacy / "audiocpp_server").read_bytes() == b"upstream's build"
        assert build_in_use(ours, root) == legacy

    check.during = while_checking

    prepared = prepare([ours, ESPEAK_NG], root, check=check)

    ours_folder = build_folder(ours, root)
    assert check.calls == [
        (
            {"audiocpp-vulkan": ours_folder, "espeak-ng": root / "engines/espeak-ng-1.52"},
            {"audiocpp-vulkan": legacy, "espeak-ng": root / "engines/espeak-ng-1.52"},
        )
    ]
    assert prepared.switched == (ours,)
    assert build_in_use(ours, root) == ours_folder
    assert ours_folder == root / "engines" / "audiocpp-vulkan" / ours.sha256[:12]
    assert (legacy / "audiocpp_server").read_bytes() == b"upstream's build"  # the fallback
    assert build_in_use(ESPEAK_NG, root) == root / "engines" / "espeak-ng-1.52"  # still used


def test_upgrading_from_0_1_2_stays_on_upstreams_build_if_ours_fails_here(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    legacy = _tomecast_0_1_2(root)
    ours = _ours(tmp_path)

    prepared = prepare([ours, ESPEAK_NG], root, check=Check("no Vulkan driver"))

    assert build_in_use(ours, root) == legacy
    assert installed_sha256(ours, root) == UPSTREAM_VULKAN_SHA
    assert prepared.notes == (UPDATE_FAILED_NOTE,)
    assert (legacy / "audiocpp_server").read_bytes() == b"upstream's build"
    assert build_sha256(build_folder(ours, root)) == ours.sha256  # kept for a retry


def test_after_the_upgrade_the_old_build_goes_once_a_newer_one_passes(tmp_path: Path) -> None:
    root = tmp_path / "data"
    legacy = _tomecast_0_1_2(root)
    ours = _ours(tmp_path)
    _book_finished(root, prepare([ours, ESPEAK_NG], root, check=Check()))
    archive = tmp_path / "next.tar.gz"
    _make_tar(archive, {"audiocpp_server": b"the next build"})
    data = archive.read_bytes()
    after = dataclasses.replace(
        ours, url=archive.as_uri(), sha256=hashlib.sha256(data).hexdigest(), size=len(data)
    )

    prepare([after, ESPEAK_NG], root, check=Check())

    assert not legacy.exists()
    assert build_sha256(build_folder(ours, root)) == ours.sha256  # now the fallback
    assert build_in_use(after, root) == build_folder(after, root)


# --- The engine update from Tomecast 0.2.0's audio.cpp 0.9.4 -----------------------------------

# Tomecast 0.2.0 pinned audiocpp-v0.9.4-tc1. Its users move to the build pinned now through the
# same safe path as any update: checked first, the old build kept, rolled back if it fails.
AUDIOCPP_0_9_4_TC1 = {
    "cpu": "fb4465a856fbae3843ef506706b5dc145300b95f55dc2b2ae068196f570200db",
    "vulkan": "8466f9c628d1635e52ccf30e9a8f98dfc1cb7b76093252d762c22f87a0664742",
}
_PINNED_ENGINES = {"cpu": AUDIOCPP_CPU, "vulkan": AUDIOCPP_VULKAN}


def _tomecast_0_2_0(root: Path, variant: str) -> Path:
    """The data folder as Tomecast 0.2.0 left it after a finished book: its 0.9.4 build of the
    engine in use and proven, and eSpeak NG (the same wheel as now) beside it."""
    builds = {f"audiocpp-{variant}": AUDIOCPP_0_9_4_TC1[variant], "espeak-ng": ESPEAK_NG.sha256}
    slots = {}
    for slot, sha256 in builds.items():
        folder = root / "engines" / slot / sha256[:12]
        folder.mkdir(parents=True)
        (folder / ".tomecast-sha256").write_text(sha256 + "\n")
        (folder / ".tomecast-installed-by").write_text("0.2.0\n")
        slots[slot] = {
            "current": _relative(folder, root),
            "previous": None,
            "chosen_by": "0.2.0",
            "proven": True,
        }
    (root / "installed.json").write_text(json.dumps({"format": 2, "slots": slots}))
    engine = root / "engines" / f"audiocpp-{variant}" / AUDIOCPP_0_9_4_TC1[variant][:12]
    (engine / "audiocpp_server").write_bytes(b"audio.cpp 0.9.4")
    return engine


def _pinned_engine(tmp_path: Path, variant: str) -> Asset:
    """The engine build pinned now, downloaded from a local tarball instead of GitHub."""
    archive = tmp_path / f"pinned-{variant}.tar.gz"
    _make_tar(archive, {"audiocpp_server": b"the pinned build", "BUILD-INFO.txt": b"pinned"})
    data = archive.read_bytes()
    return dataclasses.replace(
        _PINNED_ENGINES[variant],
        url=archive.as_uri(),
        sha256=hashlib.sha256(data).hexdigest(),
        size=len(data),
    )


@pytest.mark.parametrize("variant", ["cpu", "vulkan"])
def test_the_pinned_engine_is_an_update_of_0_2_0s_not_a_new_install(variant: str) -> None:
    # The same record in installed.json and the same folder as 0.2.0's 0.9.4 build, so that
    # build stays in use until the new one passes its check, and is kept to go back to.
    pinned = _PINNED_ENGINES[variant]
    assert pinned.slot == f"audiocpp-{variant}"
    assert pinned.path == f"engines/audiocpp-{variant}"
    assert pinned.sha256 != AUDIOCPP_0_9_4_TC1[variant]
    # 0.1.x's folder (upstream's own 0.9.4 build) is still adopted, not downloaded over.
    assert pinned.replaces == (f"engines/audiocpp-0.9.4-{variant}",)


@pytest.mark.parametrize("variant", ["cpu", "vulkan"])
def test_users_of_0_2_0_move_to_the_pinned_engine_once_it_passes_here(
    tmp_path: Path, variant: str
) -> None:
    root = tmp_path / "data"
    old = _tomecast_0_2_0(root, variant)
    new = _pinned_engine(tmp_path, variant)
    espeak = root / "engines" / "espeak-ng" / ESPEAK_NG.sha256[:12]
    assert build_in_use(new, root) == old
    # Only the engine is downloaded: eSpeak NG is the same wheel (its real URL would fail here).
    assert needs_download(new, root) and not needs_download(ESPEAK_NG, root)
    check = Check()

    def while_checking() -> None:  # 0.9.4 is still there, and still the build in use
        assert (old / "audiocpp_server").read_bytes() == b"audio.cpp 0.9.4"
        assert build_in_use(new, root) == old

    check.during = while_checking

    prepared = prepare([new, ESPEAK_NG], root, check=check)

    slot = f"audiocpp-{variant}"
    assert check.calls == [
        ({slot: build_folder(new, root), "espeak-ng": espeak}, {slot: old, "espeak-ng": espeak})
    ]
    assert prepared.switched == (new,)
    assert prepared.notes == ()
    assert prepared.builds == {slot: build_folder(new, root), "espeak-ng": espeak}
    assert build_in_use(new, root) == build_folder(new, root)
    # 0.9.4 is kept to go back to, also once the new build has finished a book.
    _book_finished(root, prepared)
    prepare([new, ESPEAK_NG], root, check=Check())
    assert build_sha256(old) == AUDIOCPP_0_9_4_TC1[variant]


@pytest.mark.parametrize("variant", ["cpu", "vulkan"])
def test_users_of_0_2_0_keep_0_9_4_if_the_pinned_engine_fails_here(
    tmp_path: Path, variant: str
) -> None:
    root = tmp_path / "data"
    old = _tomecast_0_2_0(root, variant)
    new = _pinned_engine(tmp_path, variant)

    prepared = prepare([new, ESPEAK_NG], root, check=Check("it crashed on this computer"))

    assert build_in_use(new, root) == old
    assert installed_sha256(new, root) == AUDIOCPP_0_9_4_TC1[variant]
    assert prepared.notes == (UPDATE_FAILED_NOTE,)
    assert prepared.builds[f"audiocpp-{variant}"] == old  # this run uses 0.9.4
    assert failure(new, root) == "it crashed on this computer"
    assert build_sha256(build_folder(new, root)) == new.sha256  # kept for a retry


@pytest.mark.parametrize("variant", ["cpu", "vulkan"])
def test_a_pinned_engine_that_fails_its_first_book_goes_back_to_0_9_4(
    tmp_path: Path, variant: str
) -> None:
    root = tmp_path / "data"
    old = _tomecast_0_2_0(root, variant)
    new = _pinned_engine(tmp_path, variant)
    prepared = prepare([new, ESPEAK_NG], root, check=Check())
    assert prepared.switched == (new,)

    assert roll_back(root, prepared.builds, "the voice engine keeps crashing")

    assert build_in_use(new, root) == old
    assert failure(new, root) == "the voice engine keeps crashing"
    again = prepare([new, ESPEAK_NG], root, check=Check())
    assert again.builds[f"audiocpp-{variant}"] == old  # the next book uses 0.9.4 again


# --- After the review: rollback, fairness, two versions, safe deletes ----------------------------


def _switched(tmp_path: Path, root: Path) -> tuple[Asset, Asset, Prepared]:
    """v1 in use, then v2 switched to after passing its check (it hasn't run a book yet)."""
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    prepared = prepare([new], root, check=Check())
    assert prepared.switched == (new,)
    return old, new, prepared


def test_a_switched_build_that_fails_a_real_run_is_rolled_back(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new, prepared = _switched(tmp_path, root)
    assert prepared.builds == {"engine": build_folder(new, root)}

    assert roll_back(root, prepared.builds, "the voice engine keeps crashing")

    assert _version(root, new) == "v1"  # the next run uses the build that worked
    assert failure(new, root) == "the voice engine keeps crashing"
    check = Check()
    again = prepare([new], root, check=check)
    assert check.calls == []  # the bad build isn't picked (or downloaded) again
    assert again.builds == {"engine": build_folder(old, root)}
    assert build_sha256(build_folder(new, root)) == new.sha256  # kept, for a retry later


def test_a_build_that_has_finished_a_run_is_not_rolled_back(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    mark_proven(root, prepared.builds)

    assert not roll_back(root, prepared.builds, "out of graphics memory")

    assert _version(root, new) == "v2"
    assert failure(new, root) is None


def test_only_the_build_the_run_used_is_rolled_back(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new, _ = _switched(tmp_path, root)

    assert not roll_back(root, {"engine": build_folder(old, root)}, "it failed")
    assert _version(root, new) == "v2"


def test_a_first_install_has_nothing_to_roll_back_to(tmp_path: Path) -> None:
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    prepared = prepare([asset], root, check=Check())

    assert not roll_back(root, prepared.builds, "it failed")
    assert _version(root, asset) == "v1"


def test_a_failed_check_is_tried_once_more_before_it_counts(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    check = Check("the engine didn't start within 120s", None)  # a slow first start

    prepared = prepare([new], root, check=check)

    assert len(check.calls) == 2
    assert prepared.switched == (new,)
    assert prepared.notes == ()


def test_a_recorded_failure_expires_after_a_few_days(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    prepare([new], root, check=Check("busy"))
    assert not waiting_check(new, root)

    now = time.time()
    monkeypatch.setattr("time.time", lambda: now + (FAILURE_DAYS - 0.5) * 86400)
    assert not waiting_check(new, root)
    monkeypatch.setattr("time.time", lambda: now + (FAILURE_DAYS + 0.5) * 86400)
    assert waiting_check(new, root)
    assert prepare([new], root, check=Check()).switched == (new,)


def test_no_verdict_switches_nothing_records_nothing_and_checks_again(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    unsure = Check(Inconclusive("the graphics card didn't work with any build"))

    prepared = prepare([new], root, check=unsure)

    assert len(unsure.calls) == 1  # no retry: it isn't a failure
    assert (prepared.switched, prepared.notes) == ((), ())
    assert _version(root, new) == "v1"
    assert failure(new, root) is None
    assert waiting_check(new, root)
    assert prepare([new], root, check=Check()).switched == (new,)  # the next run


def test_each_build_is_judged_by_the_voices_that_use_it_and_they_switch_together(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    engine_1, engine_2 = _build(tmp_path, "e1"), _build(tmp_path, "e2")
    rules_1 = _build(tmp_path, "r1", id="rules", path="engines/rules", replaces=())
    rules_2 = _build(tmp_path, "r2", id="rules", path="engines/rules", replaces=())
    prepare([engine_1, rules_1], root, check=Check())
    kokoro, ming = Check(), Check("Ming made silence")
    checks = [
        VoiceCheck("Kokoro", frozenset({"engine", "rules"}), kokoro),
        VoiceCheck("Ming", frozenset({"engine"}), ming),
    ]

    prepared = prepare([engine_2, rules_2], root, check=checks)

    assert len(kokoro.calls) == 1 and len(ming.calls) == 2  # Ming's failure was retried
    assert failure(engine_2, root) == "Ming: Ming made silence"
    assert failure(rules_2, root) is None  # only the engine is blamed...
    assert (_version(root, engine_2), _version(root, rules_2)) == ("e1", "r1")  # ...but neither
    assert prepared.notes == (UPDATE_FAILED_NOTE,)

    # The next run checks the new eSpeak-like build with the engine in use.
    kokoro_again = Check()
    checks = [
        VoiceCheck("Kokoro", frozenset({"engine", "rules"}), kokoro_again),
        VoiceCheck("Ming", frozenset({"engine"}), Check()),
    ]
    assert prepare([engine_2, rules_2], root, check=checks).switched == (rules_2,)
    new, _ = kokoro_again.calls[0]
    assert new == {"engine": build_folder(engine_1, root), "rules": build_folder(rules_2, root)}


def test_a_build_no_voice_uses_is_never_switched_to_unchecked(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    ming = Check()

    prepared = prepare([new], root, check=[VoiceCheck("Ming", frozenset({"other"}), ming)])

    assert ming.calls == []
    assert prepared.switched == ()
    assert _version(root, new) == "v1"


def test_an_older_tomecast_never_switches_away_from_a_newer_ones_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    ours, theirs = _build(tmp_path, "ours"), _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    prepare([ours], root, check=Check())
    monkeypatch.setattr(downloads, "__version__", "0.3.0")  # the newer CLI runs
    assert prepare([theirs], root, check=Check()).switched == (theirs,)

    monkeypatch.setattr(downloads, "__version__", "0.2.0")  # the older window still open
    check = Check()
    prepared = prepare([ours], root, check=check)

    assert check.calls == []  # no check, no switch back
    assert _version(root, ours) == "theirs"
    assert prepared.builds == {"engine": build_folder(ours, root)}  # it runs its own build
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    again = prepare([theirs], root, check=check)
    assert (check.calls, again.switched) == ([], ())  # and the newer one has nothing to undo
    assert again.builds == {"engine": build_folder(theirs, root)}


def test_an_older_tomecast_without_its_own_build_uses_the_newer_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    theirs = _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    prepare([theirs], root, check=Check())
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    ours = _build(tmp_path, "ours")
    _source(ours).unlink()  # a download would fail

    prepared = prepare([ours], root, check=Check())

    assert not needs_download(ours, root)
    assert prepared.builds == {"engine": build_folder(theirs, root)}


def test_versions_compare_as_numbers_with_pre_releases_first() -> None:
    assert version_key("0.2.0") < version_key("0.10.0")
    assert version_key("0.2.0rc1") < version_key("0.2.0") < version_key("0.2.1")
    assert version_key("1.0") == version_key("1.0.0")


def test_a_half_deleted_build_never_looks_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    v1, v2, v3 = (_build(tmp_path, f"v{n}") for n in range(1, 4))
    prepare([v1], root, check=Check())
    _book_finished(root, prepare([v2], root, check=Check()))
    real_rmtree = shutil.rmtree

    def killed_halfway(path: object, *args: object, **kwargs: object) -> None:
        if not Path(str(path)).name.startswith(".download-old-"):
            return real_rmtree(path, *args, **kwargs)  # type: ignore[call-overload,no-any-return]
        (Path(str(path)) / "VERSION").unlink()  # some files gone, then the power cut
        raise SystemExit("killed")

    monkeypatch.setattr("shutil.rmtree", killed_halfway)
    with pytest.raises(SystemExit):
        prepare([v3], root, check=Check())  # v3 passes; deleting v1 is interrupted
    monkeypatch.setattr("shutil.rmtree", real_rmtree)

    v1_folder = build_folder(v1, root)
    assert not v1_folder.exists()  # renamed away before anything was deleted
    leftovers = list((root / "engines" / "engine").glob(".download-*"))
    assert len(leftovers) == 1 and build_sha256(leftovers[0]) == v1.sha256
    assert _version(root, v3) == "v3"
    prepare([v3], root, check=Check())  # the next run tidies it away
    assert not any((root / "engines" / "engine").glob(".download-*"))


def test_a_download_cut_off_mid_way_keeps_the_old_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())

    class CutOff(io.BytesIO):
        headers = http.client.HTTPMessage()  # no Content-Length, as with chunked encoding

        def read(self, size: int | None = -1) -> bytes:
            raise http.client.IncompleteRead(b"part", 100)

        def read1(self, size: int | None = -1) -> bytes:
            raise http.client.IncompleteRead(b"part", 100)

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: CutOff())

    prepared = prepare([new], root, check=Check())

    assert prepared.notes == (UPDATE_NOT_DOWNLOADED_NOTE,)
    assert _version(root, new) == "v1"


class _Server:
    """A local web server that answers one request after another: each answer is the bytes of
    the body it sends before it closes the connection, and whether it closes it with a reset.
    The Content-Length is always the whole file's."""

    def __init__(self, length: int, answers: Sequence[tuple[bytes, bool]]) -> None:
        self.requests: list[bytes] = []
        self._length, self._answers = length, answers
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self._listener.getsockname()[1]}/model.bin"
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        for body, reset in self._answers:
            connection, _ = self._listener.accept()
            with connection:
                self.requests.append(connection.recv(65536))
                head = f"HTTP/1.1 200 OK\r\nContent-Length: {self._length}\r\n\r\n"
                connection.sendall(head.encode() + body)
                if reset:  # close with SO_LINGER at 0 seconds: a reset, not a clean end
                    linger = struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0)
                    connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, linger)

    def close(self) -> None:
        self._thread.join(10)
        self._listener.close()


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., _Server]]:
    """Start a :class:`_Server` and send every download to it (only https:// is accepted)."""
    servers: list[_Server] = []
    real = urllib.request.Request

    def start(length: int, *answers: tuple[bytes, bool]) -> _Server:
        server = _Server(length, answers)
        servers.append(server)
        monkeypatch.setattr(
            "urllib.request.Request", lambda url, headers: real(server.url, headers=headers)
        )
        return server

    yield start
    for server in servers:
        server.close()


_MODEL = bytes(range(256)) * 2000  # 512,000 bytes: more than one read


def _model_asset() -> Asset:
    pinned = hashlib.sha256(_MODEL).hexdigest()
    return Asset("test model", "https://example.invalid/m", pinned, len(_MODEL), "models/m.bin")


@pytest.mark.parametrize("arrived", [0, 1, 200_000, len(_MODEL) - 1])
def test_a_connection_closed_early_is_a_broken_download_not_a_bad_checksum(
    tmp_path: Path, serve: Callable[..., _Server], arrived: int
) -> None:
    serve(len(_MODEL), (_MODEL[:arrived], False))
    root = tmp_path / "data"

    with pytest.raises(DownloadError) as caught:
        ensure(_model_asset(), root)

    assert str(caught.value) == (
        "couldn't download test model from https://example.invalid/m: "
        f"only {arrived:,} of its 512,000 bytes arrived"
    )
    assert caught.value.asset_name == "test model"  # what the window's advice goes by
    assert isinstance(caught.value.__cause__, ConnectionError)
    assert list((root / "models").iterdir()) == []  # the short file is never used, or kept


def test_a_connection_that_is_reset_is_a_broken_download(
    tmp_path: Path, serve: Callable[..., _Server]
) -> None:
    serve(len(_MODEL), (_MODEL[:200_000], True))
    root = tmp_path / "data"

    with pytest.raises(DownloadError, match="couldn't download test model") as caught:
        ensure(_model_asset(), root)

    assert caught.value.asset_name == "test model"
    assert "checksum" not in str(caught.value)
    assert list((root / "models").iterdir()) == []


def test_the_right_size_with_the_wrong_bytes_still_fails_its_checksum(
    tmp_path: Path, serve: Callable[..., _Server]
) -> None:
    changed = b"!" + _MODEL[1:]
    serve(len(_MODEL), (changed, False))
    asset, root = _model_asset(), tmp_path / "data"

    with pytest.raises(DownloadError) as caught:
        ensure(asset, root)

    assert str(caught.value) == (
        f"test model failed its checksum check (expected {asset.sha256}, got "
        f"{hashlib.sha256(changed).hexdigest()}). The file was not used."
    )
    assert caught.value.asset_name is None
    assert list((root / "models").iterdir()) == []


def test_a_download_that_broke_off_starts_again_from_the_beginning(
    tmp_path: Path, serve: Callable[..., _Server]
) -> None:
    server = serve(len(_MODEL), (_MODEL[:200_000], False), (_MODEL, False))
    asset, root = _model_asset(), tmp_path / "data"
    with pytest.raises(DownloadError, match="only 200,000 of its 512,000 bytes arrived"):
        ensure(asset, root)

    assert ensure(asset, root).read_bytes() == _MODEL

    assert len(server.requests) == 2
    assert not any(b"\r\nrange:" in request.lower() for request in server.requests)


def test_waiting_for_another_tomecast_can_be_cancelled(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    asset = _build(tmp_path, "v1")
    with _another_tomecast_installing(root):
        started = time.monotonic()
        with pytest.raises(Cancelled):
            prepare(
                [asset], root, check=Check(), cancelled=lambda: time.monotonic() > started + 0.3
            )
        assert time.monotonic() - started < 3
    assert build_in_use(asset, root) is None


def test_waiting_for_another_tomecast_goes_on_once_it_is_done(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    asset = _build(tmp_path, "v1")
    other = _install_lock_held(root)
    threading.Timer(0.4, other.release).start()  # it finishes and lets go

    prepare([asset], root, check=Check())

    assert _version(root, asset) == "v1"


def test_a_check_stopped_by_the_user_records_nothing(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    stopped = False

    def stop_during_check() -> None:
        nonlocal stopped
        stopped = True  # Cancel pressed while the engine was starting

    check = Check("the voice engine stopped while starting")
    check.during = stop_during_check

    with pytest.raises(Cancelled):
        prepare([new], root, check=check, cancelled=lambda: stopped)

    assert failure(new, root) is None
    assert waiting_check(new, root)


def test_a_verified_model_is_not_hashed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "model.bin"
    source.write_bytes(b"a big model")
    asset = _file_asset(source)
    root = tmp_path / "data"
    ensure(asset, root)  # verified while downloading: its marker is written
    hashed: list[Path] = []
    real = downloads._sha256_of

    def counting(path: Path) -> str:
        hashed.append(path)
        return real(path)

    monkeypatch.setattr(downloads, "_sha256_of", counting)

    assert is_installed(asset, root) and not needs_download(asset, root)
    assert hashed == []
    target = root / asset.path
    target.write_bytes(b"a big modxl")  # changed (same size, new modification time)
    os.utime(target, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert not is_installed(asset, root)
    assert hashed == [target]


def test_the_gui_check_never_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "model.bin"
    source.write_bytes(b"a big model")
    asset = _file_asset(source)
    root = tmp_path / "data"
    target = root / asset.path
    target.parent.mkdir(parents=True)
    target.write_bytes(b"a big model")  # put there by Tomecast 0.1.x: no marker yet
    monkeypatch.setattr(downloads, "_sha256_of", lambda path: pytest.fail("hashed"))

    assert not needs_download(asset, root, verify=False)  # the pinned size: counts for now
    target.write_bytes(b"short")
    assert needs_download(asset, root, verify=False)


# --- Second review: deadlines, fallbacks, clocks, scans --------------------------------------


def test_proving_a_build_never_waits_long_for_another_install(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, _, prepared = _switched(tmp_path, root)
    other = _install_lock_held(root)  # another Tomecast is in the middle of a long download
    done: list[bool] = []
    thread = threading.Thread(target=lambda: done.append(mark_proven(root, prepared.builds)))
    started = time.monotonic()
    thread.start()
    thread.join(timeout=8)
    other.release()
    thread.join()

    assert time.monotonic() - started < 6  # it gave up after a couple of seconds
    assert done == [False]  # quietly: not proven this time...
    assert roll_back(root, prepared.builds, "still unproven")  # ...so it can still roll back


def test_rolling_back_never_waits_for_good_either(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    with _another_tomecast_installing(root):
        started = time.monotonic()
        assert not roll_back(root, prepared.builds, "crashed", wait=0.5)
        assert time.monotonic() - started < 3
    assert _version(root, new) == "v2"  # the next failure rolls it back
    assert roll_back(root, prepared.builds, "crashed")


def test_a_build_that_never_finished_a_book_keeps_its_fallback_through_the_next_update(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    v1, v2, v3 = (_build(tmp_path, f"v{n}") for n in range(1, 4))
    prepare([v1], root, check=Check())  # v1 worked (a first install)
    prepare([v2], root, check=Check())  # v2 passed its check but never finished a book
    # (say every run since fell back to the CPU, which proves nothing for the card)

    prepared = prepare([v3], root, check=Check())  # the next update arrives and passes

    assert prepared.switched == (v3,)
    assert build_sha256(build_folder(v1, root)) == v1.sha256  # the build known to work stays
    assert roll_back(root, prepared.builds, "v3 crashed on the book")
    assert _version(root, v3) == "v1"  # and that's where a failure goes back to


def test_a_failure_dated_in_the_future_has_expired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    now = time.time()
    monkeypatch.setattr("time.time", lambda: now + 10 * 365 * 86400)  # the clock was years ahead
    assert roll_back(root, prepared.builds, "crashed")
    monkeypatch.setattr("time.time", lambda: now)  # and then it was put right

    assert failure(new, root) is None  # not blocked for ten years
    assert waiting_check(new, root)
    assert prepare([new], root, check=Check()).switched == (new,)


def test_a_rolled_back_build_is_checked_again_once_its_failure_expires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    old, new, prepared = _switched(tmp_path, root)
    assert roll_back(root, prepared.builds, "no usable audio for c1")
    again = prepare([new], root, check=Check())
    assert again.builds == {"engine": build_folder(old, root)}
    assert not roll_back(root, again.builds, "the same book fails on the old one too")

    now = time.time()
    monkeypatch.setattr("time.time", lambda: now + FAILURE_DAYS * 86400 - 60)
    check = Check()
    prepare([new], root, check=check)
    assert check.calls == [] and failure(new, root)  # not yet
    monkeypatch.setattr("time.time", lambda: now + FAILURE_DAYS * 86400 + 60)
    check = Check()
    third = prepare([new], root, check=check)
    assert len(check.calls) == 1 and third.switched == (new,)  # tried again, once
    assert roll_back(root, third.builds, "again")  # and can be rolled back again
    assert _version(root, new) == "v1"


def test_a_failure_written_by_the_first_format_is_read(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    prepare([new], root, check=Check("fails"))
    slot = json.loads((root / "installed.json").read_text())["slots"]["engine"]
    (root / "installed.json").write_text(  # as #47 wrote it: one record, no time
        json.dumps(
            {
                "format": 1,
                "slots": {
                    "engine": {
                        "current": slot["current"],
                        "previous": slot["previous"],
                        "failed": {"sha256": new.sha256, "tomecast": __version__},
                    }
                },
            }
        )
    )
    check = Check()

    prepared = prepare([new], root, check=check)

    assert len(check.calls) == 1 and prepared.switched == (new,)  # no time: tried again


def test_a_scan_keeps_which_tomecast_chose_each_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    theirs = _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    prepare([theirs], root, check=Check())

    forget_failures(root)  # `tomecast scan` in either version

    state = json.loads((root / "installed.json").read_text())
    assert state["slots"]["engine"]["chosen_by"] == "0.3.0"


def test_a_scan_takes_the_build_back_for_a_downgraded_tomecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    ours, theirs = _build(tmp_path, "ours"), _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.3.0")  # the newer one chose last...
    prepare([theirs], root, check=Check())
    monkeypatch.setattr(downloads, "__version__", "0.2.0")  # ...then it was uninstalled
    plain = Check()
    assert prepare([ours], root, check=plain).switched == ()  # a normal run leaves it alone
    assert plain.calls == []

    check = Check()
    taken = prepare([ours], root, check=check, take_over=True)  # what `tomecast scan` does

    assert len(check.calls) == 1  # its own build is checked first, like any switch
    assert taken.switched == (ours,)
    assert _version(root, ours) == "ours"
    state = json.loads((root / "installed.json").read_text())
    assert state["slots"]["engine"]["chosen_by"] == "0.2.0"  # the new choice is recorded


def test_taking_a_build_back_keeps_the_other_one_to_go_back_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0.2 installs its build, 0.3 switches to its own (not yet proven), then the user goes back
    # to 0.2 and runs `tomecast scan`. The build before the switch is the one being taken back,
    # so it can't also be the one to go back to.
    root = tmp_path / "data"
    ours, theirs = _build(tmp_path, "ours"), _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    prepare([ours], root, check=Check())
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    assert prepare([theirs], root, check=Check()).switched == (theirs,)
    monkeypatch.setattr(downloads, "__version__", "0.2.0")

    taken = prepare([ours], root, check=Check(), take_over=True)

    assert taken.switched == (ours,)
    slot = json.loads((root / "installed.json").read_text())["slots"]["engine"]
    assert slot["current"] != slot["previous"]
    assert slot["previous"] == build_folder(theirs, root).relative_to(root).as_posix()
    assert build_sha256(build_folder(theirs, root)) is not None  # still there to go back to


def test_switching_back_after_an_older_scan_can_still_roll_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0.3 installs its build, 0.2's `tomecast scan` takes over, then 0.3 runs again and
    # switches back. A failure of that build must roll back to 0.2's, not "back" to itself.
    root = tmp_path / "data"
    ours, theirs = _build(tmp_path, "ours"), _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    prepare([theirs], root, check=Check())
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    assert prepare([ours], root, check=Check(), take_over=True).switched == (ours,)
    monkeypatch.setattr(downloads, "__version__", "0.3.0")

    back = prepare([theirs], root, check=Check())

    assert back.switched == (theirs,)
    slot = json.loads((root / "installed.json").read_text())["slots"]["engine"]
    assert slot["current"] != slot["previous"]
    assert roll_back(root, back.builds, "crashed on the book")
    assert _version(root, theirs) == "ours"


def test_a_scan_doesnt_take_the_build_back_if_its_own_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    ours, theirs = _build(tmp_path, "ours"), _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    prepare([theirs], root, check=Check())
    monkeypatch.setattr(downloads, "__version__", "0.2.0")

    taken = prepare([ours], root, check=Check("broken here"), take_over=True)

    assert taken.switched == ()
    assert _version(root, ours) == "theirs"
    state = json.loads((root / "installed.json").read_text())
    assert state["slots"]["engine"]["chosen_by"] == "0.3.0"


# --- After the 0.2.0 pre-release audit ------------------------------------------------------------


def test_a_newer_tomecast_rolls_back_a_build_an_older_one_switched_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 0.2.0 switches to v2; Tomecast is updated to 0.2.1 (same pin) before v2 finishes a book.
    root = tmp_path / "data"
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    old, new, _ = _switched(tmp_path, root)
    monkeypatch.setattr(downloads, "__version__", "0.2.1")
    prepared = prepare([new], root, check=Check())
    assert prepared.builds == {"engine": build_folder(new, root)}

    assert roll_back(root, prepared.builds, "the voice engine keeps crashing")

    assert _version(root, new) == "v1"
    assert failure(new, root) == "the voice engine keeps crashing"
    assert prepare([new], root, check=Check()).builds == {"engine": build_folder(old, root)}


def test_an_older_tomecast_never_rolls_back_a_newer_ones_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    _, new, _ = _switched(tmp_path, root)  # v2 hasn't finished a book yet
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    ours = _build(tmp_path, "ours")
    _source(ours).unlink()  # not on disk, and it can't be downloaded
    prepared = prepare([ours], root, check=Check())
    assert prepared.builds == {"engine": build_folder(new, root)}  # so it runs the newer one's

    assert not roll_back(root, prepared.builds, "crashed on the book")

    assert _version(root, new) == "v2"
    assert failure(new, root) is None


@pytest.mark.parametrize("outcome", ["no verdict", "failed", "cancelled"])
def test_an_older_tomecast_never_runs_its_own_build_before_it_passes_a_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    # 0.3.0 chose its build. 0.2.0's `tomecast scan` downloads 0.2.0's own, but its check
    # doesn't pass: the newer one's choice stands, now and once any failure has expired.
    root = tmp_path / "data"
    ours, theirs = _build(tmp_path, "ours"), _build(tmp_path, "theirs")
    monkeypatch.setattr(downloads, "__version__", "0.3.0")
    prepare([theirs], root, check=Check())
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    stopped = False
    check = Check(Inconclusive("the card is busy") if outcome == "no verdict" else "broken here")
    if outcome == "cancelled":

        def stop() -> None:
            nonlocal stopped
            stopped = True

        check.during = stop
        with pytest.raises(Cancelled):
            prepare([ours], root, check=check, take_over=True, cancelled=lambda: stopped)
    else:
        scan = prepare([ours], root, check=check, take_over=True)
        assert scan.builds == {"engine": build_folder(theirs, root)}
    assert build_sha256(build_folder(ours, root)) == ours.sha256  # kept for the next scan

    later = time.time() + (FAILURE_DAYS + 0.5) * 86400
    monkeypatch.setattr("time.time", lambda: later)  # a recorded failure has expired
    plain = Check()
    prepared = prepare([ours], root, check=plain)

    assert plain.calls == []
    assert prepared.builds == {"engine": build_folder(theirs, root)}
    assert not roll_back(root, prepared.builds, "crashed")  # it was never ours to roll back
    assert _version(root, theirs) == "theirs"


def test_the_install_lock_is_let_go_while_the_user_is_asked(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    free: list[bool] = []

    def consent(missing: Sequence[Asset], updates: bool) -> bool:
        # Another Tomecast starting while the question is unanswered gets the lock at once.
        other = FileLock(root / ".install.lock")
        free.append(other.acquire())
        other.release()
        return True

    prepared = prepare([new], root, check=Check(), consent=consent)

    assert free == [True]
    assert prepared.switched == (new,)


def test_what_another_tomecast_installed_while_the_user_was_asked_isnt_downloaded_again(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    source = tmp_path / "source.bin"
    source.write_bytes(b"model weights")
    model = _file_asset(source)

    def consent(missing: Sequence[Asset], updates: bool) -> bool:
        ensure(model, root)  # the other Tomecast's download finishes first
        source.unlink()  # so a second download would fail
        return True

    started: list[Asset] = []

    def on_download(asset: Asset, number: int, count: int) -> ProgressCallback | None:
        started.append(asset)
        return None

    prepare([model], root, check=Check(), consent=consent, on_download=on_download)

    assert started == []
    assert is_installed(model, root)


def test_a_declined_update_is_asked_about_again_once_the_run_cant_do_without_it(
    tmp_path: Path,
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())
    asked: list[bool] = []

    def consent(missing: Sequence[Asset], updates: bool) -> bool:
        asked.append(updates)
        if updates:  # meanwhile the old build goes, so v2 is no longer just an update
            shutil.rmtree(build_folder(old, root))
            (root / "installed.json").unlink()
        return not updates

    prepared = prepare([new], root, check=Check(), consent=consent)

    assert asked == [True, False]
    assert _version(root, new) == "v2"
    assert prepared.held_back == ()


def test_waiting_for_another_tomecast_is_announced_once(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    asset = _build(tmp_path, "v1")
    other = _install_lock_held(root)
    threading.Timer(0.6, other.release).start()
    waits: list[str] = []

    prepare([asset], root, check=Check(), on_wait=lambda: waits.append("waiting"))

    assert waits == ["waiting"]
    assert _version(root, asset) == "v1"
    prepare([asset], root, check=Check(), on_wait=lambda: waits.append("again"))
    assert waits == ["waiting"]  # with the lock free, there's nothing to wait for


class _Trickle:
    """A download that arrives slowly: a first piece, then nothing more until ``rest`` is set.
    Read through a buffered socket, like an HTTP response."""

    def __init__(self, data: bytes, first: int) -> None:
        self._data, self._first = data, first
        self.headers = {"Content-Length": str(len(data))}
        self.rest = threading.Event()
        self._closed = False
        self._reader, writer = socket.socketpair()
        self._file = self._reader.makefile("rb")
        threading.Thread(target=self._send, args=(writer,), daemon=True).start()

    def _send(self, writer: socket.socket) -> None:
        with writer, contextlib.suppress(OSError):
            writer.sendall(self._data[: self._first])
            if self.rest.wait(10) and not self._closed:
                writer.sendall(self._data[self._first :])

    def __enter__(self) -> "_Trickle":
        return self

    def __exit__(self, *exc: object) -> None:
        self._closed = True
        self.rest.set()
        self._file.close()
        self._reader.close()

    def read(self, size: int = -1) -> bytes:
        return self._file.read(size)

    def read1(self, size: int = -1) -> bytes:
        return self._file.read1(size)


def _trickled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Asset, bytes, _Trickle]:
    data = os.urandom(3 * 1024 * 1024)
    source = tmp_path / "source.bin"
    source.write_bytes(data)
    trickle = _Trickle(data, first=64 * 1024)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: trickle)
    return _file_asset(source), data, trickle


def test_a_slow_download_shows_progress_before_a_whole_block_arrives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, data, trickle = _trickled(tmp_path, monkeypatch)
    seen: list[int] = []

    def progress(done: int, total: int) -> None:
        seen.append(done)
        trickle.rest.set()  # the rest only comes once the first piece has been reported

    started = time.monotonic()
    ensure(asset, tmp_path / "data", progress)

    assert time.monotonic() - started < 5  # it never waited for a whole block
    assert 0 < seen[0] <= 64 * 1024
    assert seen[-1] == len(data)
    assert (tmp_path / "data" / asset.path).read_bytes() == data


def test_a_slow_download_can_be_stopped_before_a_whole_block_arrives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset, _, _ = _trickled(tmp_path, monkeypatch)  # the rest never comes

    def progress(done: int, total: int) -> None:
        raise Cancelled  # what the window's reporter does once Cancel is pressed

    started = time.monotonic()
    with pytest.raises(Cancelled):
        ensure(asset, tmp_path / "data", progress)

    assert time.monotonic() - started < 5
    assert not (tmp_path / "data" / asset.path).exists()


# --- The pinned size, and free space ------------------------------------------------------


def test_a_download_bigger_than_its_pinned_size_is_refused_before_it_is_read(
    tmp_path: Path,
) -> None:
    """A server, a redirect or a captive portal that serves something bigger than the pin is
    stopped by its Content-Length, before a byte of it is written (file:// URLs give one too)."""
    source = tmp_path / "big.bin"
    source.write_bytes(b"y" * 20_000)
    pinned = hashlib.sha256(b"x" * 1000).hexdigest()
    asset = Asset("test model", source.as_uri(), pinned, 1000, "models/test.bin")
    root = tmp_path / "data"
    seen: list[tuple[int, int]] = []

    with pytest.raises(DownloadError, match="is 20,000 bytes, not the expected 1,000 bytes"):
        ensure(asset, root, lambda done, total: seen.append((done, total)))

    assert seen == []  # nothing was written, so the progress never moved (or passed 100%)
    assert list((root / "models").iterdir()) == []


class _Endless:
    """A server that sends no Content-Length and never stops."""

    headers = http.client.HTTPMessage()

    def __init__(self) -> None:
        self.sent = 0

    def __enter__(self) -> "_Endless":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def read1(self, size: int = -1) -> bytes:
        if self.sent > 100_000_000:
            raise AssertionError("the download was never stopped")
        size = 64 * 1024 if size < 0 else size
        self.sent += size
        return b"z" * size


def test_a_download_that_never_ends_is_stopped_at_its_pinned_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = _Endless()
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: server)
    size = 200_000  # a few blocks
    asset = Asset("test model", "https://example.invalid/m.bin", "0" * 64, size, "models/m.bin")
    root = tmp_path / "data"
    seen: list[tuple[int, int]] = []

    with pytest.raises(DownloadError, match="bigger than the expected 200,000 bytes"):
        ensure(asset, root, lambda done, total: seen.append((done, total)))

    assert server.sent <= size + 1  # it took at most one byte past the pin, and stopped
    assert seen  # some of it was written: never more than the pin...
    assert all(done <= total == size for done, total in seen)  # ...so never past 100%
    assert list((root / "models").iterdir()) == []  # and the temporary file is gone


def _free_space(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    """Every disk reports ``free`` bytes free."""

    def usage(path: object) -> types.SimpleNamespace:
        return types.SimpleNamespace(total=10**12, used=10**12 - free, free=free)

    monkeypatch.setattr("shutil.disk_usage", usage)


def _no_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> object:
        raise AssertionError("a download was started")

    monkeypatch.setattr("urllib.request.urlopen", refuse)


def test_too_little_free_space_stops_before_anything_is_downloaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check counts what the downloads take once installed (an archive's extracted build,
    not its download size), so a disk with room for the downloads alone is still too small."""
    root = tmp_path / "data"
    engine = _build(tmp_path, "v1", installed_size=3_000_000)
    model_source = tmp_path / "model.bin"
    model_source.write_bytes(b"w" * 1_000_000)
    model = _file_asset(model_source)
    _free_space(monkeypatch, 20_000_000)  # far more than the two downloads
    _no_downloads(monkeypatch)

    with pytest.raises(DiskFull) as raised:
        prepare([engine, model], root, check=Check())

    assert str(raised.value) == (
        f"Tomecast needs about 21 MB free in {root} for these downloads, and that disk has "
        "20 MB free."
    )
    assert sorted(path.name for path in root.iterdir()) == [".install.lock", "installed.json"]


def test_the_free_space_needed_covers_the_biggest_archive_beside_its_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An archive is downloaded into the same temporary folder it's extracted in, so for a
    moment both are there."""
    root = tmp_path / "data"
    engine = _build(tmp_path, "v1", installed_size=3_000_000)
    installed_alone = engine.installed_size + downloads._SPACE_MARGIN

    _free_space(monkeypatch, installed_alone + engine.size - 1)
    with pytest.raises(DiskFull):
        prepare([engine], root, check=Check())

    _free_space(monkeypatch, installed_alone + engine.size)
    prepare([engine], root, check=Check())
    assert _version(root, engine) == "v1"


def test_an_update_with_too_little_free_space_keeps_the_old_build_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2", installed_size=50_000_000)
    prepare([old], root, check=Check())
    _free_space(monkeypatch, 40_000_000)
    _no_downloads(monkeypatch)

    prepared = prepare([new], root, check=Check())

    assert prepared.notes == (UPDATE_NO_SPACE_NOTE,)
    assert prepared.held_back == (new,)
    assert _version(root, new) == "v1"


def test_with_too_little_free_space_for_everything_an_update_waits_and_the_rest_comes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2", installed_size=50_000_000)
    prepare([old], root, check=Check())
    model_source = tmp_path / "model.bin"
    model_source.write_bytes(b"w" * 1000)
    model = _file_asset(model_source)
    _free_space(monkeypatch, 40_000_000)  # room for the model, not for the update

    prepared = prepare([new, model], root, check=Check())

    assert prepared.notes == (UPDATE_NO_SPACE_NOTE,)
    assert prepared.held_back == (new,)
    assert _version(root, new) == "v1"
    assert is_installed(model, root)


def test_the_free_space_check_counts_each_disk_on_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A models folder linked to another disk (from a home folder that's nearly full) is
    checked on that disk, and a disk Tomecast can't ask about isn't checked."""
    root = tmp_path / "data"
    engine = _build(tmp_path, "v1", installed_size=3_000_000)
    model_source = tmp_path / "model.bin"
    model_source.write_bytes(b"w" * 1000)
    model = dataclasses.replace(_file_asset(model_source), installed_size=10_000_000)
    (root / "models").mkdir(parents=True)
    real_stat = Path.stat
    models_free: int | None = 5_000_000

    def stat(self: Path, **kwargs: Any) -> os.stat_result:
        result = real_stat(self, **kwargs)
        if self == root / "models":  # as if it were another disk
            return os.stat_result((*result[:2], result.st_dev + 1, *result[3:]))
        return result

    def usage(path: object) -> types.SimpleNamespace:
        free = models_free if Path(str(path)) == root / "models" else 25_000_000
        if free is None:
            raise OSError(errno.EACCES, "Permission denied")
        return types.SimpleNamespace(total=10**12, used=10**12 - free, free=free)

    monkeypatch.setattr(Path, "stat", stat)
    monkeypatch.setattr("shutil.disk_usage", usage)

    with pytest.raises(DiskFull, match=f"free in {re.escape(str(root / 'models'))} for these"):
        prepare([engine, model], root, check=Check())

    models_free = None  # can't be asked: not checked. Together they wouldn't fit in 25 MB.
    prepare([engine, model], root, check=Check())

    assert _version(root, engine) == "v1" and is_installed(model, root)


class _FullDisk(io.BytesIO):
    def write(self, data: object) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")


@pytest.mark.parametrize("where", ["download", "extraction"])
def test_a_disk_that_fills_up_while_installing_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Not "couldn't download": the network is fine, the disk is full."""
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    if where == "download":
        real_open = Path.open

        def open_(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> IO[Any]:
            if self.name == "download" and "w" in mode:
                return _FullDisk()
            return real_open(self, mode, *args, **kwargs)

        monkeypatch.setattr(Path, "open", open_)
    else:

        def extract(self: tarfile.TarFile, *args: object, **kwargs: object) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(tarfile.TarFile, "extractall", extract)

    with pytest.raises(DiskFull) as raised:
        ensure(asset, root)

    assert str(raised.value) == (
        f"the disk holding {root} is full, so test engine couldn't be saved. Free up some "
        "space, then try again."
    )
    assert build_sha256(build_folder(asset, root)) is None
    assert not any((root / "engines").glob(".download-*"))


def test_an_update_that_fills_the_disk_keeps_the_old_build_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    old, new = _build(tmp_path, "v1"), _build(tmp_path, "v2")
    prepare([old], root, check=Check())

    def extract(self: tarfile.TarFile, *args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(tarfile.TarFile, "extractall", extract)

    prepared = prepare([new], root, check=Check())

    assert prepared.notes == (UPDATE_NO_SPACE_NOTE,)
    assert _version(root, new) == "v1"


# --- The command that adds an add-on's extra (#122) ------------------------------------------
# It was `uv tool install 'tomecast[layout]'`: no Python and no version floor. Fedora's own uv
# would rebuild Tomecast on the distro's Python, and where the extra can't be installed (ONNX
# Runtime has no build for 3.15 yet) uv quietly picked an older Tomecast without it.

ROOT = Path(__file__).resolve().parent.parent


def _extra_command(
    monkeypatch: pytest.MonkeyPatch, *, version: str, python: tuple[int, int], extra: str = "layout"
) -> str:
    monkeypatch.setattr(downloads, "__version__", version)
    running = types.SimpleNamespace(major=python[0], minor=python[1])
    monkeypatch.setattr(downloads, "sys", types.SimpleNamespace(version_info=running))
    return AddOn("x", "--x", (), "MIT", extra, ("x",)).install_extra


@pytest.mark.parametrize(
    ("version", "python", "command"),
    [
        ("0.3.0", (3, 14), "--python 3.14 'tomecast[layout]>=0.3'"),
        # The Python it runs on, so uv keeps its environment and only adds the extra.
        ("0.3.2", (3, 12), "--python 3.12 'tomecast[layout]>=0.3'"),
        ("0.3.0", (3, 13), "--python 3.13 'tomecast[layout]>=0.3'"),
        # Newer than ONNX Runtime has builds for: the installer's Python.
        ("0.4.1", (3, 15), "--python 3.14 'tomecast[layout]>=0.4'"),
        ("1.10.0", (3, 16), "--python 3.14 'tomecast[layout]>=1.10'"),
        ("0.3.1.dev4+g1234abc", (3, 14), "--python 3.14 'tomecast[layout]>=0.3'"),
        # A version it can't read: never below the first release with extras.
        ("unknown", (3, 14), "--python 3.14 'tomecast[layout]>=0.3'"),
    ],
)
def test_the_command_that_adds_an_extra_keeps_uvs_python_and_a_version_floor(
    monkeypatch: pytest.MonkeyPatch, version: str, python: tuple[int, int], command: str
) -> None:
    assert _extra_command(monkeypatch, version=version, python=python) == (
        f"uv tool install --managed-python {command}"
    )


def test_an_add_on_without_an_extra_has_no_command(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _extra_command(monkeypatch, version="0.3.0", python=(3, 14), extra="") == ""


def test_the_newest_python_in_the_command_is_the_installers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installer = (ROOT / "install.sh").read_text(encoding="utf-8")
    match = re.search(r'^PYTHON_VERSION="([0-9.]+)"$', installer, re.MULTILINE)
    assert match is not None

    command = _extra_command(monkeypatch, version="0.3.0", python=(3, 99))

    assert f" --python {match.group(1)} " in command


def test_the_floor_is_never_below_the_installers_floor_for_extras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The printed command and the installer agree on the first release with extras."""
    installer = (ROOT / "install.sh").read_text(encoding="utf-8")
    match = re.search(r'^EXTRAS_MIN_VERSION="([0-9.]+)"$', installer, re.MULTILINE)
    assert match is not None

    command = _extra_command(monkeypatch, version="0.3.0", python=(3, 14))

    assert command.endswith(f">={match.group(1)}'")


def test_the_readme_gives_the_same_command(monkeypatch: pytest.MonkeyPatch) -> None:
    """The README's command is what Tomecast 0.3 prints on the installer's Python."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    command = _extra_command(monkeypatch, version="0.3.0", python=(3, 14))

    assert f"```sh\n{command}\n```" in readme
    assert "uv tool install 'tomecast[" not in readme


# --- A build that loses the graphics card on every book (#86) ----------------------------------


def _state(root: Path) -> dict[str, Any]:
    state: dict[str, Any] = json.loads((root / "installed.json").read_text())
    return state


def test_a_build_that_loses_the_card_on_three_books_is_rolled_back(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new, prepared = _switched(tmp_path, root)
    assert LOST_CARD_BOOKS == 3

    assert not lost_card(root, prepared.builds)  # the first book: a driver reset, maybe
    assert not lost_card(root, prepared.builds)  # the second
    assert _version(root, new) == "v2"  # two don't roll back...
    assert failure(new, root) is None  # ...or blame the build
    assert _state(root)["slots"]["engine"]["lost_card"] == 2

    assert lost_card(root, prepared.builds)  # the third: it's the build

    assert _version(root, new) == "v1"  # the next book uses the build that worked
    assert failure(new, root) == LOST_CARD_REASON
    assert "lost_card" not in _state(root)["slots"]["engine"]  # the count went with it
    check = Check()
    again = prepare([new], root, check=check)
    assert check.calls == []  # the bad build isn't picked again (for 3 days)
    assert again.builds == {"engine": build_folder(old, root)}
    assert build_sha256(build_folder(new, root)) == new.sha256  # kept, for a retry later


def test_a_proven_build_never_rolls_back_for_a_lost_card(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    mark_proven(root, prepared.builds)  # it finished a book on the card

    for _ in range(LOST_CARD_BOOKS + 2):
        assert not lost_card(root, prepared.builds)

    assert _version(root, new) == "v2"
    assert failure(new, root) is None
    assert "lost_card" not in _state(root)["slots"]["engine"]  # not even counted


def test_a_book_finished_on_the_card_ends_the_count(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    lost_card(root, prepared.builds)
    lost_card(root, prepared.builds)

    mark_proven(root, prepared.builds)

    assert "lost_card" not in _state(root)["slots"]["engine"]
    assert not lost_card(root, prepared.builds)  # a third lost card, after a good book
    assert _version(root, new) == "v2"


def test_a_lost_card_is_counted_only_against_the_build_the_run_used(tmp_path: Path) -> None:
    root = tmp_path / "data"
    old, new, _ = _switched(tmp_path, root)

    for _ in range(LOST_CARD_BOOKS):
        assert not lost_card(root, {"engine": build_folder(old, root)})

    assert _version(root, new) == "v2"
    assert "lost_card" not in _state(root)["slots"]["engine"]


def test_a_first_install_has_nothing_to_go_back_to_after_lost_cards(tmp_path: Path) -> None:
    root = tmp_path / "data"
    asset = _build(tmp_path, "v1")
    prepared = prepare([asset], root, check=Check())

    for _ in range(LOST_CARD_BOOKS):
        assert not lost_card(root, prepared.builds)

    assert _version(root, asset) == "v1"


def test_a_newer_tomecasts_build_is_left_alone_when_it_loses_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    monkeypatch.setattr(downloads, "__version__", "0.4.0")
    _, new, prepared = _switched(tmp_path, root)  # 0.4.0 chose v2; it hasn't finished a book
    monkeypatch.setattr(downloads, "__version__", "0.3.0")

    for _ in range(LOST_CARD_BOOKS):
        assert not lost_card(root, prepared.builds)

    assert _version(root, new) == "v2"
    assert failure(new, root) is None
    assert "lost_card" not in _state(root)["slots"]["engine"]  # nothing counted, either


def test_a_newer_tomecast_counts_lost_cards_on_a_build_an_older_one_chose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    monkeypatch.setattr(downloads, "__version__", "0.2.0")
    _, new, prepared = _switched(tmp_path, root)
    monkeypatch.setattr(downloads, "__version__", "0.3.0")

    rolled = [lost_card(root, prepared.builds) for _ in range(LOST_CARD_BOOKS)]

    assert rolled == [False, False, True]  # as roll_back() does
    assert _version(root, new) == "v1"


def _saved_by_tomecast_0_2(root: Path) -> None:
    """installed.json rewritten as Tomecast 0.2.x's save writes it: only the keys it knows."""
    state = _state(root)
    known = ("current", "previous", "chosen_by", "proven", "failed")
    state["slots"] = {
        name: {key: value for key, value in slot.items() if key in known}
        for name, slot in state["slots"].items()
    }
    (root / "installed.json").write_text(json.dumps(state, indent=2) + "\n")


def test_an_older_tomecasts_save_only_starts_the_count_again(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    lost_card(root, prepared.builds)
    lost_card(root, prepared.builds)

    _saved_by_tomecast_0_2(root)  # an older Tomecast ran meanwhile, and saved

    assert not lost_card(root, prepared.builds)  # counted from 1 again: no harm
    assert not lost_card(root, prepared.builds)
    assert _version(root, new) == "v2"
    assert _state(root)["slots"]["engine"]["proven"] is False  # nothing else changed
    assert lost_card(root, prepared.builds)
    assert _version(root, new) == "v1"


@pytest.mark.parametrize("value", [True, "2", -1, 1.5, None, [2]])
def test_a_count_that_isnt_one_is_read_as_none(tmp_path: Path, value: object) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    state = _state(root)
    state["slots"]["engine"]["lost_card"] = value
    (root / "installed.json").write_text(json.dumps(state))

    assert not lost_card(root, prepared.builds)

    assert _state(root)["slots"]["engine"]["lost_card"] == 1
    assert _version(root, new) == "v2"


def test_the_count_starts_again_with_each_new_build(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, _, prepared = _switched(tmp_path, root)
    lost_card(root, prepared.builds)
    lost_card(root, prepared.builds)  # v2 has lost the card twice
    v3 = _build(tmp_path, "v3")

    again = prepare([v3], root, check=Check())  # the next update arrives and passes

    assert again.switched == (v3,)
    assert "lost_card" not in _state(root)["slots"]["engine"]
    assert not lost_card(root, again.builds)  # v3's first, not v2's third
    assert _version(root, v3) == "v3"


def test_the_count_survives_the_next_runs_prepare(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    lost_card(root, prepared.builds)
    lost_card(root, prepared.builds)

    again = prepare([new], root, check=Check())  # each book prepares first

    assert _state(root)["slots"]["engine"]["lost_card"] == 2
    assert lost_card(root, again.builds)


def test_counting_a_lost_card_never_waits_for_good(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, new, prepared = _switched(tmp_path, root)
    lost_card(root, prepared.builds)
    lost_card(root, prepared.builds)
    with _another_tomecast_installing(root):
        started = time.monotonic()
        assert not lost_card(root, prepared.builds, wait=0.5)
        assert time.monotonic() - started < 3
        assert not lost_card(root, {})  # nothing to count: the lock isn't even asked for
    assert _state(root)["slots"]["engine"]["lost_card"] == 2  # not counted this time
    assert lost_card(root, prepared.builds)
    assert _version(root, new) == "v1"


def test_a_stopped_run_counts_no_lost_card(tmp_path: Path) -> None:
    root = tmp_path / "data"
    _, _, prepared = _switched(tmp_path, root)
    with _another_tomecast_installing(root), pytest.raises(Cancelled):
        lost_card(root, prepared.builds, lambda: True)
    assert "lost_card" not in _state(root)["slots"]["engine"]
