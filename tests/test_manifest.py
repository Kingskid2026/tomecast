"""The pins in tomecast.manifest are well-formed, and the opt-in ones stay out of a normal run."""

from __future__ import annotations

import re

from tomecast import manifest
from tomecast.downloads import Asset
from tomecast.manifest import (
    AI_CLEANUP_ASSETS,
    ASSETS,
    LLAMACPP_ASSETS,
    LLAMACPP_BUILD,
    OCR_ASSETS,
    RECOGNISER,
)

_GITHUB_RELEASES = "https://github.com/Kingskid2026/tomecast/releases/download/"

# Pinned, but listed in none of ASSETS, LLAMACPP_ASSETS and AI_CLEANUP_ASSETS on purpose: the
# AI layout pass's model and the OCR add-on's (OCR_ASSETS, which holds both), which `tomecast
# doctor` doesn't know about yet (see their comments in manifest.py).
_PINNED_ELSEWHERE = OCR_ASSETS


def _every_pin() -> list[Asset]:
    """Every Asset the manifest module defines, whatever list it is in."""
    return [value for value in vars(manifest).values() if isinstance(value, Asset)]


def test_every_pin_is_well_formed() -> None:
    every = _every_pin()
    assert len(every) >= len(ASSETS) + len(LLAMACPP_ASSETS)
    for asset in every:
        assert re.fullmatch(r"[0-9a-f]{64}", asset.sha256), asset.name
        assert asset.size > 0, asset.name
        assert asset.url.startswith("https://"), asset.name
    assert len({asset.slot for asset in every}) == len(every)
    assert len({asset.path for asset in every}) == len(every)


def test_every_pin_is_listed_somewhere() -> None:
    # A pin dropped from ASSETS (say, by a merge that keeps the wrong side) disappears from
    # `tomecast doctor` without any other test noticing.
    listed = set(ASSETS) | set(LLAMACPP_ASSETS) | set(AI_CLEANUP_ASSETS) | set(_PINNED_ELSEWHERE)
    missing = [asset.name for asset in _every_pin() if asset not in listed]
    assert not missing
    # The listen-back check's recogniser is one `tomecast doctor` lists.
    assert RECOGNISER in ASSETS


def test_llamacpp_builds_are_opt_in_and_not_downloaded_by_default() -> None:
    assert not set(LLAMACPP_ASSETS) & set(ASSETS)
    for asset in LLAMACPP_ASSETS:
        assert asset.opt_in
        assert asset.archive == "tar.gz"
        # Tomecast's own build, never upstream's (which needs glibc 2.34 and GCC 12's libstdc++).
        assert asset.url.startswith(f"{_GITHUB_RELEASES}{LLAMACPP_BUILD}/{LLAMACPP_BUILD}-")
        assert asset.url.endswith(".tar.gz")


def test_llamacpp_build_tag_matches_the_version() -> None:
    assert re.fullmatch(r"llamacpp-v\d+\.\d+\.\d+-tc\d+", LLAMACPP_BUILD)
    assert LLAMACPP_BUILD.startswith(f"llamacpp-v{manifest.LLAMACPP_VERSION}-")


def test_every_pin_says_how_much_space_it_takes_once_installed() -> None:
    """The free-space check before downloading adds these up. An archive's is its extracted
    build, measured once from the pinned archive, and always bigger than the download; a
    file takes its download size."""
    for asset in _every_pin():
        assert asset.installed_size >= asset.size, asset.name
        if asset.archive:
            assert asset.installed_size > asset.size, f"{asset.name}: pin installed_size"
        else:
            assert asset.installed_size == asset.size, asset.name


def test_the_engine_settings_tomecast_sets_are_ones_its_patches_compile_in() -> None:
    """Each opt-in setting the pinned audio.cpp build is said to read (the manifest's flags)
    is one a patch in .github/patches/audiocpp/ lists under ``Binary-contains:``, which the
    build checks is in the server it makes. A setting no patch has would do nothing."""
    from pathlib import Path

    from tomecast.engines import audiocpp, ming

    patches = Path(__file__).parents[1] / ".github" / "patches" / "audiocpp"
    compiled_in = {
        name
        for patch in patches.glob("*.patch")
        for line in patch.read_text(encoding="utf-8").splitlines()
        if line.startswith("Binary-contains: ")
        for name in line.split()[1:]
    }
    assert manifest.AUDIOCPP_STRIPS_LANGUAGE_TAGS and manifest.AUDIOCPP_MING_FLOW_STEPS
    assert set(audiocpp._STRIP_LANGUAGE_TAGS) <= compiled_in
    assert set(ming.FLOW_SETTINGS) <= compiled_in
