"""The pins in tomecast.manifest are well-formed, and the opt-in ones stay out of a normal run."""

from __future__ import annotations

import re

from tomecast import manifest
from tomecast.manifest import ASSETS, LLAMACPP_ASSETS, LLAMACPP_BUILD

_GITHUB_RELEASES = "https://github.com/Kingskid2026/tomecast/releases/download/"


def test_every_pin_is_well_formed() -> None:
    every = ASSETS + LLAMACPP_ASSETS
    for asset in every:
        assert re.fullmatch(r"[0-9a-f]{64}", asset.sha256), asset.name
        assert asset.size > 0, asset.name
        assert asset.url.startswith("https://"), asset.name
    assert len({asset.slot for asset in every}) == len(every)
    assert len({asset.path for asset in every}) == len(every)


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
