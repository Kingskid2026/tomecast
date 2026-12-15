"""The listen-back check with the real speech recogniser, on the CPU.

Opt-in: run with ``uv run pytest -m integration``. It uses the audio.cpp build, Kokoro and the
recogniser's model from Tomecast's data folder (``$XDG_DATA_HOME/tomecast``), and is skipped
when any of them isn't installed. No network and no graphics card. Kokoro voices a sentence,
the recogniser hears it back, and the check passes it whole and flags it with words missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tomecast import spoken_check
from tomecast.downloads import data_dir, is_installed, local_path
from tomecast.engines import audiocpp, recogniser
from tomecast.engines.audiocpp import KokoroServer
from tomecast.engines.recogniser import RecogniserServer
from tomecast.manifest import AUDIOCPP_CPU
from tomecast.textprep import TextPrep

pytestmark = pytest.mark.integration

SENTENCE = "Alice was beginning to get very tired of sitting by her sister on the bank."
LONGER = (
    "Alice was beginning to get very tired of sitting by her sister on the bank, "
    "and of having nothing to do."
)


@pytest.fixture(scope="module")
def root() -> Path:
    root = data_dir()
    needed = (*audiocpp.required_assets(use_gpu=False), *recogniser.required_assets())
    missing = [asset.name for asset in needed if not is_installed(asset, root)]
    if missing:
        pytest.skip(f"not installed in {root}: {', '.join(missing)}")
    return root


def test_the_recogniser_hears_kokoro_and_the_check_sees_missing_words(
    root: Path, tmp_path: Path
) -> None:
    wav = tmp_path / "alice.wav"
    with KokoroServer(root, voice="af_heart", threads=2, backend="cpu") as kokoro:
        kokoro.synthesize(SENTENCE, wav)
    prep = TextPrep.for_language("en").body

    with RecogniserServer(root) as server:
        heard = server.transcribe(wav)
        again = server.transcribe(wav)  # the server stays up between chunks

    assert heard == again
    passed, comparison = spoken_check.check(SENTENCE, heard, prepare_heard=prep)
    assert passed, comparison.describe()
    # The same audio for a longer text: "and of having nothing to do" was never said.
    passed, comparison = spoken_check.check(LONGER, heard, prepare_heard=prep)
    assert not passed
    assert "nothing to do" in comparison.describe()


def test_a_voices_self_check_can_run_the_recogniser(root: Path, tmp_path: Path) -> None:
    """What a voice's self-check of a new engine build runs: the build can still hear."""
    wav = tmp_path / "check.wav"
    with KokoroServer(root, voice="af_heart", threads=2, backend="cpu") as kokoro:
        kokoro.synthesize(SENTENCE, wav)
    build = local_path(AUDIOCPP_CPU, root)

    assert recogniser.hears(root, build, wav, SENTENCE) is None
    assert recogniser.hears(root, build, wav, LONGER) is None  # words missing: the voice's
    failed = recogniser.hears(root, build, wav, "Quantum fields describe nature at small scales.")
    assert isinstance(failed, str) and "didn't hear" in failed
