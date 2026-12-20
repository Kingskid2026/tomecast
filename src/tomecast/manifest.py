"""Every engine and model Tomecast downloads, pinned by URL, size and SHA-256.

This is the one place to change a pin. It holds data only, so a pull request that moves to a
new engine build or model changes this file and nothing else (plus a note in the changelog
and THIRD_PARTY.md if something new is added). Users only ever get what is pinned here:
never "latest".

To move to a new audio.cpp build (see docs/architecture.md, "Engines and models"): publish it
with .github/workflows/engine-build.yml, then change ``AUDIOCPP_VERSION``/``AUDIOCPP_BUILD``
and the two SHA-256s and sizes below from the release's ``SHA256SUMS``, and measure the two
installed sizes again. Users' computers keep their current build until the new one passes a
self-check (:func:`tomecast.downloads.prepare`).

An archive also pins ``installed_size``, the space its extracted build takes, for the
free-space check before downloading. Measure it once from the pinned archive: install it into
an empty data folder with :func:`tomecast.downloads.ensure` and add up the build folder's
files and folders, each rounded up to a 4 KiB block. A file takes its download size, so it
needs no ``installed_size``.

Which of these a run needs is decided elsewhere (``required_assets`` in
:mod:`tomecast.engines.audiocpp`). A voice that is downloaded only when the user chooses it
(the premium Ming-3.0-tts voice, about 1.74 GB) is pinned here too, with ``opt_in=True``, and
so is the speech recogniser the listen-back check needs for that voice (:data:`RECOGNISER`);
which files a Ming run needs is decided in :mod:`tomecast.engines.ming`.

The llama.cpp builds for the optional AI add-ons (the LFM3 cleanup pass and OCR) are pinned
here as well, with ``opt_in=True`` and outside :data:`ASSETS`, so a normal run and
``tomecast doctor`` never fetch them, and so is the cleanup pass's model
(:data:`LFM3_QAD_Q4_0`, with its licence notice, :data:`LFM3_LICENCE`). They're published by
.github/workflows/llamacpp-build.yml; move to a new one the same way as audio.cpp, from the
release's ``SHA256SUMS``.
"""

from __future__ import annotations

from dataclasses import dataclass

from tomecast.downloads import AddOn, Asset

AUDIOCPP_VERSION = "0.9.8"
# Tomecast's own build of that release, published as a release of the Tomecast repo by
# .github/workflows/engine-build.yml. A new build of the same source gets a new -tcN tag.
AUDIOCPP_BUILD = f"audiocpp-v{AUDIOCPP_VERSION}-tc2"
# Whether that build reads Tomecast's Ming flow-step settings (AUDIOCPP_MING_FLOW_STEPS and
# AUDIOCPP_MING_FLOW_SCHEDULE, our own patch to Ming's flow head; upstream always takes 10
# steps). The 0.9.8 -tc1 and -tc2 builds carry the patch. On Vulkan with the listen-back check
# (2026-12-15), 5 uniform steps were 1.7x as fast as 10 on both graphics cards here, and lost
# the same words. Set it to False for a build without the patch: Ming is told to take fewer
# steps only when it's True, and the setting is part of the work folder's key and of Ming's
# measured speed (see tomecast.engines.ming).
AUDIOCPP_MING_FLOW_STEPS = True
# Whether that build takes eSpeak's language tags out of Kokoro's phonemes when told to
# (AUDIOCPP_ESPEAK_STRIP_LANGUAGE_TAGS, our own patch; audio.cpp 0.9.8 left tags like "(^k^o)"
# in, and Kokoro spoke their letters). The 0.9.8 -tc2 build carries the patch. While it's True,
# Kokoro's server is told to, and the voice check doesn't warn about Korean, Indic and Georgian
# words, which eSpeak then reads as words (tomecast.language.garbles).
AUDIOCPP_STRIPS_LANGUAGE_TAGS = True
_ENGINE_DOWNLOADS = "https://github.com/Kingskid2026/tomecast/releases/download"


def _engine_build(
    variant: str, label: str, *, sha256: str, size: int, installed_size: int
) -> Asset:
    """One of the engine tarballs (``cpu``, ``vulkan``) published with :data:`AUDIOCPP_BUILD`."""
    return Asset(
        id=f"audiocpp-{variant}",
        name=f"audio.cpp {AUDIOCPP_VERSION} voice engine ({label})",
        url=f"{_ENGINE_DOWNLOADS}/{AUDIOCPP_BUILD}/{AUDIOCPP_BUILD}-linux-x86_64-{variant}.tar.gz",
        sha256=sha256,
        size=size,
        installed_size=installed_size,
        path=f"engines/audiocpp-{variant}",
        archive="tar.gz",
        # Tomecast 0.1.x put upstream's build of 0.9.4 here.
        replaces=(f"engines/audiocpp-0.9.4-{variant}",),
    )


AUDIOCPP_CPU = _engine_build(
    "cpu",
    "CPU",
    sha256="96d669b05d5a186a945d2b1d1616c67fa05f8b33fd095afd86b2ad9d09422f00",
    size=32_808_622,
    installed_size=80_891_904,  # measured 2026-12-19
)

# The same audio.cpp, built with Vulkan. It also contains the CPU backend, so a machine that
# uses the graphics card downloads only this one. It loads the system's own Vulkan loader
# (libvulkan.so.1) and graphics driver (NVIDIA's own, or Mesa for AMD and Intel), so it only
# starts where a Vulkan loader is installed; Tomecast never manages drivers.
AUDIOCPP_VULKAN = _engine_build(
    "vulkan",
    "graphics card",
    sha256="29f052e2ee901bc7a4051c63f100b9e6018a3abd9959585808cde2e8e5f2ddbb",
    size=50_002_332,
    installed_size=138_866_688,  # measured 2026-12-19
)

ESPEAK_NG = Asset(
    id="espeak-ng",
    name="eSpeak NG 1.52 pronunciation rules",
    url=(
        "https://files.pythonhosted.org/packages/de/1e/"
        "25ec5ab07528c0fbb215a61800a38eca05c8a99445515a02d7fa5debcb32/"
        "espeakng_loader-0.2.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
    ),
    sha256="08721baf27d13d461f6be6eed9a65277e70d68234ff484fd8b9897b222cdcb6d",
    size=10_078_484,
    installed_size=21_737_472,  # measured 2026-12-15
    path="engines/espeak-ng",
    archive="zip",
    replaces=("engines/espeak-ng-1.52",),  # where Tomecast 0.1.x put this same wheel
)

KOKORO_Q8 = Asset(
    id="kokoro-82m-q8_0",
    name="Kokoro voice model (82M, 8-bit)",
    url=(
        "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/"
        "fd2fe4c3195bc410f8b817bf7c7519fd822686fb/Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf"
    ),
    sha256="9a4ca6176460cdc8c7845b804c0bbe85a4791ee3ffff568a3fdadbb708c63f47",
    size=189_550_976,
    path="models/kokoro-82m-q8_0.gguf",
)

# The optional AI pass for PDF page layout (issue #12): Docling Heron, the official ONNX
# export of docling-project/docling-layout-heron (Apache 2.0), FP32. There is no official
# INT8 file, and FP32 runs at about 0.7 s a page on 4 threads (docs/architecture.md). It is
# downloaded only when the user turns the AI pass on (`--ai-layout`, or "Read complex layouts
# with AI" in the window), and only needed with the "layout" extra (onnxruntime). It's an
# add-on (LAYOUT_ADDON below), so it isn't in ASSETS.
HERON_LAYOUT = Asset(
    id="docling-layout-heron",
    name="Docling Heron page layout model (43M, FP32 ONNX)",
    url=(
        "https://huggingface.co/docling-project/docling-layout-heron-onnx/resolve/"
        "40bde044036bb181c130ddf6c51792187268748f/model.onnx"
    ),
    sha256="59c81a3a2923042d85034ffc487f8f47e4854117e879aef89b2b9f728fb4922a",
    size=171_220_471,
    path="models/docling-layout-heron.onnx",
    opt_in=True,
)

# The speech recogniser for the listen-back check (tomecast.spoken_check, docs/spoken-check.md):
# Moonshine Streaming Tiny, run by the same audio.cpp build on its CPU backend. Downloaded only
# with a voice that needs the check (opt-in), never with Kokoro.
RECOGNISER = Asset(
    id="moonshine-streaming-tiny-q8_0",
    name="Moonshine speech recogniser (tiny, 8-bit), for the listen-back check",
    url=(
        "https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/"
        "d10b30545a7488e023baf7e34833c26a431734d7/Moonshine-Streaming-GGUF/"
        "moonshine-streaming-tiny-q8_0.gguf"
    ),
    sha256="0f795f14924dbfe40d2ee0e220382c9b23cd9e89064c6ffb97e236d81f1d7020",
    size=60_409_088,
    path="models/moonshine-streaming-tiny-q8_0.gguf",
    opt_in=True,
)

# The premium voice (issue #11): audio.cpp's own Q8_0 file of Ming-3.0-tts 0.5B (MIT, from
# inclusionAI), downloaded only after the user chooses it. It runs on the engine builds
# above, needs no eSpeak, and is offered only with a graphics card (too slow on a CPU).
MING_Q8 = Asset(
    id="ming-3.0-tts-0.5b-q8_0",
    name="Ming-3.0-tts premium voice model (0.5B, 8-bit)",
    url=(
        "https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF/resolve/"
        "2eb8d37c7f10672e69c8aa33091baa04c461b66c/ming-3.0-tts-0.5b-q8_0.gguf"
    ),
    sha256="fcf2aa25e8e9cf2065a936e506581735c64d6255fb7869f09fbb61a2dde09aa1",
    size=1_742_280_896,
    path="models/ming-3.0-tts-0.5b-q8_0.gguf",
    opt_in=True,
)

# OCR for scanned PDFs (issue #14): MiniCPM-OCR 1.0 (OpenBMB, Apache 2.0), from OpenBMB's own
# GGUF files: the language part at 8 bits and the vision part (mmproj) at 16. llama.cpp's
# llama-server runs them (Tomecast's own build of llama.cpp 1.1.1, #90; needs b11901 or
# newer). Heron (above) finds the text blocks first. Downloaded only when the user turns OCR
# on. Not in ASSETS yet, like Heron.
_MINICPM_OCR = (
    "https://huggingface.co/openbmb/MiniCPM-OCR-1.0-gguf/resolve/"
    "0133ad8db635210441a55dcf421e25bfb9915142"
)
MINICPM_OCR = Asset(
    id="minicpm-ocr-1.0-q8_0",
    name="MiniCPM-OCR 1.0 text reader (8-bit)",
    url=f"{_MINICPM_OCR}/MiniCPM-OCR-1_0-Q8_0.gguf",
    sha256="791486a476bdacb48acb3f31aa3a18dbb5be87e723a4074bcd13a37d61c852e2",
    size=811_598_432,
    path="models/MiniCPM-OCR-1_0-Q8_0.gguf",
    opt_in=True,
)
MINICPM_OCR_VISION = Asset(
    id="minicpm-ocr-1.0-mmproj",
    name="MiniCPM-OCR 1.0 vision part (16-bit)",
    url=f"{_MINICPM_OCR}/mmproj-model-f16-4x.gguf",
    sha256="ceed82261b3b1380c3165f8b37c10117a50093be1362cbfeeb692fa036444682",
    size=901_017_536,
    path="models/MiniCPM-OCR-1_0-mmproj-f16.gguf",
    opt_in=True,
)
# What OCR needs besides llama.cpp: about 1.9 GB.
OCR_ASSETS: tuple[Asset, ...] = (HERON_LAYOUT, MINICPM_OCR, MINICPM_OCR_VISION)

# Everything pinned, in the order `tomecast doctor` lists it.
ASSETS: tuple[Asset, ...] = (
    AUDIOCPP_CPU,
    AUDIOCPP_VULKAN,
    ESPEAK_NG,
    KOKORO_Q8,
    MING_Q8,
    RECOGNISER,
)

# The optional AI add-ons (0.3.0), listed by `tomecast doctor` (ADDONS, below), in that order.
# Each is off by default and downloads its files only after the user turns it on and agrees;
# none of their files is in ASSETS.
LAYOUT_ADDON = AddOn(
    name="AI page layout for PDFs (Docling Heron)",
    switch="--ai-layout",
    assets=(HERON_LAYOUT,),
    licence="Apache 2.0",
    extra="layout",
    modules=("numpy", "onnxruntime"),
)
# Its models; it also downloads llama.cpp's build for the CPU or the graphics card (16 or
# 29 MB), whichever it reads on.
OCR_ADDON = AddOn(
    name="OCR for scanned PDFs (MiniCPM-OCR 1.0)",
    switch="--ocr",
    assets=OCR_ASSETS,
    licence="Apache 2.0",
    extra="layout",  # Heron finds the blocks to read
    modules=("numpy", "onnxruntime"),
)

LLAMACPP_VERSION = "1.1.1"
# Tomecast's own build of that release (upstream build b12977), published as a release of the
# Tomecast repo by .github/workflows/llamacpp-build.yml. A new build of the same source gets a
# new -tcN tag.
LLAMACPP_BUILD = f"llamacpp-v{LLAMACPP_VERSION}-tc1"


def _llamacpp_build(
    variant: str, label: str, *, sha256: str, size: int, installed_size: int
) -> Asset:
    """One of the llama.cpp tarballs (``cpu``, ``vulkan``) published with :data:`LLAMACPP_BUILD`."""
    return Asset(
        id=f"llamacpp-{variant}",
        name=f"llama.cpp {LLAMACPP_VERSION} AI engine ({label})",
        url=f"{_ENGINE_DOWNLOADS}/{LLAMACPP_BUILD}/{LLAMACPP_BUILD}-linux-x86_64-{variant}.tar.gz",
        sha256=sha256,
        size=size,
        installed_size=installed_size,
        path=f"engines/llamacpp-{variant}",
        archive="tar.gz",
        opt_in=True,
    )


# llama-server and llama-quantize and the libraries they load, at the top of the tarball. It
# runs on any x86-64 CPU: it holds a CPU backend for each CPU generation and loads the best one.
LLAMACPP_CPU = _llamacpp_build(
    "cpu",
    "CPU",
    sha256="0998b484b6ecf6b001b10f9caac2d80505e078f770d9e5c5175fd09228fa8c1b",
    size=15_830_698,
    installed_size=43_933_696,  # measured 2026-12-15
)

# The same llama.cpp, plus its Vulkan backend. Unlike the audio.cpp Vulkan build, it also
# starts without a Vulkan loader or a usable card, and then runs on the CPU: ask
# ``llama-server --list-devices`` which cards it sees before relying on one.
LLAMACPP_VULKAN = _llamacpp_build(
    "vulkan",
    "graphics card",
    sha256="74838d3ca016179a92764eb9e0ada4cab792da790514a1e31b21623bb10b1551",
    size=29_025_075,
    installed_size=88_555_520,  # measured 2026-12-15
)

# The programs in each llama.cpp build folder.
LLAMACPP_SERVER = "llama-server"
LLAMACPP_QUANTIZE = "llama-quantize"

# The llama.cpp builds, for the AI add-ons to pick from. Not part of ASSETS.
LLAMACPP_ASSETS: tuple[Asset, ...] = (LLAMACPP_CPU, LLAMACPP_VULKAN)

# The AI cleanup pass's model ("Tidy up with AI", ``--ai-cleanup``; tomecast.ai.cleanup_pass):
# Liquid AI's own LFM3-1.7B file, trained to recover 4-bit losses (QAD). LFM Open License
# v1.0: commercial use is only licensed for a person or company with under US$10M annual
# revenue; non-commercial use has no cap. Downloaded by the user, on first use, after seeing
# :data:`LFM3_LICENCE`, so Tomecast never redistributes it (the maintainer's decision,
# 2026-12-14). It needs llama.cpp b11960 or newer; v1.1.1 is b12977.
LFM3_QAD_Q4_0 = Asset(
    id="lfm3-1.7b-qad-q4_0",
    name="LFM3-1.7B AI cleanup model (4-bit, QAD)",
    url=(
        "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/"
        "cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf"
    ),
    sha256="43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452",
    size=1_049_615_680,
    path="models/LFM3-1.7B-QAD-Q4_0.gguf",
    opt_in=True,
)

# What the AI cleanup pass downloads on the CPU: llama.cpp's CPU build and the model (1.07 GB
# together). On a graphics card it downloads llama.cpp's Vulkan build instead of the CPU build
# (1.08 GB), so a computer without one never needs the Vulkan build for it.
AI_CLEANUP_ASSETS: tuple[Asset, ...] = (LLAMACPP_CPU, LFM3_QAD_Q4_0)


@dataclass(frozen=True, slots=True)
class LicenceNotice:
    """A model's licence, as the user sees it before choosing to download the model."""

    name: str
    url: str  # the licence text, at the same commit as the pinned file
    summary: str  # what it allows, in plain words, for the terminal
    short: str  # the same in one line, for the window


LFM3_LICENCE = LicenceNotice(
    name="LFM Open License v1.0",
    url=(
        "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/"
        "cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LICENSE"
    ),
    summary=(
        "The AI cleanup model, LFM3-1.7B, is made by Liquid AI and comes under the LFM Open "
        "License v1.0. It's free for personal and other non-commercial use. Commercial use is "
        "only allowed for people and companies with less than US$10 million in yearly revenue. "
        "Tomecast doesn't include the model: it downloads it from Liquid AI for you."
    ),
    short="Free for personal use, and for companies under US$10M a year in revenue",
)

# The AI cleanup pass as an add-on (the licence's terms are shown, in full, before it's
# downloaded: LFM3_LICENCE). Its model; it also downloads llama.cpp's build for the CPU or the
# graphics card (16 or 29 MB), whichever it runs on.
AI_CLEANUP_ADDON = AddOn(
    name="AI cleanup (LFM3-1.7B by Liquid AI)",
    switch="--ai-cleanup",
    assets=(LFM3_QAD_Q4_0,),
    licence=LFM3_LICENCE.name,
)

# The optional AI add-ons, in the order `tomecast doctor` lists them.
ADDONS: tuple[AddOn, ...] = (LAYOUT_ADDON, OCR_ADDON, AI_CLEANUP_ADDON)
