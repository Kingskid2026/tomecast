"""What the judge downloads: llama.cpp's official CPU build and the model files, pinned.

Data only, like :mod:`tomecast.manifest`. These aren't in ``manifest.ASSETS`` yet, so
``tomecast doctor`` and a normal conversion never fetch them; they move there when the AI
pass is wired into the window and the terminal command.

- **llama.cpp:** the official prebuilt ``ubuntu-x64`` CPU build from ggml-org's releases. Its
  programs need glibc 2.34 and the system's libstdc++ from GCC 12 or newer (``GLIBCXX_3.4.30``,
  checked with ``objdump -T``), the same glibc floor as Tomecast's window. It holds CPU
  kernels for every x86-64 level and picks the best one at run time. LFM3 needs b11960 or
  newer; the NVFP4 file (not used) needs b12088. The SHA-256 is the digest GitHub publishes
  for the release asset.
- **LFM3-1.7B QAD-Q4_0:** Liquid AI's own file, trained to recover 4-bit losses (QAD). LFM
  Open License v1.0: commercial use is only licensed for a person or company with **under
  US$10M annual revenue**; non-commercial use has no cap. Downloaded by the user, on first
  use, so Tomecast never redistributes it. The user sees :data:`LFM3_LICENCE` before
  choosing the download (the maintainer's decision, 2026-12-14). It's the only cleanup model:
  the MiniCPM5-2B backup was dropped then.
"""

from __future__ import annotations

from dataclasses import dataclass

from tomecast.downloads import Asset

LLAMA_CPP_BUILD = "b12282"

LLAMA_CPP_CPU = Asset(
    id="llama-cpp-cpu",
    name=f"llama.cpp {LLAMA_CPP_BUILD} (CPU)",
    url=(
        f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_BUILD}/"
        f"llama-{LLAMA_CPP_BUILD}-bin-ubuntu-x64.tar.gz"
    ),
    sha256="26f7e67260769ea02db1972b0536cc881b5f13fc30a1caecd8cb3f070c9d5200",
    size=23_283_478,
    path="engines/llama-cpp-cpu",
    archive="tar.gz",
    opt_in=True,
)

# The program inside the archive, relative to the extracted build folder.
LLAMA_SERVER = f"llama-{LLAMA_CPP_BUILD}/llama-server"

LFM3_QAD_Q4_0 = Asset(
    id="lfm3-1.7b-qad-q4_0",
    name="LFM3-1.7B judge model (4-bit, QAD)",
    url=(
        "https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/"
        "cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LFM3-1.7B-QAD-Q4_0.gguf"
    ),
    sha256="43a7d09a0e9cba91b63eb7052488b9564569bddfd65754d2e426465e572a7452",
    size=1_049_615_680,
    path="models/LFM3-1.7B-QAD-Q4_0.gguf",
    opt_in=True,
)

JUDGE_ASSETS: tuple[Asset, ...] = (LLAMA_CPP_CPU, LFM3_QAD_Q4_0)


@dataclass(frozen=True, slots=True)
class LicenceNotice:
    """A model's licence, as the user sees it before choosing to download the model."""

    name: str
    url: str  # the licence text, at the same commit as the pinned file
    summary: str  # what it allows, in plain words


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
)
