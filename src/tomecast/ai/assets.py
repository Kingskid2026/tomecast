"""What the judge downloads: Tomecast's llama.cpp CPU build and the model file, pinned.

Data only, like :mod:`tomecast.manifest`. These aren't in ``manifest.ASSETS``, so ``tomecast
doctor`` and a normal conversion never fetch them; the model's pin moves to the manifest
when the AI pass is wired into the window and the terminal command.

- **llama.cpp:** Tomecast's own CPU build of llama.cpp v1.1.1 (``manifest.LLAMACPP_CPU``,
  built on glibc 2.28 for the AI add-ons; see docs/architecture.md, section 9). It holds CPU
  kernels for every x86-64 level and picks the best one at run time. LFM3 needs llama.cpp
  b11960 or newer; v1.1.1 is b12977.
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
from tomecast.manifest import LLAMACPP_CPU, LLAMACPP_SERVER

# The program the judge runs, in the extracted build folder (``LLAMACPP_CPU.path``).
LLAMA_SERVER = LLAMACPP_SERVER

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

JUDGE_ASSETS: tuple[Asset, ...] = (LLAMACPP_CPU, LFM3_QAD_Q4_0)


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
