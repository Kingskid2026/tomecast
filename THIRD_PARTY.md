# Third-party engines and models

Tomecast's own code is licensed under [Apache 2.0](LICENSE). Tomecast does **not** include the engines and models below. It downloads them onto your computer when a feature needs them, and each one keeps its own license. Everything comes from its official source, except two engines that Tomecast builds itself from their official source: the audio.cpp voice engine (see [below](#audiocpp-builds-distributed-by-tomecast)) and llama.cpp for the optional AI add-ons (see [below](#llamacpp-builds-distributed-by-tomecast)).

This list reflects the current design ([docs/architecture.md](docs/architecture.md)) and is updated as features land.

## Voice models

| Model | Used for | License | Source |
|---|---|---|---|
| Kokoro 82M | Default voice, any computer | Apache 2.0 | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), GGUF from [audio-cpp](https://huggingface.co/audio-cpp/audio.cpp-gguf) |
| Ming-3.0-tts 0.5B | Premium voice, graphics card; downloaded only when the user chooses it (`ming-3.0-tts-0.5b-q8_0.gguf`, 1.74 GB, pinned by commit and SHA-256) | MIT | [inclusionAI/Ming-3.0-tts](https://github.com/inclusionAI/Ming-3.0-tts), GGUF from [audio-cpp](https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF) |

## Speech recogniser

| Model | Used for | License | Source |
|---|---|---|---|
| Moonshine Streaming Tiny | The listen-back check: hearing the premium voice's audio back to catch skipped words, on the CPU. Downloaded with the premium voice, never with Kokoro | MIT | [moonshine-ai/moonshine-streaming-tiny](https://huggingface.co/moonshine-ai/moonshine-streaming-tiny), GGUF from [audio-cpp](https://huggingface.co/audio-cpp/audio.cpp-gguf) |

## Optional AI cleanup models

| Model | Used for | License | Source |
|---|---|---|---|
| Docling Heron (43M) | PDF page layout, and finding the text blocks on scanned pages (optional AI pass). Tomecast downloads the official FP32 ONNX export, pinned by commit and SHA-256 | Apache 2.0 | [docling-project/docling-layout-heron](https://huggingface.co/docling-project/docling-layout-heron), ONNX file from [docling-project/docling-layout-heron-onnx](https://huggingface.co/docling-project/docling-layout-heron-onnx) |
| MiniCPM-OCR 1.0 (1.3B, built on MiniCPM-V 4.6) | Scanned PDF pages (optional AI pass): it retypes the text blocks Docling Heron finds, one at a time | Apache 2.0 | [openbmb/MiniCPM-OCR-1.0](https://huggingface.co/openbmb/MiniCPM-OCR-1.0). Tomecast downloads OpenBMB's own GGUF files from [openbmb/MiniCPM-OCR-1.0-gguf](https://huggingface.co/openbmb/MiniCPM-OCR-1.0-gguf) (revision `0133ad8`): the Q8_0 language part and the 16-bit vision part (`mmproj-model-f16-4x.gguf`), pinned by SHA-256 |
| LFM3-1.7B (`LFM3-1.7B-QAD-Q4_0.gguf`, 1.05 GB) | Judgment calls: lines to skip and where chapters start | **LFM Open License v1.0** (not an OSI license). Use, changes and sharing are allowed, but **commercial use is only licensed for a person or company with annual revenue under US$10M** (US$10M or more is outside the license). Non-commercial use has no revenue limit, and qualifying non-profits are exempt for non-commercial or research use. Anyone sharing the file must pass the license on. Tomecast never ships the file: each user downloads it from Liquid AI on first use | [LiquidAI/LFM3-1.7B-GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF), [license at the pinned commit](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/cd0c74c575b5c416f3011b5b4c298077f26ca8c2/LICENSE) |

## Engines and tools

| Component | Used for | License | Source |
|---|---|---|---|
| audio.cpp | Running the voice models and the speech recogniser: a CPU build, and a Vulkan build for graphics cards (through the installed driver; downloaded only when the graphics card is used) | Apache 2.0 | Built by Tomecast from [0xShug0/audio.cpp](https://github.com/0xShug0/audio.cpp), see [below](#audiocpp-builds-distributed-by-tomecast) |
| llama.cpp | Running the text and OCR models of the optional AI add-ons (`llama-server`, started only while an add-on runs, reachable only from this computer): a CPU build, and a Vulkan build for graphics cards (downloaded only when an add-on is turned on, such as reading a scanned PDF, or tidying up with AI on a computer with a graphics card) | MIT | Built by Tomecast from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), see [below](#llamacpp-builds-distributed-by-tomecast) |
| ONNX Runtime 1.31+ (with numpy, protobuf, flatbuffers, packaging) | Running Docling Heron. Python dependencies of the optional `layout` extra only (`tomecast[layout]`), not of the base install | ONNX Runtime: MIT. numpy: BSD-3-Clause. protobuf: BSD-3-Clause. flatbuffers: Apache 2.0. packaging: Apache 2.0 or BSD-2-Clause | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) |
| python-docx | Reading DOCX documents (it also installs typing-extensions, PSF-2.0) | MIT | [python-openxml/python-docx](https://github.com/python-openxml/python-docx) |
| pypdfium2 5.14+ / PDFium | Reading PDFs. A Python dependency, installed from PyPI; its wheel carries a PDFium build | pypdfium2: Apache 2.0 or BSD-3-Clause. PDFium: BSD-3-Clause. The PDFium build also includes FreeType (FreeType License), ICU (Unicode License v3), libjpeg-turbo, OpenJPEG, libpng, Little CMS, zlib, Abseil and others under permissive licences, listed in the wheel's `licenses` folder | [pypdfium2](https://github.com/pypdfium2-team/pypdfium2), [PDFium](https://pdfium.googlesource.com/pdfium/), [pdfium-binaries](https://github.com/bblanchon/pdfium-binaries) |
| FFmpeg (via imageio-ffmpeg) | Building M4B/MP3 files; runs as a separate program | LGPL/GPL | [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) |
| eSpeak NG 1.52 (from the espeakng-loader wheel) | Turning text into sounds for Kokoro, needed for every sentence. Downloaded as a runtime file and used by audio.cpp, not imported by Tomecast | GPL-3.0-or-later | [espeak-ng](https://github.com/espeak-ng/espeak-ng), [espeakng-loader](https://pypi.org/project/espeakng-loader/) |
| uv | Installing Tomecast | Apache 2.0 or MIT | [astral-sh/uv](https://github.com/astral-sh/uv) |
| Qt 6 / PySide6-Essentials | The desktop window | LGPL-3.0 (installed from PyPI as a separate library, not modified) | [PySide6-Essentials](https://pypi.org/project/PySide6-Essentials/), [qt.io](https://www.qt.io/licensing/open-source-lgpl-obligations) |

## audio.cpp builds distributed by Tomecast

audio.cpp's own Linux binaries need a newer glibc than many distros have (2.38 for 0.9.8, so not Ubuntu 22.04 or Debian 12; 2.43 for 0.9.4) ([#18](https://github.com/Kingskid2026/tomecast/issues/18)). So Tomecast builds the same release itself and publishes the result as release assets of this repository, for example [audio.cpp 0.9.8 engine builds](https://github.com/Kingskid2026/tomecast/releases/tag/audiocpp-v0.9.8-tc2). Tomecast then downloads them like any other engine, pinned by SHA-256.

- **What they are:** `audiocpp_server` from audio.cpp's tagged release, built with upstream's own release build options. The other changes are about where it runs: it's built on an older system (manylinux_2_28, glibc 2.28) with the C++ and OpenMP runtimes linked in, and for any CPU with AVX2 instead of for the build machine's own CPU. The CPU build and the Vulkan build come from the same source; the Vulkan build uses the computer's own Vulkan loader and graphics driver and includes no driver.
- **Tomecast's patches:** `audiocpp-v0.9.4-tc1` is unmodified. From `audiocpp-v0.9.8-tc1` on, the source carries Tomecast's own small patches from [`.github/patches/audiocpp/`](.github/patches/audiocpp/), written for Tomecast and not part of upstream audio.cpp. Each is **opt-in**: unless its environment variables are set, the server behaves exactly like upstream's. There are two. `0001-ming-flow-steps.patch` lets Ming's flow sampler (used by Ming-3.0-tts, and by upstream's Ming3 Audio talker, which Tomecast doesn't load) run fewer flow-matching steps (`AUDIOCPP_MING_FLOW_STEPS`, `AUDIOCPP_MING_FLOW_SCHEDULE`) for about 1.55× the speed. `0002-strip-language-tags.patch` (from `audiocpp-v0.9.8-tc2`) takes eSpeak's language-switch tags, such as `(^k^o)`, out of Kokoro's phonemes, so Kokoro doesn't say their letters (`AUDIOCPP_ESPEAK_STRIP_LANGUAGE_TAGS`). audio.cpp has fixed that on its main branch since 0.9.8, so it goes with the next release. The patches are under audio.cpp's license (Apache 2.0), the changed lines are marked in the code, and each tarball includes them in `patches/` and lists them in `BUILD-INFO.txt`.
- **The current build:** [`audiocpp-v0.9.8-tc2`](https://github.com/Kingskid2026/tomecast/releases/tag/audiocpp-v0.9.8-tc2), audio.cpp v0.9.8 at upstream commit [`423d43fc`](https://github.com/0xShug0/audio.cpp/commit/423d43fc58b0ba993bbf23348b1bf2176c6f9c26), built by [this workflow run](https://github.com/Kingskid2026/tomecast/actions/runs/49634483943) from Tomecast commit [`fa2cf58`](https://github.com/Kingskid2026/tomecast/commit/fa2cf58758fe5d43569f4dd54389f96af8d323d0). It adds the language-tag patch to `-tc1`.
- **The previous build:** [`audiocpp-v0.9.8-tc1`](https://github.com/Kingskid2026/tomecast/releases/tag/audiocpp-v0.9.8-tc1), the same source with only the Ming patch, built by [this workflow run](https://github.com/Kingskid2026/tomecast/actions/runs/49465270520) from Tomecast commit [`614cacf`](https://github.com/Kingskid2026/tomecast/commit/614cacfd38e2a47c3c0b8275675066efd58bd10d). Before it, [`audiocpp-v0.9.4-tc1`](https://github.com/Kingskid2026/tomecast/releases/tag/audiocpp-v0.9.4-tc1), audio.cpp v0.9.4 at upstream commit [`f7ac446f`](https://github.com/0xShug0/audio.cpp/commit/f7ac446fb75e594a6913c846bea6c85b637f6ac0), built by [this workflow run](https://github.com/Kingskid2026/tomecast/actions/runs/42525635111) from Tomecast commit [`9033d73`](https://github.com/Kingskid2026/tomecast/commit/9033d73b1615dbaedb3a3026163a23de00da07e5). Users who already have either keep it: it stays in use if the new build fails its check on their computer, and a rollback goes back to it.
- **How:** [`.github/workflows/engine-build.yml`](.github/workflows/engine-build.yml) and [`.github/scripts/build-audiocpp.sh`](.github/scripts/build-audiocpp.sh) do the whole build in GitHub Actions, from pinned sources (audio.cpp by commit, the build image by digest, everything else by SHA-256). Each tarball has a signed build provenance attestation, which `gh attestation verify FILE --repo Kingskid2026/tomecast` checks.
- **License:** audio.cpp is Apache 2.0. Each tarball includes audio.cpp's `LICENSE`, a `licenses/` folder with the licenses of the code compiled into it (ggml, sentencepiece and its bundled libraries, cJSON, cpp-httplib, libyaml, utf8proc, LZ4 (BSD-2-Clause; new in the 0.9.8 builds, for the model downloader that upstream's release options build in), BoringSSL, and for the Vulkan build the Vulkan and SPIR-V headers), and `BUILD-INFO.txt` with the exact source commit, patches and build options. The GCC runtime libraries linked in (libstdc++, libgcc, libgomp) are covered by the GCC Runtime Library Exception.

## llama.cpp builds distributed by Tomecast

llama.cpp's own Linux x64 binaries are built on Ubuntu 22.04. They need glibc 2.34, the system's libstdc++ from GCC 12 (`GLIBCXX_3.4.30`), and the system's libgomp and OpenSSL 3, so they don't start on RHEL, Alma or Rocky 9, or in a plain Ubuntu 22.04 or Fedora install without those libraries. So Tomecast builds the same release itself, the same way as audio.cpp, and publishes the result as release assets of this repository: [llama.cpp 1.1.1 engine builds](https://github.com/Kingskid2026/tomecast/releases/tag/llamacpp-v1.1.1-tc1). Tomecast downloads them only when an AI add-on is turned on, pinned by SHA-256.

- **What they are:** `llama-server` (with image input, for the OCR model) and `llama-quantize` from llama.cpp's tagged release, and the libraries they load, built from upstream's unchanged source with upstream's release build options. They include a CPU backend for each x86-64 CPU generation, and the server loads the best one the CPU supports. The other changes are about where they run: they're built on an older system (manylinux_2_28, glibc 2.28), they need no newer libstdc++ than GCC 8's, and the OpenMP runtime is included. They leave out what Tomecast doesn't use: the other tools, the web interface, the RPC backend and HTTPS. The CPU build and the Vulkan build come from the same source; the Vulkan build uses the computer's own Vulkan loader and graphics driver when there is one, and includes no driver.
- **The current build:** [`llamacpp-v1.1.1-tc1`](https://github.com/Kingskid2026/tomecast/releases/tag/llamacpp-v1.1.1-tc1), llama.cpp v1.1.1 (upstream build b12977) at commit [`1579b025`](https://github.com/ggml-org/llama.cpp/commit/1579b02545274244eb159d204218d8dfab37baf0).
- **How:** [`.github/workflows/llamacpp-build.yml`](.github/workflows/llamacpp-build.yml) and [`.github/scripts/build-llamacpp.sh`](.github/scripts/build-llamacpp.sh) do the whole build in GitHub Actions, from pinned sources (llama.cpp by commit, the build image by digest, the Vulkan headers, loader and shader compiler by SHA-256). Each tarball has a signed build provenance attestation, which `gh attestation verify FILE --repo Kingskid2026/tomecast` checks.
- **License:** llama.cpp, which includes ggml, is MIT. Each tarball includes llama.cpp's `LICENSE`, a `licenses/` folder with the licenses of the code compiled into it, and `BUILD-INFO.txt` with the exact source commit and build options. The code compiled in: nlohmann/json, cpp-httplib, the llamafile matrix code and rotate-bits (MIT), xxHash (BSD-2-Clause), SHA-1 and SHA-256 (public domain), stb_image (public domain or MIT), miniaudio (public domain or MIT-0), subprocess.h (the Unlicense), and for the Vulkan build the Vulkan headers (Apache 2.0 or MIT) and SPIR-V headers (MIT). The parts of libstdc++ newer than GCC 8's (linked in) and `libgomp.so.1` (included as a file, from the build system's GCC 8) are covered by the GPL with the GCC Runtime Library Exception.

## Data files we generate

| Item | Used for | License | Source |
|---|---|---|---|
| `src/tomecast/data/common_words.txt` | The name finder's list of ordinary English words, so it doesn't list them as names | Public domain: a list of words (every word that appears in lowercase at least 3 times) counted from 23 public-domain Project Gutenberg books | Rebuild with `scripts/make_wordlist.py`; book list in that script |

## Bundled with the app

These ship inside the Tomecast package itself (`src/tomecast/gui/`).

| Item | Used for | License | Source |
|---|---|---|---|
| Doto (font) | Big numerals and timers | SIL Open Font License 1.1 | See `src/tomecast/gui/fonts/README.md` |
| IBM Plex Sans, IBM Plex Mono (fonts) | Interface text, labels and data | SIL Open Font License 1.1 | See `src/tomecast/gui/fonts/README.md` |
| Luca della Robbia, *Cantoria* (1431–38), photograph | Drop screen art, shown as dots | Public domain | See `src/tomecast/gui/assets/CREDITS.md` |
