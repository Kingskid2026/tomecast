"""Head-to-head test of OCR set-ups on scanned book pages (#14).

    uv run python -I scripts/ocr_bench.py read --mode block --pdf SCAN.pdf --out RUN.json \\
        --server llama-server --model MODEL.gguf --mmproj MMPROJ.gguf --layout HERON.onnx \\
        --threads 4 [--gpu] [--pages 0,1,2]
    uv run python -I scripts/ocr_bench.py read --mode page --prompt "OCR:" ... (no --layout)
    uv run --with rapidfuzz python -I scripts/ocr_bench.py score --reference PG.txt \\
        --start "THE GIFT OF THE MAGI" --end "They are the magi." --pdf SCAN.pdf RUN.json ... \\
        [--text-layer IA.pdf --first 27]

``read`` runs one set-up and saves every page's blocks, timings and token counts, the server's
peak memory and the load average:

- ``block`` is Tomecast's pipeline as it ships: Heron finds the boxes, and each text box is read
  on its own, with the loop guard (:func:`tomecast.readers.scanned.ocr_pages`).
- ``page`` reads each whole page in one call, drawn at up to 1,003,520 pixels (PaddleOCR-VL's
  limit), as the first prototype did. The same loop guard applies. The running header and page
  number are split off with the prototype's rules, so they don't count against it.

``score`` turns each run into the text Tomecast would speak (``read_pdf(..., scanned=...)``,
then cleanup with its default switches) and compares it with a reference text: character
error rate (quotes, dashes and spaces normalised), word errors, how many blocks looped at
first and how many pages stayed flagged, header or page-number words left in, and speed.
``--text-layer`` scores the hidden OCR text layer of the original scan the same way.
Run ``read`` under ``taskset -c 0-3`` to keep to four CPUs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import resource
import statistics
import time
import unicodedata
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from tomecast.book import Band, Book, RawChapter
from tomecast.cleanup import clean, is_page_number
from tomecast.engines.llamacpp import LlamaServer, ServerConfig
from tomecast.llama_ocr import CONTEXT, EXTRA_ARGS, LlamaOcrReader
from tomecast.readers.pdf import read_pdf
from tomecast.readers.pdf_layout import Label, Region
from tomecast.readers.scanned import (
    MERGE_AREA,
    Crop,
    ReadResult,
    ScannedPage,
    ScannedText,
    ocr_pages,
)

PAGE_PIXELS = 1_003_520  # PaddleOCR-VL's own picture limit


class _Recorder:
    """Passes reads to the reader and keeps each one's numbers."""

    def __init__(self, runner: LlamaOcrReader) -> None:
        self.runner = runner
        self.reads: list[dict[str, Any]] = []

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        result = self.runner.read(crop, max_tokens=max_tokens, temperature=temperature, guard=guard)
        self.reads.append(
            {
                "page": crop.page,
                "pixels": [crop.width, crop.height],
                "temperature": temperature,
                "seconds": result.seconds,
                "prompt_tokens": result.prompt_tokens,
                "generated_tokens": result.generated_tokens,
                "stopped": result.stopped,
                "chars": len(result.text),
            }
        )
        return result


class _WholePage:
    """A "layout model" that sees one box: the whole page."""

    def detect(self, page: Any, width: float, height: float) -> list[Region]:
        left, bottom, right, top = (float(value) for value in page.get_cropbox())
        return [Region(Label.TEXT, 1.0, left, bottom, right, top)]


def _peak_kb(pid: int | None) -> int:
    if pid is None:
        return 0
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    return 0


def read(args: argparse.Namespace) -> None:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(args.pdf)
    total = len(document)
    width, height = (float(v) for v in document[0].get_size())
    document.close()
    pages = [int(p) for p in args.pages.split(",")] if args.pages else list(range(total))
    scale = 2.0 if args.mode == "block" else math.sqrt(PAGE_PIXELS / (width * height)) * 0.995
    detector: Any
    if args.mode == "block":
        from tomecast.readers.heron import HeronModel

        detector = HeronModel(args.layout, threads=args.threads)
    else:
        detector = _WholePage()
    env = {} if args.gpu else {"CUDA_VISIBLE_DEVICES": "", "GGML_VK_VISIBLE_DEVICES": ""}
    config = ServerConfig(
        executable=args.server,
        model=args.model,
        mmproj=args.mmproj,
        threads=args.threads,
        context=CONTEXT,
        gpu_layers=99 if args.gpu else 0,
        device=args.device if args.gpu else None,
        extra_args=EXTRA_ARGS,
        extra_env=env,
        log=args.out.with_suffix(".log"),
    )
    load_before = os.getloadavg()
    started = time.monotonic()
    with LlamaServer(config) as runner:
        loaded = time.monotonic() - started
        recorder = _Recorder(LlamaOcrReader(runner, args.prompt))
        done: list[float] = []

        def progress(count: int, of: int, left: float) -> None:
            done.append(time.monotonic())
            print(f"  page {count}/{of}, about {left / 60:.1f} min left", flush=True)

        results = ocr_pages(
            args.pdf,
            pages,
            detector=detector,
            reader=recorder,
            progress=progress,
            scale=scale,
            merge_area=args.merge_area,
        )
        server_peak = _peak_kb(runner.pid)
    wall = time.monotonic() - started - loaded
    run = {
        "mode": args.mode,
        "model": str(args.model),
        "mmproj": str(args.mmproj),
        "server": str(args.server),
        "prompt": args.prompt,
        "threads": args.threads,
        "gpu": args.gpu,
        "scale": scale,
        "merge_area": args.merge_area,
        "load_seconds": loaded,
        "wall_seconds": wall,
        "load_average_before": load_before,
        "load_average_after": os.getloadavg(),
        "server_peak_mb": server_peak / 1024,
        "python_peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "reads": recorder.reads,
        "pages": [results[index].to_json() for index in sorted(results)],
    }
    args.out.write_text(json.dumps(run, indent=1, ensure_ascii=False))
    print(
        f"{args.out.name}: {len(results)} pages, "
        f"{_speed([results[i] for i in sorted(results)])}, "
        f"server peak {server_peak / 1024:.0f} MB, load {load_before[0]:.1f}"
    )


def _speed(pages: list[ScannedPage]) -> str:
    """Seconds per page with text. The first page carries the warm-up (the first picture
    through the model), so the speed is the mean of the pages after it; the mean of all of
    them is given too. This is how docs/architecture.md gives speeds."""
    seconds = [page.seconds for page in pages if page.blocks]
    if not seconds:
        return "no pages with text"
    after = seconds[1:] or seconds
    return (
        f"{statistics.fmean(after):.1f} s/page after the first ({len(after)} pages; "
        f"{statistics.fmean(seconds):.1f} with it)"
    )


# --- Scoring ---------------------------------------------------------------------------------

_QUOTES = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2014": "--",
    "\u2013": "-",
    "`": "'",
}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    for a, b in _QUOTES.items():
        text = text.replace(a, b)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r'\s*"\s*', '"', text)  # the 1906 setting puts spaces inside quotes
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s*--\s*", "--", text)
    return text.strip()


def words(text: str) -> list[str]:
    plain = norm(text).lower().replace("--", " ").replace("-", "")
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", plain)


_HEADER_WORDS = 8
_RUN_ON_NUMBER = re.compile(
    r"\s+(\[\s*(?:\d{1,4}|[ivxlc]{1,7})\s*\]|\(\s*(?:\d{1,4}|[ivxlc]{1,7})\s*\))$", re.I
)


def _split_whole_page(page: ScannedPage) -> ScannedPage:
    """The first prototype's rules: a short capitals line on top is the running header, a
    page number at the foot (or run onto the last line) is the footer."""
    if len(page.blocks) != 1:
        return page
    block = page.blocks[0]
    lines = [line.strip() for line in block.text.splitlines() if line.strip()]
    header = footer = None
    letters = [c for c in lines[0] if c.isalpha()] if lines else []
    if len(lines) > 1 and (
        is_page_number(lines[0])
        or (
            len(lines[0].split()) <= _HEADER_WORDS and letters and all(c.isupper() for c in letters)
        )
    ):
        header = lines.pop(0)
    if len(lines) > 1 and is_page_number(lines[-1]):
        footer = lines.pop()
    elif lines and (glued := _RUN_ON_NUMBER.search(lines[-1])) and glued.start() > 0:
        footer = glued.group(1)
        lines[-1] = lines[-1][: glued.start()]
    x0, y0, x1, y1 = block.box
    blocks = []
    if header is not None:
        blocks.append(
            replace(block, text=header, band=Band.TOP, lines=1, box=(x0, y1 - 20, x1, y1))
        )
    blocks.append(replace(block, text="\n".join(lines)))
    if footer is not None:
        blocks.append(
            replace(block, text=footer, band=Band.BOTTOM, lines=1, box=(x0, y0, x1, y0 + 20))
        )
    return replace(page, blocks=tuple(blocks))


def spoken(pdf: Path, run: dict[str, Any]) -> str:
    pages = {p["page"]: ScannedPage.from_json(p) for p in run["pages"]}
    if run["mode"] == "page":
        pages = {index: _split_whole_page(page) for index, page in pages.items()}
    # A run of some pages only (--pages): the rest are left out on purpose, as pages with
    # nothing on them, since read_pdf refuses a scanned page the OCR didn't read.
    for index in range(_page_count(pdf)):
        pages.setdefault(index, ScannedPage(index, ()))
    book = read_pdf(pdf, scanned=ScannedText(pages, accept_problems=True))
    return _text_of(clean(book).book)


def _page_count(pdf: Path) -> int:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(pdf)
    try:
        return len(document)
    finally:
        document.close()


def _text_of(book: Book) -> str:
    return "\n".join(
        paragraph for chapter in book.chapters for paragraph in chapter.spoken_paragraphs()
    )


def text_layer(pdf: Path, first: int, count: int) -> str:
    book = read_pdf(pdf)
    blocks = tuple(
        block
        for chapter in book.raw
        for block in chapter.blocks
        if block.page is not None and first <= block.page < first + count
    )
    selected = Book(book.title, book.authors, None, (), None, (RawChapter("", blocks),))
    return _text_of(clean(selected).book)


def leaks(text: str, reference: str) -> int:
    """Running heads and page numbers spoken: "THE FOUR MILLION", extra "THE GIFT OF THE
    MAGI"s, and the printed page numbers (16 to 25 in the test pages) outside a price."""
    lowered = norm(text).lower()
    heads = len(re.findall(r"four million", lowered))
    titles = len(re.findall(r"gift of the magi", lowered)) - len(
        re.findall(r"gift of the magi", norm(reference).lower())
    )
    numbers = len(re.findall(r"(?<![$\d.,])\b(?:1[6-9]|2[0-5])\b(?![.,]?\d)", text))
    return heads + max(0, titles) + numbers


def score(args: argparse.Namespace) -> None:
    from rapidfuzz.distance import Levenshtein

    lines = Path(args.reference).read_text(encoding="utf-8-sig").splitlines()
    start = next(i for i, line in enumerate(lines) if i > 300 and line.strip() == args.start)
    end = next(i for i, line in enumerate(lines) if args.end in line)
    reference = norm(" ".join(line.strip() for line in lines[start : end + 1]))
    reference_words = words(reference)

    rows: list[tuple[str, str, dict[str, Any] | None]] = []
    if args.text_layer:
        rows.append(("text layer", text_layer(args.text_layer, args.first, 10), None))
    for path in args.runs:
        run = json.loads(Path(path).read_text())
        rows.append((Path(path).stem, spoken(args.pdf, run), run))

    print(f"reference: {len(reference)} characters, {len(reference_words)} words")
    for name, text, run in rows:
        hypothesis = norm(text)
        cer = Levenshtein.distance(hypothesis, reference) / len(reference)
        found = words(text)
        errors = 0
        examples = []
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(found, reference_words):
            if tag == "equal":
                continue
            errors += max(i2 - i1, j2 - j1)
            examples.append(f"{' '.join(found[i1:i2])!r}->{' '.join(reference_words[j1:j2])!r}")
        line = (
            f"== {name}: CER {cer:.2%}, word errors {errors}/{len(reference_words)} "
            f"({errors / len(reference_words):.2%}), header/number leaks {leaks(text, reference)}"
        )
        if run is not None:
            pages = [ScannedPage.from_json(p) for p in run["pages"]]
            reads = run["reads"]
            first_loops = sum(
                1 for r in reads if r["stopped"] and r["temperature"] == 0 and r["pixels"]
            )
            flagged = [p.page for p in pages if p.problem]
            prompt = sum(r["prompt_tokens"] for r in reads)
            generated = sum(r["generated_tokens"] for r in reads)
            line += (
                f", reads {len(reads)}, guard stops {sum(1 for r in reads if r['stopped'])}"
                f" (first tries {first_loops}), flagged pages {flagged}"
                f"\n   {_speed(pages)} ({run['threads']} threads"
                f"{', GPU' if run['gpu'] else ''}), load {run['load_seconds']:.1f} s, "
                f"tokens in/out {prompt}/{generated}, server peak {run['server_peak_mb']:.0f} MB,"
                f" python peak {run['python_peak_mb']:.0f} MB, load average "
                f"{run['load_average_before'][0]:.1f}->{run['load_average_after'][0]:.1f}"
            )
        print(line)
        print("   diffs:", "; ".join(examples[: args.examples]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("read")
    run.add_argument("--mode", choices=("block", "page"), default="block")
    run.add_argument("--pdf", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--server", type=Path, required=True)
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--mmproj", type=Path, required=True)
    run.add_argument("--layout", type=Path)
    run.add_argument("--prompt", default="Text Recognition:")
    run.add_argument("--threads", type=int, default=4)
    run.add_argument("--gpu", action="store_true")
    run.add_argument("--device", default="Vulkan0")
    run.add_argument("--pages", default="")
    run.add_argument("--merge-area", type=float, default=MERGE_AREA, help="0: box by box")
    rate = commands.add_parser("score")
    rate.add_argument("--reference", type=Path, required=True)
    rate.add_argument("--start", required=True)
    rate.add_argument("--end", required=True)
    rate.add_argument("--pdf", type=Path, required=True)
    rate.add_argument("--text-layer", type=Path)
    rate.add_argument("--first", type=int, default=0)
    rate.add_argument("--examples", type=int, default=25)
    rate.add_argument("runs", nargs="*")
    args = parser.parse_args()
    if args.command == "read":
        if args.mode == "block" and args.layout is None:
            parser.error("--mode block needs --layout")
        read(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
