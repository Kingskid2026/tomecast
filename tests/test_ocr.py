"""The OCR add-on's wiring (tomecast.ocr): the offer, reading a scan's pages into a book with
every word in order, Cancel and carrying on after it, pages read only in part, and the
llama-server it runs (on the card, or on the CPU when the card fails).

No model runs here: the layout model and MiniCPM-OCR are stand-ins handing out canned boxes
and text, and llama-server is tests/fake_llama.py. No network.
"""

from __future__ import annotations

import contextlib
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fake_llama import fake_server
from fake_ocr import BODY, LOOP, FakeDetector, FakeReader, opens
from pdf_factory import MARGIN, PAGE_HEIGHT, PAGE_WIDTH, PageBuilder, PdfPage, build_pdf

from tomecast import downloads, manifest, ocr
from tomecast.cleanup import clean
from tomecast.engines import llamacpp
from tomecast.engines.audiocpp import AUDIOCPP_VULKAN
from tomecast.engines.llamacpp import LlamaServerError, Placement
from tomecast.readers import ScannedPdfError, read_book
from tomecast.readers.pdf_layout import Detector, Label, Region
from tomecast.readers.scanned import (
    Crop,
    OcrCache,
    OcrProblem,
    OcrUnavailable,
    ReadResult,
    ScannedText,
    cache_folder,
    cache_key,
    seconds_per_page,
)

PAGES = [
    "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies.",
    "Three times Della counted it. And the next day would be Christmas.",
    "There was clearly nothing to do but flop down on the shabby little couch and howl.",
]
FIRST = "The magi, as you know, were wise men who brought gifts to the Babe in the manger."
LAST = "Of all who give and receive gifts, such as they are wisest."


def _words(text: str) -> list[str]:
    return re.findall(r"[\w']+", text)


def _scan() -> PdfPage:
    return PageBuilder().picture(0, 0, PAGE_WIDTH, PAGE_HEIGHT).page


def _text(line: str) -> PdfPage:
    return PageBuilder().paragraph([line]).page


def _mixed(tmp_path: Path) -> Path:
    """A text page, three scanned pages, a text page."""
    pages = [_text(FIRST), _scan(), _scan(), _scan(), _text(LAST)]
    return build_pdf(tmp_path / "magi.pdf", pages)


def _all_scans(tmp_path: Path, count: int = 3) -> Path:
    return build_pdf(tmp_path / "scan.pdf", [_scan() for _ in range(count)])


STAMP = "Generated on 2026-12-14 15:32 GMT / Public Domain, Google-digitized"


def _stamped() -> PdfPage:
    """A scanned page as HathiTrust and Google hand them out: a picture, with a stamp of real
    text in small print at its foot (pdf-PDF-14)."""
    page = PageBuilder().picture(0, 40, PAGE_WIDTH, PAGE_HEIGHT - 40)
    page.line(STAMP, size=7, y=20, x=MARGIN)
    return page.page


class LoopingReader(FakeReader):
    """Reads each page as :data:`PAGES` has it, except ``page`` (0-based), which loops."""

    def __init__(self, page: int) -> None:
        super().__init__([])
        self.page = page

    def read(
        self,
        crop: Crop,
        *,
        max_tokens: int,
        temperature: float,
        guard: Callable[[str], str | None],
    ) -> ReadResult:
        self.calls += 1
        text = LOOP if crop.page == self.page else PAGES[crop.page]
        return ReadResult(text, 2.0, stopped=guard(text))


def _spoken(book: Any) -> str:
    cleaned = clean(book).book
    return "\n".join(paragraph for chapter in cleaned.chapters for paragraph in chapter.paragraphs)


# --- The offer --------------------------------------------------------------------------------


def test_the_offer_gives_the_pages_the_time_here_and_the_real_download(tmp_path: Path) -> None:
    path = _all_scans(tmp_path)
    offer = ocr.make_offer(path, [0, 1, 2], 3, root=tmp_path / "data", use_gpu=False, threads=8)
    assert (offer.pages, offer.page_count, offer.done, offer.on_card) == ((0, 1, 2), 3, 0, False)
    assert offer.seconds == pytest.approx(3 * seconds_per_page(threads=8, gpu=False))
    # Nothing is installed: MiniCPM-OCR's two files, the layout model and llama.cpp's CPU build.
    wanted = [*manifest.OCR_ASSETS, manifest.LLAMACPP_CPU]
    assert offer.download == sum(asset.size for asset in wanted)
    assert offer.download > 1_000_000_000  # the model is most of it
    on_card = ocr.make_offer(path, [0, 1, 2], 3, root=tmp_path / "data", use_gpu=True, threads=8)
    assert on_card.seconds == pytest.approx(3 * seconds_per_page(threads=8, gpu=True))
    # The card's build, and the voice engine's Vulkan build, which picks the card.
    card_assets = [*manifest.OCR_ASSETS, manifest.LLAMACPP_VULKAN, AUDIOCPP_VULKAN]
    assert on_card.download == sum(asset.size for asset in card_assets)


def test_once_installed_there_is_nothing_to_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr, "needs_download", lambda asset, root, verify=True: False)
    assert ocr.download_size(tmp_path, use_gpu=False) == 0
    assert ocr.missing(tmp_path, use_gpu=True) == []


# --- Reading ----------------------------------------------------------------------------------


def test_a_scan_is_refused_without_ocr_and_read_whole_with_it(tmp_path: Path) -> None:
    path = _all_scans(tmp_path)
    with pytest.raises(ScannedPdfError) as caught:
        read_book(path)
    assert (caught.value.pages, caught.value.page_count) == ((0, 1, 2), 3)
    seen: list[ocr.Progress] = []
    result = ocr.read_scan(
        path,
        caught.value.pages,
        root=tmp_path / "data",
        progress=seen.append,
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES)),
    )
    assert result.book is not None and result.unread == () and result.card == ""
    assert _words(_spoken(result.book)) == _words(" ".join(PAGES))
    assert [(step.done, step.total) for step in seen] == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert seen[0].seconds_left > seen[1].seconds_left > seen[-1].seconds_left == 0


def test_every_word_of_a_mixed_pdf_is_spoken_in_page_order(tmp_path: Path) -> None:
    path = _mixed(tmp_path)
    with pytest.raises(ScannedPdfError) as caught:  # three scanned pages of five
        read_book(path)
    result = ocr.read_scan(
        path,
        caught.value.pages,
        root=tmp_path / "data",
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES)),
    )
    assert result.book is not None
    assert _words(_spoken(result.book)) == _words(" ".join([FIRST, *PAGES, LAST]))


def test_a_few_picture_pages_in_a_text_pdf_are_named_and_can_be_read(tmp_path: Path) -> None:
    pages = [_text(FIRST), _text(FIRST), _scan(), _text(LAST), _text(LAST)]
    path = build_pdf(tmp_path / "plate.pdf", pages)
    book = read_book(path)
    assert book.picture_pages == (2,)  # one picture page of five isn't a scan, but it's named
    assert book.warnings == (
        "Page 3 is a picture with no text, so it wasn't read. It may need OCR.",
    )
    result = ocr.read_scan(
        path,
        book.picture_pages,
        root=tmp_path / "data",
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES[:1])),
    )
    assert result.book is not None and result.book.picture_pages == ()
    spoken = _words(_spoken(result.book))
    assert spoken == _words(" ".join([FIRST, FIRST, PAGES[0], LAST, LAST]))


def test_a_picture_cover_is_not_a_page_to_read(tmp_path: Path) -> None:
    pages = [_scan(), _text(FIRST), _text(FIRST), _text(LAST), _text(LAST)]
    book = read_book(build_pdf(tmp_path / "cover.pdf", pages))
    assert book.cover is not None and book.picture_pages == ()


def test_a_scan_with_a_text_stamp_is_refused_and_read_whole_with_ocr(tmp_path: Path) -> None:
    """A scan whose pages carry a stamp of real text is still a scan (pdf-PDF-14): refused
    without OCR, with every page to read, and read whole with it. The stamp's text layer
    isn't read on top of what the OCR model read."""
    path = build_pdf(tmp_path / "stamped.pdf", [_stamped() for _ in range(3)])
    with pytest.raises(ScannedPdfError) as caught:
        read_book(path)
    assert (caught.value.pages, caught.value.page_count) == ((0, 1, 2), 3)

    result = ocr.read_scan(
        path,
        caught.value.pages,
        root=tmp_path / "data",
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES)),
    )

    assert result.book is not None
    assert (result.book.warnings, result.book.picture_pages) == ((), ())
    assert _words(_spoken(result.book)) == _words(" ".join(PAGES))


def test_a_one_page_stamped_scan_is_named_and_offered_for_ocr_then_read_whole(
    tmp_path: Path,
) -> None:
    """A scan of one page (HathiTrust hands those out) has its stamp on no other page, so it
    isn't refused as a scan (#134). Its stamp is all the PDF's text, so the page is named, the
    cover too, and it's in ``Book.picture_pages``, so OCR is offered for it. Read with OCR,
    the page's own text is spoken and nothing is named any more."""
    path = build_pdf(tmp_path / "one.pdf", [_stamped()])
    book = read_book(path)
    assert book.cover is not None
    assert book.picture_pages == (0,)
    assert book.warnings == (
        "Page 1 is a picture with only a few lines of text at the edge. It may need OCR.",
    )
    assert _words(_spoken(book)) == _words(STAMP)  # the stamp is read, not dropped

    result = ocr.read_scan(
        path,
        book.picture_pages,
        root=tmp_path / "data",
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES[:1])),
    )

    assert result.book is not None
    assert (result.book.warnings, result.book.picture_pages) == ((), ())
    assert _words(_spoken(result.book)) == _words(PAGES[0])


def test_picture_pages_beside_a_picture_cover_are_named_then_read_in_page_order(
    tmp_path: Path,
) -> None:
    """A text PDF with a picture cover, a picture page and two stamped picture pages: the
    picture pages are named in the warnings (pdf-PDF-24) and listed for OCR, but not the
    cover. Read with OCR, every word comes in page order, and nothing is named any more."""
    pages = [_scan(), _text(FIRST), _scan(), _text(FIRST), _stamped(), _text(LAST)]
    pages += [_stamped(), _text(LAST)]
    path = build_pdf(tmp_path / "plates.pdf", pages)
    book = read_book(path)
    assert book.cover is not None
    assert book.picture_pages == (2, 4, 6)
    assert book.warnings == (
        "Page 3 is a picture with no text, so it wasn't read. It may need OCR.",
        "Pages 5 and 7 are pictures with only a few lines of text at the edge. They may need OCR.",
    )

    result = ocr.read_scan(
        path,
        book.picture_pages,
        root=tmp_path / "data",
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES)),
    )

    assert result.book is not None
    assert (result.book.warnings, result.book.picture_pages) == ((), ())
    expected = [FIRST, PAGES[0], FIRST, PAGES[1], LAST, PAGES[2], LAST]
    assert _words(_spoken(result.book)) == _words(" ".join(expected))


def test_cancel_keeps_the_pages_read_and_the_next_job_carries_on(tmp_path: Path) -> None:
    path = _all_scans(tmp_path)
    root = tmp_path / "data"
    control = ocr.ScanControl()

    def cancel_after_one(step: ocr.Progress) -> None:
        if step.done == 1:
            control.cancel()

    first = FakeReader(PAGES)
    stopped = ocr.read_scan(
        path,
        [0, 1, 2],
        root=root,
        progress=cancel_after_one,
        control=control,
        detector=FakeDetector(),
        reader=opens(first),
    )
    assert stopped.book is None and first.calls == 1
    assert ocr.cached_pages(root, path, [0, 1, 2]) == 1
    offer = ocr.make_offer(path, [0, 1, 2], 3, root=root, use_gpu=False, threads=4)
    assert offer.done == 1
    assert offer.seconds == pytest.approx(2 * seconds_per_page(threads=4, gpu=False))

    seen: list[ocr.Progress] = []
    second = FakeReader(PAGES[1:])
    resumed = ocr.read_scan(
        path,
        [0, 1, 2],
        root=root,
        progress=seen.append,
        control=ocr.ScanControl(),
        detector=FakeDetector(),
        reader=opens(second),
    )
    assert second.calls == 2  # page 1 came from the cache
    assert seen[0].done == 1
    assert resumed.book is not None
    assert _words(_spoken(resumed.book)) == _words(" ".join(PAGES))


def test_cancel_while_a_page_is_being_read_stops_without_an_error(tmp_path: Path) -> None:
    path = _all_scans(tmp_path)
    control = ocr.ScanControl()

    def stop_on_the_second(call: int) -> None:
        if call == 1:
            control.cancel()  # Cancel stops the server, so the read fails
            raise LlamaServerError("page 2: llama-server was stopped")

    result = ocr.read_scan(
        path,
        [0, 1, 2],
        root=tmp_path / "data",
        control=control,
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES, before=stop_on_the_second)),
    )
    assert result.book is None
    assert ocr.cached_pages(tmp_path / "data", path, [0, 1, 2]) == 1


def test_cancel_while_the_book_is_read_after_its_pages_stops_without_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel after the last page, while the whole book is read with them: the read stops
    before its next page, as the window's other reads do, and the pages stay cached."""
    path = _all_scans(tmp_path)
    control = ocr.ScanControl()
    asked: list[bool] = []

    def read_and_cancel(book: Path, **kwargs: Any) -> Any:
        control.cancel()
        cancelled = kwargs["cancelled"]
        asked.append(cancelled())
        return read_book(book, **kwargs)

    monkeypatch.setattr(ocr, "read_book", read_and_cancel)
    result = ocr.read_scan(
        path,
        [0, 1, 2],
        root=tmp_path / "data",
        control=control,
        detector=FakeDetector(),
        reader=opens(FakeReader(PAGES)),
    )
    assert result.book is None and asked == [True]
    assert ocr.cached_pages(tmp_path / "data", path, [0, 1, 2]) == 3


def test_a_server_failure_without_cancel_is_an_error(tmp_path: Path) -> None:
    def fail(call: int) -> None:
        raise LlamaServerError("page 1: llama-server failed part way through a reply")

    with pytest.raises(LlamaServerError, match="part way"):
        ocr.read_scan(
            _all_scans(tmp_path),
            [0, 1, 2],
            root=tmp_path / "data",
            control=ocr.ScanControl(),
            detector=FakeDetector(),
            reader=opens(FakeReader(PAGES, before=fail)),
        )


def test_a_page_read_only_in_part_keeps_its_text_and_is_named(tmp_path: Path) -> None:
    path = _all_scans(tmp_path)
    seen: list[ocr.Progress] = []
    result = ocr.read_scan(
        path,
        [0, 1, 2],
        root=tmp_path / "data",
        progress=seen.append,
        detector=FakeDetector(),
        reader=opens(LoopingReader(1)),  # page 2 loops every time it's read
    )
    assert result.unread == (1,) and seen[-1].unread == (1,)
    assert result.book is not None
    assert result.book.warnings[-1] == "Scanned page 2 couldn't be read cleanly."
    spoken = _spoken(result.book)
    assert "pennies" in spoken and "howl" in spoken and "and the" in spoken
    # Without accepting it, the library still refuses a page read only in part.
    pages = ocr.read_scan(
        path,
        [0, 1, 2],
        root=tmp_path / "data",
        detector=FakeDetector(),
        reader=opens(FakeReader([])),  # all three come from the cache
    )
    assert pages.unread == (1,)
    key = cache_key(path, ocr._settings())
    cache = OcrCache(cache_folder(tmp_path / "data", key), key)
    cached = {index: page for index in range(3) if (page := cache.get(index)) is not None}
    with pytest.raises(OcrProblem, match=r"\(page 2\)"):
        read_book(path, scanned=ScannedText(cached))


def _printed_page() -> PdfPage:
    """A page of printed type as a scan's picture has it: ink, with no text behind it."""
    return PageBuilder().ink_lines(12, y=PAGE_HEIGHT - 2 * MARGIN).page


_TWELVE = "\n".join(
    f"Printed line {number} of the page Heron took for a picture." for number in range(1, 13)
)


@pytest.mark.parametrize("readable", [True, False], ids=["read", "unreadable"])
def test_a_page_of_text_the_layout_model_took_for_a_picture_is_read(
    tmp_path: Path, readable: bool
) -> None:
    """Heron can take a faint or decorated page of text for a picture. Its printed lines are
    still found, and read as a box of their own, so nothing is lost. If the model can't read
    them either, the page is named as read only in part (on the command line, the banner and
    Done), never dropped without a word. A blank page it calls a picture has no ink, and
    isn't read or named."""
    path = build_pdf(tmp_path / "scan.pdf", [_scan(), _printed_page(), _scan()])
    picture = Region(Label.PICTURE, 0.6, 0, 0, PAGE_WIDTH, PAGE_HEIGHT)
    seen: list[ocr.Progress] = []
    middle = [_TWELVE] if readable else ["", "", "", ""]  # unreadable: every retry, and halves
    result = ocr.read_scan(
        path,
        [0, 1, 2],
        root=tmp_path / "data",
        progress=seen.append,
        detector=_by_page([[BODY], [picture], [BODY]]),
        reader=opens(FakeReader([PAGES[0], *middle, PAGES[2]])),
    )
    assert result.book is not None
    if readable:
        assert result.unread == () and result.book.warnings == ()
        assert _words(_spoken(result.book)) == _words(f"{PAGES[0]} {_TWELVE} {PAGES[2]}")
    else:
        assert result.unread == (1,) and seen[-1].unread == (1,)
        assert result.book.warnings == ("Scanned page 2 couldn't be read cleanly.",)
        assert _words(_spoken(result.book)) == _words(f"{PAGES[0]} {PAGES[2]}")

    (tmp_path / "blank").mkdir()
    blank = ocr.read_scan(
        _all_scans(tmp_path / "blank"),
        [0, 1, 2],
        root=tmp_path / "data",
        detector=_by_page([[BODY], [picture], [BODY]]),
        reader=opens(FakeReader([PAGES[0], PAGES[2]])),
    )
    assert blank.book is not None and (blank.unread, blank.book.warnings) == ((), ())


def test_a_page_the_layout_model_failed_on_is_read_whole_and_named(tmp_path: Path) -> None:
    result = ocr.read_scan(
        _all_scans(tmp_path),
        [0, 1, 2],
        root=tmp_path / "data",
        detector=_by_page([[BODY], RuntimeError("bad input"), [BODY]]),
        reader=opens(FakeReader(PAGES)),
    )
    assert result.book is not None and result.unread == ()
    assert result.book.warnings == (
        "Scanned page 2 was read as one block, as the layout model failed on it, so its text "
        "may be read out of order.",
    )
    assert _words(_spoken(result.book)) == _words(" ".join(PAGES))


def _by_page(pages: list[list[Region] | Exception]) -> Detector:
    """The layout model's stand-in, handing out each page's boxes in turn (or failing)."""

    class InTurn:
        def __init__(self) -> None:
            self.left = list(pages)

        def detect(self, page: Any, width: float, height: float) -> list[Region]:
            boxes = self.left.pop(0)
            if isinstance(boxes, Exception):
                raise boxes
            return boxes

    return InTurn()


def test_without_the_layout_model_ocr_is_refused_clearly(tmp_path: Path) -> None:
    with pytest.raises(OcrUnavailable, match="OCR add-on"):
        ocr.read_scan(_all_scans(tmp_path), [0, 1, 2], root=tmp_path / "data")


def test_pages_read_in_part_are_named_for_people() -> None:
    assert ocr.unread_warning([11]) == "Scanned page 12 couldn't be read cleanly."
    assert ocr.unread_warning([11, 95, 96]) == (
        "3 scanned pages couldn't be read cleanly: 12, 96 and 97."
    )
    assert ocr.unread_banner([11, 95, 96], 192) == (
        "Tomecast couldn't read all of the text cleanly on 3 of the 192 pages (12, 96 and 97), "
        "so some of it may be missing or garbled. Every other page is here."
    )
    assert "on 1 of the 10 pages (page 4)" in ocr.unread_banner([3], 10)
    assert ocr.layout_failed_warning([11, 95, 96]) == (
        "3 scanned pages were read as one block each, as the layout model failed on them, so "
        "their text may be read out of order: 12, 96 and 97."
    )
    assert ocr.page_list([1, 3, 4, 5]) == "pages 2 and 4–6"


# --- The server -------------------------------------------------------------------------------


def _on_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **env: str
) -> tuple[Path, ocr._Started]:
    monkeypatch.setattr(downloads, "is_installed", lambda asset, root: True)
    server = fake_server(tmp_path / "bin")
    where = Placement(server, "Vulkan0", "NVIDIA RTX PRO 1000")
    monkeypatch.setattr(llamacpp, "placement", lambda root, use_gpu, cancelled=None: where)
    record = tmp_path / "record.jsonl"
    monkeypatch.setenv("FAKE_RECORD", str(record))
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    return record, ocr._Started()


def _started_on(record: Path) -> list[str]:
    devices = []
    for line in record.read_text().splitlines():
        entry = json.loads(line)
        if "argv" in entry:
            devices.append(entry["argv"][entry["argv"].index("--device") + 1])
    return devices


def test_ocr_runs_on_the_card_the_voice_would_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, started = _on_card(tmp_path, monkeypatch, FAKE_PIECES='["So Della did it."]')
    with ocr.llama_reader(tmp_path, use_gpu=True, threads=2, started=started) as reader:
        read = reader.read(Crop(0, 1, 1, b"png"), max_tokens=64, temperature=0.0, guard=_never)
    assert read.text == "So Della did it."
    assert (started.card, started.warning) == ("NVIDIA RTX PRO 1000", None)
    assert _started_on(record) == ["Vulkan0"]
    assert not llamacpp._RUNNING  # stopped on the way out


def test_when_the_card_fails_ocr_runs_on_the_cpu_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record, started = _on_card(tmp_path, monkeypatch, FAKE_FAIL_START="card")
    with ocr.llama_reader(tmp_path, use_gpu=True, threads=2, started=started) as reader:
        read = reader.read(Crop(0, 1, 1, b"png"), max_tokens=64, temperature=0.0, guard=_never)
    assert read.text == "Hello."
    assert (started.card, started.warning) == ("", ocr.CARD_FAILED_NOTE)
    assert _started_on(record) == ["Vulkan0", "none"]
    assert not llamacpp._RUNNING


def test_when_the_card_wanted_can_t_be_placed_ocr_runs_on_the_cpu_and_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """placement() gave the CPU with a reason (the card didn't answer in time, say): the
    server starts on the CPU, and the reason is the job's warning, not silence."""
    record, started = _on_card(tmp_path, monkeypatch)
    where = Placement(fake_server(tmp_path / "cpu"), reason=llamacpp.CARD_NO_ANSWER_NOTE)
    monkeypatch.setattr(llamacpp, "placement", lambda root, use_gpu, cancelled=None: where)
    with ocr.llama_reader(tmp_path, use_gpu=True, threads=2, started=started) as reader:
        read = reader.read(Crop(0, 1, 1, b"png"), max_tokens=64, temperature=0.0, guard=_never)
    assert read.text == "Hello."
    assert (started.card, started.warning) == ("", llamacpp.CARD_NO_ANSWER_NOTE)
    assert _started_on(record) == ["none"]


def test_reading_on_the_cpu_instead_of_the_card_says_why_and_the_cpu_s_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The offer's time was the card's; once the CPU reads instead, the reason and the CPU's
    time are given, the time left counts at the CPU's pace, and every page is still read."""
    path = _all_scans(tmp_path)

    @contextlib.contextmanager
    def on_the_cpu(*args: Any, started: Any = None, **kwargs: Any) -> Iterator[FakeReader]:
        started.warning = llamacpp.CARD_NO_ANSWER_NOTE
        yield FakeReader(PAGES)

    monkeypatch.setattr(ocr, "llama_reader", on_the_cpu)
    said: list[ocr.Reading] = []
    seen: list[ocr.Progress] = []
    result = ocr.read_scan(
        path,
        [0, 1, 2],
        root=tmp_path / "data",
        use_gpu=True,
        threads=8,
        progress=seen.append,
        on_reading=said.append,
        detector=FakeDetector(),
    )
    cpu = seconds_per_page(threads=8)
    assert [(where.card, where.warning) for where in said] == [("", llamacpp.CARD_NO_ANSWER_NOTE)]
    assert said[0].seconds == pytest.approx(3 * cpu)
    assert seen[0].seconds_left == pytest.approx(3 * seconds_per_page(threads=8, gpu=True))
    assert seen[1].seconds_left == pytest.approx(2 * cpu)
    assert result.warning == llamacpp.CARD_NO_ANSWER_NOTE
    assert result.book is not None
    assert _words(_spoken(result.book)) == _words(" ".join(PAGES))


def test_cancel_stops_the_server_part_way_through_a_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = json.dumps(["word "] * 400)
    _, started = _on_card(tmp_path, monkeypatch, FAKE_PIECES=pieces, FAKE_DELAY="0.05")
    control = ocr.ScanControl()
    timer = threading.Timer(0.5, control.cancel)
    began = time.monotonic()
    with (
        pytest.raises(LlamaServerError, match="stopped"),
        ocr.llama_reader(
            tmp_path, use_gpu=True, threads=2, control=control, started=started
        ) as reader,
    ):
        timer.start()
        reader.read(Crop(0, 1, 1, b"png"), max_tokens=999, temperature=0.0, guard=_never)
    assert time.monotonic() - began < 10  # not the 20 s the whole reply takes
    assert not llamacpp._RUNNING


def test_a_cancel_before_the_server_starts_never_loads_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancel pressed just after Read the pages (or the window closing) as the server is about
    to start: it isn't started at all, on the card or on the CPU, so the job ends at once."""
    record, started = _on_card(tmp_path, monkeypatch)
    control = ocr.ScanControl()
    control.cancel()
    with (
        pytest.raises(LlamaServerError, match="was stopped"),
        ocr.llama_reader(tmp_path, use_gpu=True, threads=2, control=control, started=started),
    ):
        pass
    assert not record.exists()  # no server was started
    assert not llamacpp._RUNNING


def test_without_llama_cpp_ocr_is_refused_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llamacpp, "placement", lambda root, use_gpu, cancelled=None: None)
    reading = ocr.llama_reader(tmp_path, use_gpu=False, threads=2)
    with pytest.raises(OcrUnavailable, match=r"needs llama\.cpp"):
        reading.__enter__()


def _never(text: str) -> str | None:
    return None


def test_without_the_layout_extra_nothing_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "onnxruntime" else real(name)
    )
    why = ocr.layout_extra_missing()
    assert why == ocr.LAYOUT_EXTRA_MISSING.format(command=manifest.OCR_ADDON.install_extra)
    # The command that keeps uv's Python and this release, as the layout pass gives it.
    assert "uv tool install --managed-python --python 3." in why
    assert "'tomecast[layout]>=" in why

    def never(*args: object, **kwargs: object) -> bool:
        raise AssertionError("asked to download")

    with pytest.raises(OcrUnavailable, match=r"tomecast\[layout\]"):
        ocr.prepare(tmp_path, False, consent=never)
