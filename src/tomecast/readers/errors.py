"""The errors readers raise for a file they can't read."""

from __future__ import annotations

from collections.abc import Sequence


class InvalidEbookError(ValueError):
    """Raised when a file can't be read as the book format it claims to be, or can't be read
    completely."""


class ScannedPdfError(InvalidEbookError):
    """Raised for a PDF that is a scan: its pages are pictures with no text layer, so only OCR
    can read them. ``pages`` lists those pages (0-based), so the OCR add-on can say how long
    reading them takes; ``page_count`` is how many pages the PDF has."""

    def __init__(self, message: str, pages: Sequence[int], page_count: int = 0) -> None:
        super().__init__(message)
        self.pages = tuple(pages)
        self.page_count = page_count or len(self.pages)
