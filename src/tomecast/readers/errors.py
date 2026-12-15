"""The error every reader raises for a file it can't read."""

from __future__ import annotations


class InvalidEbookError(ValueError):
    """Raised when a file can't be read as the book format it claims to be, or can't be read
    completely."""


def naming_the_book(message: str, name: str) -> str:
    """A reader's ``message`` about the book file ``name``, so that it names the book.

    Most messages start with the file's name ("alice.epub isn't an EPUB: it's not a zip file").
    One about a file inside the book names only that file ("OEBPS/c1.xhtml is too large to read
    safely"), and one about the book as a whole may name nothing ("it's DRM-protected, …"):
    those get "couldn't read alice.epub:" first. The window and the command line both use it.
    """
    message = message.strip()
    return message if name in message else f"couldn't read {name}: {message}"
