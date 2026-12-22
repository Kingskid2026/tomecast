"""MiniCPM-OCR's table markup, as plain rows.

MiniCPM-OCR often writes a table as OTSL, the table markup of Docling's DocTags: a tag before
each cell and one at the end of each row. The tags are plain characters in its reply, not
special tokens. It writes three forms:

- whole: ``<otsl><fcel>Metric<fcel>Range<nl><ecel><fcel>0-1<nl></otsl>``;
- without the outer tags, and without the first cell's:
  ``Assurance Level<lcel><lcel><nl><fcel>Impact<fcel>1<fcel>2<nl>``, or only on some of the
  rows: ``Day Oats Hay\\nMonday 4<ecel><ecel>``;
- cells parted by tabs, and a stray ">" after each row's end:
  ``Abbreviation<TAB>Term<nl>>N/A<TAB>Not Applicable<nl>>NARA...``.

Text prep and the voice would read the tags out, and the words on either side of one would run
together. So every reply goes through :func:`plain_rows` before its LaTeX is read
(:class:`tomecast.llama_ocr.LlamaOcrReader`), and so does a page an older build saved in the
OCR cache (:class:`tomecast.readers.scanned.OcrCache`). Every cell's text is kept, in order.
Pure functions, no model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# The format's tags: a cell with text, an empty one, one merged with the cell to its left,
# above it or both, a column's, a row's and a corner's heading, a section's row, the end of a
# row, and the table itself.
_CELLS = ("fcel", "ecel", "lcel", "ucel", "xcel", "ched", "rhed", "corn", "srow")
_ROW_END = "nl"
_TABLE = "otsl"
_KNOWN = frozenset((*_CELLS, _ROW_END, _TABLE))
# A tag, opening or closing: one of the format's, or one that isn't but is spelled like them
# ("<bcel>"), and isn't a word in angle brackets ("<shed>", "<grow>").
_TAG = re.compile(
    rf"</?({'|'.join((*_CELLS, _ROW_END, _TABLE))}"
    r"|(?!shed|[bcgptv]row)[a-z](?:cel|hed|row))/?>"
)
# A tag a reply that stopped in the middle of one ends in ("Monday 4<fce").
_CUT_TAG = re.compile(r"</?([a-z]{1,4})\Z")
# A tag's name with a bracket missing ("fcel>Hay", "<fcel Hay"). None of these is a word.
_BROKEN_TAG = re.compile(rf"</?(?:[fleux]cel|{_TABLE})\b|\b(?:[fleux]cel|{_TABLE})/?>")
# What stands against a tag printed as a word: "(<fcel>)", "the <nl>-separated list".
_BEFORE_WORD = frozenset("([{\"'\u2018\u201c-/")
_AFTER_WORD = frozenset(".,;:!?)]}\"'\u2019\u201d-/")
_UPRIGHT = re.compile(r"(?:^|(?<=\s))\|(?=\s|$)")
_ENDS_CLAUSE = re.compile(r"[.,;:!?\u2026][\"'\u2019\u201d)\]]*\Z")


@dataclass(frozen=True, slots=True)
class PlainRows:
    """A reply with its table markup turned into rows of text, and the markup that isn't the
    format's (``unknown``), which was taken out."""

    text: str
    unknown: tuple[str, ...] = ()

    @property
    def problem(self) -> str | None:
        """Why the text may be garbled, if there was markup the format doesn't have (names up
        to three), else ``None``."""
        if not self.unknown:
            return None
        return f"it wrote table markup that isn't known ({', '.join(self.unknown[:3])})"


def plain_rows(reply: str) -> PlainRows:
    """``reply`` with the table markup MiniCPM-OCR wrote turned into plain rows.

    Each row is a line of its own: its cells' text with a comma between them, and a full stop
    at its end, so words in two cells never run together, the voice pauses between cells, and
    one row isn't read on into the next. A cell or row that ends in a mark of its own gets no
    second one. Empty and merged cells say nothing. A line with no markup in it, before or
    after the rows, stays as the model wrote it.

    A tag that isn't the format's but is spelled like one of its own ("<bcel>") is taken for a
    cell's and named in ``unknown``. So is a tag with a bracket missing, or cut off by the end
    of the reply.

    Only markup is changed. Any other "<" stays ("a < b", "<b>"), and so does a tag a book
    prints as a word ("the <fcel> tag marks a cell"): the model puts no space around a tag, so
    a reply whose every tag stands apart, as a word does, is returned as it is.
    """
    if "<" not in reply or not _has_markup(reply):
        return PlainRows(reply)
    unknown: list[str] = []
    cut = _CUT_TAG.search(reply)
    if cut is not None and any(name.startswith(cut.group(1)) for name in _KNOWN):
        unknown.append(cut.group())
        reply = reply[: cut.start()]
    # The ">" the model puts after a row's end is stray only if a letter follows one: in a
    # table without it, a row's first cell may be ">10".
    stray = re.search(rf"<{_ROW_END}>>[^\W\d_]", reply) is not None
    rows = _Rows()
    end = 0
    for match in _TAG.finditer(reply):
        rows.text(reply[end : match.start()])
        end = match.end()
        name = match.group(1)
        if name not in _KNOWN:
            unknown.append(match.group())
        rows.tag(name)
        if name == _ROW_END and stray and reply.startswith(">", end):
            end += 1
    rows.text(reply[end:])
    rows.end_row()

    def broken(match: re.Match[str]) -> str:
        unknown.append(match.group())
        return " "

    plain = _BROKEN_TAG.sub(broken, "\n".join(rows.lines))
    return PlainRows(plain, tuple(dict.fromkeys(unknown)))


def untagged(reply: str) -> str:
    """``reply`` so far with a "|" for each tag, for the loop guard: the tags aren't text, so
    they don't count toward what the box can hold, and a row of blank cells isn't the model
    repeating itself (it is after as many as the guard allows of any mark)."""
    return _TAG.sub("|", reply) if "<" in reply else reply


class _Rows:
    """The rows of a reply, built tag by tag."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.cells: list[str] = []  # the row so far
        self.marked = False  # whether it has a tag in it
        self.closed = False  # whether a tag has just ended a row: what's left of its line isn't one

    def text(self, piece: str) -> None:
        """Add the text between two tags. Tabs part cells too, and a line's end ends a row."""
        first, *rest = piece.split("\n")
        self.cells += first.split("\t")
        for line in rest:
            self.end_row()
            self.cells = line.split("\t")

    def tag(self, name: str) -> None:
        """Add a tag. Each one ends the cell before it."""
        if name == _TABLE:
            if self.marked or any(cell.strip() for cell in self.cells):
                self.end_row()
            self.cells = []
            self.closed = True
        elif name == _ROW_END:
            self.marked = True
            self.end_row()
            self.closed = True
        else:
            self.marked = True

    def end_row(self) -> None:
        if self.marked or len(self.cells) > 1:
            if row := _row(self.cells):
                self.lines.append(row)
        elif self.cells != [""] or not self.closed:
            self.lines += self.cells
        self.cells, self.marked, self.closed = [], False, False


def _row(cells: list[str]) -> str:
    """A row's cells as a line of text, "" if they're all empty."""
    row = ""
    # The model draws some tables' upright rules as well, with a space on each side.
    parts = (part for cell in cells for part in _UPRIGHT.split(cell))
    for cell in (part.strip() for part in parts):
        if cell and row:
            row += " " if _ENDS_CLAUSE.search(row[-8:]) else ", "
        row += cell
    return row if not row or _ENDS_CLAUSE.search(row[-8:]) else f"{row}."


def _has_markup(reply: str) -> bool:
    """Whether a tag in ``reply`` is markup, not a word the book prints: one with the text or
    another tag right against it. One that isn't the format's counts only if it's a cell's
    ("<bcel>")."""
    for match in _TAG.finditer(reply):
        name = match.group(1)
        if name not in _KNOWN and not name.endswith("cel"):
            continue
        before = reply[match.start() - 1 : match.start()]
        after = reply[match.end() : match.end() + 1]
        if (before and not before.isspace() and before not in _BEFORE_WORD) or (
            after and not after.isspace() and after not in _AFTER_WORD
        ):
            return True
    return False
