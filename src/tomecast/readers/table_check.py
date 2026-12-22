"""Whether a table read by OCR has all the letters printed in its box.

MiniCPM-OCR can stop early in a table, most of all in a ruled one with blank cells: it writes
the heading and a row or two, and ends its reply as if that were all. A count of characters
for the size of the box can't tell, because a table is mostly white. So the letters printed in
the box are counted from the ink (:func:`printed_letters`), line by line, with the table's
rules taken out, and the reply is held against them (:func:`table_short`). A cell whose text
runs over several printed lines is one row in the reply, so the letters are compared first,
and the rows only where each one read is a printed line. Pure functions, no model.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence

# A stretch of ink this long (points) along a row or a column is one of the table's rules, not
# a letter's stroke. RULE_PIECE: a piece of ink thinner than this (points) is what noise or a
# skewed scan left of a rule.
RULE = 18.0
RULE_PIECE = 0.75
# A piece of ink is a letter if it's LETTER points tall or more and LETTER_SHARE of the usual
# height or more; from MARK_SHARE up, only if it isn't narrow as well, as a comma is. (The
# usual height can be a capital's or a digit's; a small letter is about 0.65 of that. A
# contents page's leader dots, with a scan's noise on them, come to about half.)
LETTER = 2.0
LETTER_SHARE = 0.7
MARK_SHARE = 0.6
# Two pieces no more than JOIN points apart are one letter printed in pieces (thin strokes break
# in a scan), if they're no wider together than JOINED times the usual height.
JOIN = 0.5
JOINED = 1.2
# A pixel of a table is ink if it's darker than this share of the paper's brightness. Lighter
# than for a line of text: thin type in a scan breaks up into pieces otherwise, and each would
# be a letter. Letters that run together instead make the count low, which flags nothing.
INK = 0.7
# A table is short if its reply has fewer than TABLE_SHARE of the letters printed. Measured on
# RTX 3090 replies for 315 tables, contents pages, forms and indexes, digital and scanned: every
# whole read came to 0.92 or more, and those that lost rows or cells to 0.89 or less, nearly all
# under a half (the ones over TABLE_SHARE fail by their rows).
TABLE_SHARE = 0.85
# A row read is a printed line if their letters differ by no more than ROW_SHARE of the line's,
# or ROW_LETTERS.
ROW_SHARE = 0.2
ROW_LETTERS = 2
# With fewer letters printed than this, there's too little to go by.
FEWEST_LETTERS = 8

_INK = re.compile(rb"\x01+")
# Marks too small to be counted as letters from the ink, so they aren't counted in a reply.
_SMALL_MARKS = frozenset(
    ".,;:'\"`*^_=~|\u00b0\u00b7\u2032\u2026\u2018\u2019\u201c\u201d-\u2010\u2011\u2013\u2014\u2212"
)


def printed_letters(rows: Sequence[bytes], scale: float) -> list[int]:
    """How many letters each printed line of a box has, top to bottom, not counting stops,
    commas and dashes. ``rows`` are the box's rows of pixels, a byte a pixel, 1 for ink;
    ``scale`` is pixels per point. Letters that touch count as one, and one printed in pieces
    as several, so the counts are close, not exact."""
    if not rows or not rows[0]:
        return []
    pieces = [
        (x0, y0, x1, y1)
        for x0, y0, x1, y1 in _pieces(_without_rules(rows, max(2, round(RULE * scale))))
        if y1 - y0 >= LETTER * scale and x1 - x0 >= RULE_PIECE * scale
    ]
    if not pieces:
        return []
    usual = statistics.median(y1 - y0 for _, y0, _, y1 in pieces)
    letters = sorted(
        (y0, y1, x0, x1)
        for x0, y0, x1, y1 in pieces
        if y1 - y0 >= LETTER_SHARE * usual
        or (y1 - y0 >= MARK_SHARE * usual and x1 - x0 >= 0.6 * (y1 - y0))
    )
    lines: list[list[tuple[int, int]]] = []  # each line's letters: (first column, end)
    foot = 0.0  # how far down the line so far goes
    for top, bottom, x0, x1 in letters:
        if not lines or (top + bottom) / 2 > foot:
            lines.append([])
            foot = bottom
        lines[-1].append((x0, x1))
    return [_joined(sorted(line), JOIN * scale, JOINED * usual) for line in lines]


def _joined(pieces: Sequence[tuple[int, int]], gap: float, widest: float) -> int:
    """How many letters a line's ``pieces`` of ink (left to right) are: pieces no more than
    ``gap`` apart are one letter, up to ``widest`` across."""
    count = 0
    start, end = 0, 0
    for x0, x1 in pieces:
        if count and x0 - end <= gap and x1 - start <= widest:
            end = max(end, x1)
        else:
            count += 1
            start, end = x0, x1
    return count


def table_short(text: str, printed: Sequence[int]) -> str | None:
    """Why ``text``, read in a table with ``printed`` letters on each of its lines
    (:func:`printed_letters`), is missing some of it, or ``None``.

    It's short if it has fewer than :data:`TABLE_SHARE` of the letters printed. The rest looks
    at rows, and only where the rows read are the lines printed, letter for letter or nearly
    (:data:`ROW_SHARE`). It's short if there are printed lines after the last row, even a week's
    last day with blank cells beside it, unless the reply has their letters too (the end of the
    last row's text, run over). One or two letters there can be what a skewed scan left of the
    table's last rule, so they don't count. And it's short if there's a
    row for each line but one row has too few letters (a cell left out), while most have all
    of theirs. Where cells run over several lines, the rows read aren't the lines printed, and
    only the letters are compared."""
    total = sum(printed)
    if total < FEWEST_LETTERS:
        return None
    rows = [count for line in text.splitlines() if (count := _letters(line))]
    read = sum(rows)
    if read < TABLE_SHARE * total:
        return f"it left out part of a table ({read} of about {total} letters)"
    near = [
        abs(row - line) <= max(ROW_LETTERS, ROW_SHARE * line)
        for row, line in zip(rows, printed, strict=False)
    ]
    unread = sum(printed[len(rows) :])
    if 2 * (total - read) > unread > ROW_LETTERS and all(near):
        return f"it stopped early in a table ({len(rows)} of {len(printed)} rows)"
    if len(rows) == len(printed) and 2 * sum(near) > len(near):
        for number, (row, line) in enumerate(zip(rows, printed, strict=True)):
            if row < line and not near[number]:
                return f"it left out part of a table's row {number + 1} ({row} of {line} letters)"
    return None


def _letters(line: str) -> int:
    return sum(not char.isspace() and char not in _SMALL_MARKS for char in line)


def _without_rules(rows: Sequence[bytes], longest: int) -> list[bytes]:
    """``rows`` with every stretch of ink of ``longest`` pixels or more, along a row or a
    column, taken out."""
    width = len(rows[0])
    ink = b"".join(rows)
    kept = bytearray(ink)
    rule = re.compile(rb"\x01{%d,}" % longest)
    for number in range(len(rows)):
        for match in rule.finditer(ink, number * width, (number + 1) * width):
            kept[match.start() : match.end()] = bytes(match.end() - match.start())
    for column in range(width):
        for match in rule.finditer(ink[column::width]):
            begin, end = match.span()
            kept[column + begin * width : column + end * width : width] = bytes(end - begin)
    return [bytes(kept[start : start + width]) for start in range(0, len(kept), width)]


def _pieces(rows: Sequence[bytes]) -> list[tuple[int, int, int, int]]:
    """Each piece of touching ink in ``rows``, as a box (x0, y0, x1, y1)."""
    boxes: list[list[int]] = []
    parent: list[int] = []

    def root(piece: int) -> int:
        while parent[piece] != piece:
            parent[piece] = parent[parent[piece]]
            piece = parent[piece]
        return piece

    above: list[tuple[int, int, int]] = []  # the row before: (first column, end, piece)
    for y, row in enumerate(rows):
        here: list[tuple[int, int, int]] = []
        first = 0
        for match in _INK.finditer(row):
            begin, end = match.span()
            while first < len(above) and above[first][1] < begin:
                first += 1
            touching = first
            piece = -1
            while touching < len(above) and above[touching][0] <= end:
                other = root(above[touching][2])
                touching += 1
                if piece < 0:
                    piece = other
                elif other != piece:
                    parent[other] = piece
                    mine, theirs = boxes[piece], boxes[other]
                    mine[0], mine[1] = min(mine[0], theirs[0]), min(mine[1], theirs[1])
                    mine[2], mine[3] = max(mine[2], theirs[2]), max(mine[3], theirs[3])
            if piece < 0:
                piece = len(boxes)
                parent.append(piece)
                boxes.append([begin, y, end, y + 1])
            else:
                box = boxes[piece]
                box[0], box[2], box[3] = min(box[0], begin), max(box[2], end), y + 1
            here.append((begin, end, piece))
        above = here
    return [
        (box[0], box[1], box[2], box[3])
        for piece, box in enumerate(boxes)
        if parent[piece] == piece
    ]
