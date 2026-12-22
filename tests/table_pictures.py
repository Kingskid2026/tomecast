"""Tables drawn as pixels, for the tests that count a table's letters from its ink. ``#`` is ink.

Each letter is a solid mark 6 pixels wide and 12 tall, 3 apart (3 x 6 points at the scale pages
are drawn at), so a printed line has as many marks as its text has letters."""

from __future__ import annotations

from collections.abc import Sequence

LETTER_WIDE, LETTER_TALL, STEP = 6, 12, 9


def drawn_table(
    lines: Sequence[Sequence[str]],
    *,
    column: int = 200,
    row: int = 28,
    ruled: bool = True,
) -> list[str]:
    """``lines`` of cells as rows of pixels. Each printed line is ``row`` pixels tall, with a
    rule above and below it and beside every cell if ``ruled``. A cell that runs over is given
    as more lines, with "" in the cells beside it."""
    columns = max(len(cells) for cells in lines)
    width, height = columns * column + 1, len(lines) * row + 1
    pixels = [["."] * width for _ in range(height)]
    for number, cells in enumerate(lines):
        for at, cell in enumerate(cells):
            for place, letter in enumerate(cell):
                if letter == " ":
                    continue
                left, top = at * column + 8 + place * STEP, number * row + 8
                assert left + LETTER_WIDE < (at + 1) * column, f"{cell!r} is too long to draw"
                for y in range(top, top + LETTER_TALL):
                    pixels[y][left : left + LETTER_WIDE] = "#" * LETTER_WIDE
    if ruled:
        for y in range(0, height, row):
            pixels[y] = ["#"] * width
        for x in range(0, width, column):
            for line in pixels:
                line[x] = "#"
    return ["".join(line) for line in pixels]


def ink(rows: Sequence[str]) -> list[bytes]:
    """The same picture a byte a pixel, 1 for ink, as the letters are counted."""
    return [bytes(char == "#" for char in row) for row in rows]
