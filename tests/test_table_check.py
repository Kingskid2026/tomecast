"""Counting a table's letters from its ink, and holding a reply against them. No model runs."""

from __future__ import annotations

from table_pictures import drawn_table, ink

from tomecast.readers.table_check import printed_letters, table_short

SCALE = 2.0
# A week of fodder, with blank cells: what MiniCPM-OCR stopped early in.
LEDGER = [
    ["Day", "Oats", "Hay", "Coal"],
    ["Monday", "14", "", ""],
    ["Tuesday", "", "22", ""],
    ["Wednesday", "", "", "7"],
    ["Thursday", "", "5", ""],
    ["Friday", "", "", ""],
]
LEDGER_LETTERS = [14, 8, 9, 10, 9, 6]


def _said(lines: list[list[str]]) -> str:
    return "\n".join(", ".join(cell for cell in line if cell) + "." for line in lines)


def test_letters_are_counted_line_by_line_without_the_rules() -> None:
    assert printed_letters(ink(drawn_table(LEDGER)), SCALE) == LEDGER_LETTERS
    assert printed_letters(ink(drawn_table(LEDGER, ruled=False)), SCALE) == LEDGER_LETTERS
    assert printed_letters(ink(drawn_table([["", ""], ["", ""]])), SCALE) == []
    assert printed_letters([], SCALE) == []


def test_specks_and_letters_in_pieces_are_not_letters_of_their_own() -> None:
    rows = drawn_table([["Hay", ""]], ruled=False)
    speck = [list(row) for row in rows]
    speck[18][300:302] = "##"  # a comma-sized mark
    assert printed_letters(ink(["".join(row) for row in speck]), SCALE) == [3]
    # A thin stroke broke in the scan: a letter 6 pixels wide with a white column in it.
    broken = [row[:10] + "." + row[11:] for row in rows]
    assert printed_letters(ink(broken), SCALE) == [3]


def test_a_whole_table_isn_t_short() -> None:
    assert table_short(_said(LEDGER), LEDGER_LETTERS) is None
    # A letter or two misread, or two that touch in the ink, change nothing.
    assert table_short(_said(LEDGER).replace("Oats", "Oat"), LEDGER_LETTERS) is None
    assert table_short(_said(LEDGER), [13, 8, 7, 10, 8, 6]) is None


def test_a_reply_that_stopped_early_is_short() -> None:
    assert table_short(_said(LEDGER[:2]), LEDGER_LETTERS) == (
        "it left out part of a table (22 of about 56 letters)"
    )
    assert table_short("", LEDGER_LETTERS) is not None


def test_a_last_row_of_few_letters_is_missed() -> None:
    """Five rows of six: 89% of the letters, more than a good read can have, but each row read
    is a printed line and one is left."""
    assert table_short(_said(LEDGER[:-1]), LEDGER_LETTERS) == (
        "it stopped early in a table (5 of 6 rows)"
    )


def test_what_a_skewed_scan_leaves_of_the_last_rule_is_not_a_row() -> None:
    assert table_short(_said(LEDGER), [*LEDGER_LETTERS, 2]) is None


def test_a_row_with_a_cell_left_out_is_short() -> None:
    lines = [["Kate King", "absent"], ["Ruth Foster", "present"], ["Alice Brown", "present"]]
    printed = [14, 17, 17]
    assert table_short(_said(lines), printed) is None
    assert table_short(_said([["Kate King", ""], *lines[1:]]), printed) == (
        "it left out part of a table's row 1 (8 of 14 letters)"
    )


def test_cells_that_run_over_several_lines_aren_t_rows_left_out() -> None:
    """A row whose cell is printed over three lines is one row of the reply: the letters are
    all there, and the rows can't be held against the lines."""
    printed = printed_letters(
        ink(
            drawn_table(
                [
                    ["Change", "Location"],
                    ["Added definitions for", "Appendix A"],
                    ["manageability and", ""],
                    ["predictability", ""],
                    ["Fixed wording", "Part 5"],
                ],
                ruled=False,
            )
        ),
        SCALE,
    )
    assert len(printed) == 5
    whole = (
        "Change, Location.\nAdded definitions for manageability and predictability, Appendix A."
        "\nFixed wording, Part 5."
    )
    assert table_short(whole, printed) is None
    assert table_short("Change, Location.\nAdded definitions for", printed) is not None


def test_a_box_with_next_to_no_letters_has_too_little_to_go_by() -> None:
    assert table_short("", [3, 4]) is None
