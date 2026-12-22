"""MiniCPM-OCR's table markup, turned into plain rows. No model runs.

The replies are real ones, from public domain books and US government reports: NIST SP 800-63-3,
USGS Fact Sheet 2022-3001, and L. E. Dickson's algebra (Gutenberg 29785).
"""

from __future__ import annotations

import re

import pytest

from tomecast.ocr_latex import plain_text
from tomecast.ocr_tables import plain_rows, untagged

_TAGS = re.compile(r"</?(?:[a-z]cel|[cr]hed|corn|srow|nl|otsl)>")

USGS = (
    "<otsl><fcel>Metric<fcel>Definition and interpretation<fcel>Possible range; Interpretation"
    "<fcel>Observed range<nl><fcel>Mapped IAG output type\u2014Continuous Percent cover "
    "(0\u2013100%), abundance, biomass<lcel><lcel><lcel><nl><fcel>nMAE and nRMSE<fcel>nMAE or "
    "nRMSE are rescaled to make the measures comparable across studies by normalizing them to "
    "range from 0 (perfect fit) to 1 (no better than random chance).<fcel>0\u20131; smaller is "
    "better<fcel>0.130\u20130.700<nl><fcel>Mapped IAG output type\u2014Categorical Occurrence "
    "(absent = 0, present = 1), or binned data (example: >10% cover = 1, <10% cover = 0)"
    "<lcel><lcel><lcel><nl></otsl>"
)
NIST_LEVELS = (
    "Assurance Level<lcel><lcel><lcel><nl><fcel>Impact Categories<fcel>1<fcel>2<fcel>3<nl>"
    "<fcel>Financial loss or agency liability<fcel>Low<fcel>Mod<fcel>High<nl>"
    "<fcel>Personal Safety<fcel>N/A<fcel>Low<fcel>Mod/High<nl>"
)
NIST_CHANGES = (
    "<otsl><fcel>Date<fcel>Type<fcel>Change<fcel>Location<nl><fcel>2017-12-01<fcel>Editorial"
    "<fcel>Removed the term \u2018cryptographic\u2019 from the AAL3 description.<fcel>Executive "
    "Summary<nl><ecel><fcel>Editorial<fcel>Updated reference to Risk Management Framework"
    "<fcel>\u00a75<nl></otsl>"
)
NIST_TERMS = (
    "Abbreviation\tTerm<nl>>N/A\tNot Applicable<nl>>NARA\tNational Archives and Records "
    "Administration<nl>>OMB\tOffice of Management and Budget<nl>\tRA\tRegistration Authority<nl>"
    ">SA&A\tSecurity Authorization & Accreditation<nl>"
)
DICKSON = "<otsl><fcel>x<fcel>Signs<fcel>Variations<nl><fcel>-1<fcel>- - + +<fcel>1<nl></otsl>"


@pytest.mark.parametrize(
    ("reply", "rows"),
    [
        (
            NIST_LEVELS,
            [
                "Assurance Level.",
                "Impact Categories, 1, 2, 3.",
                "Financial loss or agency liability, Low, Mod, High.",
                "Personal Safety, N/A, Low, Mod/High.",
            ],
        ),
        (
            NIST_CHANGES,
            [
                "Date, Type, Change, Location.",
                # The cell's own full stop is its pause: no comma after it.
                "2017-12-01, Editorial, Removed the term \u2018cryptographic\u2019 from the AAL3 "
                "description. Executive Summary.",
                "Editorial, Updated reference to Risk Management Framework, \u00a75.",
            ],
        ),
        (
            NIST_TERMS,
            [
                "Abbreviation, Term.",
                "N/A, Not Applicable.",
                "NARA, National Archives and Records Administration.",
                "OMB, Office of Management and Budget.",
                "RA, Registration Authority.",
                "SA&A, Security Authorization & Accreditation.",
            ],
        ),
        (DICKSON, ["x, Signs, Variations.", "-1, - - + +, 1."]),
        # Tags with no <otsl>, on some of the rows only.
        (
            "Day Oats Hay Coal\nMonday 4<ecel><ecel><ecel>\nTuesday 5<ecel>2",
            ["Day Oats Hay Coal", "Monday 4.", "Tuesday 5, 2."],
        ),
        # The rest of the format: cells merged upward and both ways, headings, a section's row.
        (
            "<otsl><corn><ched>Hay<ched>Oats<nl><srow>Horses<lcel><lcel><nl><rhed>Monday"
            "<fcel>4<fcel>5<nl><ucel><xcel><fcel>6<nl></otsl>",
            ["Hay, Oats.", "Horses.", "Monday, 4, 5.", "6."],
        ),
        # Upright rules the model drew inside a marked row.
        ("<fcel>Year | Born<nl><fcel>1601 | 4<nl>", ["Year, Born.", "1601, 4."]),
        # Text around a table keeps its lines.
        (
            "TABLE 4\n<otsl><fcel>Hay<fcel>5<nl></otsl>\nSold in June.",
            ["TABLE 4", "Hay, 5.", "Sold in June."],
        ),
    ],
)
def test_table_markup_becomes_a_line_a_row(reply: str, rows: list[str]) -> None:
    read = plain_rows(reply)
    assert [line for line in read.text.split("\n") if line] == rows
    assert read.unknown == () and read.problem is None


@pytest.mark.parametrize("reply", [USGS, NIST_LEVELS, NIST_CHANGES, NIST_TERMS, DICKSON])
def test_every_cell_s_words_are_kept_in_order_and_never_fuse(reply: str) -> None:
    def words(text: str) -> list[str]:
        return re.findall(r"[^\W_]+", text)

    said = plain_text(plain_rows(reply).text).text
    assert words(said) == words(_TAGS.sub(" ", reply))
    assert _TAGS.search(said) is None


def test_a_cell_s_own_brackets_stay() -> None:
    """The USGS table's ">10% cover = 1, <10% cover = 0" isn't markup, and nor is a first cell
    of ">10" after a row's end, in a table without the stray ">"."""
    assert "(example: >10% cover = 1, <10% cover = 0)" in plain_rows(USGS).text
    ages = "<fcel>Age<fcel>Men<nl>>10<fcel>4<nl>>20<fcel>5<nl>"
    assert plain_rows(ages).text == "Age, Men.\n>10, 4.\n>20, 5."


def test_latex_in_a_cell_is_read_as_anywhere() -> None:
    """Emch's tables of cos x (Gutenberg 13692): a fraction and an overline in a cell."""
    reply = (
        "<fcel>.2<fcel>0.9801\\( \\overline{0} \\)<fcel>1987<nl>"
        "<fcel>\\( \\frac{1}{2}\\pi \\)<fcel>0000<fcel>10017<nl>"
    )
    rows = plain_rows(reply)
    assert rows.text.count("\\(") == 2  # left for plain_text
    said = plain_text(rows.text)
    assert said.problem is None and "\\" not in said.text
    first, second = said.text.split("\n")
    assert first.startswith(".2, 0.9801") and first.endswith("1987.")
    assert "\u00bd" in second and second.endswith("0000, 10017.")


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Let a < b, and b > c.\nThen a<b still.",
        "Press <b>Enter</b>, or <Ctrl>.",
        "He wrote <sic> beside it, and <shed> and <grow> in the margin.",
        "Columns\tparted\tby tabs with no markup",
        "Year | Born | Died",
        # A book about the format prints its tags as words.
        "The <fcel> tag marks a cell with text, and <nl> ends a row (see <otsl>).",
        "a list of <nl>-separated rows",
    ],
)
def test_text_that_isn_t_table_markup_is_kept_as_it_is(text: str) -> None:
    read = plain_rows(text)
    assert read.text == text and read.problem is None


@pytest.mark.parametrize(
    ("reply", "text", "named"),
    [
        ("<fcel>Hay<bcel>Oats<nl>", "Hay, Oats.", "<bcel>"),
        ("Hay<zcel>Oats", "Hay, Oats.", "<zcel>"),
        ("<fcel>Hay<nl><fcel>Oats<fce", "Hay.\nOats.", "<fce"),
        ("<fcel>Hay<nl>fcel>Oats<nl>", "Hay.\nOats.", "fcel>"),
    ],
)
def test_markup_the_format_doesn_t_have_is_taken_out_and_named(
    reply: str, text: str, named: str
) -> None:
    read = plain_rows(reply)
    assert [" ".join(line.split()) for line in read.text.split("\n")] == text.split("\n")
    assert read.unknown == (named,)
    assert read.problem == f"it wrote table markup that isn't known ({named})"


def test_a_table_s_blank_cells_are_silent() -> None:
    assert plain_rows("<otsl><ecel><ecel><nl><fcel>Hay<ecel><nl></otsl>").text == "Hay."
    assert plain_rows("<otsl><ecel><ecel><nl></otsl>").text == ""


def test_the_loop_guard_sees_a_mark_for_each_tag() -> None:
    assert untagged("<fcel>Hay<ecel><ecel><nl>") == "|Hay|||"
    assert untagged("a < b and\n<b>c") == "a < b and\n<b>c"
