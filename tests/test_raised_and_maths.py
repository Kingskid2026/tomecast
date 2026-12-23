"""Raised numbers, formulas and contents titles: what's drawn above, below or on another line
must never run into the number or word beside it, in any format, and nothing may be lost.

Before, "10" and a raised "6" were read "one hundred six" from a DOCX or an FB2, a formula's
half was read "twelve", and a contents entry with a line break lost the space there.
"""

from __future__ import annotations

import re
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from epub_factory import NavPoint, Page, build_epub
from format_factory import fb2_document

from tomecast.book import Book
from tomecast.cleanup import clean
from tomecast.convert import plan_chunks
from tomecast.readers import read_book

MATH = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'


def spoken(book: Book) -> str:
    """The words planned for the voice."""
    plan = plan_chunks(clean(book).book, 400)
    return " ".join(chunk.text for chapter in plan for chunk in chapter)


def read_text(book: Book) -> str:
    return " ".join(paragraph for chapter in book.chapters for paragraph in chapter.paragraphs)


def letters(text: str) -> str:
    """The text's letters and digits, in order: a gap may be added, never a character lost."""
    return "".join(char for char in text if char.isalnum())


# --- Raised text, in every format -----------------------------------------------------------


def _html(folder: Path, markup: str) -> Path:
    path = folder / "book.html"
    page = f"<html lang='en'><head><title>One</title></head><body><p>{markup}</p></body></html>"
    path.write_text(page, encoding="utf-8")
    return path


def _epub(folder: Path, markup: str) -> Path:
    page = Page("a.xhtml", f"<h1>One</h1><p>{markup}</p>")
    return build_epub(folder / "book.epub", [page], toc=[NavPoint("One", "a.xhtml")])


def _fb2(folder: Path, markup: str) -> Path:
    path = folder / "book.fb2"
    path.write_bytes(fb2_document(f"<section><p>{markup}</p></section>"))
    return path


def _docx(folder: Path, markup: str) -> Path:
    document = Document()
    paragraph = document.add_paragraph()
    for raised, lowered, plain in re.findall(r"<sup>(.*?)</sup>|<sub>(.*?)</sub>|([^<]+)", markup):
        run = paragraph.add_run(raised or lowered or plain)
        if raised:
            run.font.superscript = True
        elif lowered:
            run.font.subscript = True
    document.save(str(folder / "book.docx"))
    return folder / "book.docx"


FORMATS = {"html": _html, "epub": _epub, "fb2": _fb2, "docx": _docx}


@pytest.mark.parametrize("make", FORMATS.values(), ids=FORMATS)
@pytest.mark.parametrize(
    ("markup", "text", "words"),
    [
        ("about 10<sup>6</sup> cells", "about 10 6 cells", "about ten six cells"),
        ("of 10<sup>-6</sup> metres", "of 10 -6 metres", None),
        (
            "in 1905<sup>12</sup> and later",
            "in 1905 12 and later",
            "in nineteen oh five twelve and later",
        ),
        ("the word<sup>[2]</sup> here", "the word [2] here", None),
        ("the 21<sup>st</sup> of May", "the 21st of May", "the twenty-first of May"),
        ("le 1<sup>er</sup> mai", "le 1er mai", None),
        ("said M<sup>r</sup> Darcy", "said Mr Darcy", "said Mr Darcy"),
        ("some H<sub>2</sub>O here", "some H2O here", "some H2O here"),
        ("the variety a<sup>1</sup> grew", "the variety a1 grew", None),
        ("it ended.<sup>12</sup> He left", "it ended.12 He left", None),
    ],
)
def test_a_raised_number_never_runs_into_the_one_before(
    tmp_path: Path, make: Callable[[Path, str], Path], markup: str, text: str, words: str | None
) -> None:
    book = read_book(make(tmp_path, markup))

    assert read_text(book) == text
    assert letters(text) == letters(re.sub(r"<[^>]+>", "", markup))
    if words is not None:
        assert spoken(book).removeprefix("One ") == words


def test_an_fb2_note_link_is_read_as_before(tmp_path: Path) -> None:
    """Raised or not, a link to a note is its marker; a raised number after it stays apart."""
    path = tmp_path / "book.fb2"
    path.write_bytes(
        fb2_document(
            '<section><p>In 1905<sup><a l:href="#n1" type="note">1</a></sup> it began, in 1906'
            '<a l:href="#n1" type="note">1</a><sup>2</sup> it ended.</p></section>',
            extra='<body name="notes"><section id="n1"><title><p>1</p></title>'
            "<p>The note.</p></section></body>",
        )
    )

    book = clean(read_book(path)).book

    assert read_text(book) == "In 1905 it began, in 1906 2 it ended."


def _docx_with(folder: Path, *runs: str) -> Path:
    """A DOCX of one paragraph made of these pieces of WordprocessingML."""
    document = Document()
    raised = document.styles.add_style("Raised", WD_STYLE_TYPE.CHARACTER)
    raised.font.superscript = True
    document.styles.add_style("RaisedToo", WD_STYLE_TYPE.CHARACTER).base_style = raised
    loop = document.styles.add_style("Loop", WD_STYLE_TYPE.CHARACTER)
    loop.base_style = loop
    paragraph = document.add_paragraph()
    for run in runs:
        element: Any = paragraph._p
        element.append(parse_xml(re.sub(r"^<([\w:]+)", rf"<\1 {nsdecls('w')} {MATH}", run)))
    document.save(str(folder / "book.docx"))
    return folder / "book.docx"


def _run(text: str, properties: str = "") -> str:
    return f'<w:r><w:rPr>{properties}</w:rPr><w:t xml:space="preserve">{text}</w:t></w:r>'


RAISED = '<w:vertAlign w:val="superscript"/>'


@pytest.mark.parametrize(
    ("runs", "text"),
    [
        ([_run("10"), _run("6", '<w:rStyle w:val="Raised"/>')], "10 6"),
        ([_run("10"), _run("6", '<w:rStyle w:val="RaisedToo"/>')], "10 6"),
        # A run's own setting wins over its style's, and a style may be based on itself.
        ([_run("10"), _run("6", f'<w:rStyle w:val="Raised"/>{RAISED}')], "10 6"),
        (
            [_run("10"), _run("6", '<w:rStyle w:val="Raised"/><w:vertAlign w:val="baseline"/>')],
            "106",
        ),
        ([_run("10"), _run("6", '<w:rStyle w:val="Loop"/>')], "106"),
        ([_run("10"), _run("6", '<w:rStyle w:val="Missing"/>')], "106"),
        # One superscript in several runs, and one number on the line in several.
        ([_run("1905"), _run("1", RAISED), _run("2", RAISED), _run(" on")], "1905 12 on"),
        ([_run("10"), _run("-", RAISED), "<w:proofErr/>", _run("6", RAISED)], "10 -6"),
        (
            [_run("10"), f"<w:r><w:rPr>{RAISED}</w:rPr><w:noBreakHyphen/><w:t>6</w:t></w:r>"],
            "10 -6",
        ),
        # Lifted and made smaller by hand, as LibreOffice writes it from a web page. Text converted
        # from a PDF is lifted a little to sit where it was, and isn't a superscript.
        ([_run("10"), _run("6", '<w:position w:val="8"/><w:sz w:val="19"/>')], "10 6"),
        ([_run("19"), _run("05", '<w:position w:val="2"/><w:sz w:val="24"/>')], "1905"),
        ([_run("19"), _run("05", '<w:position w:val="8"/>')], "1905"),
        ([_run("H"), _run("2", '<w:position w:val="-2"/><w:sz w:val="19"/>'), _run("O")], "H2O"),
        ([_run("k"), _run("m"), _run("2", RAISED)], "km 2"),
        ([_run("19"), _run("05")], "1905"),
        ([_run("2"), _run("n", RAISED), _run("d", RAISED)], "2nd"),
    ],
)
def test_a_docx_superscript_is_read_whole_and_from_its_style(
    tmp_path: Path, runs: list[str], text: str
) -> None:
    assert read_text(read_book(_docx_with(tmp_path, *runs))) == text


def test_a_long_chain_of_docx_styles_is_read_quickly(tmp_path: Path) -> None:
    document = Document()
    styles = document.styles.element
    for number in range(20_000):
        styles.append(
            parse_xml(
                f'<w:style {nsdecls("w")} w:type="character" w:styleId="s{number}">'
                f'<w:basedOn w:val="s{number + 1}"/></w:style>'
            )
        )
    document.add_paragraph("Some text.")
    document.save(str(tmp_path / "book.docx"))

    start = time.monotonic()
    assert read_text(read_book(tmp_path / "book.docx")) == "Some text."
    assert time.monotonic() - start < 20


# --- Word's formulas ------------------------------------------------------------------------


def _m(text: str) -> str:
    return f"<m:r><m:t>{text}</m:t></m:r>"


HALF = f"<m:f><m:num>{_m('1')}</m:num><m:den>{_m('2')}</m:den></m:f>"
MILLION = f"<m:sSup><m:e>{_m('10')}</m:e><m:sup>{_m('6')}</m:sup></m:sSup>"


@pytest.mark.parametrize(
    ("formula", "text", "words"),
    [
        (HALF, "½", "one half"),
        (_m("3") + HALF, "3 ½", "three and a half"),
        (MILLION, "10^6", "ten to the power of six"),
        (_m("5") + MILLION + _m("3"), "5 10^6 3", "five ten to the power of six three"),
        (
            f"<m:sSup><m:e>{_m('10')}</m:e><m:sup>{_m('-6')}</m:sup></m:sSup>",
            "10^\u22126",
            "ten to the power of minus six",
        ),
        # Nested: ten to the sixth, over a half squared.
        (
            f"<m:f><m:num>{MILLION}</m:num><m:den><m:sSup><m:e>{HALF}</m:e><m:sup>{_m('2')}"
            "</m:sup></m:sSup></m:den></m:f>",
            "(10^6)/((½)^2)",
            "(ten to the power of six)/((one half) squared)",
        ),
        (
            f"<m:sSup><m:e><m:d><m:e>{_m('a+b')}</m:e></m:d></m:e><m:sup>{_m('2')}</m:sup>"
            "</m:sSup>",
            "(a+b)^2",
            "(a+b) squared",
        ),
        (
            f"<m:sSubSup><m:e>{_m('x')}</m:e><m:sub>{_m('1')}</m:sub><m:sup>{_m('2')}</m:sup>"
            "</m:sSubSup>",
            "x_1^2",
            "x_1 squared",
        ),
        (
            f"<m:rad><m:deg>{_m('4')}</m:deg><m:e>{_m('16')}</m:e></m:rad>",
            "√[4](16)",
            "the fourth root of (sixteen)",
        ),
        (f"<m:rad><m:deg/><m:e>{_m('2')}</m:e></m:rad>", "√2", "√two"),
        (
            '<m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr>'
            f"<m:sub>{_m('i=1')}</m:sub><m:sup>{_m('n')}</m:sup><m:e>{_m('i')}</m:e></m:nary>",
            "∑ i=1 n i",
            None,
        ),
        (f"<m:func><m:fName>{_m('sin')}</m:fName><m:e>{_m('x')}</m:e></m:func>", "sin x", None),
        (
            f"<m:m><m:mr><m:e>{_m('1')}</m:e><m:e>{_m('2')}</m:e></m:mr>"
            f"<m:mr><m:e>{_m('3')}</m:e><m:e>{HALF}</m:e></m:mr></m:m>",
            "1, 2, 3, ½",
            "one, two, three, one half",
        ),
        (
            '<m:f><m:fPr><m:type m:val="noBar"/></m:fPr>'
            f"<m:num>{_m('n')}</m:num><m:den>{_m('k')}</m:den></m:f>",
            "n k",
            None,
        ),
        # Not laid out as it should be: every part is still read, and kept apart.
        (f"<m:f><m:num>{_m('1')}</m:num></m:f>{_m('2')}", "1, 2", None),
        (f"<m:sSup><m:sup>{_m('6')}</m:sup><m:e>{_m('10')}</m:e></m:sSup>", "6, 10", None),
        (_m("x-ray unit"), "x-ray unit", None),
    ],
)
def test_a_word_formula_keeps_its_parts_apart(
    tmp_path: Path, formula: str, text: str, words: str | None
) -> None:
    path = _docx_with(
        tmp_path, _run("The value "), f"<m:oMath>{formula}</m:oMath>", _run(" is given.")
    )

    book = read_book(path)

    assert read_text(book) == f"The value {text} is given."
    written = "".join(re.findall(r"<m:t>(.*?)</m:t>", formula))
    assert letters(text).replace("½", "12") == letters(written)
    if words is not None:
        assert spoken(book) == f"The value {words} is given."


def test_a_word_formula_right_beside_text_and_on_its_own_line(tmp_path: Path) -> None:
    path = _docx_with(
        tmp_path,
        _run("About 3"),
        f"<m:oMath>{HALF}</m:oMath>",
        _run("cups, where"),
        f"<m:oMathPara><m:oMath>{_m('a=b')}</m:oMath><m:oMath>{_m('c=d')}</m:oMath></m:oMathPara>",
        _run("holds."),
    )

    assert read_text(read_book(path)) == "About 3 ½ cups, where a=b c=d holds."


# --- MathML ---------------------------------------------------------------------------------


def _n(number: str) -> str:
    return f"<mn>{number}</mn>"


TEX = r'<annotation encoding="application/x-tex">\frac{1}{2}</annotation>'
ML_HALF = f"<mfrac>{_n('1')}{_n('2')}</mfrac>"


@pytest.mark.parametrize("make", [_html, _epub], ids=["html", "epub"])
@pytest.mark.parametrize(
    ("formula", "text", "words"),
    [
        (f"<math>{ML_HALF}</math>", "½", "one half"),
        (
            f"<math><semantics><mrow>{ML_HALF}</mrow>{TEX}</semantics></math>",
            "½",
            "one half",
        ),
        (
            f"<math><semantics><msup>{_n('10')}{_n('6')}</msup>"
            '<annotation encoding="application/x-tex">10^6</annotation>'
            '<annotation-xml encoding="MathML-Content"><apply><power/><cn>10</cn><cn>6</cn>'
            "</apply></annotation-xml></semantics></math>",
            "10^6",
            "ten to the power of six",
        ),
        (
            "<math>\n <mn>3</mn>\n <mfrac>\n  <mn>1</mn>\n  <mn>2</mn>\n </mfrac>\n</math>",
            "3 ½",
            "three and a half",
        ),
        (
            f"<math><msup>{_n('10')}<mrow><mo>-</mo>{_n('6')}</mrow></msup></math>",
            "10^\u22126",
            "ten to the power of minus six",
        ),
        (f"<math><msub><mi>x</mi>{_n('1')}</msub><mi>y</mi></math>", "x_1 y", "x_1 y"),
        (
            f"<math><msubsup><mi>x</mi>{_n('1')}{_n('2')}</msubsup></math>",
            "x_1^2",
            "x_1 squared",
        ),
        (
            f"<math><msubsup><mo>∫</mo>{_n('0')}{_n('1')}</msubsup><mi>x</mi></math>",
            "∫ 0, 1 x",
            "∫ zero, one x",
        ),
        (
            "<math><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi>"
            "</munderover><mi>i</mi></math>",
            "∑ i=1 n i",
            None,
        ),
        (f"<math><mroot>{_n('16')}{_n('4')}</mroot></math>", "√[4](16)", None),
        (f"<math><msqrt>{_n('2')}</msqrt></math>", "√2", None),
        (
            f"<math><mtable><mtr><mtd>{_n('1')}</mtd><mtd>{_n('2')}</mtd></mtr>"
            f"<mtr><mtd>{_n('3')}</mtd><mtd>{ML_HALF}</mtd></mtr></mtable></math>",
            "1, 2, 3, ½",
            "one, two, three, one half",
        ),
        (f"<math><mfenced>{_n('1')}{_n('2')}</mfenced></math>", "(1, 2)", None),
        # Content MathML, which draws nothing between its parts.
        ("<math><apply><plus/><cn>1</cn><cn>2</cn></apply></math>", "1, 2", None),
        # A mark or an ordinal's ending joins what it's on, as before.
        ("<math><msup><mi>f</mi><mo>′</mo></msup></math>", "f′", "f prime"),
        (f"<math><msup>{_n('21')}<mi>st</mi></msup></math>", "21st", "twenty-first"),
        ("<math><mover><mi>x</mi><mo>¯</mo></mover></math>", "x¯", None),
        ("<math><mi>x</mi><mo>=</mo><mn>12</mn></math>", "x=12", None),
        # Nothing to see: what the formula says about itself, never silence.
        ('<math alttext="ten to the sixth"></math>', "ten to the sixth", None),
        (f"<math><semantics><mrow></mrow>{TEX}</semantics></math>", "½", "one half"),
        (
            '<math><semantics><mrow></mrow><annotation-xml encoding="MathML-Presentation">'
            f"{ML_HALF}</annotation-xml></semantics></math>",
            "½",
            "one half",
        ),
        # Not laid out as it should be: every part is still read, and kept apart.
        (f"<math><mfrac>{_n('1')}</mfrac>{_n('2')}</math>", "1, 2", None),
        (f"<math><msup>{_n('1')}{_n('2')}{_n('3')}</msup></math>", "1, 2, 3", None),
        (
            "<math><mtext>as noted<a epub:type='noteref' href='#n1'>1</a></mtext></math>",
            "as noted1",
            "as noted",
        ),
        (f"<math><mfrac>7{_n('1')}{_n('2')}</mfrac></math>", "712", None),
    ],
)
def test_a_mathml_formula_keeps_its_parts_apart(
    tmp_path: Path,
    make: Callable[[Path, str], Path],
    formula: str,
    text: str,
    words: str | None,
) -> None:
    book = read_book(make(tmp_path, f"The value {formula} is given."))

    assert read_text(book) == f"The value {text} is given."
    seen = re.sub(r"<annotation.*</annotation(-xml)?>|<[^>]+>", "", formula)
    if letters(seen):
        # In order, but a root's degree is said before what it's of.
        assert sorted(letters(text).replace("½", "12")) == sorted(letters(seen))
    if words is not None:
        assert spoken(book).removeprefix("One ") == f"The value {words} is given."


def test_a_formula_right_beside_text_is_kept_apart_from_it(tmp_path: Path) -> None:
    markup = (
        f"About 3<math>{ML_HALF}</math>cups, 10<math><msup><mi></mi><mn>6</mn></msup></math>"
        "cells, where<math display='block'><mi>sin</mi><mi>x</mi></math>holds."
    )

    text = read_text(read_book(_html(tmp_path, markup)))

    assert text == "About 3 ½ cups, 10 6cells, where sin x holds."


@pytest.mark.parametrize("make", [_html, _epub], ids=["html", "epub"])
def test_a_wikipedia_formula_is_read_as_before(
    tmp_path: Path, make: Callable[[Path, str], Path]
) -> None:
    formula = (
        '<span class="mwe-math-element"><span class="mwe-math-mathml-inline" '
        f'style="display: none;"><math alttext="{{\\displaystyle 1/2}}"><semantics>{ML_HALF}{TEX}'
        '</semantics></math></span><img src="a.svg" class="mwe-math-fallback-image-inline" '
        'aria-hidden="true" alt="{\\displaystyle 1/2}"/></span>'
    )

    assert read_text(read_book(make(tmp_path, f"The value is {formula}half."))) == (
        "The value is half."
    )


def test_a_formula_that_is_never_closed_loses_no_text(tmp_path: Path) -> None:
    path = tmp_path / "book.html"
    path.write_text(
        "<body><p>Before.</p><math><mi>x</mi><p>First after.</p><p>Second after.</p></body>",
        encoding="utf-8",
    )

    text = read_text(read_book(path))

    assert text == "Before. x First after. Second after."


def test_an_annotation_outside_a_formula_is_read(tmp_path: Path) -> None:
    text = read_text(read_book(_html(tmp_path, "He <annotation>wrote</annotation> it.")))

    assert text == "He wrote it."


def test_a_deeply_nested_formula_is_read(tmp_path: Path) -> None:
    depth = 200
    formula = (
        f"<math>{'<msqrt><mrow>' * (depth // 2)}<mn>2</mn>{'</mrow></msqrt>' * (depth // 2)}</math>"
    )

    assert "2" in read_text(read_book(_epub(tmp_path, formula)))


# --- Contents titles ------------------------------------------------------------------------


@pytest.mark.parametrize("version", [3, 2])
@pytest.mark.parametrize(
    ("label", "heading", "title"),
    [
        ("CHAPTER I<br/>Loomings", "CHAPTER I<br/>Loomings", "CHAPTER I Loomings"),
        (
            "<span>CHAPTER I<br/></span><span>Loom<i>ings</i></span>",
            "CHAPTER I<br/>Loomings",
            "CHAPTER I Loomings",
        ),
        ("<div>CHAPTER I</div><div>Loomings</div>", "CHAPTER I Loomings", "CHAPTER I Loomings"),
        ("C<small>HAPTER</small> I", "C<small>HAPTER</small> I", "CHAPTER I"),
        ("C<span class='sc'>HAPTER</span> I", "CHAPTER I", "CHAPTER I"),
        ("The Year 1905<sup>2</sup>", "The Year 1905<sup>2</sup>", "The Year 1905 2"),
        (f"The <math>{ML_HALF}</math> Crown", f"The <math>{ML_HALF}</math> Crown", "The ½ Crown"),
    ],
)
def test_a_contents_title_is_its_heading_and_is_read_once(
    tmp_path: Path, version: Literal[2, 3], label: str, heading: str, title: str
) -> None:
    page = Page("a.xhtml", f"<h1>{heading}</h1><p>Call me Ishmael.</p>")
    path = build_epub(
        tmp_path / "book.epub", [page], toc=[NavPoint("LABEL", "a.xhtml")], version=version
    )
    _replace_label(path, label)

    book = read_book(path)

    assert [chapter.title for chapter in book.chapters] == [title]
    assert read_text(clean(book).book) == "Call me Ishmael."


def _replace_label(path: Path, label: str) -> None:
    with zipfile.ZipFile(path) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in files.items():
            if name.endswith(("nav.xhtml", "toc.ncx")):
                assert b"LABEL" in data
                data = data.replace(b"LABEL", label.encode())
            archive.writestr(name, data)
