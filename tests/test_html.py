"""Tests for the single-file HTML reader. Every page is built here from public-domain text."""

import base64
import contextlib
import random
import time
from html import escape
from pathlib import Path

import pytest
from format_factory import (
    ALICE_1,
    ALICE_2,
    ALICE_3,
    CHAPTERS,
    ISHMAEL,
    expected_source_text,
    paragraphs_of,
    sentences_of,
    spoken_sentences,
    titles_of,
)

from tomecast.book import Book, Chapter
from tomecast.chunking import verify_coverage
from tomecast.cleanup import CleanupOptions, CleanupResult, Matter, clean
from tomecast.convert import plan_chunks
from tomecast.readers import InvalidEbookError, _markup, read_html
from tomecast.readers import html as html_reader
from tomecast.readers._markup import Block, DocumentWalker, parse_document
from tomecast.textprep import TextPrep


def _page(body: str, *, head: str = "<title>Alice</title>", lang: str = "en") -> str:
    return (
        f'<!DOCTYPE html>\n<html lang="{lang}"><head><meta charset="utf-8">{head}'
        "<style>p { color: red }</style><script>var neverRead = 1;</script></head>"
        f"<body>{body}</body></html>"
    )


def _write(tmp_path: Path, content: str | bytes, name: str = "book.html") -> Path:
    path = tmp_path / name
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return path


def _chapters_html() -> str:
    return "".join(
        f"<h2>{escape(title)}</h2>" + "".join(f"<p>{escape(p)}</p>" for p in paragraphs)
        for title, paragraphs in CHAPTERS
    )


def test_h1_and_h2_headings_start_chapters(tmp_path: Path) -> None:
    body = (
        "<h1>Book One</h1><p>Intro.</p>" + _chapters_html() + "<h3>Not a chapter</h3><p>More.</p>"
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["Book One", "Down the Rabbit-Hole", "The Pool of Tears"]
    assert paragraphs_of(book) == [
        ["Intro."],
        [ALICE_1, ALICE_2],
        [ALICE_3, ISHMAEL, "Not a chapter", "More."],
    ]


def test_text_before_the_first_heading_is_a_chapter_without_a_title(tmp_path: Path) -> None:
    book = read_html(_write(tmp_path, _page("<p>Preface.</p><h1>One</h1><p>Text.</p>")))

    assert titles_of(book) == ["", "One"]
    assert paragraphs_of(book) == [["Preface."], ["Text."]]


def test_a_page_without_headings_is_one_chapter_titled_by_the_page_title(tmp_path: Path) -> None:
    book = read_html(_write(tmp_path, _page(f"<p>{ALICE_1}</p><p>{ALICE_2}</p>")))

    assert titles_of(book) == ["Alice"]
    assert paragraphs_of(book) == [[ALICE_1, ALICE_2]]
    untitled = read_html(_write(tmp_path, "<p>Just text.</p>", "plain page.htm"))
    assert titles_of(untitled) == ["plain page"]


def test_scripts_styles_and_markup_noise_are_not_read(tmp_path: Path) -> None:
    body = (
        "<h1>Title</h1><p>Some <em>stressed</em> words&nbsp;and&nbsp;an entity &amp; more.</p>"
        "<script>alert('never read')</script><style>.x{}</style>"
        '<span class="pagenum">[Pg 12]</span><div id="pg-footer"><p>License text.</p></div>'
        "<p>Line<br>break.</p>"
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert paragraphs_of(book) == [["Some stressed words and an entity & more.", "Line break."]]
    assert "never read" not in str(book) and "neverRead" not in str(book)


def test_headings_drawn_as_pictures_start_chapters(tmp_path: Path) -> None:
    rabbits = "Once upon a time there were four little Rabbits, and their names were Peter."
    garden = "Now, my dears, said old Mrs. Rabbit one morning, you may go into the fields."
    body = (
        f'<h2><img src="ch1.png" alt="CHAPTER I. THE BURROW"></h2><p>{rabbits}</p>'
        f'<h2><img src="ch2.png" alt="CHAPTER II. THE GARDEN"></h2><p>{garden}</p>'
    )

    book = read_html(_write(tmp_path, _page(body, head="<title>Peter Rabbit</title>")))

    assert titles_of(book) == ["CHAPTER I. THE BURROW", "CHAPTER II. THE GARDEN"]
    assert paragraphs_of(book) == [[rabbits], [garden]]


def test_words_in_another_script_drawn_in_a_sentence_are_read(tmp_path: Path) -> None:
    """Old books drew Greek words as pictures. Their alt text is read in their place, but alt
    text in the sentence's own script describes a picture, and isn't."""
    body = (
        '<h1>Chapter 1</h1><p>The motto over the door was <img src="greek.png" alt="γνῶθι '
        'σεαυτόν"> and he read it aloud every morning.</p>'
        '<p>The word<img src="logos.png" alt="λόγος">means a word.</p>'
        '<p>The sign <img src="leaf.png" alt="Fleuron"> marked the end.</p>'
        '<p><img src="greek.png" alt="γνῶθι σεαυτόν"></p>'
        # With no words of its own, a paragraph's script can't be told: alt text isn't read.
        '<p><img src="map.png" alt="Map of the island"> 1843.</p>'
        '<p>“<img src="motto.png" alt="Εικόνα">” 1843.</p>'
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert paragraphs_of(book) == [
        [
            "The motto over the door was γνῶθι σεαυτόν and he read it aloud every morning.",
            "The word λόγος means a word.",
            "The sign marked the end.",
            "1843.",
            "“” 1843.",
        ]
    ]


def test_latin_alt_text_in_a_book_in_another_script_describes_a_picture(tmp_path: Path) -> None:
    """Transcribers describe pictures in English, so Latin-script alt text in a Russian
    sentence isn't words that were drawn, and isn't read."""
    body = '<h1>Глава 1</h1><p>Он открыл дверь <img src="door.png" alt="Illustration"> и вошёл.</p>'

    book = read_html(_write(tmp_path, _page(body, lang="ru")))

    assert paragraphs_of(book) == [["Он открыл дверь и вошёл."]]


def test_a_drop_cap_in_a_heading_of_its_own_starts_the_next_paragraph(tmp_path: Path) -> None:
    body = '<h2><img src="t.png" alt="T"></h2><p>he quick fox.</p>'

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["Alice"]
    assert paragraphs_of(book) == [["The quick fox."]]


def test_ruby_text_over_a_word_is_not_read(tmp_path: Path) -> None:
    """Ruby text is a reading guide set over a word (furigana in Japanese), and the brackets
    in <rp> are for readers that can't draw it: only the word itself is read."""
    body = (
        "<h1>第一章</h1>"
        "<p>吾輩は<ruby>猫<rp>（</rp><rt>ねこ</rt><rp>）</rp></ruby>である。名前はまだ無い。</p>"
        "<p>The <ruby>漢<rt>kan</rt>字<rt>ji</rt></ruby> word, and "
        "<ruby>東京<rtc><rt>とう</rt><rt>きょう</rt></rtc></ruby> too.</p>"
    )

    book = read_html(_write(tmp_path, _page(body, lang="ja")))

    assert paragraphs_of(book) == [
        ["吾輩は猫である。名前はまだ無い。", "The 漢字 word, and 東京 too."]
    ]


# Public-domain text: Jane Austen, Pride and Prejudice (1813), as Project Gutenberg's #1342
# sets it, with Hugh Thomson's illustrations (1894).
_BENNET = "MR. BENNET was among the earliest of those who waited on Mr. Bingley."
_INTENDED = (
    "He had always intended to visit him, though to the last always assuring his wife that he "
    "should not go."
)


def test_a_caption_in_a_heading_is_read_after_it_and_kept_out_of_the_title(
    tmp_path: Path,
) -> None:
    body = (
        '<h2><a id="CHAPTER_II"></a><img alt="" src="i_005_a.jpg"><br>'
        '<span class="caption">I hope Mr. Bingley will like it.</span><br><br>CHAPTER II.</h2>'
        f"<p>{_BENNET}</p>"
        '<div class="figcenter" role="figure"><img alt="" src="i_006.jpg">'
        '<div class="caption"><p>“He came down to see the place”</p>'
        "<p>[<i>Copyright 1894 by George Allen.</i>]</p></div></div>"
        f"<p>{_INTENDED}</p>"
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["CHAPTER II."]
    assert paragraphs_of(book) == [
        [
            "I hope Mr. Bingley will like it.",
            _BENNET,
            "“He came down to see the place”",
            "[Copyright 1894 by George Allen.]",
            _INTENDED,
        ]
    ]
    assert clean(book).book.chapters == (Chapter("CHAPTER II.", (_BENNET, _INTENDED)),)


def test_a_heading_with_only_a_caption_keeps_it_as_its_text(tmp_path: Path) -> None:
    body = (
        '<h2><img alt="" src="i.jpg"><br><span class="caption">The Netherfield Ball</span></h2>'
        f"<p>{_BENNET}</p>"
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["The Netherfield Ball"]
    assert paragraphs_of(book) == [[_BENNET]]


_SONNET = "Shall I compare thee to a summer’s day? Thou art more lovely and more temperate."


@pytest.mark.parametrize(
    ("body", "captions"),
    [
        pytest.param(
            '<figure><img src="a.png" alt=""><figcaption>Alice and the Rabbit</figcaption>'
            "</figure>",
            ["Alice and the Rabbit"],
            id="figcaption",
        ),
        pytest.param(
            '<div role="figure"><img src="a.png" alt=""><p>The Mad Tea-Party</p></div>',
            ["The Mad Tea-Party"],
            id="role-figure",
        ),
        pytest.param(
            '<p class="center"><img src="a.png" alt=""><br><span class="caption">The Queen</span>'
            "</p>",
            ["The Queen"],
            id="caption-class-by-a-picture",
        ),
        # Without a picture, a "caption" may be anything: a poem's attribution, or the text of a
        # document the book reproduces (Les Misérables, Project Gutenberg's #135).
        pytest.param(
            f"<figure><blockquote><p>{_SONNET}</p></blockquote>"
            "<figcaption>William Shakespeare</figcaption></figure>",
            [],
            id="figure-without-a-picture",
        ),
        pytest.param(
            '<div class="fig"><span>[Illustration]</span><p class="caption">Learn this list by '
            "heart. After so doing you will tear it up.</p></div>",
            [],
            id="caption-class-without-a-picture",
        ),
        # A long one isn't a caption, so a figure left open can't take the book's text with it.
        pytest.param(
            f'<div role="figure"><img src="a.png" alt=""><p>{ALICE_1}</p><p>{ALICE_3}</p></div>',
            [],
            id="too-long",
        ),
    ],
)
def test_what_counts_as_a_caption(body: str, captions: list[str]) -> None:
    root = parse_document(_page(f"<h1>Alice</h1>{body}<p>{ALICE_2}</p>").encode(), "page.html")

    blocks = [event for event in DocumentWalker({}).walk(root) if isinstance(event, Block)]

    assert [block.text for block in blocks if block.caption] == captions
    assert blocks[-1] == Block(ALICE_2)


def test_metadata_comes_from_the_head(tmp_path: Path) -> None:
    head = (
        "<title>Through the Looking-Glass</title>"
        '<meta name="author" content="Lewis Carroll"><meta name="DC.creator" content="Dodgson">'
    )

    book = read_html(_write(tmp_path, _page("<h1>One</h1><p>Text.</p>", head=head, lang="en-GB")))

    assert book.title == "Through the Looking-Glass"
    assert book.authors == ("Lewis Carroll", "Dodgson")
    assert book.language == "en-GB"
    assert book.cover is None


def test_the_declared_encoding_is_used(tmp_path: Path) -> None:
    page = '<html><head><meta charset="iso-8859-1"></head><body><p>Café society.</p></body></html>'

    book = read_html(_write(tmp_path, page.encode("latin-1")))

    assert paragraphs_of(book) == [["Café society."]]


# Windows-1252 text, and what it reads as.
_CP1252_TEXT = (
    b"\x93And what is the use of a book,\x94 thought Alice. It\x92s caf\xe9 time\x85 she said."
)
_CP1252_READ = "“And what is the use of a book,” thought Alice. It’s café time… she said."


@pytest.mark.parametrize(
    "head",
    [
        pytest.param(b"", id="no-charset"),
        pytest.param(b'<meta charset="utf-8">', id="wrong-utf-8-charset"),
    ],
)
def test_windows_1252_without_a_charset_is_not_read_as_utf8(tmp_path: Path, head: bytes) -> None:
    # Read as UTF-8, every quote, apostrophe and accent would become U+FFFD and go unspoken.
    page = b"<html><head>" + head + b"</head><body><p>" + _CP1252_TEXT + b"</p></body></html>"

    book = read_html(_write(tmp_path, page))

    assert paragraphs_of(book) == [[_CP1252_READ]]


@pytest.mark.parametrize(
    "charset", ["us-ascii", "ascii", "iso-8859-1", "ISO_8859-1", "latin1", "windows-1252"]
)
def test_ascii_and_latin1_labels_are_read_as_windows_1252(tmp_path: Path, charset: str) -> None:
    # Browsers do the same: pages labelled so nearly always hold Windows-1252 punctuation.
    # Read as Latin-1, the quotes would be control characters and the ellipsis (0x85) a space;
    # read as ASCII, the é would refuse the whole page.
    page = (
        f'<html><head><meta charset="{charset}"><title>Alice</title></head><body><p>'.encode()
        + _CP1252_TEXT
        + b"</p></body></html>"
    )

    book = read_html(_write(tmp_path, page))

    assert paragraphs_of(book) == [[_CP1252_READ]]


def test_a_utf8_page_with_a_wrong_single_byte_label_stays_utf8(tmp_path: Path) -> None:
    page = '<html><head><meta charset="iso-8859-1"></head><body><p>{}</p></body></html>'

    book = read_html(_write(tmp_path, page.format(ALICE_3).encode("utf-8")))

    assert paragraphs_of(book) == [[ALICE_3]]


@pytest.mark.parametrize("charset", ["shift_jis", "gb2312", "big5", "euc-kr", "euc-jp"])
def test_a_multibyte_label_the_bytes_dont_fit_is_ignored(tmp_path: Path, charset: str) -> None:
    # Windows-1252 text labelled as a multibyte encoding. Read by the label, the bytes it can't
    # decode would be dropped, and some it can would swallow a letter: in Shift JIS the opening
    # quote and the "A" after it are one kanji, as are the apostrophe and "s" in "It's".
    page = (
        f'<html><head><meta charset="{charset}"></head><body><p>'.encode()
        + _CP1252_TEXT
        + b" Na\xefve.</p></body></html>"
    )

    book = read_html(_write(tmp_path, page))

    assert paragraphs_of(book) == [[_CP1252_READ + " Naïve."]]


def test_a_damaged_byte_in_a_shift_jis_page_is_read_not_dropped(tmp_path: Path) -> None:
    # A genuine Shift JIS page with one byte that isn't Shift JIS keeps its label. The stray
    # byte is read as Windows-1252 (an ellipsis here), not dropped. From Natsume Sōseki's "I Am
    # a Cat" (1905), in the public domain.
    text = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"
    page = (
        b'<html><head><meta charset="shift_jis"></head><body><p>'
        + (text * 4).encode("cp932")
        + b"\x85 "
        + text.encode("cp932")
        + b"</p></body></html>"
    )

    book = read_html(_write(tmp_path, page))

    assert paragraphs_of(book) == [[text * 4 + "… " + text]]


def test_a_nul_and_control_characters_are_never_read(tmp_path: Path) -> None:
    # A NUL would cut a chunk short in the voice engine, and the HTML parser turns a raw NUL or
    # "&#0;" into U+FFFD. "&#146;" in XHTML (parsed as XML) is a C1 control character, which
    # stands for the Windows-1252 apostrophe.
    body = "<p>It&#146;s the lazy dog\x00 and then\x01 it runs&#0; far away.</p><p>Last.</p>"
    xhtml = f'<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body>{body}</body></html>'

    for name, page in (("a.html", _page(body)), ("b.xhtml", xhtml)):
        book = read_html(_write(tmp_path, page, name))

        assert paragraphs_of(book) == [["It’s the lazy dog and then it runs far away.", "Last."]]


# --- Entities a page defines itself ---------------------------------------------------------

_INTERNAL_SUBSET = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<!DOCTYPE html [ <!ENTITY nbsp "&#160;"> <!ENTITY author "Jane Austen">\n'
    "  <!-- a comment with ]> in it --> <!ATTLIST p id ID #IMPLIED> ]>\n"
    '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head><body>\n'
    "<p>One&nbsp;two.</p><p>Written by &author; in 1813.</p>{extra}</body></html>"
)


@pytest.mark.parametrize(
    ("extra", "more"),
    [
        pytest.param("", [], id="well-formed-xml"),
        pytest.param("<p>Broken<br>", ["Broken"], id="html-parser"),
    ],
)
def test_entities_defined_in_the_doctype_are_expanded(
    tmp_path: Path, extra: str, more: list[str]
) -> None:
    # The HTML parser doesn't understand the definitions: it would read "]>" and the <title>
    # as text and "&author;" literally, so "Jane Austen" would never be voiced.
    page = _INTERNAL_SUBSET.format(extra=extra)

    book = read_html(_write(tmp_path, page, "book.xhtml"))

    assert titles_of(book) == ["T"]  # the page title names the chapter, and isn't read in it
    assert paragraphs_of(book) == [["One two.", "Written by Jane Austen in 1813.", *more]]


@pytest.mark.parametrize(
    ("definitions", "body"),
    [
        pytest.param('<!ENTITY x SYSTEM "secret.txt">', "&x;", id="from-a-file"),
        pytest.param('<!ENTITY a "Jane"><!ENTITY x "&a; Austen">', "&x;", id="nested"),
        pytest.param('<!ENTITY x "<em>Jane</em>">', "&x;", id="markup"),
        pytest.param("<!ENTITY % p \"<!ENTITY x 'Jane'>\"> %p;", "&x;", id="parameter"),
        # A parameter entity defined by text could redefine an HTML entity, too.
        pytest.param(
            "<!ENTITY % p \"<!ENTITY nbsp 'Jane'>\"> %p;", "&nbsp;", id="parameter-redefines"
        ),
        # One from a file could define anything; only HTML's own entities are known.
        pytest.param(
            '<!ENTITY % p SYSTEM "secret.ent"> %p;', "&author;", id="parameter-from-a-file"
        ),
        pytest.param('<!ENTITY x "Jane" ', "&x;", id="damaged-doctype"),
    ],
)
def test_entities_that_cant_be_expanded_safely_are_refused(
    tmp_path: Path, definitions: str, body: str
) -> None:
    (tmp_path / "secret.txt").write_text("TOP SECRET")
    page = f"<!DOCTYPE html [{definitions}]><html><body><p>Written by {body}.</p></body></html>"

    with pytest.raises(InvalidEbookError, match=r"book\.xhtml .*(entit|DOCTYPE)"):
        read_html(_write(tmp_path, page, "book.xhtml"))


def test_an_unsafe_entity_that_is_never_used_is_harmless(tmp_path: Path) -> None:
    page = (
        '<!DOCTYPE html [<!ENTITY x SYSTEM "secret.txt"><!ENTITY a "Jane">]>'
        "<html><body><p>Written by &a; Austen.</p></body></html>"
    )

    book = read_html(_write(tmp_path, page, "book.xhtml"))

    assert paragraphs_of(book) == [["Written by Jane Austen."]]


@pytest.mark.parametrize(
    ("extra", "more"),
    [
        pytest.param("", [], id="well-formed-xml"),
        pytest.param("<p>Broken<br>", ["Broken"], id="html-parser"),
    ],
)
def test_the_w3c_html_entity_sets_pulled_in_by_parameter_entities_are_read(
    tmp_path: Path, extra: str, more: list[str]
) -> None:
    # XHTML 1.1 books pull in the HTML entity sets this way. Tomecast doesn't read those files,
    # but the HTML parser knows their entities, so the page is read, and "%HTMLlat1; ]>" isn't.
    page = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN"'
        ' "http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd" [\n'
        '  <!ENTITY % HTMLlat1 PUBLIC "-//W3C//ENTITIES Latin 1 for XHTML//EN" "xhtml-lat1.ent">\n'
        "  %HTMLlat1;\n"
        '  <!ENTITY % HTMLspecial PUBLIC "-//W3C//ENTITIES Special for XHTML//EN"'
        ' "xhtml-special.ent">\n'
        "  %HTMLspecial;\n"
        '  <!ENTITY author "Jane Austen">\n'
        "]>\n"
        '<html xmlns="http://www.w3.org/1999/xhtml"><head><title>T</title></head><body>'
        "<p>Caf&eacute; by &author;&nbsp;&mdash; &amp; others.</p>"
        f"{extra}</body></html>"
    )

    book = read_html(_write(tmp_path, page, "book.xhtml"))

    assert paragraphs_of(book) == [["Café by Jane Austen — & others.", *more]]


def test_entity_references_where_xml_never_expands_them_are_left_alone(tmp_path: Path) -> None:
    # A comment is never read, so an unsafe entity named in one refuses nothing, and in a CDATA
    # section "&author;" is text, as XML has it.
    page = (
        '<!DOCTYPE html [<!ENTITY ext SYSTEM "file:///etc/passwd"><!ENTITY author "Jane">]>'
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><h1>One</h1><!-- &ext; -->'
        "<?note &ext;?><p>The dog ran.</p><p><![CDATA[Mind &author;]]> and &author;.</p>"
        "</body></html>"
    )

    book = read_html(_write(tmp_path, page, "book.xhtml"))

    assert paragraphs_of(book) == [["The dog ran.", "Mind &author; and Jane."]]


@pytest.mark.parametrize(
    "definitions",
    [
        pytest.param(
            '<!ENTITY lol "lol">'
            + "".join(f'<!ENTITY lol{n} "{f"&lol{n - 1};" * 10}">' for n in range(1, 10)),
            id="billion-laughs",
        ),
        pytest.param(f'<!ENTITY lol9 "{"lol" * 10_000}">', id="many-copies-of-a-long-entity"),
    ],
)
def test_entities_that_swell_into_too_much_text_are_refused_quickly(
    tmp_path: Path, definitions: str
) -> None:
    page = f"<!DOCTYPE html [{definitions}]><html><body><p>{'&lol9;' * 1_000}</p></body></html>"
    started = time.monotonic()

    with pytest.raises(InvalidEbookError, match="entit"):
        read_html(_write(tmp_path, page, "book.xhtml"))

    assert time.monotonic() - started < 5


def _fastest_parse(source: bytes) -> float:
    """The fastest of three parses, in seconds, so a moment of load on the machine can't skew
    it. A parse may refuse the file: only its time counts here."""
    times = []
    for _ in range(3):
        started = time.perf_counter()
        with contextlib.suppress(InvalidEbookError):
            parse_document(source, "book.xhtml")
        times.append(time.perf_counter() - started)
    return min(times)


@pytest.mark.parametrize("where", ["subset", "body"])
def test_unended_comments_beside_a_doctype_subset_take_linear_time(where: str) -> None:
    # Each "<!--" with no "-->" after it made the subset and entity scans look for "-->" to the
    # end of the text again, so the time grew with the square of the size: 48 KB took 3.4 s,
    # and 1 MB would take about 25 minutes. 16 times the size should take about 16 times as
    # long, never anything near the 256 times a square gives. Compared, not timed against a
    # clock, so a busy machine doesn't fail it.
    def page(size: int) -> bytes:
        comments = "<!--x>" * (size // len("<!--x>"))
        subset, body = (comments, "") if where == "subset" else ("", comments)
        return (
            f'<?xml version="1.0"?><!DOCTYPE html [<!ENTITY a "Alice">{subset}]>'
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><p>x &a; '
            f"{body}</p></body></html>"
        ).encode()

    small = _fastest_parse(page(64_000))
    large = _fastest_parse(page(1_000_000))

    assert large < 64 * max(small, 0.001)


def test_a_comment_that_never_ends_is_an_error_not_silently_lost(tmp_path: Path) -> None:
    # HTML reads everything after a "<!--" with no "-->" as one comment, and the HTML parser
    # did that without a word: this was read as "Alice was" alone.
    markup = "<p>Alice was <!-- beginning to get very tired.</p><p>Down the Rabbit-Hole.</p>"

    with pytest.raises(InvalidEbookError, match=r"book\.html has a comment that never ends"):
        read_html(_write(tmp_path, _page(markup)))


@pytest.mark.parametrize(
    "tail", ["", "-", "--", "--!", "\n--", "\r\n--", "---", "<!-", "<!--", "<!", "--\n", "a-"]
)
def test_a_cut_off_file_whose_comment_never_ends_is_an_error_whatever_its_last_characters(
    tmp_path: Path, tail: str
) -> None:
    # At the end of the file the HTML parser leaves a "-", "--" or "--!" out of the comment, so
    # the comment didn't match the rest of the file, and this was read as "Alice was" alone.
    markup = "<html><body><p>Alice was <!-- beginning to get very tired.</p><p>Down the Rabbit"

    with pytest.raises(InvalidEbookError, match=r"book\.html has a comment that never ends"):
        read_html(_write(tmp_path, markup + tail))


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param("<!--</body></html>\n", id="end-tags"),
        pytest.param("<!--</body>\n</html>--", id="end-tags-and-dashes"),
        pytest.param("<!-- <br/> </body></html>", id="a-bare-tag"),
    ],
)
def test_a_comment_that_never_ends_with_only_bare_tags_in_it_loses_nothing(
    tmp_path: Path, tail: str
) -> None:
    book = read_html(_write(tmp_path, "<html><body><p>Alice was here.</p>" + tail))

    assert book.chapters[0].paragraphs == ("Alice was here.",)


@pytest.mark.parametrize(
    "tail",
    [
        pytest.param("<!-- end of chapter</body></html>", id="words"),
        pytest.param('<!-- <img alt="The White Rabbit"/></body></html>', id="an-alt-text"),
        pytest.param("<!--&nbsp;</body></html>", id="an-entity"),
        pytest.param("<!--</body></html", id="a-broken-tag"),
    ],
)
def test_a_comment_that_never_ends_with_anything_but_bare_tags_in_it_is_an_error(
    tmp_path: Path, tail: str
) -> None:
    # Words in it may be the book's own, so a doubtful comment is refused, never dropped.
    with pytest.raises(InvalidEbookError, match=r"book\.html has a comment that never ends"):
        read_html(_write(tmp_path, "<html><body><p>Alice was here.</p>" + tail))


@pytest.mark.parametrize(
    "markup",
    [
        pytest.param("<p>Alice <!-- a note --> was here.</p>", id="a-comment-that-ends"),
        pytest.param("<p>Alice <!--> was here.</p>", id="an-empty-comment"),
        pytest.param("<p>Alice <!-- a note --!> was here.</p>", id="ended-the-html-way"),
        pytest.param('<p>Alice <img alt="<!--"/> was here.</p>', id="in-an-attribute"),
        pytest.param('<script>var a = "<!--";</script><p>Alice was here.</p>', id="in-a-script"),
    ],
)
def test_a_comment_mark_that_takes_no_text_is_read(tmp_path: Path, markup: str) -> None:
    book = read_html(_write(tmp_path, _page(markup + "<p>Down the Rabbit-Hole.</p>")))

    assert [" ".join(p.split()) for p in book.chapters[0].paragraphs] == [
        "Alice was here.",
        "Down the Rabbit-Hole.",
    ]


def test_a_comment_that_never_ends_with_only_space_after_it_loses_nothing(
    tmp_path: Path,
) -> None:
    book = read_html(_write(tmp_path, _page("<p>Alice was here.</p>") + "<!-- \n "))

    assert book.chapters[0].paragraphs == ("Alice was here.",)


@pytest.mark.parametrize(
    "markup",
    [
        pytest.param("<!-- c\n<html><body><p>Alice was here.</p></body></html>", id="before-html"),
        pytest.param(
            "<!DOCTYPE html>\n<!-- c\n<html><body><p>Alice was here.</p></body></html>",
            id="after-a-doctype",
        ),
        pytest.param(
            "<html><body><p>Intro.</p></body></html>\n<!-- c\n<p>More text here.</p>",
            id="after-html",
        ),
        pytest.param("<html><body><p>Hi</p></body></html><!-- trailing note", id="a-note-after"),
        pytest.param("<!-- Alice was here.", id="the-only-content"),
    ],
)
def test_a_comment_that_never_ends_outside_the_html_element_is_an_error(markup: str) -> None:
    # The check looked only inside <html>: a comment after it was lost without a word, and one
    # before it made the whole file one comment, read as an empty page.
    with pytest.raises(InvalidEbookError, match=r"book\.xhtml has a comment that never ends"):
        parse_document(markup.encode(), "book.xhtml")


@pytest.mark.parametrize(
    "markup",
    [
        pytest.param("<html><body><p>Hi</p></body></html><!-- </body></html>\n", id="after-html"),
        pytest.param("<!DOCTYPE html>\n<!-- \n", id="the-only-content"),
    ],
)
def test_a_comment_that_never_ends_outside_the_html_element_with_no_text_loses_nothing(
    markup: str,
) -> None:
    root = parse_document(markup.encode(), "book.xhtml")

    assert "<!--" not in "".join(root.itertext())


@pytest.mark.parametrize("start", ["<!-", "<!", "<?", "</", "</3", "<![CDATA["])
def test_a_cut_off_file_whose_bogus_comment_never_ends_is_an_error(start: str) -> None:
    # HTML reads "<!" without "--", "<?" and "</" before something that isn't a letter as a
    # comment up to the next ">". With no ">" after it, the rest of the file was lost without
    # a word: this was read as "Intro. Down" alone.
    markup = f"<p>Intro.</p><p>Down {start} the Rabbit-Hole, and Alice was tired"

    with pytest.raises(InvalidEbookError, match=r"book\.xhtml has a comment that never ends"):
        parse_document(markup.encode(), "book.xhtml")


@pytest.mark.parametrize(
    "markup",
    [
        pytest.param("<p>Alice was here.</p><![if !supportLists]>.<![endif]>", id="word-html"),
        pytest.param("<p>Alice was here, x < y", id="a-less-than-sign"),
        pytest.param("<p>Alice was here.</p><? a note ?>", id="an-ended-instruction"),
    ],
)
def test_a_bogus_comment_that_ends_or_a_lone_less_than_sign_is_read(markup: str) -> None:
    root = parse_document(markup.encode(), "book.xhtml")

    assert "Alice was here" in "".join(root.itertext())


def test_xhtml_and_sloppy_html_both_parse(tmp_path: Path) -> None:
    xhtml = (
        '<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body>'
        "<h1>X</h1><p>Well formed.</p></body></html>"
    )
    sloppy = "<h1>S<p>Unclosed paragraph<p>Another one<br>and a break"

    assert paragraphs_of(read_html(_write(tmp_path, xhtml, "a.xhtml"))) == [["Well formed."]]
    assert paragraphs_of(read_html(_write(tmp_path, sloppy, "b.htm"))) == [
        ["Unclosed paragraph", "Another one and a break"]
    ]


def test_every_sentence_of_the_source_is_in_the_book(tmp_path: Path) -> None:
    book = read_html(_write(tmp_path, _page(_chapters_html())))

    assert not set(sentences_of(expected_source_text())) - spoken_sentences(book)


# --- Project Gutenberg and Standard Ebooks pages --------------------------------------------

_OLD_HEADER = """
<h1>The Project Gutenberg EBook of Alice's Adventures in Wonderland<br>by Lewis Carroll</h1>
<h2>(#2 in our series by Lewis Carroll)</h2>
<pre>
Copyright laws are changing all over the world. Be sure to check the
copyright laws for your country before downloading this eBook.

Title: Alice's Adventures in Wonderland

*** START OF THE PROJECT GUTENBERG EBOOK, ALICE'S ADVENTURES IN WONDERLAND ***

(Additional editing by a volunteer)
</pre>
"""
_OLD_FOOTER = """
<pre>The last words of the book.

End of the Project Gutenberg EBook of Alice's Adventures in Wonderland, by Lewis Carroll

*** END OF THIS PROJECT GUTENBERG EBOOK ALICE'S ADVENTURES IN WONDERLAND ***

This file should be named alice30h.htm.
</pre>
<p>Donations are welcome, and the license follows.</p>
"""
_NEWER_HEADER = "<div>*** START OF THE PROJECT GUTENBERG EBOOK 11 ***</div>"
_NEWER_FOOTER = """
<div>*** END OF THE PROJECT GUTENBERG EBOOK 11 ***</div>
<div><p>Donations are welcome, and the license follows.</p></div>
"""


@pytest.mark.parametrize(
    ("header", "footer", "opening", "closing"),
    [
        pytest.param(
            _OLD_HEADER,
            _OLD_FOOTER,
            ["(Additional editing by a volunteer)"],
            ["The last words of the book."],
            id="old-pre",
        ),
        pytest.param(_NEWER_HEADER, _NEWER_FOOTER, [], [], id="bare-div"),
    ],
)
def test_gutenberg_lines_without_their_ids_drop_the_header_and_license(
    tmp_path: Path, header: str, footer: str, opening: list[str], closing: list[str]
) -> None:
    book = read_html(_write(tmp_path, _page(header + _chapters_html() + footer)))

    untitled = [""] if opening else []  # what follows the header's START line
    assert titles_of(book) == [*untitled, "Down the Rabbit-Hole", "The Pool of Tears"]
    assert paragraphs_of(book) == ([opening] if opening else []) + [
        [ALICE_1, ALICE_2],
        [ALICE_3, ISHMAEL, *closing],
    ]
    assert "Gutenberg" not in str(book.chapters) and "license" not in str(book.chapters)


@pytest.mark.parametrize("end", ["end", "End"])
def test_a_note_that_wraps_before_end_of_this_ebook_never_ends_the_book(
    tmp_path: Path, end: str
) -> None:
    """A line break in a paragraph's source is a line start, so the sentence below must not be
    taken for Project Gutenberg's end line: everything after that line would be cut."""
    note = (
        "<p>Transcriber's Note: Footnotes have been collected at the\n"
        f"{end} of this Project Gutenberg eBook, after the last chapter.</p>"
    )

    book = read_html(_write(tmp_path, _page(note + _chapters_html())))

    assert titles_of(book) == ["", "Down the Rabbit-Hole", "The Pool of Tears"]
    assert paragraphs_of(book)[1:] == [[ALICE_1, ALICE_2], [ALICE_3, ISHMAEL]]
    assert f"the {end} of this Project Gutenberg eBook" in paragraphs_of(book)[0][0]


def test_standard_ebooks_back_matter_and_notes_in_a_single_page(tmp_path: Path) -> None:
    body = f"""
        <section id="chapter-1" epub:type="chapter"><h2>Down the Rabbit-Hole</h2>
          <p>{ALICE_1.replace(" ", ' <a href="#note-1" epub:type="noteref">1</a> ', 1)}</p>
        </section>
        <section id="endnotes" epub:type="backmatter endnotes"><h2>Endnotes</h2>
          <ol><li id="note-1" epub:type="endnote"><p>Written for Alice Liddell.
            <a href="#noteref-1" epub:type="backlink">↩︎</a></p></li></ol></section>
        <section id="colophon" epub:type="backmatter colophon"><h2>Colophon</h2>
          <p>This ebook was produced for Standard Ebooks.</p></section>
        <section id="uncopyright" epub:type="backmatter copyright-page"><h2>Uncopyright</h2>
          <p>May you do good and not evil.</p></section>
    """

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["Down the Rabbit-Hole", "Endnotes"]
    assert paragraphs_of(book)[1] == ["Written for Alice Liddell."]
    cleaned = clean(book)
    assert [chapter.title for chapter in cleaned.book.chapters] == ["Down the Rabbit-Hole"]
    assert cleaned.book.chapters[0].paragraphs == (ALICE_1,)
    at_end = clean(book, CleanupOptions(footnotes="end")).book.chapters
    assert at_end[1].title == "Endnotes"
    assert at_end[1].paragraphs == ("Written for Alice Liddell.",)


# Note links without a note's tags, as Project Gutenberg and converters write them. Each case:
# the paragraph's markup, what cleanup leaves to read, the same with note markers kept, and
# the words a listener hears (with markers removed).
_PLAIN_NOTE_LINKS = {
    "sup-around-link": (
        'In 1905<sup><a href="#fn1">1</a></sup> the war began.',
        "In 1905 the war began.",
        "In 1905 1 the war began.",
        "In nineteen oh five the war began.",
    ),
    "bracketed-link": (
        'By 1910<a href="#fn2">[2]</a> it was over.',
        "By 1910 it was over.",
        "By 1910 [2] it was over.",
        "By nineteen ten it was over.",
    ),
    "link-around-sup": (
        'These little <a id="footnote1tag"/><a href="book.html#footnote1" class="pginternal">'
        "<sup>1</sup></a> volumes sold.",
        "These little volumes sold.",
        "These little 1 volumes sold.",
        "These little volumes sold.",
    ),
    "sup-around-bracketed-link": (
        'The town grew<sup>[<a href="#fn3">3</a>]</sup>.',
        "The town grew.",
        "The town grew [3].",
        "The town grew.",
    ),
}
# Raised numbers and links that aren't notes, read as their own words.
_NOT_NOTE_LINKS = {
    "raised-number-without-link": (
        "They won 300<sup>3</sup> prizes.",
        "They won 300 3 prizes.",
        "They won three hundred three prizes.",
    ),
    "raised-minus": ("It was 10<sup>-6</sup> metres.", "It was 10 -6 metres.", None),
    "link-around-words": (
        'See <a href="#ch2">the second chapter</a> for more.',
        "See the second chapter for more.",
        "See the second chapter for more.",
    ),
    "chapter-cross-reference": (
        'As we saw in chapter <a href="#ch2">2</a>, the war ended.',
        "As we saw in chapter 2, the war ended.",
        "As we saw in chapter two, the war ended.",
    ),
    "link-label-after-a-word": (
        'Read chapter<a href="#ch2">2</a> next.',
        "Read chapter 2 next.",
        None,
    ),
    "web-link-in-sup": (
        'Sold 40<sup><a href="https://example.org/#fn1">1</a></sup> copies.',
        "Sold 40 1 copies.",
        "Sold forty one copies.",
    ),
    "ordinal": ("On the 1<sup>st</sup> of May.", "On the 1st of May.", None),
    # eSpeak says "a1" with the letter's name, and "a 1" with the word "a".
    "after-a-single-letter": (
        "Namely a<sup>1</sup> and m<sup>1</sup>.",
        "Namely a1 and m1.",
        None,
    ),
    "after-a-decade": (
        "In the 1990s<sup>2</sup> it grew.",
        "In the 1990s 2 it grew.",
        "In the nineteen nineties two it grew.",
    ),
}
_NOTES = (
    '<p id="fn1">1. The war began in the spring.</p>'
    # A note that opens with its own label, linking back: the label stays (it's no reference).
    '<p id="fn2"><a href="#ref2">[2]</a> It was over by the winter.</p>'
    '<p id="fn3"><sup><a href="#ref3">3</a></sup>. A small town by the sea.</p>'
    '<p class="footnote"><a id="footnote1"/>Footnote 1: Two volumes in all.</p>'
)


def _chunk_texts(book: Book) -> list[str]:
    """The text of every chunk planned for the first chapter, checked to hold every word of
    its paragraphs after text prep."""
    chunks = plan_chunks(book, 200)[0]
    verify_coverage(TextPrep.for_language("en").chapter(book.chapters[0]), chunks)
    return [chunk.text for chunk in chunks]


@pytest.mark.parametrize("case", list(_PLAIN_NOTE_LINKS), ids=list(_PLAIN_NOTE_LINKS))
def test_plain_note_links_are_note_references(tmp_path: Path, case: str) -> None:
    """A link into the book, raised or bracketed like a note's label, is a note reference even
    without a note's tags: cleanup removes it, the switch keeps it, and its number never runs
    into the number before it ("In 1905¹" is not "19051"). The notes it points to that aren't
    tagged as notes are still read where they are."""
    markup, removed, kept, heard = _PLAIN_NOTE_LINKS[case]
    book = read_html(_write(tmp_path, _page(f"<h1>One</h1><p>{markup}</p>{_NOTES}")))

    cleaned = clean(book)
    assert cleaned.book.chapters[0].paragraphs == (
        removed,
        "1. The war began in the spring.",
        "[2] It was over by the winter.",
        "3. A small town by the sea.",
    )  # the tagged note ("Footnote 1") is dropped, as --footnotes drop says
    assert [r.rule for r in cleaned.removed].count("footnote-markers") == 1
    without_switch = clean(book, CleanupOptions(footnote_markers=False))
    assert without_switch.book.chapters[0].paragraphs[0] == kept
    texts = _chunk_texts(cleaned.book)
    assert heard in texts
    assert "The war began in the spring." in texts and "A small town by the sea." in texts


@pytest.mark.parametrize("case", list(_NOT_NOTE_LINKS), ids=list(_NOT_NOTE_LINKS))
def test_raised_numbers_and_links_that_arent_notes_are_read_as_words(
    tmp_path: Path, case: str
) -> None:
    markup, read, heard = _NOT_NOTE_LINKS[case]
    book = read_html(_write(tmp_path, _page(f"<h1>One</h1><p>{markup}</p>")))

    cleaned = clean(book)
    assert cleaned.book.chapters[0].paragraphs == (read,)
    assert not cleaned.removed
    if heard is not None:
        assert _chunk_texts(cleaned.book) == ["One", heard]


# A <sup> typed as a note reference is one wherever it is and whatever it holds, as on any
# other element. Each case: the paragraph's markup, what cleanup leaves, the same with note
# markers kept, and the label it removes.
_TYPED_RAISED_NOTES = {
    "typed-sup": (
        '<p>The town<sup epub:type="noteref">1</sup> grew.</p>',
        "The town grew.",
        "The town 1 grew.",
        "1",
    ),
    "role-sup-bracketed": (
        '<p>Before<sup role="doc-noteref">[3]</sup>, after.</p>',
        "Before, after.",
        "Before [3], after.",
        "[3]",
    ),
    "typed-sup-opening-a-paragraph": (
        '<p><sup epub:type="noteref">1</sup> Opening note ref.</p>',
        "Opening note ref.",
        "1 Opening note ref.",
        "1",
    ),
    "typed-sup-with-a-web-link": (
        '<p>He said<sup epub:type="noteref"><a href="https://example.org/n">1</a></sup> that.</p>',
        "He said that.",
        "He said 1 that.",
        "1",
    ),
}


@pytest.mark.parametrize("case", list(_TYPED_RAISED_NOTES), ids=list(_TYPED_RAISED_NOTES))
def test_a_sup_typed_as_a_note_reference_is_one(tmp_path: Path, case: str) -> None:
    markup, removed, kept, label = _TYPED_RAISED_NOTES[case]
    book = read_html(_write(tmp_path, _page(f"<h1>One</h1>{markup}")))

    cleaned = clean(book)
    assert cleaned.book.chapters[0].paragraphs == (removed,)
    assert [(r.rule, r.text) for r in cleaned.removed] == [("footnote-markers", label)]
    without_switch = clean(book, CleanupOptions(footnote_markers=False))
    assert without_switch.book.chapters[0].paragraphs == (kept,)
    assert _chunk_texts(cleaned.book)[1:] == [removed]


def test_a_raised_number_after_a_note_reference_stays_apart_from_the_number_before(
    tmp_path: Path,
) -> None:
    """The word break is kept after a removed note reference too: "1905¹²" isn't "19052"."""
    markup = (
        '<p>In 1905<sup><a href="#fn1">1</a></sup><sup>2</sup> the war began.</p>'
        '<p>Said<sup><a href="#n1">1</a></sup><sup>2</sup> the man.</p>'
    )
    book = read_html(_write(tmp_path, _page(f"<h1>One</h1>{markup}")))

    cleaned = clean(book)
    assert cleaned.book.chapters[0].paragraphs == ("In 1905 2 the war began.", "Said 2 the man.")
    assert [r.text for r in cleaned.removed] == ["1", "1"]  # no word break in the label
    kept = clean(book, CleanupOptions(footnote_markers=False)).book.chapters[0].paragraphs
    assert kept == ("In 1905 1 2 the war began.", "Said 1 2 the man.")
    assert _chunk_texts(cleaned.book)[1:] == [
        "In nineteen oh five two the war began.",
        "Said two the man.",
    ]


def test_a_bracketed_year_linked_into_the_book_is_read(tmp_path: Path) -> None:
    """A link labelled like a year in brackets may be the book's own text (a dated reference),
    so it isn't taken for a note's label, and it's read."""
    markup = '<p>In <a href="#y1905">[1905]</a> it ended, by 1910<a href="#fn2">[2]</a>.</p>'
    book = read_html(_write(tmp_path, _page(f"<h1>One</h1>{markup}")))

    cleaned = clean(book)
    assert cleaned.book.chapters[0].paragraphs == ("In [1905] it ended, by 1910.",)
    assert [r.text for r in cleaned.removed] == ["[2]"]


def test_a_long_word_before_a_raised_number_is_read_quickly(tmp_path: Path) -> None:
    """Checking for a word before a raised number looks only at the end of the text before it,
    so a long unbroken run of letters (a DNA sequence, unpunctuated Chinese) doesn't take
    quadratic time."""
    sequence = "ACGT" * 50_000
    markup = f"<p>The sequence is {sequence}. It was read in 1905<sup>1</sup> by them.</p>"
    path = _write(tmp_path, _page(f"<h1>One</h1>{markup}"))

    start = time.monotonic()
    book = read_html(path)
    assert time.monotonic() - start < 10  # quadratic, this took hours
    assert book.chapters[0].paragraphs == (
        f"The sequence is {sequence}. It was read in 1905 1 by them.",
    )


# Old Project Gutenberg HTML puts the contents under an <h2> and the stories in <h3>. With two
# stories or more the reader starts a chapter at each <h3> (see chapter_level), but with one it
# files the story under "Contents", so cleanup must see that the section isn't a list. A play's
# short speeches and a poem's lines look like the lines of a list, so they're here too
# (generated, every line different).
_PAIRS = [
    (thing, place)
    for thing in ("fan", "gloves", "watch", "key", "bottle", "cake", "door", "hedge")
    for place in ("hall", "pool", "garden", "table", "burrow", "river", "court", "wood")
]
_LONG_STORIES = {
    "I. Down the Rabbit-Hole": [ALICE_1, ALICE_2] * 4,
    "II. The Pool of Tears": [ALICE_3, ISHMAEL] * 4,
}
_PLAY = {
    "Act I": [
        f"ALICE. I left the {thing} by the {place}, and the Rabbit took it."
        for thing, place in _PAIRS
    ],
    "Act II": [
        f"THE RABBIT. My {thing} is by the {place}, and I am late." for thing, place in _PAIRS
    ],
}
_POEMS = {
    "The Hall": [f"The {thing} lay waiting by the {place}," for thing, place in _PAIRS[:32]],
    "The Wood": [f"And the {thing} went down to the {place}." for thing, place in _PAIRS[32:]],
}
_ONE_STORY = {"I. Down the Rabbit-Hole": [ALICE_1, ALICE_2, ALICE_3, ISHMAEL] * 4}
_ONE_ACT = {"Act I": _PLAY["Act I"]}
_ONE_POEM = {"The Hall": [*_POEMS["The Hall"], *_POEMS["The Wood"]]}


def _under_contents(tmp_path: Path, stories: dict[str, list[str]]) -> CleanupResult:
    """Clean an old Project Gutenberg page with ``stories`` in <h3> under "Contents"."""
    body = (
        "<h1>Alice</h1><h2>Preface</h2>"
        + "".join(f"<p>{escape(p)}</p>" for p in (ALICE_1, ALICE_2, ISHMAEL))
        + "<h2>Contents</h2>"
        + "".join(f'<p><a href="#c{n}">{escape(t)}</a></p>' for n, t in enumerate(stories))
        + "".join(
            f'<h3 id="c{n}">{escape(title)}</h3>' + "".join(f"<p>{escape(p)}</p>" for p in text)
            for n, (title, text) in enumerate(stories.items())
        )
    )
    return clean(read_html(_write(tmp_path, _page(body))))


def _assert_all_voiced(result: CleanupResult, stories: dict[str, list[str]]) -> None:
    kept = Book("Alice", (), None, tuple(result.book.chapters[i] for i in result.kept))
    assert not set(sentences_of([p for text in stories.values() for p in text])) - (
        spoken_sentences(kept)
    )


@pytest.mark.parametrize(
    "stories", [_ONE_STORY, _ONE_ACT, _ONE_POEM], ids=["story", "play", "poem"]
)
def test_a_story_left_under_a_contents_heading_is_voiced(
    tmp_path: Path, stories: dict[str, list[str]]
) -> None:
    """Cleanup must not skip the story, the play or the poem as contents."""
    result = _under_contents(tmp_path, stories)

    assert titles_of(result.book) == ["Alice", "Preface", "Contents"]
    assert result.kept == [1, 2]
    _assert_all_voiced(result, stories)


@pytest.mark.parametrize(
    "stories", [_LONG_STORIES, _PLAY, _POEMS], ids=["stories", "play", "poems"]
)
def test_stories_under_a_contents_heading_are_voiced(
    tmp_path: Path, stories: dict[str, list[str]]
) -> None:
    """The reader starts their chapters, and cleanup skips none of them."""
    result = _under_contents(tmp_path, stories)

    assert titles_of(result.book) == ["Alice", "Preface", "Contents", *stories]
    assert {1, 3, 4} <= set(result.kept)
    _assert_all_voiced(result, stories)


# --- Safety --------------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["", "<html><head><title>T</title></head><body></body></html>"])
def test_a_page_with_no_text_is_refused(tmp_path: Path, content: str) -> None:
    with pytest.raises(InvalidEbookError, match="no readable text"):
        read_html(_write(tmp_path, content))


def test_a_page_too_large_to_read_safely_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 1_000)

    with pytest.raises(InvalidEbookError, match=r"^book\.html is too large to read safely$"):
        read_html(_write(tmp_path, _page("<p>" + "word " * 1_000 + "</p>")))


def _picture(size: int, seed: int) -> str:
    """A picture of ``size`` random bytes as a data: URI, as a page saved as one file has it."""
    data = base64.b64encode(random.Random(seed).randbytes(size)).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def test_a_page_with_its_pictures_inside_it_is_read_completely(tmp_path: Path) -> None:
    """A book saved as one page (pandoc's --embed-resources, a browser's "save as one file")
    carries its pictures as data: URIs. They're bytes, not markup, so this 24 MB page with six
    4 MB pictures is read, every paragraph of it, though one markup file may have only 16 MB."""
    texts = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL]
    body: list[str] = []
    expected: list[list[str]] = []
    for chapter in range(1, 7):
        paragraphs = [f"{chapter}.{n}. {texts[n % len(texts)]}" for n in range(20)]
        body.append(f"<h2>Chapter {chapter}</h2>")
        body.append(f'<p><img alt="" src="{_picture(3_000_000, chapter)}"/></p>')
        body.extend(f"<p>{escape(text)}</p>" for text in paragraphs)
        expected.append(paragraphs)
    path = _write(tmp_path, _page("\n".join(body)))
    assert path.stat().st_size > 24_000_000 > _markup.MAX_DOCUMENT_BYTES

    book = read_html(path)

    assert titles_of(book) == [f"Chapter {chapter}" for chapter in range(1, 7)]
    assert paragraphs_of(book) == expected


def test_a_page_as_large_as_a_single_file_book_may_be_is_never_too_much_in_all() -> None:
    """A page's pictures count toward the book's limit on markup (base64 in text is text the
    reader keeps), and the page is the whole book, so the most a page may have is within it.
    The 24 MB page above, and Pride and Prejudice with its 164 pictures (34 MB), are read."""
    assert _markup.MAX_FILE_BYTES <= _markup.MAX_BOOK_MARKUP_BYTES


def test_a_page_s_pictures_count_toward_the_limit_on_markup_in_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 20_000)
    monkeypatch.setattr(_markup, "MAX_BOOK_MARKUP_BYTES", 100_000)
    picture = f'<p><img alt="" src="{_picture(60_000, 1)}"/></p>'

    book = read_html(_write(tmp_path, _page(picture + f"<p>{ALICE_1}</p>")))
    assert paragraphs_of(book) == [[ALICE_1]]

    with pytest.raises(
        InvalidEbookError,
        match=r"^book\.html has more pictures inside its pages than Tomecast can read safely$",
    ):
        read_html(_write(tmp_path, _page(picture * 2 + f"<p>{ALICE_1}</p>")))


def test_a_page_s_pictures_let_no_more_markup_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 20_000)
    picture = f'<p><img alt="" src="{_picture(100_000, 1)}"/></p>'

    book = read_html(_write(tmp_path, _page(picture + f"<p>{ALICE_1}</p>")))
    assert paragraphs_of(book) == [[ALICE_1]]

    with pytest.raises(InvalidEbookError, match=r"^book\.html is too large to read safely$"):
        read_html(_write(tmp_path, _page(picture + "<p>" + "word " * 5_000 + "</p>")))


def _wrapped_picture(size: int, seed: int) -> str:
    """A picture as a data: URI whose base64 is wrapped at 76 characters, as MIME and Python's
    base64.encodebytes write it."""
    data = base64.encodebytes(random.Random(seed).randbytes(size)).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def test_a_page_with_wrapped_pictures_inside_it_is_read_completely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Base64 wrapped in lines is a picture too: a 21 MB page of five 4 MB wrapped pictures
    and 4,500 words was refused as too large, though its markup is small."""
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 150_000)
    body: list[str] = []
    expected: list[str] = []
    for n in range(5):
        texts = [f"{n}.{m}. {ALICE_1}" for m in range(10)]
        body.extend(f"<p>{escape(text)}</p>" for text in texts)
        body.append(f'<img alt="" src="{_wrapped_picture(100_000, n)}"/>')
        expected.extend(texts)
    path = _write(tmp_path, _page("<h1>Pictures</h1>" + "\n".join(body)))
    assert path.stat().st_size > 600_000 > 150_000

    book = read_html(path)

    assert [text for chapter in paragraphs_of(book) for text in chapter] == expected


def test_a_page_with_indented_wrapped_pictures_inside_it_is_read_completely(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of whitespace starts one attribute at most, so an indented line of base64 counts
    as one break: a 13.8 MB page whose pictures' lines were indented 32 spaces was refused as
    too large, though every word of it was read before."""
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 40_000)
    indent = " " * 32
    body: list[str] = []
    expected: list[str] = []
    for n in range(2):
        data = base64.encodebytes(random.Random(n).randbytes(50_000)).decode("ascii")
        lines = "".join(f"\n{indent}{line}" for line in data.splitlines())
        texts = [f"{n}.{m}. {ALICE_1}" for m in range(3)]
        body.extend(f"<p>{escape(text)}</p>" for text in texts)
        body.append(f'<img alt="" src="data:image/jpeg;base64,{lines}\n{indent}"/>')
        expected.extend(texts)
    path = _write(tmp_path, _page("<h1>Pictures</h1>" + "\n".join(body)))
    assert path.stat().st_size > 190_000

    book = read_html(path)

    assert [text for chapter in paragraphs_of(book) for text in chapter] == expected


def test_wrapped_base64_out_of_place_counts_as_markup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Out of place in a tag, whitespace in base64 starts an attribute, as a "/" does, so it
    counts as markup too."""
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 20_000)
    names = " ".join(f"a{n}" for n in range(6_000))
    page = _page(f"<p data:image/png;base64,{names}>Text.</p>")
    paragraph = _markup.parse_document(page.encode(), "book.html").find(".//p")
    assert paragraph is not None
    assert len(paragraph.attrib) > 6_000  # one after each space

    with pytest.raises(InvalidEbookError, match=r"^book\.html is too large to read safely$"):
        read_html(_write(tmp_path, page))


def test_base64_out_of_place_counts_as_markup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In a tag, out of place, each "/" in base64 starts an attribute of its own, so a page
    can't pass off markup as a picture: "/" counts."""
    monkeypatch.setattr(_markup, "MAX_DOCUMENT_BYTES", 20_000)
    names = "/".join(f"a{n}" for n in range(6_000))
    page = _page(f"<p data:image/png;base64,{names}>Text.</p>")
    paragraph = _markup.parse_document(page.encode(), "book.html").find(".//p")
    assert paragraph is not None
    assert len(paragraph.attrib) > 6_000  # one after each "/"

    with pytest.raises(InvalidEbookError, match=r"^book\.html is too large to read safely$"):
        read_html(_write(tmp_path, page))


# --- Chapters from heading levels ----------------------------------------------------------

_STORIES = (
    ("I. Down the Rabbit-Hole", ALICE_1),
    ("II. The Pool of Tears", ALICE_2),
    ("III. A Caucus-Race", ALICE_3),
    ("IV. Loomings", ISHMAEL),
)


def test_h3_chapters_under_h2_parts_start_chapters(tmp_path: Path) -> None:
    # As in a Standard Ebooks single-page book: <h1> title, <h2> parts, <h3> chapters numbered
    # from I again in each part.
    numbers = ("I", "II", "III", "IV")
    texts = [text for _, text in _STORIES]

    def part(title: str, subtitle: str) -> str:
        return f"<h2>{title}</h2><p>{subtitle}</p>" + "".join(
            f"<h3>{number}</h3><p>{escape(text)}</p>"
            for number, text in zip(numbers, texts, strict=True)
        )

    body = (
        "<h1>A Tale of Two Cities</h1><h2>Contents</h2><p>Book the First</p>"
        + part("Book the First", "Recalled to Life")
        + part("Book the Second", "The Golden Thread")
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == [
        "A Tale of Two Cities",
        "Contents",
        "Book the First",
        *numbers,
        "Book the Second",
        *numbers,
    ]
    assert paragraphs_of(book) == [
        [],
        ["Book the First"],
        ["Recalled to Life"],
        *([text] for text in texts),
        ["The Golden Thread"],
        *([text] for text in texts),
    ]
    assert not set(sentences_of(texts)) - spoken_sentences(book)


def test_stories_in_h3_under_one_contents_h2_start_chapters(tmp_path: Path) -> None:
    # As in old Project Gutenberg HTML: the stories' <h3>s sit in the <h2> "CONTENTS" section.
    body = (
        "<h1>Stories</h1><h2>Preface</h2><p>These stories first appeared in a magazine.</p>"
        "<h2>Contents</h2>"
        + "".join(f"<p>{title}</p>" for title, _ in _STORIES[:2])
        + "".join(f"<h3>{title}</h3><p>{escape(text)}</p>" for title, text in _STORIES[:2])
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book)[-2:] == [title for title, _ in _STORIES[:2]]
    assert paragraphs_of(book)[-2:] == [[text] for _, text in _STORIES[:2]]


def test_a_subtitle_under_each_chapter_heading_does_not_split_chapters(tmp_path: Path) -> None:
    body = "".join(
        f"<h2>Chapter {number}</h2><h3>{title}</h3><p>{escape(text)}</p>"
        for number, (title, text) in enumerate(_STORIES, start=1)
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == [f"Chapter {number}" for number in range(1, 5)]
    assert paragraphs_of(book) == [[title, text] for title, text in _STORIES]


def test_sections_inside_one_long_chapter_stay_paragraphs(tmp_path: Path) -> None:
    # As in Project Gutenberg's Sherlock Holmes: one story has parts I, II and III in <h3>.
    body = (
        "<h2>A Scandal in Bohemia</h2><h3>I.</h3><p>Short.</p><h3>II.</h3><p>Short.</p>"
        "<h3>III.</h3><p>Short.</p>"
        + "".join(f"<h2>{title}</h2><p>{escape(text)}</p>" for title, text in _STORIES)
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["A Scandal in Bohemia", *(title for title, _ in _STORIES)]


_REPORT = ("Introduction", "Methods", "Results", "Discussion", "Conclusion")
_LIFE = ("The Early Years", "Into the City", "A Long Winter", "The War", "Afterwards")
_LEAD_IN = "Alice was beginning to get very tired of sitting by her sister."  # 12 words
_VERSE = "Twinkle, twinkle, little bat! How I wonder what you're at!"
# Section names, all different: (Rain, Snow, Wind, Frost) for the first chapter, and so on.
_NAMES = (
    "Rain", "Snow", "Wind", "Frost", "Fog", "Hail", "Storm", "Thunder", "Sun", "Cloud",
    "Dew", "Mist", "Ice", "Sleet", "Gale", "Haze", "Drizzle", "Breeze", "Squall", "Blizzard",
)  # fmt: skip
_SECTION_TEXTS = (ALICE_2, ALICE_3, ISHMAEL)


def _names(chapter: int, count: int = 4) -> tuple[str, ...]:
    return _NAMES[chapter * count : (chapter + 1) * count]


def _sectioned(
    chapters: list[tuple[str, tuple[str, ...]]], summary: str
) -> tuple[str, list[list[str]]]:
    """A page of <h2> chapters, each with a summary paragraph (if any) and then <h3> sections,
    and the paragraphs each chapter should have."""
    body, expected = "", []
    for title, sections in chapters:
        body += f"<h2>{escape(title)}</h2>" + (f"<p>{escape(summary)}</p>" if summary else "")
        paragraphs = [summary] if summary else []
        for number, section in enumerate(sections):
            text = _SECTION_TEXTS[number % len(_SECTION_TEXTS)]
            body += f"<h3>{escape(section)}</h3><p>{escape(text)}</p>"
            paragraphs += [section, text]
        expected.append(paragraphs)
    return body, expected


@pytest.mark.parametrize(
    ("chapters", "summary"),
    [
        # Each chapter sums up its sections before them, as in a report or a thesis.
        ([(title, _names(i)) for i, title in enumerate(_REPORT)], ALICE_1),
        ([(title, ("Background", "Details")) for title in _REPORT], ALICE_1),
        (
            [
                (f"Chapter {n}. Variation", tuple(f"Section {s}: Subtopic" for s in (1, 2, 3)))
                for n in range(1, 11)
            ],
            ALICE_1,
        ),
        # The same section names in every chapter.
        ([(title, ("Overview", "Evidence")) for title in _REPORT], ""),
        ([(title, ("Overview", "Evidence", "Summary", "Notes")) for title in _REPORT], ""),
        # Chapters titled as chapters, with named scenes.
        ([(f"Chapter {i + 1}", _names(i)) for i in range(5)], ""),
        # Section numbers under each chapter's number.
        (
            [
                (
                    f"{i + 1} {title}",
                    tuple(f"{i + 1}.{n} {name}" for n, name in enumerate(_names(i), start=1)),
                )
                for i, title in enumerate(_REPORT)
            ],
            "",
        ),
        # Only a few sections in each chapter.
        ([(title, _names(i, count=3)) for i, title in enumerate(_REPORT)], ""),
        # Named chapters with named sections, all different, and no summary or a short one.
        ([(title, _names(i)) for i, title in enumerate(_LIFE)], ""),
        ([(title, _names(i, count=5)) for i, title in enumerate(_LIFE[:4])], _LEAD_IN),
        # One chapter, numbered, with named sections.
        ([("IV", _names(0, count=5))], ""),
    ],
    ids=[
        "summaries",
        "summaries-and-the-same-names",
        "summaries-and-numbered-sections",
        "the-same-two-names",
        "the-same-four-names",
        "chapter-titles",
        "section-numbers",
        "three-sections-each",
        "four-named-sections-each",
        "a-short-lead-in-and-five-named-sections",
        "one-numbered-chapter",
    ],
)
def test_sections_in_every_chapter_stay_paragraphs(
    tmp_path: Path, chapters: list[tuple[str, tuple[str, ...]]], summary: str
) -> None:
    body, expected = _sectioned(chapters, summary)

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == [title for title, _ in chapters]
    assert paragraphs_of(book) == expected
    source = [title for title, _ in chapters] + [text for chapter in expected for text in chapter]
    assert not set(sentences_of(source)) - spoken_sentences(book)


def test_a_book_of_named_chapters_with_named_sections_reads_every_chapter(
    tmp_path: Path,
) -> None:
    # A biography: an <h1> title, then <h2> chapters, each with four <h3> sections.
    body, expected = _sectioned([(title, _names(i)) for i, title in enumerate(_LIFE)], "")
    body = "<h1>A Life</h1>" + body

    book = read_html(_write(tmp_path, _page(body, head="<title>A Life</title>")))
    result = clean(book)

    assert titles_of(book) == ["A Life", *_LIFE]
    assert paragraphs_of(book)[1:] == expected
    # Only the title page is left out: every chapter, and its heading, is read.
    assert [book.chapters[index].title for index in result.kept] == list(_LIFE)


@pytest.mark.parametrize(
    ("parts", "chapters"),
    [
        # Named parts holding numbered chapters.
        (("The Old World", "The New World"), [f"Chapter {n}" for n in range(1, 9)]),
        # Parts titled as parts, holding named chapters.
        (("Part One", "Part Two"), list(_NAMES[:8])),
        (("Book the First", "Book the Second"), list(_NAMES[:8])),
        (("The First Part", "The Second Part"), list(_NAMES[:8])),
        (("Act I", "Act II"), [f"Scene {n}" for n in (1, 2, 3, 4, 1, 2, 3, 4)]),
    ],
    ids=["named-parts", "part-one", "book-the-first", "the-first-part", "acts-and-scenes"],
)
def test_chapters_in_parts_start_chapters(
    tmp_path: Path, parts: tuple[str, str], chapters: list[str]
) -> None:
    # Each chapter is a few paragraphs long (over 100 words), as chapters are.
    texts = [
        [ALICE_1, ALICE_2, _SECTION_TEXTS[n % len(_SECTION_TEXTS)]] for n in range(len(chapters))
    ]
    body = "".join(
        f"<h2>{escape(part)}</h2>"
        + "".join(
            f"<h3>{escape(title)}</h3>" + "".join(f"<p>{escape(p)}</p>" for p in paragraphs)
            for title, paragraphs in list(zip(chapters, texts, strict=True))[4 * i : 4 * i + 4]
        )
        for i, part in enumerate(parts)
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == [parts[0], *chapters[:4], parts[1], *chapters[4:]]
    assert paragraphs_of(book) == [[], *texts[:4], [], *texts[4:]]


@pytest.mark.parametrize(
    ("parts", "chapters"),
    [
        (("Act I", "Act II"), [f"Scene {n}" for n in (1, 2, 3, 4, 1, 2, 3, 4)]),
        (("ACT I", "ACT II"), [f"SCENE {n}. The {name}." for n, name in enumerate(_NAMES[:8])]),
        (("The First Part", "The Second Part"), list(_NAMES[:8])),
        (("FIRST PART", "SECOND PART"), list(_NAMES[:8])),
        (("Part One", "Part Two"), list(_NAMES[:8])),
        (("Book the First", "Book the Second"), list(_NAMES[:8])),
    ],
    ids=["acts", "acts-in-capitals", "the-first-part", "first-part", "part-one", "book-the-first"],
)
def test_the_first_parts_heading_is_read(
    tmp_path: Path, parts: tuple[str, str], chapters: list[str]
) -> None:
    """#111: cleanup skipped the first part's heading ("Act I") as front matter, and read
    the others."""
    body = "".join(
        f"<h2>{escape(part)}</h2>"
        + "".join(
            f"<h3>{escape(title)}</h3><p>{escape(ALICE_1)}</p><p>{escape(ALICE_2)}</p>"
            for title in chapters[4 * i : 4 * i + 4]
        )
        for i, part in enumerate(parts)
    )
    book = read_html(_write(tmp_path, _page(body)))

    result = clean(book)

    titles = [parts[0], *chapters[:4], parts[1], *chapters[4:]]
    assert titles_of(book) == titles
    assert [book.chapters[index].title for index in result.kept] == titles
    assert not set(sentences_of([*titles, ALICE_1, ALICE_2])) - _voiced(book)


# The Gold-Bug (Poe, 1843): its motto and the opening of its first part.
GOLD_BUG_MOTTO = (
    "What ho! what ho! this fellow is dancing mad! He hath been bitten by the Tarantula.",
    "All in the Wrong.",
)
LEGRAND = (
    "Many years ago, I contracted an intimacy with a Mr. William Legrand. He was of an ancient "
    "Huguenot family, and had once been wealthy; but a series of misfortunes had reduced him to "
    "want. To avoid the mortification consequent upon his disasters, he left New Orleans, the "
    "city of his forefathers, and took up his residence at Sullivan\u2019s Island, near "
    "Charleston, South Carolina."
)


def _gold_bug(tmp_path: Path, under_title: tuple[str, ...], title: str) -> Book:
    body = "<h2>The Gold-Bug</h2>" + "".join(f"<p>{escape(line)}</p>" for line in under_title)
    body += "".join(
        f"<h3>{part}</h3><p>{escape(LEGRAND)}</p><p>{escape(ALICE_2)}</p>"
        for part in ("I", "II", "III")
    )
    return read_html(_write(tmp_path, _page(body, head=f"<title>{escape(title)}</title>")))


@pytest.mark.parametrize("title", ["The Gold-Bug", "Tales"])
def test_a_motto_under_the_books_own_heading_is_read(tmp_path: Path, title: str) -> None:
    """finish #94: a heading with the book's title over its motto and its numbered parts was
    taken for a half-title page, and the motto was skipped with it."""
    book = _gold_bug(tmp_path, GOLD_BUG_MOTTO, title)

    result = clean(book)

    assert titles_of(book) == ["The Gold-Bug", "I", "II", "III"]
    assert result.matter == (None, None, None, None)
    assert not set(sentences_of([*GOLD_BUG_MOTTO, LEGRAND, ALICE_2])) - _voiced(book)


@pytest.mark.parametrize(
    "under_title",
    [(), ("by Edgar Allan Poe",), ("Edgar Allan Poe",), ("A Tale",), ("Philadelphia, 1843.",)],
    ids=["alone", "credit", "author", "subtitle", "publisher"],
)
def test_a_half_title_page_is_still_skipped(tmp_path: Path, under_title: tuple[str, ...]) -> None:
    book = _gold_bug(tmp_path, under_title, "The Gold-Bug")

    result = clean(book)

    assert result.matter == (Matter.FRONT, None, None, None)
    assert not set(sentences_of([LEGRAND, ALICE_2])) - _voiced(book)


# Walden's epigraph (Thoreau, 1854).
WALDEN_EPIGRAPH = (
    "I do not propose to write an ode to dejection, but to brag as lustily as chanticleer in "
    "the morning, standing on his roost, if only to wake my neighbors up."
)


def test_a_short_epigraph_without_a_heading_before_the_first_chapter_is_read(
    tmp_path: Path,
) -> None:
    """#129: short text before the first heading was front matter by its size alone."""
    body = f"<p>{escape(WALDEN_EPIGRAPH)}</p>" + "".join(
        f"<h2>Chapter {n}</h2><p>{escape(ALICE_1)}</p><p>{escape(ALICE_2)}</p>" for n in (1, 2)
    )
    book = read_html(_write(tmp_path, _page(body, head="<title>Walden</title>")))

    result = clean(book)

    assert titles_of(book) == ["", "Chapter 1", "Chapter 2"]
    assert result.matter == (None, None, None)
    assert not set(sentences_of([WALDEN_EPIGRAPH, ALICE_1, ALICE_2])) - _voiced(book)


def test_an_interlude_between_parts_does_not_stop_their_chapters(tmp_path: Path) -> None:
    body = (
        "<h2>Part One</h2>"
        + "".join(f"<h3>{name}</h3><p>{escape(ALICE_2)}</p>" for name in _names(0))
        + f"<h2>Interlude</h2><p>{escape(ALICE_1)}</p>"
        + "<h2>Part Two</h2>"
        + "".join(f"<h3>{name}</h3><p>{escape(ALICE_3)}</p>" for name in _names(1))
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["Part One", *_names(0), "Interlude", "Part Two", *_names(1)]


def test_numbered_parts_of_a_few_poems_stay_in_their_poems(tmp_path: Path) -> None:
    # A collection of short poems, two of them long ones in numbered parts.
    poems = [f"Song of the {name}" for name in _NAMES[:8]]
    numbers = ("I", "II", "III", "IV", "V")
    body = ""
    for index, poem in enumerate(poems):
        body += f"<h2>{poem}</h2><p>{_VERSE}</p>"
        if index in (1, 5):
            body += "".join(f"<h3>{n}</h3><p>{escape(ISHMAEL)}</p>" for n in numbers)

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == poems
    assert paragraphs_of(book)[1] == [_VERSE, *(text for n in numbers for text in (n, ISHMAEL))]


def _voiced(book: Book) -> set[str]:
    """Every sentence voiced with the default cleanup (chapter titles included)."""
    result = clean(book)
    chapters = [result.book.chapters[index] for index in result.kept]
    return set(sentences_of([text for chapter in chapters for text in chapter.spoken_paragraphs()]))


def _section(title: str) -> str:
    """A heading and a chapter's worth of text (over 100 words)."""
    return f"<h3>{escape(title)}</h3><p>{escape(ALICE_1)}</p><p>{escape(ALICE_2)}</p>"


@pytest.mark.parametrize(
    "chapters",
    [
        # One chapter among others holds named sections, with most of the book's text.
        {"The Early Years": _names(0), "Afterwards": ()},
        # One story, in numbered parts.
        {"The Gold-Bug": ("I", "II", "III")},
        # Sections numbered from 1 again in each chapter.
        {
            title: tuple(f"{n}. {name}" for n, name in enumerate(_names(i), start=1))
            for i, title in enumerate(_REPORT[:3])
        },
    ],
    ids=["one-chapter-with-sections", "a-story-in-parts", "numbered-sections-in-each-chapter"],
)
def test_a_chapter_with_sections_is_read_with_its_title(
    tmp_path: Path, chapters: dict[str, tuple[str, ...]]
) -> None:
    body = "<h1>The Book</h1>" + "".join(
        f"<h2>{escape(title)}</h2>"
        + ("".join(_section(name) for name in names) or f"<p>{escape(ISHMAEL)}</p>")
        for title, names in chapters.items()
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["The Book", *chapters]
    # Every chapter is read, with its title, not only its sections.
    assert [book.chapters[index].title for index in clean(book).kept] == list(chapters)
    names = [name for names in chapters.values() for name in names]
    source = [*chapters, *names, ALICE_1, ALICE_2, ISHMAEL if "Afterwards" in chapters else ""]
    assert not set(sentences_of(source)) - _voiced(book)


@pytest.mark.parametrize(
    ("opening", "titles"),
    [("<h1>Verses</h1>", ["Verses"]), ("", ["Alice"])],
    ids=["under-the-title", "with-no-chapter-headings"],
)
def test_short_poems_at_the_start_are_read(tmp_path: Path, opening: str, titles: list[str]) -> None:
    # Made chapters, the first poems would be short sections before the book's text starts,
    # which cleanup takes for front matter. So the poems stay paragraphs.
    texts = (_VERSE, _VERSE, ALICE_3, f"{ALICE_1} {ALICE_2}", ISHMAEL, ALICE_1)
    body = opening + "".join(
        f"<h3>{name}</h3><p>{escape(text)}</p>"
        for name, text in zip(_names(0, count=6), texts, strict=True)
    )

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == titles
    assert not set(sentences_of([*_names(0, count=6), *texts])) - _voiced(book)


def test_a_short_opening_before_the_sections_of_a_page_is_read(tmp_path: Path) -> None:
    # A page with no <h1> or <h2>: an epigraph, then <h3> chapters.
    body = f"<p>{escape(_VERSE)}</p>" + "".join(_section(name) for name in _names(0))

    book = read_html(_write(tmp_path, _page(body)))

    assert titles_of(book) == ["Alice"]
    assert not set(sentences_of([_VERSE, *_names(0), ALICE_1, ALICE_2])) - _voiced(book)


# --- Metadata ------------------------------------------------------------------------------


def test_the_dublin_core_title_wins_over_the_page_title(tmp_path: Path) -> None:
    head = (
        "<title>Alice’s Adventures in Wonderland | Project Gutenberg</title>"
        '<meta name="dc.title" content="Alice\'s Adventures in Wonderland">'
        '<meta property="og:title" content="Not this one">'
        '<meta name="dc.creator" content="Carroll, Lewis, 1832-1898">'
    )

    book = read_html(_write(tmp_path, _page("<h1>One</h1><p>Text.</p>", head=head)))

    assert book.title == "Alice's Adventures in Wonderland"
    assert book.authors == ("Lewis Carroll",)


@pytest.mark.parametrize(
    ("head", "title", "authors"),
    [
        ('<meta property="og:title" content="The Great Gatsby">', "The Great Gatsby", ()),
        (
            "<title>Alice’s Adventures in Wonderland | Project Gutenberg</title>",
            "Alice’s Adventures in Wonderland",
            (),
        ),
        (
            "<title>The Project Gutenberg eBook of The Great Gatsby</title>",
            "The Great Gatsby",
            (),
        ),
        (
            "<title>The Project Gutenberg EBook of The Adventures of Sherlock Holmes, by Sir "
            "Arthur Conan Doyle</title>",
            "The Adventures of Sherlock Holmes",
            ("Sir Arthur Conan Doyle",),
        ),
        (
            "<title>A Tale of Two Cities, by the fire</title>",
            "A Tale of Two Cities, by the fire",
            (),
        ),
        # Project Gutenberg escapes a line break in its titles twice, so the parser leaves a
        # "&#10;" behind; so are other references, and characters that are never read go.
        (
            '<meta name="dc.title" content="A Modest Proposal&amp;#10;For preventing the '
            'children of poor people&amp;#0;">'
            '<meta name="dc.creator" content="Swift, Jonathan&amp;#10;, 1667-1745">',
            "A Modest Proposal For preventing the children of poor people",
            ("Jonathan Swift",),
        ),
        (
            '<meta name="dc.title" content="Tom &amp;amp; Jerry &amp;#x2014; a Tale">',
            "Tom & Jerry — a Tale",
            (),
        ),
    ],
)
def test_project_gutenberg_additions_are_taken_off_the_title(
    tmp_path: Path, head: str, title: str, authors: tuple[str, ...]
) -> None:
    book = read_html(_write(tmp_path, _page("<h1>One</h1><p>Text.</p>", head=head)))

    assert (book.title, book.authors) == (title, authors)


@pytest.mark.parametrize(
    ("creator", "author"),
    [
        ("Carroll, Lewis, 1832-1898", "Lewis Carroll"),
        ("Fitzgerald, F. Scott (Francis Scott), 1896-1940", "F. Scott Fitzgerald"),
        ("Doyle, Arthur Conan, 1859-1930", "Arthur Conan Doyle"),
        ("Le Fanu, Joseph Sheridan, 1814-1873", "Joseph Sheridan Le Fanu"),
        ("King, Martin Luther, Jr., 1929-1968", "Martin Luther King Jr."),
        ("Homer, 750? BCE-650? BCE", "Homer"),
        ("Austen, Jane", "Jane Austen"),
        ("Lewis Carroll", "Lewis Carroll"),
        ("Lewis Carroll, John Tenniel", "Lewis Carroll, John Tenniel"),
        # Titles after the given names are left out, and so is a surname given twice.
        ("Doyle, Arthur Conan, Sir, 1859-1930", "Arthur Conan Doyle"),
        ("Tennyson, Alfred Tennyson, Baron, 1809-1892", "Alfred Tennyson"),
        ("Teresa, of Avila, Saint, 1515-1582", "Teresa of Avila"),
        ("Augustine, Saint, Bishop of Hippo, 354-430", "Saint Augustine"),
        # More than one person in one tag: nobody is dropped or run together.
        ("Smith, John, Jones, Mary", "Smith, John, Jones, Mary"),
        (
            "Smith, John, 1800-1850, Jones, Mary, 1810-1870",
            "Smith, John, 1800-1850, Jones, Mary, 1810-1870",
        ),
    ],
)
def test_library_style_creators_are_turned_around(
    tmp_path: Path, creator: str, author: str
) -> None:
    head = f'<title>T</title><meta name="dc.creator" content="{creator}">'

    book = read_html(_write(tmp_path, _page("<h1>One</h1><p>Text.</p>", head=head)))

    assert book.authors == (author,)


@pytest.mark.parametrize(
    ("name", "creator", "authors"),
    [
        ("dc.creator", "Defoe, Daniel; Swift, Jonathan", ("Daniel Defoe", "Jonathan Swift")),
        (
            "dcterms.creator",
            "Defoe, Daniel, 1661?-1731; Swift, Jonathan, 1667-1745",
            ("Daniel Defoe", "Jonathan Swift"),
        ),
        ("author", "Lewis Carroll; John Tenniel", ("Lewis Carroll", "John Tenniel")),
    ],
)
def test_people_in_one_creator_tag_are_each_kept(
    tmp_path: Path, name: str, creator: str, authors: tuple[str, ...]
) -> None:
    head = f'<title>T</title><meta name="{name}" content="{creator}">'

    book = read_html(_write(tmp_path, _page("<h1>One</h1><p>Text.</p>", head=head)))

    assert book.authors == authors


def test_a_page_with_pictures_inside_it_is_still_limited_in_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_FILE_BYTES", 100_000)
    page = _page(f'<p><img alt="" src="{_picture(100_000, 1)}"/></p><p>{ALICE_1}</p>')

    with pytest.raises(InvalidEbookError, match=r"^book\.html is too large to read safely$"):
        read_html(_write(tmp_path, page))


def test_dense_markup_is_refused_before_it_is_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A page of 2.1 million tags (8 MB of "<p>a") would take over a gigabyte to read."""
    path = _write(tmp_path, "<p>a" * 2_100_000)

    def parse(data: bytes, name: str) -> object:
        raise AssertionError(f"{name} was parsed")

    monkeypatch.setattr(html_reader, "parse_document", parse)

    with pytest.raises(
        InvalidEbookError, match=r"^book\.html has more text than Tomecast can read safely$"
    ):
        read_html(path)


def test_a_page_with_too_many_tags_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_markup, "MAX_TAGS", 1_000)

    with pytest.raises(InvalidEbookError, match="has more text than Tomecast can read safely"):
        read_html(_write(tmp_path, _page("<p>Text.</p>" * 600)))


@pytest.mark.parametrize("depth", [300, 400])
def test_a_page_nested_too_deeply_to_read_completely_is_refused(tmp_path: Path, depth: int) -> None:
    page = "<html><body>" + "<div>" * depth + "<p>Deep.</p>" + "</div>" * depth + "</body></html>"

    with pytest.raises(
        InvalidEbookError, match=r"^book\.html is nested too deeply to read safely$"
    ):
        read_html(_write(tmp_path, page))


def test_a_page_with_a_paragraph_too_long_to_read_completely_is_refused(tmp_path: Path) -> None:
    """libxml2 stops at a text of about 10 MB, and its message names options a reader can't
    use ("try XML_PARSE_HUGE"), so it's said plainly."""
    page = "<html><body><p>" + "a" * (11 * 1024 * 1024) + "</p><p>After.</p></body></html>"

    with pytest.raises(InvalidEbookError) as error:
        read_html(_write(tmp_path, page))

    assert str(error.value) == (
        "book.html has a picture or a single block of text too large to read safely"
    )


def test_a_page_with_a_picture_too_large_to_read_completely_says_it_may_be_a_picture(
    tmp_path: Path,
) -> None:
    """libxml2 stops at an attribute of about 10 MB with the same error as at a long text, so
    a page with one large picture inside it isn't told it has too much text."""
    page = _page(f'<p>Before the picture.</p><img src="{_picture(8_500_000, 1)}"/><p>After.</p>')

    with pytest.raises(InvalidEbookError) as error:
        read_html(_write(tmp_path, page))

    assert str(error.value) == (
        "book.html has a picture or a single block of text too large to read safely"
    )


def test_a_page_as_large_as_the_largest_gutenberg_books_is_read_completely(tmp_path: Path) -> None:
    """The limits leave real books far below them. The largest single-page books on Project
    Gutenberg, like the Complete Works of Shakespeare, are 6 to 8 MB of HTML; so is this page
    (of public-domain text), and every paragraph of it is read."""
    texts = [ALICE_1, ALICE_2, ALICE_3, ISHMAEL]
    body: list[str] = []
    expected: list[list[str]] = []
    for chapter in range(1, 201):
        paragraphs = [f"{chapter}.{n}. {texts[n % len(texts)]}" for n in range(150)]
        body.append(f"<h2>Chapter {chapter}</h2>")
        body.extend(f'<p class="text">{escape(text)}</p>' for text in paragraphs)
        expected.append(paragraphs)
    path = _write(tmp_path, _page("\n".join(body)))
    assert path.stat().st_size > 6_000_000

    book = read_html(path)

    assert titles_of(book) == [f"Chapter {chapter}" for chapter in range(1, 201)]
    assert paragraphs_of(book) == expected
