"""Tests for the single-file HTML reader. Every page is built here from public-domain text."""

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
from tomecast.cleanup import CleanupOptions, clean
from tomecast.readers import InvalidEbookError, read_html
from tomecast.readers._markup import Block, DocumentWalker, parse_document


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


# Old Project Gutenberg HTML puts the contents under an <h2> and the stories in <h3>, so the
# reader files every story under "Contents". A play's short speeches and a poem's lines look
# like the lines of a list, so they're here too (generated, every line different).
_PAIRS = [
    (thing, place)
    for thing in ("fan", "gloves", "watch", "key", "bottle", "cake", "door", "hedge")
    for place in ("hall", "pool", "garden", "table", "burrow", "river", "court", "wood")
]
_STORIES = {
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


@pytest.mark.parametrize("stories", [_STORIES, _PLAY, _POEMS], ids=["stories", "play", "poems"])
def test_stories_under_a_contents_heading_are_voiced(
    tmp_path: Path, stories: dict[str, list[str]]
) -> None:
    """Cleanup must not skip the stories, the play or the poems as contents."""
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
    result = clean(read_html(_write(tmp_path, _page(body))))
    kept = Book("Alice", (), None, tuple(result.book.chapters[i] for i in result.kept))

    assert titles_of(result.book) == ["Alice", "Preface", "Contents"]
    assert result.kept == [1, 2]
    assert not set(sentences_of([p for text in stories.values() for p in text])) - (
        spoken_sentences(kept)
    )


# --- Safety --------------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["", "<html><head><title>T</title></head><body></body></html>"])
def test_a_page_with_no_text_is_refused(tmp_path: Path, content: str) -> None:
    with pytest.raises(InvalidEbookError, match="no readable text"):
        read_html(_write(tmp_path, content))


def test_a_page_too_large_to_read_safely_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tomecast.readers import _markup

    monkeypatch.setattr(_markup, "MAX_FILE_BYTES", 1_000)

    with pytest.raises(InvalidEbookError, match="too large"):
        read_html(_write(tmp_path, _page("<p>" + "word " * 1_000 + "</p>")))


def test_a_page_nested_too_deeply_to_read_completely_is_refused(tmp_path: Path) -> None:
    page = "<html><body>" + "<div>" * 400 + "<p>Deep.</p>" + "</div>" * 400 + "</body></html>"

    with pytest.raises(InvalidEbookError, match="can't be read completely"):
        read_html(_write(tmp_path, page))
