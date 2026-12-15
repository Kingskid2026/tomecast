"""Tests for decoding text and markup files, shared by the TXT, HTML, EPUB and FB2 readers."""

import codecs

import pytest

from tomecast.readers._decoding import decode_markup, decode_text, readable_text


def test_windows_1252_punctuation_and_its_undefined_bytes() -> None:
    # 0x85 is an ellipsis, not the control character NEL (which counts as a line break), and
    # 0x81, which Windows-1252 leaves undefined, is never read.
    text = decode_text(b"\x93Well,\x94 she said\x85 \x96 it\x92s \x81caf\xe9.")

    assert readable_text(text) == "“Well,” she said… – it’s café."


def test_text_that_is_not_mostly_utf8_stays_windows_1252() -> None:
    # "É”" happens to be valid UTF-8 (C9 94), but the bytes around it aren't, so the whole file
    # is Windows-1252, not UTF-8 with stray bytes.
    data = "“CAFÉ” and café".encode("cp1252")

    assert decode_text(data) == "“CAFÉ” and café"
    assert decode_markup(b'<meta charset="iso-8859-1"><p>' + data) == (
        '<meta charset="iso-8859-1"><p>“CAFÉ” and café'
    )


def test_mostly_utf8_text_reads_only_its_stray_bytes_as_windows_1252() -> None:
    data = "“Curiouser and curiouser!” — It’s ".encode() + b"caf\xe9\x85"

    assert decode_text(data) == "“Curiouser and curiouser!” — It’s café…"
    assert decode_markup(b'<meta charset="utf-8">' + data).endswith("It’s café…")


@pytest.mark.parametrize(
    ("mark", "encoding"),
    [
        (codecs.BOM_UTF8, "utf-8"),
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF32_LE, "utf-32-le"),
        (codecs.BOM_UTF32_BE, "utf-32-be"),
    ],
)
def test_a_byte_order_mark_wins_and_is_not_part_of_the_text(mark: bytes, encoding: str) -> None:
    text = "<p>“Café”</p>"

    assert decode_text(mark + text.encode(encoding)) == text
    assert decode_markup(mark + text.encode(encoding)) == text


def test_an_odd_byte_in_utf16_does_not_refuse_the_text() -> None:
    data = codecs.BOM_UTF16_LE + "Alice was beginning to get very tired.".encode("utf-16-le")

    assert readable_text(decode_text(data + b"\x00")) == "Alice was beginning to get very tired."


@pytest.mark.parametrize(
    ("label", "data", "expected"),
    [
        # ISO-2022-JP is all 7-bit bytes, so its label is believed even though it's valid UTF-8.
        ("iso-2022-jp", b"\x1b$B$3$s$K$A$O\x1b(B", "こんにちは"),
        # A UTF-16 label on bytes that aren't UTF-16 is wrong: they're read as UTF-8.
        ("utf-16", "Déjà vu".encode(), "Déjà vu"),
        # Labels that aren't an encoding a page could be in are ignored.
        ("base64", "Déjà vu".encode(), "Déjà vu"),
        ("unicode_escape", b"\\u0041 caf\xe9", "\\u0041 café"),
        ("no-such-encoding", b"caf\xe9", "café"),
        # Browsers read Shift JIS with Microsoft's extensions (cp932), like this circled one.
        ("shift_jis", "①".encode("cp932"), "①"),
    ],
)
def test_declared_encodings(label: str, data: bytes, expected: str) -> None:
    prefix = f'<meta charset="{label}">'

    assert decode_markup(prefix.encode() + data) == prefix + expected


def test_readable_text_removes_what_is_never_read_and_keeps_whitespace() -> None:
    text = "a\x00b\x01c\x08d\x1be\x7ff\ufffdg\x81h\x92i\t\n\r\f\vj"

    assert readable_text(text) == "abcdefgh’i\t\n\r\f\vj"
