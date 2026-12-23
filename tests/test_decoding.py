"""Tests for decoding text and markup files, shared by the TXT, HTML, EPUB and FB2 readers."""

import codecs

import pytest

from tomecast.book import MARKER_END, MARKER_START
from tomecast.readers._decoding import (
    UnknownEncodingError,
    decode_markup,
    decode_text,
    readable_text,
)

ALICE = "“Curiouser and curiouser!” cried Alice (she was so much surprised)."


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


# Windows-1252 text in which Shift JIS decodes some byte pairs ("\x93H" and "\x92s") but not
# others: the label is wrong.
_MISLABELLED = b"\x93Hello,\x94 she said\x85 caf\xe9 na\xefve. It\x92s Alice\x92s."


@pytest.mark.parametrize("label", ["shift_jis", "gb2312", "big5", "euc-kr", "euc-jp"])
def test_a_multibyte_label_the_bytes_dont_fit_is_ignored(label: str) -> None:
    prefix = f'<meta charset="{label}">'

    assert decode_markup(prefix.encode() + _MISLABELLED) == (
        prefix + "“Hello,” she said… café naïve. It’s Alice’s."
    )


def test_a_label_the_bytes_almost_fit_is_kept_and_the_stray_bytes_read() -> None:
    # Shift JIS throughout but for two damaged bytes, which are read as Windows-1252 (0x85 is
    # "…", and 0x81 means nothing there, so it is never read), not dropped.
    text = "吾輩は猫である。名前はまだ無い。" * 8
    prefix = '<meta charset="shift_jis">'
    data = prefix.encode() + text.encode("cp932") + b"\x85 \x81 " + text.encode("cp932")

    assert readable_text(decode_markup(data)) == prefix + text + "…  " + text


def test_a_label_with_too_many_stray_bytes_is_ignored_however_much_it_decodes() -> None:
    # Many byte pairs decode by chance; one byte in ten that doesn't is far too many for a
    # file really in Shift JIS.
    data = b'<meta charset="shift_jis">' + b"It\x92s Alice\x92s. " * 10 + b"Caf\xe9."

    assert decode_markup(data).endswith("It’s Alice’s. Café.")


def test_readable_text_removes_what_is_never_read_and_keeps_whitespace() -> None:
    text = "a\x00b\x01c\x08d\x1be\x7ff\ufffdg\x81h\x92i\t\n\r\f\vj"

    assert readable_text(text) == "abcdefgh’i\t\n\r\f\vj"


def test_readable_text_removes_the_footnote_marker_characters_and_nothing_else() -> None:
    # Readers wrap footnote markers in U+E000 and U+E001, and cleanup removes what lies between
    # them, so the book's own copies (from a medieval or an icon font) must go first. Other
    # private-use characters aren't markers and stay.
    text = f"The scribe wrote {MARKER_START}every word{MARKER_END} here."

    assert readable_text(text) == "The scribe wrote every word here."


# --- Old encodings other than Windows-1252 -----------------------------------------------------

# Public-domain openings: Journey to the West, Anna Karenina, and I Am a Cat.
CHINESE = "诗曰：混沌未分天地乱，茫茫渺渺无人见。自从盘古破鸿蒙，开辟从兹清浊辨。"
TAIWANESE = "詩曰：混沌未分天地亂，茫茫渺渺無人見。自從盤古破鴻濛，開闢從茲清濁辨。"
RUSSIAN = (
    "Глава 1\n\nВсе счастливые семьи похожи друг на друга, каждая несчастливая семья несчастлива."
)
JAPANESE = "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"


@pytest.mark.parametrize(
    ("text", "encoding"),
    [
        (CHINESE, "gbk"),
        (TAIWANESE, "big5"),
        (RUSSIAN, "cp1251"),
        (RUSSIAN, "koi8-r"),
        (RUSSIAN, "cp866"),
        (JAPANESE, "cp932"),
        (JAPANESE, "euc_jp"),
        ("나는 고양이다. 이름은 아직 없다. 어디서 태어났는지 도무지 모른다.", "cp949"),
        ("Όλες οι ευτυχισμένες οικογένειες μοιάζουν μεταξύ τους.", "cp1253"),
    ],
)
def test_text_in_another_old_encoding_is_refused_not_read_as_junk(text: str, encoding: str) -> None:
    # Windows-1252 decodes every byte, so these would be read as lines of accented letters.
    with pytest.raises(UnknownEncodingError):
        decode_text(text.encode(encoding))
    # A long English header doesn't hide it.
    with pytest.raises(UnknownEncodingError):
        decode_text(b"This eBook is for the use of anyone anywhere.\n" * 5 + text.encode(encoding))
    assert decode_text(text.encode()) == text


@pytest.mark.parametrize(
    "text",
    [
        # Hugo, Goethe, the Njáls saga and Cervantes, and the letters Icelandic adds.
        "« Où étaient les élèves ? » L’été, à Noël, là-bas… Ça a été très gênant, œuvre à façon.",
        "„Übermütig,“ sagte er. Größe, Süße, Mädchen – für die Öffnung müßte ich früh aufstehen.",
        "Mörður hét maður er kallaður var gígja. Hann var sonur Sighvats hins rauða. Þá mælti hún.",
        "¿Qué? ¡Señor! En un lugar de la Mancha, de cuyo nombre no quiero acordarme, vivía él.",
        "ÉTÉ\n\nÀ Noël",
        "Été",
        "À É È Ù Ç",
        "He wrote the letters À Á Â Ã Ä Å Æ Ç È É on the board, and she copied every one of them.",
        # A table drawn with DOS box characters, which are "ÚÄÄÂÄÄ¿" in Windows-1252.
        "ÚÄÄÄÄÄÄÂÄÄÄÄÄÄÂÄÄÄÄÄÄ¿\n³ Name ³ Age  ³ Town ³\nÀÄÄÄÄÄÄÁÄÄÄÄÄÄÁÄÄÄÄÄÄÙ",
    ],
)
def test_western_text_is_still_windows_1252(text: str) -> None:
    data = text.encode("cp1252")

    assert decode_text(data) == text
    assert decode_text(f"{ALICE}\n\n".encode("cp1252") * 3 + data).endswith(text)
