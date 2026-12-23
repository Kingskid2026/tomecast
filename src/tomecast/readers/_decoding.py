"""Turn the bytes of a text or markup file into text, never refusing a book over a few bad bytes.

The TXT reader and the markup readers (HTML, EPUB documents, FB2) share this. Decoding follows
what browsers do (the WHATWG Encoding Standard) where it matters for books:

- A byte-order mark wins. UTF-16 without one is spotted by its NUL bytes.
- Text that is valid UTF-8, or mostly UTF-8 with a few stray bytes, is UTF-8. Only the stray
  bytes are read as Windows-1252, so one bad byte can't garble (or refuse) the whole book.
- Otherwise the encoding a markup file declares is used, and with none (or a wrong "utf-8"),
  Windows-1252. "ascii", "latin1" and "iso-8859-1" mean Windows-1252, as they do in browsers,
  because files labelled so nearly always hold its curly quotes and dashes.
- A declared encoding the bytes don't fit is wrong, and the file is read as if it declared
  none, unless only a few bytes (under 1 in 100 of the characters it decodes beyond ASCII)
  don't fit: those few are then read as Windows-1252. So no byte is ever dropped.
- Windows-1252 decodes every byte, so decoding never fails: 0x80 to 0x9F are its punctuation
  (0x85 is "…"), and the five bytes it leaves undefined become C1 control characters.
- So a plain-text file in another old encoding (Chinese GBK, Russian Windows-1251, Japanese
  Shift JIS) decodes too, as lines of accented junk. :func:`decode_text` refuses such a file
  instead (see :func:`_is_another_encoding`). It never guesses which encoding it is.

:func:`readable_text` then removes what is never meant to be read: NUL and the other control
characters, U+FFFD, and the two private-use characters Tomecast marks footnote markers with.
"""

from __future__ import annotations

import codecs
import re

from tomecast.book import MARKER_END, MARKER_START

_BYTE_ORDER_MARKS = (
    (codecs.BOM_UTF8, "utf-8"),
    (codecs.BOM_UTF32_LE, "utf-32-le"),  # before UTF-16: its mark starts with UTF-16 LE's
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
)

# Windows-1252 as browsers decode it: the five bytes Python's cp1252 leaves undefined (0x81,
# 0x8D, 0x8F, 0x90 and 0x9D) become the C1 control characters with the same numbers.
_WINDOWS_1252 = "".join(
    bytes([byte]).decode("cp1252", errors="ignore") or chr(byte) for byte in range(256)
)
# The labels browsers decode as Windows-1252 (WHATWG), and Python's names for the same labels.
_WINDOWS_1252_LABELS = frozenset(
    {
        "ansi_x3.4-1968", "ascii", "cp1252", "cp819", "csisolatin1", "ibm819", "iso-8859-1",
        "iso-ir-100", "iso8859-1", "iso88591", "iso_8859-1", "iso_8859-1:1987", "l1", "latin1",
        "us-ascii", "windows-1252", "x-cp1252",
    }
)  # fmt: skip
_WINDOWS_1252_CODECS = frozenset({"ascii", "iso8859-1", "cp1252"})
# Encodings browsers decode with a superset of what the label names (WHATWG), by Python name.
_SUPERSETS = {
    "gb2312": "gbk",
    "shift_jis": "cp932",
    "euc_kr": "cp949",
    "big5": "big5hkscs",
    "iso8859-9": "cp1254",
    "iso8859-11": "cp874",
    "tis-620": "cp874",
}
# Python codecs that decode bytes but aren't a character set a document could be written in.
_NOT_CHARACTER_SETS = frozenset(
    {"unicode-escape", "raw-unicode-escape", "utf-7", "idna", "punycode", "undefined"}
)

_XML_ENCODING = re.compile(rb"""^\s*<\?xml[^>]*?\sencoding\s*=\s*["']([A-Za-z0-9._:-]+)""")
_META_CHARSET = re.compile(rb"""<meta[^>]*?charset\s*=\s*["']?([A-Za-z0-9._:-]+)""", re.IGNORECASE)

# Characters that are never read aloud, and are removed: C0 control characters other than
# whitespace (which becomes spaces and line breaks later), DEL, and U+FFFD (what a decoder
# leaves for bytes it couldn't read). A NUL matters most: the voice engine reads text as a C
# string, so a NUL would silently end the chunk there. MARKER_START and MARKER_END (U+E000 and
# U+E001, in Unicode's private-use area) go too: readers put them around a footnote marker, and
# cleanup removes everything between them. A book's own text can hold them (from a medieval or
# an icon font), so they're removed before any reader adds its markers, or the words between
# two of them would be lost.
_UNREADABLE = re.compile(rf"[\x00-\x08\x0e-\x1b\x7f\ufffd{MARKER_START}{MARKER_END}]")
# C1 control characters (U+0080 to U+009F) are never real text. They're Windows-1252
# punctuation decoded as Latin-1 (a "&#146;" in XHTML, or a file converted badly), so each
# becomes the punctuation it stands for. The five that Windows-1252 leaves undefined are removed.
_C1 = re.compile(r"[\x80-\x9f]")
_C1_AS_WINDOWS_1252 = {
    chr(code): _WINDOWS_1252[code] if _WINDOWS_1252[code] != chr(code) else ""
    for code in range(0x80, 0xA0)
}

# How many stray bytes (bytes an encoding can't decode) text may hold, for each character
# beyond ASCII that decodes properly, and still count as being in that encoding. Text in a
# single-byte encoding almost never holds a valid UTF-8 sequence by chance, so UTF-8 only has
# to outnumber the stray bytes. Multibyte encodings like Shift JIS decode most pairs of bytes,
# though: in Windows-1252 text labelled Shift JIS, a curly quote and the letter after it decode
# as one kanji ("\x93H" is "滴"). So a declared encoding the bytes don't fit is believed only
# when the stray bytes are rare, as they are where a file in it was damaged.
_UTF8_STRAY_SHARE = 1.0
_DECLARED_STRAY_SHARE = 0.01

# The bytes above ASCII that Western text in Windows-1252 often has beside its accented letters:
# quotes, dashes and spaces, and the signs in "¿Qué?", "1º", "½", "20°", "£5", "€5" and "§ 5".
_WESTERN_SIGNS = (
    "\u20ac\u201e\u2026\u2039\u2018\u2019\u201c\u201d\u2022\u2013\u2014\u2122\u203a"
    "\xa0\xa1\xa3\xa7\xaa\xab\xb0\xb7\xba\xbb\xbc\xbd\xbe\xbf"
).encode("cp1252")
_ASCII_LETTERS = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_OTHER_HIGH_BYTES = bytes(byte for byte in range(0x80, 0x100) if byte not in _WESTERN_SIGNS)
_ALL_BUT_ASCII_LETTERS = bytes(byte for byte in range(256) if byte not in _ASCII_LETTERS)
_ALL_BUT_OTHER_HIGH_BYTES = bytes(byte for byte in range(256) if byte not in _OTHER_HIGH_BYTES)
_LINE_BREAK = re.compile(rb"[\r\n]+")
# In Western text most letters are ASCII, in every line: about 1 in 20 is accented in French and
# 1 in 7 in Icelandic. A line of another encoding read as Windows-1252 has more bytes above ASCII
# than ASCII letters, and at least this many, of this many kinds (a table drawn with DOS box
# characters has a few kinds, over and over: "ÚÄÄÄÂÄÄÄ¿").
_FOREIGN_LINE_BYTES = 6
_FOREIGN_LINE_KINDS = 5
# The share of a text's letters in such lines that makes it another encoding's. It's small, as a
# short book can come with a long license in English, and Western books hold no such lines at all
# but for the odd row of accented letters.
_FOREIGN_SHARE = 0.1

# Stray bytes are first kept as lone surrogates (U+DC00 plus the byte), which no decoder makes
# from valid text, so they can be counted and then read as Windows-1252.
_ESCAPE_STRAY_BYTES = "tomecast-escape-stray-bytes"
_STRAY_BYTE = re.compile("[\udc00-\udcff]")
_STRAY_BYTE_AS_WINDOWS_1252 = {0xDC00 + byte: _WINDOWS_1252[byte] for byte in range(256)}


class UnknownEncodingError(ValueError):
    """Raised for plain text in an old encoding Tomecast can't tell, such as GBK."""


def windows_1252(data: bytes) -> str:
    """Decode bytes as Windows-1252, the way browsers do. Every byte decodes."""
    return codecs.charmap_decode(data, "strict", _WINDOWS_1252)[0]


def _escape_stray_bytes(error: UnicodeError) -> tuple[str, int]:
    """A codec error handler: keep each byte that couldn't be decoded as a lone surrogate."""
    if not isinstance(error, UnicodeDecodeError):
        raise error
    stray = error.object[error.start : error.end]
    return "".join(chr(0xDC00 + byte) for byte in stray), error.end


codecs.register_error(_ESCAPE_STRAY_BYTES, _escape_stray_bytes)


def _stray_bytes_as_windows_1252(text: str) -> str:
    """Read the stray bytes :func:`_escape_stray_bytes` kept as Windows-1252."""
    if _STRAY_BYTE.search(text) is None:
        return text
    return text.translate(_STRAY_BYTE_AS_WINDOWS_1252)


def decode_text(data: bytes) -> str:
    """Decode a plain-text file: by its byte-order mark, as UTF-16 if it looks like it, else as
    UTF-8 (stray bytes as Windows-1252) or Windows-1252.

    Raises:
        UnknownEncodingError: if it's none of them (see :func:`_is_another_encoding`), as it
            would be read aloud as junk from beginning to end.
    """
    text = _decode_unicode(data)
    if text is None:
        text = _decode_utf8(data)
    if text is None:
        if _is_another_encoding(data):
            raise UnknownEncodingError("the text is in an encoding that can't be told")
        text = windows_1252(data)
    return text


def _is_another_encoding(data: bytes) -> bool:
    """Whether bytes that aren't UTF-8 aren't Windows-1252 either, but another old encoding, such
    as GBK, Big5, Shift JIS, Windows-1251 or KOI8-R: lines with more bytes above ASCII than
    ASCII letters hold a tenth of its letters or more.

    Encodings that share most letters with ASCII (Windows-1250 for Polish and Czech, Windows-1254
    for Turkish) can't be told from Windows-1252 so, and are read as it.
    """
    letters = foreign = 0
    for line in _LINE_BREAK.split(data):
        ascii_letters = len(line.translate(None, _ALL_BUT_ASCII_LETTERS))
        others = line.translate(None, _ALL_BUT_OTHER_HIGH_BYTES)
        letters += ascii_letters + len(others)
        if (
            len(others) > ascii_letters
            and len(others) >= _FOREIGN_LINE_BYTES
            and len(set(others)) >= _FOREIGN_LINE_KINDS
        ):
            foreign += ascii_letters + len(others)
    return foreign > 0 and foreign >= letters * _FOREIGN_SHARE


def decode_markup(data: bytes) -> str:
    """Decode an (X)HTML or XML file, using its byte-order mark, its bytes, and the encoding its
    XML declaration or ``<meta>`` tag names. Never fails.

    Bytes that are mostly UTF-8 are read as UTF-8 whatever the label says, because a file
    saved as UTF-8 with an old label left in is common, and text in a single-byte encoding is
    almost never valid UTF-8 by chance.
    """
    text = _decode_unicode(data)
    if text is not None:
        return text
    encoding = _declared_encoding(data)
    if encoding is None or encoding == "utf-8":
        return decode_utf8(data)
    text = _decode_mostly(data, "utf-8", _UTF8_STRAY_SHARE)
    if text is not None:
        return text
    if encoding == "cp1252":
        return windows_1252(data)
    try:
        return data.decode(encoding)
    except UnicodeDecodeError:
        pass
    # The bytes don't fit the label. Dropping the ones that don't would silently lose text, and
    # a wrong multibyte label garbles even the bytes it decodes, so unless only a few don't fit
    # (a damaged file), the label is wrong and the file is read as if it had none.
    text = _decode_mostly(data, encoding, _DECLARED_STRAY_SHARE)
    return text if text is not None else decode_utf8(data)


def decode_utf8(data: bytes) -> str:
    """Decode bytes as UTF-8, reading stray bytes in mostly-UTF-8 text as Windows-1252, or as
    Windows-1252 throughout if they aren't mostly UTF-8."""
    text = _decode_utf8(data)
    return text if text is not None else windows_1252(data)


def _decode_utf8(data: bytes) -> str | None:
    """Decode bytes that are UTF-8, or mostly so (see :func:`_decode_mostly`), else None."""
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return _decode_mostly(data, "utf-8", _UTF8_STRAY_SHARE)


def _decode_mostly(data: bytes, encoding: str, stray_share: float) -> str | None:
    """Decode text that is mostly in an encoding, reading the stray bytes it can't decode as
    Windows-1252. None if there are ``stray_share`` stray bytes or more for each character beyond
    ASCII that decodes properly (see ``_UTF8_STRAY_SHARE``), or no such character at all.

    Pure ASCII isn't counted as being in any encoding here, so its label still decides.
    """
    text = data.decode(encoding, errors=_ESCAPE_STRAY_BYTES)
    stray = len(_STRAY_BYTE.findall(text))
    decoded = len(text) - len(text.encode("ascii", errors="ignore")) - stray
    if stray >= decoded * stray_share:
        return None
    return _stray_bytes_as_windows_1252(text)


def _decode_unicode(data: bytes) -> str | None:
    """Decode text that has a byte-order mark, or is UTF-16 without one; else None."""
    for mark, encoding in _BYTE_ORDER_MARKS:
        if data.startswith(mark):
            if encoding == "utf-8":
                text = data[len(mark) :].decode("utf-8", errors=_ESCAPE_STRAY_BYTES)
                return _stray_bytes_as_windows_1252(text)
            return data[len(mark) :].decode(encoding, errors="replace")
    utf16 = utf16_without_bom(data)
    return data.decode(utf16, errors="replace") if utf16 is not None else None


def utf16_without_bom(data: bytes) -> str | None:
    """Spot UTF-16 that has no byte-order mark, returning "utf-16-le", "utf-16-be" or None.

    Books are mostly ASCII, so near the start of a UTF-16 file every other byte is NUL:
    ``<p`` is ``<\\0p\\0`` in little-endian order and ``\\0<\\0p`` in big-endian order.
    """
    sample = data[:256]
    pairs = len(sample) // 2
    if pairs < 2:
        return None
    even_nuls, odd_nuls = sample[0 : pairs * 2 : 2].count(0), sample[1 : pairs * 2 : 2].count(0)
    if odd_nuls >= pairs / 2 and even_nuls < pairs / 8:
        return "utf-16-le"
    if even_nuls >= pairs / 2 and odd_nuls < pairs / 8:
        return "utf-16-be"
    return None


def _declared_encoding(data: bytes) -> str | None:
    """The Python codec for the encoding a markup file declares, or None if it declares none
    that can be used."""
    match = _XML_ENCODING.match(data) or _META_CHARSET.search(data)
    if match is None:
        return None
    label = match.group(1).decode("ascii").lower()
    if label in _WINDOWS_1252_LABELS:
        return "cp1252"
    try:
        name = codecs.lookup(label).name
    except LookupError:
        return None
    if name in _WINDOWS_1252_CODECS:
        return "cp1252"
    if name.startswith(("utf-16", "utf-32")) or name in _NOT_CHARACTER_SETS:
        # A UTF-16 label in bytes that aren't UTF-16 is wrong (browsers read such files as UTF-8).
        return None
    try:
        b"".decode(name)
    except LookupError:  # a codec from bytes to bytes, like "base64"
        return None
    return _SUPERSETS.get(name, name)


def readable_text(text: str) -> str:
    """Remove the characters that are never read aloud, and turn C1 control characters into
    the Windows-1252 punctuation they stand for (see ``_UNREADABLE`` and ``_C1``).

    Whitespace control characters (tab, line breaks, form feed) stay, for the readers to turn
    into paragraph breaks and spaces.
    """
    text = _UNREADABLE.sub("", text)
    return _C1.sub(_c1_as_windows_1252, text)


def needs_readable_text(text: str) -> bool:
    """Whether :func:`readable_text` would change the text."""
    return _UNREADABLE.search(text) is not None or _C1.search(text) is not None


def _c1_as_windows_1252(match: re.Match[str]) -> str:
    return _C1_AS_WINDOWS_1252[match.group()]
