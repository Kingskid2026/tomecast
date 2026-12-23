"""Pronunciation lists: plain-text files that say how to read names and odd words.

A list is a text file with one fix per line::

    # a comment
    Hermione  →  her-my-oh-nee
    Lothlórien -> loth-LOR-ee-en       # "->" works too
    kernel → colonel

* The left side is what the book says, the right side is how to say it. Both are plain
  text: the voice reads the right side in place of the left.
* Matching is by whole word. A left side written in lowercase matches the word in any case
  ("kernel", "Kernel", "KERNEL"). A left side with a capital letter matches that exact
  spelling, and its ALL-CAPS version (for headings).
* Apostrophe-like marks touching a letter count as apostrophes on both sides
  (:func:`tomecast.marks.speakable`), so ``Qurʾān`` matches the book's ``Qur'ān`` and the
  other way round, and a fix for ``Siobhan`` covers ``Siobhanʼs``. A straight apostrophe and a
  curly one count as the same too, so ``O'Brien`` typed on a keyboard matches the book's
  ``O\u2019Brien``. If a list has both with different values, the one written like the book's word
  is used (:func:`same_apostrophes`). Letters are compared the
  way text prep writes them (:func:`tomecast.marks.normalised`), so an accent typed as a
  separate combining mark, or a zero-width space inside a word, makes no difference.
* Several words work too: ``New Zealand → noo zee-lund``.
* Lines starting with ``#`` are comments, and so is anything after `` #`` on a line.

The right side is a *respelling*, not a phonetic alphabet: write the word the way you'd spell
it so an English reader says it right, with hyphens between syllables. Capital letters
for the stressed syllable are fine for readability; Tomecast lowercases them before speaking,
because the pronouncer (eSpeak NG) would spell out a word in capitals letter by letter.
Where the book's word starts with a capital letter, so does the respelling (``Della`` is
said as ``Dell-uh``), so a sentence that starts with a fixed word still reads as a new
sentence: the chunker takes a lowercase word after a full stop for the same sentence going on.
A respelling that starts with a lone ``i``, ``v``, ``x``, ``l``, ``c``, ``d`` or ``m``
(``i-vahn``) stays as it is, since text prep would read that capital letter as a Roman
numeral.

Phonetic spellings are not supported: audio.cpp's server can't take phonemes (checked in
v0.9.4 and again in v0.9.8; see docs/architecture.md, section 10), and eSpeak reads IPA
symbols out by name ("small capital I", "stress").
:func:`phonetic_notation` says what counts as one: IPA
symbols (the IPA letters, stress and length marks, and the others listed at ``_IPA``),
eSpeak's ``[[phoneme]]`` markup, or a value wrapped in ``/slashes/`` or ``[brackets]`` the
way phonetic spellings are written. Such a line is skipped with a warning, and the window
refuses to save one.

A list may start with a UTF-8 byte-order mark (some editors write one): it is ignored.

The window edits these files with :func:`edit` and :func:`save`, which change only the line
for the word being fixed and keep every other line and comment as the user wrote it.
"""

from __future__ import annotations

import contextlib
import os
import re
import secrets
import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from tomecast.marks import normalised, speakable
from tomecast.textprep_en import EXPANDED_ABBREVIATIONS, starts_with_numeral

GLOBAL_FILE_NAME = "pronunciations.txt"
BOOK_FILE_SUFFIX = ".pronunciations.txt"
# Why a list file couldn't be read, when its bytes aren't UTF-8 (see unreadable_reason).
NOT_UTF8 = "it isn't UTF-8 text"

_SEPARATOR = re.compile(r"\s*(?:→|->)\s*")
_COMMENT = re.compile(r"(?:^|\s)#.*$")
_CAPITALS = re.compile(r"[A-Za-z]{2,}")
# Symbols only a phonetic alphabet uses. Letters that real spellings use too (æ, ð, þ, ŋ, ø,
# accented letters) are left out, and so are the marks that transliterations of names use:
# the ʻokina (U+02BB), the apostrophe ʼ (U+02BC), the primes ʹ ʺ and the half rings ʾ ʿ.
# (eSpeak would read those marks out by name too, so tomecast.marks makes them apostrophes.)
_IPA = re.compile(
    "["
    "\u03b2\u03b8\u03c7"  # β θ χ: the Greek letters IPA uses, read out as "beta", "theta"
    "\u0250-\u02af"  # IPA Extensions: ɐ ɑ ə ɛ ɡ ɪ ɔ ʃ ʊ ʌ ʒ ʔ ...
    "\u02b0-\u02b8"  # raised letters for aspiration, palatalisation and so on: ʰ ʲ ʷ
    "\u02c0\u02c1"  # ˀ ˁ
    "\u02c8\u02cc"  # stress: ˈ (primary) and ˌ (secondary)
    "\u02d0\u02d1"  # length: ː (long) and ˑ (half long)
    "\u02de"  # ˞ (r-coloured)
    "\u02e0-\u02e9"  # ˠ ˡ ˢ ˣ ˤ, and the tone letters ˥ ˦ ˧ ˨ ˩
    "\u035c\u0361"  # tie bars, as in t͡ʃ
    "\u1d00-\u1dbf"  # Phonetic Extensions: ᴜ ᵊ ᵻ ᵿ ...
    "]"
)


@dataclass(frozen=True, slots=True)
class Pronunciation:
    """One fix: say ``spoken`` wherever the book has ``written``."""

    written: str
    spoken: str


def global_list_path(data_folder: Path) -> Path:
    """The list that applies to every book: ``pronunciations.txt`` in Tomecast's data folder."""
    return data_folder / GLOBAL_FILE_NAME


def book_list_path(book: Path) -> Path:
    """The list for one book: next to the book file, ``Title.pronunciations.txt`` for
    ``Title.epub``. It travels with the book and is easy to find and edit."""
    return book.with_suffix(BOOK_FILE_SUFFIX)


Notation = Literal["IPA", "markup", "slashes", "brackets"]


def phonetic_notation(spoken: str) -> Notation | None:
    """What makes a right-hand side a phonetic spelling rather than a respelling, or ``None``
    for a respelling. The voice can't use any of these: it would read them out.

    * ``"IPA"``: IPA symbols (the letters ``ə ɪ ʃ ɔ``..., ``β θ χ``, stress and length marks
      ``ˈ ˌ ː ˑ``, raised letters ``ʰ ʲ ʷ``, tone letters, tie bars and the Phonetic
      Extensions such as ``ᵻ``): ``ʃɪˈvɔːn``, ``shi-ˈvawn``, ``/ʃɪˈvɔːn/``, ``[ʃɪˈvɔːn]``.
    * ``"markup"``: eSpeak's ``[[phoneme]]`` markup, anywhere in the value.
    * ``"slashes"`` or ``"brackets"``: plain letters wrapped in one pair of slashes or
      square brackets (``/shi-vawn/``, ``[shi-vawn]``), the way phonetic spellings are
      written. Slashes or brackets inside a respelling (``a/b``, ``ay [bee] see``,
      ``[ay] bee [see]``) are fine.

    Accented letters (é, ñ, ø, ł, ð) and the marks names use, such as the ʻokina in
    *Hawaiʻi*, are fine.
    """
    spoken = spoken.strip()
    if _IPA.search(spoken):
        return "IPA"
    if "[[" in spoken:
        return "markup"
    if _wrapped(spoken, "/", "/"):
        return "slashes"
    if _wrapped(spoken, "[", "]"):
        return "brackets"
    return None


def is_phonetic(spoken: str) -> bool:
    """True if a right-hand side is a phonetic spelling (:func:`phonetic_notation`)."""
    return phonetic_notation(spoken) is not None


def _wrapped(text: str, opening: str, closing: str) -> bool:
    """True if ``text`` is one ``opening … closing`` pair: ``[sic]``, not ``[ay] bee [see]``."""
    inside = text[1:-1]
    return (
        len(text) >= 2
        and text.startswith(opening)
        and text.endswith(closing)
        and opening not in inside
        and closing not in inside
    )


def respelling(value: str) -> str:
    """How a right-hand side is actually spoken: capitalised syllables are lowercased, and
    apostrophe-like marks eSpeak would read out by name are plain apostrophes
    (:func:`tomecast.marks.speakable`).

    ``her-MY-oh-nee`` -> ``her-my-oh-nee``, ``ha-WAI-ʼee`` -> ``ha-wai-'ee``. Single capital
    letters are left alone.
    """
    value = speakable(normalised(value))
    return _CAPITALS.sub(lambda m: m.group().lower() if m.group().isupper() else m.group(), value)


@dataclass(frozen=True, slots=True)
class Pronunciations:
    """A set of fixes that can be applied to text. Later entries win over earlier ones."""

    entries: tuple[Pronunciation, ...] = ()
    _pattern: re.Pattern[str] | None = field(default=None, init=False, repr=False, compare=False)
    # Every entry, grouped by its lowercase left side with straight apostrophes, in list order:
    # (any case?, key, spoken).
    _rules: dict[str, list[tuple[bool, str, str]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        rules: dict[str, list[tuple[bool, str, str]]] = {}
        # One regex alternative per spelling an entry matches, each carrying its own case
        # rule, so the longest matching entry wins whichever kind it is.
        alternatives: dict[str, int] = {}
        for entry in self.entries:
            key = _normalise_key(entry.written)
            any_case = key == key.lower()
            rules.setdefault(_straight(key).lower(), []).append(
                (any_case, key, respelling(entry.spoken))
            )
            if any_case:
                alternatives["(?i:" + _literal(key) + ")"] = len(key)
            else:
                alternatives[_literal(key)] = len(key)
                if len(key) > 1 and key.upper() != key:
                    alternatives[_literal(key.upper())] = len(key)
        pattern = None
        if alternatives:
            ordered = sorted(alternatives, key=alternatives.__getitem__, reverse=True)
            pattern = re.compile(r"(?<!\w)(?:" + "|".join(ordered) + r")(?!\w)")
        object.__setattr__(self, "_pattern", pattern)
        object.__setattr__(self, "_rules", rules)

    def __len__(self) -> int:
        return len(self.entries)

    def apply(self, text: str) -> str:
        """Replace every whole-word match in ``text`` with its respelling.

        Where several entries match the same words (say a global ``alice`` and a book's
        ``Alice``), the last one in the list wins, so the book's own list beats the global
        one. A capitalised entry's ALL-CAPS form gives way to an entry written in capitals.

        A word that starts with a capital letter gets a respelling that starts with one too
        (:func:`_with_capital`), whatever the case of the list's left side.

        The text is matched, and comes back, with its letters normalised and its
        apostrophe-like marks as apostrophes (:func:`tomecast.marks.normalised`,
        :func:`tomecast.marks.speakable`), the way the left sides are matched.
        """
        text = speakable(normalised(text))
        pattern = self._pattern
        if pattern is None:
            return text

        def replace(match: re.Match[str]) -> str:
            found = _normalise_key(match.group())
            every = self._rules.get(_straight(found).lower(), [])
            # The entries written with the book's own apostrophes first, then the others.
            exact = [rule for rule in every if _marks(rule[1]) == _marks(found)]
            spoken = _spoken_for(found, exact)
            if spoken is None and not _may_close_a_quote(match):
                straight = [(any_case, _straight(key), said) for any_case, key, said in every]
                spoken = _spoken_for(_straight(found), straight)
            if spoken is not None:
                return _with_capital(found, spoken)
            word, mark = match.group()[:-1], match.group()[-1]
            return self.apply(word) + mark  # the word inside the quotation may have its own fix

        return pattern.sub(replace, text)

    def then(self, other: Pronunciations) -> Pronunciations:
        """These fixes followed by ``other``'s; where both fix a word, ``other`` wins."""
        return Pronunciations((*self.entries, *other.entries))

    def written_words(self) -> frozenset[str]:
        """The lowercase left sides, for skipping words that already have a fix."""
        return frozenset(_normalise_key(e.written).lower() for e in self.entries)


def _spoken_for(found: str, rules: list[tuple[bool, str, str]]) -> str | None:
    """What the last of ``rules`` that matches the word ``found`` says it as."""
    written_in_capitals = any(not any_case and key == found for any_case, key, _ in rules)
    for any_case, key, spoken in reversed(rules):
        if key == found or (any_case and key == found.lower()):
            return spoken
        if found == key.upper() and len(key) > 1 and not written_in_capitals:
            return spoken
    return None


_OPENS_A_QUOTE = re.compile(r"(?<!\w)['\u2018](?=\w)")
_CLOSES_A_QUOTE = re.compile(r"['\u2019](?!\w)")


def _may_close_a_quote(match: re.Match[str]) -> bool:
    """True if the mark that ends a word may close a quotation that opened before it, and be no
    apostrophe of the word's own: "\u2018He saw Ma\u2019" doesn't have "Ma'"."""
    if match.group()[-1] not in "'\u2019":
        return False
    before = match.string[max(0, match.start() - 2000) : match.start() + 1]
    opened = max((found.start() for found in _OPENS_A_QUOTE.finditer(before)), default=-1)
    closed = max((found.start() for found in _CLOSES_A_QUOTE.finditer(before)), default=-1)
    return opened > closed


def _with_capital(written: str, spoken: str) -> str:
    """``spoken`` with its first letter capitalised if ``written`` (the book's word) starts
    with a capital letter: ``Della`` is said as ``Dell-uh``, not ``dell-uh``.

    Only the first letter changes. Without it, a respelling at the start of a sentence would
    join that sentence onto the one before ("late. dell-uh heard"), because the chunker
    takes a lowercase word after a full stop for the same sentence going on (#68). With the
    book's capital, every sentence break stays where the book has it. eSpeak says a
    respelling the same either way (checked: ``Dell-uh``, ``Shi-vawn``, ``A-lee-sha``),
    apart from the few words it says differently with a capital (``Polish``, ``polish``).

    A respelling that would then start with a Roman numeral keeps its small letter
    (``Ivan → i-vahn`` stays ``i-vahn``): text prep reads a capital ``I``, ``V``, ``X``,
    ``L``, ``C``, ``D`` or ``M`` standing on its own as a number, so a chapter titled
    "I-vahn" would be read as "one-vahn", and "Book I-vahn" as "Book one-vahn".

    So does a respelling whose first word is one of text prep's abbreviations (``Senn →
    sen``, ``Kohl → col``): with a capital and a full stop after it, text prep would say
    "Sen." as "Senator" and drop the full stop.
    """
    first = next((c for c in written if c.isalnum()), "")
    if not first.isupper():
        return spoken
    for index, character in enumerate(spoken):
        if character.isalnum():
            if not character.islower():
                return spoken
            capitalised = spoken[:index] + character.upper() + spoken[index + 1 :]
            rest = capitalised[index:]
            first_word = re.match(r"[^\W\d_]*", rest)
            if starts_with_numeral(rest) or (
                first_word is not None and first_word.group().lower() in EXPANDED_ABBREVIATIONS
            ):
                return spoken
            return capitalised
    return spoken


def _normalise_key(text: str) -> str:
    """A left side or word as it is compared: spacing evened out, letters normalised, and
    apostrophe-like marks as apostrophes."""
    return speakable(normalised(" ".join(text.split())))


def _straight(key: str) -> str:
    """``key`` (from :func:`_normalise_key`) with its curly apostrophes straight. Only U+2019,
    which is the apostrophe of printed books; U+2018 only opens quotes."""
    return key.replace("\u2019", "'")


def _marks(key: str) -> str:
    """Which apostrophes ``key`` has, in order."""
    return "".join(character for character in key if character in "'\u2019")


def _literal(key: str) -> str:
    """``key`` as a regex that matches it literally, with any run of whitespace between words
    and either apostrophe for the other."""
    return re.escape(_straight(key)).replace(r"\ ", r"\s+").replace("'", "['\u2019]")


def _lines(text: str) -> Iterator[tuple[int, Pronunciation | None]]:
    """Each line of a list that isn't blank or a comment: its number, and its fix (``None``
    for a line without an arrow and something on each side)."""
    for number, raw in enumerate(text.splitlines(), start=1):
        line = _COMMENT.sub("", raw).strip()
        if line:
            yield number, _fix_on(line)


def _fix_on(line: str) -> Pronunciation | None:
    """The fix on a line with its comment taken off, or None if it has no arrow with something
    on each side."""
    parts = _SEPARATOR.split(line, maxsplit=1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        return None
    return Pronunciation(parts[0].strip(), parts[1].strip())


_SKIPPED = {
    "IPA": "looks like IPA, and the voice can't use phonetic symbols",
    "markup": "is eSpeak phoneme markup, which the voice can't use",
    "slashes": "is in slashes, the way phonetic spellings are written",
    "brackets": "is in brackets, the way phonetic spellings are written",
}


def parse(text: str, source: str = "pronunciations") -> tuple[Pronunciations, list[str]]:
    """Read a list from its text. Returns the fixes and a warning for every line skipped."""
    entries: list[Pronunciation] = []
    warnings: list[str] = []
    for number, entry in _lines(text):
        if entry is None:
            warnings.append(f"{source}, line {number}: expected 'written → say it as'")
            continue
        notation = phonetic_notation(entry.spoken)
        if notation is not None:
            leave_out = (
                f"leave the {notation} out and " if notation in ("slashes", "brackets") else ""
            )
            warnings.append(
                f"{source}, line {number}: '{entry.spoken}' {_SKIPPED[notation]}, so the line "
                f"is skipped; {leave_out}write a respelling for '{entry.written}' instead, "
                f"the way it sounds in plain letters, like shi-vawn"
            )
            continue
        entries.append(entry)
    return Pronunciations(tuple(entries)), warnings


def phonetic_lines(text: str) -> tuple[Pronunciation, ...]:
    """The fixes in a list's text that :func:`parse` skips because their right side is a
    phonetic spelling, in list order. The window replaces one of these when its word is
    given a respelling, so its warning goes away."""
    return tuple(
        entry for _, entry in _lines(text) if entry is not None and is_phonetic(entry.spoken)
    )


def without_phonetic(text: str, word: str) -> str:
    """``text`` without the lines for ``word`` that :func:`parse` skips as phonetic spellings
    (matched as :func:`matches` does). Every other line and comment is kept as it is."""

    def phonetic_for_word(line: str) -> bool:
        entry = _fix_on(_COMMENT.sub("", line.rstrip("\r\n")).strip())
        return entry is not None and is_phonetic(entry.spoken) and matches(entry.written, word)

    return "".join(line for line in text.splitlines(keepends=True) if not phonetic_for_word(line))


def read_list(path: Path) -> str:
    """A list file's text, without the byte-order mark some editors put at the start.

    Raises:
        OSError, UnicodeDecodeError: if it can't be read.
    """
    return path.read_text(encoding="utf-8-sig")


def unreadable_reason(error: OSError | UnicodeDecodeError) -> str:
    """Why a list file couldn't be read, in a few plain words: ``"permission denied"``, or
    :data:`NOT_UTF8` (saved in another encoding, such as Latin-1 from a Windows editor)."""
    if isinstance(error, UnicodeDecodeError):
        return NOT_UTF8
    return error.strerror.lower() if error.strerror else str(error)


def load(path: Path) -> tuple[Pronunciations, list[str]]:
    """Read a list file. A missing file is an empty list; an unreadable one is a warning that
    names the file and says why in plain words."""
    try:
        text = read_list(path)
    except FileNotFoundError:
        return Pronunciations(), []
    except (OSError, UnicodeDecodeError) as error:
        reason = unreadable_reason(error)
        return Pronunciations(), [f"couldn't read {path} ({reason}), so its fixes aren't used"]
    return parse(text, source=path.name)


def load_for_book(data_folder: Path, book: Path | None) -> tuple[Pronunciations, list[str]]:
    """The global list followed by the book's own (which wins where they disagree)."""
    combined, warnings = load(global_list_path(data_folder))
    if book is not None:
        own, own_warnings = load(book_list_path(book))
        combined = combined.then(own)
        warnings += own_warnings
    return combined, warnings


# --- Editing a list file ------------------------------------------------------------------------


def same_written(written: str, other: str) -> bool:
    """True if the left sides ``written`` and ``other`` are the same, apart from spacing (and
    apostrophe-like marks, which count as apostrophes)."""
    return _normalise_key(written) == _normalise_key(other)


def matches(written: str, word: str) -> bool:
    """True if a fix whose left side is ``written`` applies to the whole of ``word``.

    The same rule :class:`Pronunciations` uses: a lowercase left side matches any case, one
    with a capital matches that spelling and its ALL-CAPS version, and a straight apostrophe
    matches a curly one. Where another fix has the word's own apostrophes, that one is used
    (:func:`same_apostrophes`).
    """
    key, word = _straight(_normalise_key(written)), _straight(_normalise_key(word))
    if key == key.lower():
        return word.lower() == key
    return word == key or (len(key) > 1 and word == key.upper())


def same_apostrophes(written: str, word: str) -> bool:
    """True if ``written`` and ``word`` have the same apostrophes, straight or curly. Of two fixes
    that match a word, ``O'Brien`` and ``O\u2019Brien``, the one that has the word's own is used."""
    return _marks(_normalise_key(written)) == _marks(_normalise_key(word))


def edit(text: str, written: str, spoken: str | None) -> str:
    """``text`` (a list file's contents) with the fix for ``written`` set to ``spoken``, or
    removed when ``spoken`` is ``None``. Every other line, comment and blank line is kept.

    Lines are found by their left side (:func:`same_written`). Changing a fix that is there
    rewrites the right side of its last line (the one that wins), keeping the left side, the
    arrow, the spacing and any comment; a new fix goes at the end as ``written → spoken``.
    Removing a fix removes every line for it, so no older line takes its place.
    """
    lines = text.splitlines(keepends=True)
    found = [i for i, line in enumerate(lines) if _left_side(line) == _normalise_key(written)]
    if spoken is None:
        return "".join(line for i, line in enumerate(lines) if i not in found)
    if found:
        lines[found[-1]] = _with_right_side(lines[found[-1]], spoken)
        return "".join(lines)
    newline = "\r\n" if "\r\n" in text else "\n"
    if text and not text.endswith(("\n", "\r")):
        text += newline
    return f"{text}{' '.join(written.split())} → {spoken}{newline}"


def _left_side(line: str) -> str | None:
    """The left side of a fix line (spacing normalised), or None for comments and blanks."""
    content = _COMMENT.sub("", line.rstrip("\r\n")).strip()
    parts = _SEPARATOR.split(content, maxsplit=1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        return None
    return _normalise_key(parts[0])


def _with_right_side(line: str, spoken: str) -> str:
    body = line.rstrip("\r\n")
    ending = line[len(body) :]
    comment = _COMMENT.search(body)
    content, tail = (body[: comment.start()], body[comment.start() :]) if comment else (body, "")
    arrow = _SEPARATOR.search(content)
    assert arrow is not None  # only called for lines that have a left side
    right = content[arrow.end() :]
    padding = right[len(right.rstrip()) :]  # keeps a comment lined up where it was
    return content[: arrow.end()] + spoken + padding + tail + ending


def save(path: Path, text: str) -> None:
    """Write a list file: to a temporary file next to it, then moved into place, so a list is
    never left half written. A list that is a symbolic link stays one (the file it points to
    is written), and a list left with nothing in it is removed rather than kept empty.

    Raises:
        OSError: if the folder can't be written to.
    """
    if not text.strip() and not path.is_symlink():
        path.unlink(missing_ok=True)
        return
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    # A plain open (not mkstemp), so a new list gets the usual permissions for the user.
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="") as file:
            file.write(text)
        if target.exists():
            shutil.copymode(target, temporary)
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temporary.unlink()
        raise
