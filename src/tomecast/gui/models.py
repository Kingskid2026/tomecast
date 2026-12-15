"""The chapter list (``ChapterModel``) and the estimates shown under it.

Which sections are front or back matter comes from :mod:`tomecast.cleanup`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from PySide6.QtCore import (
    QAbstractListModel,
    QByteArray,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    Qt,
    Signal,
)

from tomecast.book import Book, Chapter
from tomecast.cleanup import NUMBER_PATTERN, Matter, find_matter
from tomecast.speed import WORDS_PER_MINUTE, audio_minutes, make_minutes
from tomecast.speed import word_count as word_count

# How much faster than real time voicing runs, until the speed test (or a conversion) has
# measured it on this computer.
DEFAULT_SPEEDUP = 4.7
# Dots in each row's length meter.
METER_DOTS = 17

# The "CHAPTER I. " in "CHAPTER I. Down the Rabbit-Hole": rows show titles only (see the mockups).
# A number in words needs a separator after it: "Chapter Seven Seas" may be the whole title,
# and showing it whole hides nothing.
_CHAPTER_PREFIX = re.compile(
    r"^\s*(?:chapter|chap\.)\s+"
    # a number, then ". ", ": ", " - " or "\u2014" (a bare hyphen belongs to "Twenty-One")
    rf"(?:{NUMBER_PATTERN}(?:\s*[.:]\s*|\s*[\u2014\u2013]\s*|\s+-\s+)"
    # or digits or a Roman numeral all in one case, then a space: "Chapter 7 Seas", "CHAPTER
    # VII Seas". A word in mixed case is part of the title: "Mix" in "Chapter Mix Tape" is MIX.
    rf"|(?=(?:\d+|(?-i:[IVXLCDM]+|[ivxlcdm]+))\s){NUMBER_PATTERN}\s+)(?=\S)",
    re.IGNORECASE,
)
# The "IV. " in "IV. Pig and Pepper" and the "12. " in "12. Home".
_BARE_PREFIX = re.compile(r"^\s*(?:\d+|[IVXLCDM]{2,})[.:)]\s+(?=\S)")
# The "I. " in "I. A New Day". A lone letter can be an initial ("C. S. Lewis Remembered",
# "L. Frank Baum"), so it's a number only in a book that numbers its titles this way, and
# never before another initial. D and M (500 and 1000) never number a chapter on their own.
_BARE_LETTER = re.compile(r"^\s*[IVXLC][.:)]\s+(?![A-Z]\.(?:\s|$))(?=\S)")

FRONT_MATTER_LABEL = "FRONT MATTER"
BACK_MATTER_LABEL = "BACK MATTER"


UNTITLED = "Untitled section"
"""What a section with no title is called in the window."""


def display_title(title: str, *, bare_numbering: bool = False) -> str:
    """The title without a leading "Chapter N.": the window shows chapter titles only.
    A section with no title is called "Untitled section".

    ``bare_numbering``: the book numbers its titles "I. ", "II. "…, so a lone "I. " or
    "V. " is a number too (see :func:`uses_bare_numbering`).
    """
    prefixes = (_CHAPTER_PREFIX, _BARE_PREFIX, _BARE_LETTER)
    for prefix in prefixes if bare_numbering else prefixes[:2]:
        stripped = prefix.sub("", title, count=1)
        if stripped != title:
            return stripped.strip() or UNTITLED
    return title.strip() or UNTITLED


def uses_bare_numbering(titles: Sequence[str]) -> bool:
    """True when at least two titles start with a bare number ("I. ", "2. ", "IV. ")."""
    return sum(1 for title in titles if _BARE_PREFIX.match(title) or _BARE_LETTER.match(title)) >= 2


def matter_labels(matter: Sequence[Matter | None]) -> list[str]:
    """``"FRONT MATTER"`` for flagged sections before the story, ``"BACK MATTER"`` after it,
    ``""`` for the rest. A flagged section between two read ones (the contents after a
    preface, an "Also by" list between an afterword and the notes) goes with the nearer end."""
    story = [i for i, kind in enumerate(matter) if kind is None]
    first, last = (story[0], story[-1]) if story else (len(matter), len(matter))
    return [
        "" if kind is None else (FRONT_MATTER_LABEL if i - first <= last - i else BACK_MATTER_LABEL)
        for i, kind in enumerate(matter)
    ]


def _round(value: float) -> int:
    """Round halves up, as the mockups do (Python's round() rounds halves to even)."""
    return math.floor(value + 0.5)


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 'S'}"


def _hours_minutes(minutes: int) -> str:
    """``"2 H 47 MIN"`` or ``"36 MIN"``."""
    hours, rest = divmod(minutes, 60)
    return f"{hours} H {rest:02d} MIN" if hours else f"{rest} MIN"


def about_time(seconds: float) -> str:
    """A time as the window rounds it, never under a minute: ``"40 MIN"``, ``"2 H 05 MIN"``."""
    return _hours_minutes(max(1, _round(seconds / 60)))


def summarize(
    words: int,
    sections: int,
    total_sections: int,
    speedup: float,
    speed: float = 1.0,
    voice_speed: float | None = None,
    listen_back: bool = False,
) -> dict[str, str]:
    """The four summary lines under the chapter list, as ready-to-show uppercase strings.

    ``speed`` is the chosen speaking speed. The audio ends up that much shorter. Making it
    takes as long as voicing it takes (``speedup`` is measured on the voice's own audio, so
    the voice's speed counts), and the time-stretch on top is quick. ``listen_back``: the
    voice's pieces are listened back to and ``speedup`` leaves that out (see
    :func:`tomecast.speed.make_minutes`).
    """
    listening = audio_minutes(words, speed)
    making = make_minutes(words, speed, speedup, voice_speed=voice_speed, listen_back=listen_back)
    if words == 0:
        audio, make = "NO AUDIO", "NOTHING TO MAKE"
    else:
        audio = (
            "UNDER 1 MIN OF AUDIO"
            if _round(listening) < 1
            else f"ABOUT {_hours_minutes(_round(listening))} OF AUDIO"
        )
        make = (
            "UNDER 1 MIN TO MAKE HERE"
            if _round(making) < 1
            else f"ABOUT {_hours_minutes(_round(making))} TO MAKE HERE"
        )
    noun = "SECTION" if total_sections == 1 else "SECTIONS"
    return {
        "sections": f"{sections:,} OF {total_sections:,} {noun}",
        "words": _plural(words, "WORD"),
        "audio": audio,
        "make": make,
    }


@dataclass(slots=True)
class Section:
    """One row of the chapter list: a chapter of the book as read."""

    chapter: Chapter
    title: str  # as shown, without a "Chapter N." prefix
    words: int
    front_matter: bool  # front or back matter: "Skip front matter" unticks it
    selected: bool
    matter_label: str = ""  # "FRONT MATTER", "BACK MATTER" or ""

    @property
    def minutes(self) -> float:
        return self.words / WORDS_PER_MINUTE

    @property
    def minutes_label(self) -> str:
        return "<1 min" if self.minutes < 1 else f"{_round(self.minutes)} min"

    @property
    def label(self) -> str:
        """``"A CAUCUS-RACE AND A LONG TALE"``, as the converting screen shows it."""
        return self.title.upper()


# How many words of a section's text find its row again when its title can't.
_KEY_WORDS = 8
_WORD = re.compile(r"[^\W\d_]+")  # letters only: a page number kept or not doesn't count

# A row's keys, best first (see _row_keys). None where the row has nothing to go on.
_RowKeys = tuple[tuple[object, ...] | None, ...]


def _first_words(chapter: Chapter) -> str:
    """The first words of a section's text, lowercased, without numbers or punctuation."""
    for paragraph in chapter.paragraphs:
        words = _WORD.findall(paragraph.casefold())
        if words:
            return " ".join(words[:_KEY_WORDS])
    return ""


def _row_keys(sections: Sequence[Section]) -> list[_RowKeys]:
    """What finds each row again after the book is cleaned again, best first: its title and
    first words together, its title alone, then its first words alone. Each key ends with
    how many rows above have the same one, so sections with the same title stay apart."""
    seen: Counter[tuple[object, ...]] = Counter()
    rows: list[_RowKeys] = []
    for section in sections:
        title = " ".join(section.chapter.title.split())
        words = _first_words(section.chapter)
        keys: list[tuple[object, ...] | None] = []
        for key in (("both", title, words), ("title", title), ("words", words)):
            if any(key[1:]):
                keys.append((*key, seen[key]))
                seen[key] += 1
            else:
                keys.append(None)  # no title, or no text
        rows.append(tuple(keys))
    return rows


def _find_rows(
    chosen: Sequence[tuple[_RowKeys, bool]], rows: Sequence[_RowKeys]
) -> dict[int, bool]:
    """Find each of the user's choices (with its old row's keys) among the new ``rows``, by
    the best key they share. A choice whose section is gone is dropped."""
    found: dict[int, bool] = {}
    for best in range(3):
        free = {keys[best]: row for row, keys in enumerate(rows) if row not in found}
        free.pop(None, None)
        waiting: list[tuple[_RowKeys, bool]] = []
        for keys, selected in chosen:
            row = free.pop(keys[best], None) if keys[best] is not None else None
            if row is None:
                waiting.append((keys, selected))
            else:
                found[row] = selected
        chosen = waiting
    return found


class ChapterModel(QAbstractListModel):
    """One row per section of the book, with an editable ``selected`` role."""

    TitleRole = Qt.ItemDataRole.UserRole + 2
    WordsLabelRole = Qt.ItemDataRole.UserRole + 3
    MinutesLabelRole = Qt.ItemDataRole.UserRole + 4
    MeterLitRole = Qt.ItemDataRole.UserRole + 5
    FrontMatterRole = Qt.ItemDataRole.UserRole + 6
    SelectedRole = Qt.ItemDataRole.UserRole + 7
    MatterLabelRole = Qt.ItemDataRole.UserRole + 8

    _ROLE_NAMES: ClassVar[dict[int, bytes]] = {
        TitleRole: b"title",
        WordsLabelRole: b"wordsLabel",
        MinutesLabelRole: b"minutesLabel",
        MeterLitRole: b"meterLit",
        FrontMatterRole: b"frontMatter",
        SelectedRole: b"selected",
        MatterLabelRole: b"matterLabel",
    }

    selectionChanged = Signal()  # any row's ``selected`` changed, or the rows were replaced

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sections: list[Section] = []
        self._meter_scale = 1.0
        # The rows the user ticked or unticked, and how: kept when the book is cleaned again.
        self._choices: dict[int, bool] = {}

    # --- Filling ------------------------------------------------------------------------

    def set_book(
        self,
        book: Book,
        *,
        skip_front_matter: bool,
        matter: Sequence[Matter | None] | None = None,
        keep_selection: bool = False,
    ) -> None:
        """Replace the rows with ``book``'s chapters.

        ``matter`` says which chapters are front or back matter (as found by
        :func:`tomecast.cleanup.clean`); without it, :func:`tomecast.cleanup.find_matter`
        decides. With ``keep_selection`` (the same book, cleaned again), a row the user
        ticked or unticked keeps that tick wherever its section is now, even when the new
        cleanup added or removed a section before it. Rows the user didn't touch get the
        new defaults.
        """
        kinds = tuple(matter) if matter is not None else find_matter(book)
        bare_numbering = uses_bare_numbering([chapter.title for chapter in book.chapters])
        sections: list[Section] = []
        for chapter, kind, label in zip(book.chapters, kinds, matter_labels(kinds), strict=True):
            title = display_title(chapter.title, bare_numbering=bare_numbering)
            is_matter = kind is not None
            sections.append(
                Section(
                    chapter=chapter,
                    title=title,
                    words=word_count(chapter),
                    front_matter=is_matter,
                    selected=not (is_matter and skip_front_matter),
                    matter_label=label,
                )
            )
        choices: dict[int, bool] = {}
        if keep_selection:
            old_keys = _row_keys(self._sections)
            chosen = [(old_keys[row], selected) for row, selected in self._choices.items()]
            choices = _find_rows(chosen, _row_keys(sections))
            for row, selected in choices.items():
                sections[row].selected = selected
        longest = max((section.minutes for section in sections), default=0.0)
        self.beginResetModel()
        self._sections = sections
        self._choices = choices
        # One dot per minute, unless the longest section wouldn't fit in the meter.
        self._meter_scale = min(1.0, METER_DOTS / longest) if longest > 0 else 1.0
        self.endResetModel()
        self.selectionChanged.emit()

    def clear(self) -> None:
        self.beginResetModel()
        self._sections = []
        self._choices = {}
        self.endResetModel()
        self.selectionChanged.emit()

    # --- Reading ------------------------------------------------------------------------

    @property
    def sections(self) -> Sequence[Section]:
        return tuple(self._sections)

    def selected_rows(self) -> list[int]:
        return [row for row, section in enumerate(self._sections) if section.selected]

    def summary(
        self,
        speedup: float,
        speed: float = 1.0,
        *,
        voice_speed: float | None = None,
        listen_back: bool = False,
    ) -> dict[str, str]:
        """``{sections, words, audio, make}`` for the rows that are ticked. ``voice_speed`` is
        the voice's own speed (the premium voice's is always 1.0; None: Kokoro's split), and
        ``listen_back`` whether ``speedup`` leaves out the listen-back check (see
        :func:`summarize`)."""
        chosen = [section for section in self._sections if section.selected]
        return summarize(
            sum(section.words for section in chosen),
            len(chosen),
            len(self._sections),
            speedup,
            speed,
            voice_speed,
            listen_back,
        )

    def meter_lit(self, row: int) -> int:
        lit = _round(self._sections[row].minutes * self._meter_scale)
        return max(0, min(METER_DOTS, lit))

    # --- Changing the selection ------------------------------------------------------------

    def set_selected(self, row: int, selected: bool) -> bool:
        """Tick or untick one row. Returns False if ``row`` doesn't exist."""
        if not 0 <= row < len(self._sections):
            return False
        self._choices[row] = selected
        if self._sections[row].selected != selected:
            self._sections[row].selected = selected
            index = self.index(row)
            self.dataChanged.emit(index, index, [self.SelectedRole])
            self.selectionChanged.emit()
        return True

    def set_front_matter_selected(self, selected: bool) -> None:
        """Tick or untick every row marked as front matter. Those rows follow the switch
        from now on, whatever the user chose for them before."""
        changed = False
        for row, section in enumerate(self._sections):
            if section.front_matter:
                self._choices.pop(row, None)
            if section.front_matter and section.selected != selected:
                section.selected = selected
                index = self.index(row)
                self.dataChanged.emit(index, index, [self.SelectedRole])
                changed = True
        if changed:
            self.selectionChanged.emit()

    # --- QAbstractListModel --------------------------------------------------------------

    def rowCount(self, parent: QModelIndex | QPersistentModelIndex | None = None) -> int:
        if parent is not None and parent.isValid():
            return 0
        return len(self._sections)

    def roleNames(self) -> dict[int, QByteArray]:
        return {role: QByteArray(name) for role, name in self._ROLE_NAMES.items()}

    def data(
        self,
        index: QModelIndex | QPersistentModelIndex,
        role: int = Qt.ItemDataRole.DisplayRole,
    ) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._sections):
            return None
        section = self._sections[index.row()]
        if role in (self.TitleRole, Qt.ItemDataRole.DisplayRole):
            return section.title
        if role == self.WordsLabelRole:
            return f"{section.words:,}"
        if role == self.MinutesLabelRole:
            return section.minutes_label
        if role == self.MeterLitRole:
            return self.meter_lit(index.row())
        if role == self.FrontMatterRole:
            return section.front_matter
        if role == self.SelectedRole:
            return section.selected
        if role == self.MatterLabelRole:
            return section.matter_label
        return None

    def setData(
        self,
        index: QModelIndex | QPersistentModelIndex,
        value: Any,
        role: int = Qt.ItemDataRole.EditRole,
    ) -> bool:
        if role != self.SelectedRole or not index.isValid():
            return False
        return self.set_selected(index.row(), bool(value))

    def flags(self, index: QModelIndex | QPersistentModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsEditable
