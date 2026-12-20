"""A stand-in ``Backend`` for the QML window: Alice in Wonderland's real numbers, no engine.

It implements the whole Python-QML contract in ``docs/gui.md`` with static data, and its slots
change state plausibly (moving between screens, choosing chapters, voice and speed, pausing),
so the QML can be tested and screenshotted without a book, a voice model or a display.
It deliberately doesn't import ``tomecast.gui.backend`` or ``tomecast.gui.models``.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from PySide6.QtCore import (
    Property,
    QAbstractListModel,
    QByteArray,
    QModelIndex,
    QObject,
    QPersistentModelIndex,
    QSize,
    Qt,
    QUrl,
    Signal,
    Slot,
)
from PySide6.QtGui import QColor, QImage
from PySide6.QtQml import QQmlEngine, qmlRegisterSingletonInstance, qmlRegisterType
from PySide6.QtQuick import QQuickImageProvider

from tomecast.manifest import AUDIOCPP_VERSION

MIN_SPEED, MAX_SPEED, SPEED_STEP = 0.5, 3.0, 0.25  # as in tomecast.gui.backend
# The drop screen's footer (as in tomecast.gui.backend).
ENGINE_LABEL = f"KOKORO 82M · AUDIO.CPP {AUDIOCPP_VERSION} · EVERYTHING STAYS ON THIS COMPUTER"
# The "Use graphics card" note before a speed-up is measured (as in tomecast.gui.backend).
GPU_NOTE_ON = "FASTER · USES THE DRIVER ALREADY INSTALLED"
GPU_NOTE_OFF = "USING THE CPU · THE GRAPHICS CARD IS USUALLY SEVERAL TIMES FASTER"
# The AI layout pass's note in each state, as the maintainer's mockup (layout-A.html) shows it
# for Alice set as a 192-page PDF.
LAYOUT_PAGES = 192
LAYOUT_NOTES = {
    "off": (
        "COMPLEX LAYOUTS · AN AI MODEL READS COLUMNS, BOXES AND FOOTNOTES · HERON · "
        "171 MB DOWNLOAD ONCE · APACHE 2.0"
    ),
    "downloading": "DOWNLOADING THE LAYOUT MODEL ONCE · 45% OF 171 MB",
    "reading": "READING THE LAYOUT · PAGE 37 OF 192 · ABOUT 2 MIN LEFT",
    "done": (
        "LAYOUT READ BY AI · 192 PAGES · FOUND 186 HEADERS AND FOOTERS, 41 FOOTNOTES AND 12 "
        "PICTURE CAPTIONS"
    ),
}

QML_URI = "TomecastNative"
DATA_PATH = Path(__file__).resolve().parent / "data" / "alice_demo.json"
SCREENS = ("drop", "chapters", "voice", "names", "converting", "done")
STAGES = ("downloading", "starting", "voicing", "packaging")
METER_DOTS = 17
NAME_METER_DOTS = 11
# "Tidy up with AI" (mockups/0.3.0/ai-pass-A.html), as in tomecast.gui.backend.
AI_NOTE_DOWNLOAD = (
    "TIDY UP WITH AI LEAVES OUT STRAY LINES, LIKE LEFTOVER HEADERS · 1.07 GB DOWNLOAD ONCE"
)
AI_EXPLANATION = (
    "The AI pass reads the book\u2019s short lines and leaves out the ones that aren\u2019t part "
    "of it, like leftover headers and picture labels. It never changes a word. You can put "
    "back anything it leaves out."
)
AI_MODEL_LINE = "LFM3-1.7B BY LIQUID AI · 1.07 GB, DOWNLOADED ONCE · RUNS ON THIS COMPUTER"
AI_LICENCE_LINE = (
    "LICENCE · LFM OPEN LICENSE V1.0 · FREE FOR PERSONAL USE, AND FOR COMPANIES UNDER "
    "US$10M A YEAR IN REVENUE"
)
# The lines the mockup's pass left out, most first, with "THE END" put back (state 4).
AI_DEMO_LEFT_OUT = (
    ("[Illustration]", 25, "IN 11 CHAPTERS"),
    ("Alice\u2019s Adventures in Wonderland", 6, "IN 6 CHAPTERS"),
    ("Larger image", 3, "IN 3 CHAPTERS"),
    ("Illustrated by John Tenniel", 1, "DOWN THE RABBIT-HOLE"),
    ("Transcriber\u2019s note: obvious typos have been corrected.", 1, "ALICE\u2019S EVIDENCE"),
    ("THE END", 1, "ALICE\u2019S EVIDENCE"),
)

# The fixes the mockup shows (Names-B-own-step.dc.html): two in Alice's list, one global.
DEMO_FIXES = (
    {"word": "Gryphon", "say": "GRIFF-on", "scope": "book"},
    {"word": "Lory", "say": "LOR-ee", "scope": "book"},
    {"word": "Hermione", "say": "her-MY-oh-nee", "scope": "all"},
)

VOICE_CATALOG = (
    (
        "AMERICAN · FEMALE",
        "af",
        (
            "heart",
            "bella",
            "nicole",
            "sarah",
            "sky",
            "nova",
            "river",
            "jessica",
            "kore",
            "aoede",
            "alloy",
        ),
    ),
    (
        "AMERICAN · MALE",
        "am",
        ("michael", "adam", "eric", "liam", "onyx", "puck", "echo", "fenrir", "santa"),
    ),
    ("BRITISH · FEMALE", "bf", ("emma", "isabella", "alice", "lily")),
    ("BRITISH · MALE", "bm", ("george", "lewis", "daniel", "fable")),
)

_CHAPTER_PREFIX = re.compile(r"^CHAPTER\s+[IVXLC\d]+\.\s*", re.IGNORECASE)
_ModelIndex = QModelIndex | QPersistentModelIndex


def load_demo_data(path: Path = DATA_PATH) -> dict[str, Any]:
    """The Alice numbers measured from the real book (see ``tests/gui/data``)."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _half_up(value: float) -> int:
    return math.floor(value + 0.5)


def _display_title(raw: str) -> str:
    """'CHAPTER III. A Caucus-Race…' -> 'A Caucus-Race…'; all-caps titles in title case."""
    title = _CHAPTER_PREFIX.sub("", raw).strip()
    return title.title() if title.isupper() else title


@dataclass
class Section:
    """One row of the chapter list."""

    title: str
    words: int
    minutes: float
    front_matter: bool
    chunks: int
    selected: bool = True

    @property
    def matter_label(self) -> str:
        return "FRONT MATTER" if self.front_matter else ""


class DemoChapterModel(QAbstractListModel):
    """``ChapterModel``-compatible list: the roles documented in docs/gui.md."""

    TitleRole = Qt.ItemDataRole.UserRole + 1
    WordsLabelRole = Qt.ItemDataRole.UserRole + 2
    MinutesLabelRole = Qt.ItemDataRole.UserRole + 3
    MeterLitRole = Qt.ItemDataRole.UserRole + 4
    FrontMatterRole = Qt.ItemDataRole.UserRole + 5
    SelectedRole = Qt.ItemDataRole.UserRole + 6
    MatterLabelRole = Qt.ItemDataRole.UserRole + 7

    _ROLE_NAMES: ClassVar[dict[int, bytes]] = {
        TitleRole: b"title",
        WordsLabelRole: b"wordsLabel",
        MinutesLabelRole: b"minutesLabel",
        MeterLitRole: b"meterLit",
        FrontMatterRole: b"frontMatter",
        SelectedRole: b"selected",
        MatterLabelRole: b"matterLabel",
    }

    selectionChanged = Signal()

    def __init__(self, sections: list[Section], parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._sections = sections

    @property
    def sections(self) -> list[Section]:
        return self._sections

    def rowCount(self, parent: _ModelIndex = QModelIndex()) -> int:  # noqa: B008
        return 0 if parent.isValid() else len(self._sections)

    def roleNames(self) -> dict[int, QByteArray]:
        return {role: QByteArray(name) for role, name in self._ROLE_NAMES.items()}

    def data(self, index: _ModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or not 0 <= index.row() < len(self._sections):
            return None
        section = self._sections[index.row()]
        if role in (self.TitleRole, Qt.ItemDataRole.DisplayRole):
            return section.title
        if role == self.WordsLabelRole:
            return f"{section.words:,}"
        if role == self.MinutesLabelRole:
            if section.minutes < 1:
                return "<1 min"
            return f"{_half_up(section.minutes)} min"
        if role == self.MeterLitRole:
            return min(METER_DOTS, _half_up(section.minutes))
        if role == self.FrontMatterRole:
            return section.front_matter
        if role == self.SelectedRole:
            return section.selected
        if role == self.MatterLabelRole:
            return section.matter_label
        return None

    def setData(self, index: _ModelIndex, value: Any, role: int = Qt.ItemDataRole.EditRole) -> bool:
        if role != self.SelectedRole or not index.isValid():
            return False
        return self.set_selected(index.row(), bool(value))

    def flags(self, index: _ModelIndex) -> Qt.ItemFlag:
        base = super().flags(index)
        return base | Qt.ItemFlag.ItemIsEditable if index.isValid() else base

    def set_selected(self, row: int, selected: bool) -> bool:
        if not 0 <= row < len(self._sections):
            return False
        section = self._sections[row]
        if section.selected == selected:
            return True
        section.selected = selected
        model_index = self.index(row, 0)
        self.dataChanged.emit(model_index, model_index, [self.SelectedRole])
        self.selectionChanged.emit()
        return True


def name_rows(names: list[list[Any]]) -> list[dict[str, Any]]:
    """``{word, count, countLabel, meterLit}`` rows, the meter log-scaled to the top name."""
    top = math.log(names[0][1]) if names and names[0][1] > 1 else 0.0
    rows = []
    for word, count in names:
        share = math.log(count) / top if top > 0 else 1.0
        lit = max(1, min(NAME_METER_DOTS, _half_up(share * NAME_METER_DOTS)))
        rows.append({"word": word, "count": count, "countLabel": f"{count}×", "meterLit": lit})
    return rows


# Design 2A's scan (scan-A.html): Alice as a 192-page scan, and the real download's size.
SCAN_FILE = "ALICE-1866.PDF"
SCAN_DOWNLOAD = "1.9 GB"
NO_SCAN: dict[str, Any] = {
    "scanState": "",
    "scanTitle": "",
    "scanFacts": "",
    "scanModelLine": "",
    "scanStatus": "",
    "scanPages": 0,
    "scanDone": 0,
    "scanCurrent": -1,
    "scanUnread": [],
    "scanFile": "",
}


def _notify(name: str) -> Callable[[DemoBackend], None]:
    def emit(backend: DemoBackend) -> None:
        getattr(backend, f"{name}Changed").emit()

    return emit


class DemoBackend(QObject):
    """The ``Backend`` singleton, with Alice in Wonderland and no engine behind it."""

    screenChanged = Signal()
    themeSettingChanged = Signal()
    themeChanged = Signal()
    reduceMotionChanged = Signal()
    hardwareLabelChanged = Signal()
    gpuAvailableChanged = Signal()
    useGpuChanged = Signal()
    gpuNameChanged = Signal()
    gpuNoteChanged = Signal()
    errorMessageChanged = Signal()
    bookLoadedChanged = Signal()
    loadingChanged = Signal()
    bookTitleChanged = Signal()
    bookAuthorsChanged = Signal()
    coverSourceChanged = Signal()
    artSourceChanged = Signal()
    formatsLabelChanged = Signal()
    chaptersChanged = Signal()
    skipFrontMatterChanged = Signal()
    bookHasPagesChanged = Signal()
    skipPageNumbersChanged = Signal()
    footnotesAtEndChanged = Signal()
    aiLayoutChanged = Signal()
    aiLayoutNoteChanged = Signal()
    aiLayoutBusyChanged = Signal()
    aiLayoutPagesChanged = Signal()
    aiLayoutPagesDoneChanged = Signal()
    selectionSummaryChanged = Signal()
    voiceGroupsChanged = Signal()
    voiceChanged = Signal()
    voiceLabelChanged = Signal()
    speedChanged = Signal()
    outputFormatChanged = Signal()
    previewTextChanged = Signal()
    previewPlayingChanged = Signal()
    previewAvailableChanged = Signal()
    namesChanged = Signal()
    nameFixesChanged = Signal()
    fixesChanged = Signal()
    bookListNameChanged = Signal()
    playingNameChanged = Signal()
    tryPlayingChanged = Signal()
    downloadNoteChanged = Signal()
    premiumNoteChanged = Signal()
    stageChanged = Signal()
    downloadLabelChanged = Signal()
    chunksDoneChanged = Signal()
    chunksTotalChanged = Signal()
    chapterLabelChanged = Signal()
    timeLeftChanged = Signal()
    progressLabelChanged = Signal()
    speedLabelChanged = Signal()
    nowSpeakingChanged = Signal()
    pausedChanged = Signal()
    outputPathChanged = Signal()
    audioLengthChanged = Signal()
    doneSummaryChanged = Signal()
    warningsChanged = Signal()
    aiCleanupChanged = Signal()
    aiStepChanged = Signal()
    aiNoteChanged = Signal()
    aiProgressLabelChanged = Signal()
    aiChaptersDoneChanged = Signal()
    aiChaptersTotalChanged = Signal()
    aiLeftOutChanged = Signal()
    aiLeftOutLabelChanged = Signal()
    aiListShownChanged = Signal()
    scanStateChanged = Signal()
    scanTitleChanged = Signal()
    scanFactsChanged = Signal()
    scanModelLineChanged = Signal()
    scanStatusChanged = Signal()
    scanPagesChanged = Signal()
    scanDoneChanged = Signal()
    scanCurrentChanged = Signal()
    scanUnreadChanged = Signal()
    scanFileChanged = Signal()

    def __init__(self, parent: QObject | None = None, *, data: dict[str, Any] | None = None):
        super().__init__(parent)
        self._data = data if data is not None else load_demo_data()
        self._chapters = DemoChapterModel(self._make_sections(), self)
        self._chapters.selectionChanged.connect(self._on_selection_changed)
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._values: dict[str, Any] = {}
        self._cover_generation = 1
        self._try_text = ""  # the TRY ANY WORD text playing
        self.reset()

    # -- state ----------------------------------------------------------------------------------

    def _make_sections(self) -> list[Section]:
        sections: list[Section] = []
        chapter = 0
        for raw in self._data["sections"]:
            title = str(raw["title"])
            numbered = bool(_CHAPTER_PREFIX.match(title))
            front = not numbered and chapter == 0
            if numbered:
                chapter += 1
            sections.append(
                Section(
                    title=_display_title(title),
                    words=int(raw["words"]),
                    minutes=float(raw["minutes"]),
                    front_matter=front,
                    chunks=int(raw["chunks"]),
                    selected=not front,
                )
            )
        return sections

    def reset(self) -> None:
        """Back to a fresh window: the drop screen, dark theme, Alice ready to be opened."""
        data = self._data
        speedup = float(data["speedup"])
        for section in self._chapters.sections:
            section.selected = not section.front_matter
        self._chapters.beginResetModel()
        self._chapters.endResetModel()
        story = [s for s in self._chapters.sections if not s.front_matter]
        chunks_total = int(data["story_chunks"])
        chunks_done = 225
        third = story[2]
        self._cover_generation = 1
        values: dict[str, Any] = {
            "screen": "drop",
            "themeSetting": "dark",
            "theme": "dark",
            "reduceMotion": False,
            "hardwareLabel": f"CPU · ABOUT {speedup}× REAL TIME",
            "gpuAvailable": False,
            "useGpu": True,
            "gpuName": "",
            "gpuNote": GPU_NOTE_ON,
            "errorMessage": "",
            "bookLoaded": False,
            "loading": False,
            "bookTitle": str(data["title"]),
            "bookAuthors": ", ".join(data["authors"]),
            "coverSource": "",
            "artSource": "",
            "formatsLabel": "EPUB · PDF · DOCX · FB2 · HTML · TXT",
            "skipFrontMatter": True,
            # The mockup shows all three switches, as for a book with pages.
            "bookHasPages": True,
            "skipPageNumbers": True,
            "footnotesAtEnd": False,
            "aiLayout": False,
            "aiLayoutNote": LAYOUT_NOTES["off"],
            "aiLayoutBusy": False,
            "aiLayoutPages": 0,
            "aiLayoutPagesDone": 0,
            "selectionSummary": {},
            "voiceGroups": self._voice_groups(),
            "voice": "af_heart",
            "voiceLabel": "",
            "speed": 1.0,
            "outputFormat": "m4b",
            "previewText": str(data["ch1_first_sentences"][0]),
            "previewPlaying": False,
            "previewAvailable": True,
            "downloadNote": "",
            "premiumNote": "",
            "names": name_rows(data["names"]),
            "nameFixes": {},
            "fixes": [dict(fix) for fix in DEMO_FIXES],
            "bookListName": "alice.pronunciations.txt",
            "playingName": "",
            "tryPlaying": False,
            "stage": "voicing",
            "downloadLabel": ("DOWNLOADING ONCE · KOKORO VOICE MODEL (82M, 8-BIT) · 45% OF 190 MB"),
            "chunksDone": chunks_done,
            "chunksTotal": chunks_total,
            "chapterLabel": third.title.upper(),
            "timeLeft": "00:30:32",
            "progressLabel": (
                f"{chunks_done:,} / {chunks_total:,} PIECES · "
                f"{_half_up(100 * chunks_done / chunks_total)}%"
            ),
            "speedLabel": f"{speedup}× REAL TIME",
            "nowSpeaking": str(data["ch3_sentence"]),
            "paused": False,
            "outputPath": str(Path.home() / "Books" / "Alice’s Adventures in Wonderland.m4b"),
            "audioLength": "2:47:00",
            "doneSummary": "OF AUDIO · 12 CHAPTERS · ABOUT 79 MB · MADE IN ABOUT 36 MIN",
            "warnings": [],
            "aiCleanup": False,
            "aiStep": "off",
            "aiNote": AI_NOTE_DOWNLOAD,
            "aiProgressLabel": "",
            "aiChaptersDone": 0,
            "aiChaptersTotal": 0,
            "aiLeftOut": [],
            "aiLeftOutLabel": "",
            "aiListShown": True,
            **NO_SCAN,
        }
        values["voiceLabel"] = self._label_for(values["voice"])
        values["selectionSummary"] = self._summary()
        values["artSource"] = self._art_url("dark")
        values["nameFixes"] = self._name_fixes(values["names"], values["fixes"])
        changed = [k for k, v in values.items() if self._values.get(k) != v]
        self._values = values
        self.calls.clear()
        for key in changed:
            _notify(key)(self)

    def _set(self, name: str, value: Any) -> None:
        if self._values.get(name) == value:
            return
        self._values[name] = value
        _notify(name)(self)

    def _get(self, name: str) -> Any:
        return self._values[name]

    def _record(self, name: str, *args: Any) -> None:
        self.calls.append((name, args))

    @staticmethod
    def _voice_groups() -> list[dict[str, Any]]:
        return [
            {
                "label": label,
                "voices": [{"id": f"{prefix}_{name}", "name": name.title()} for name in names],
            }
            for label, prefix, names in VOICE_CATALOG
        ]

    @staticmethod
    def _label_for(voice_id: str) -> str:
        for label, prefix, names in VOICE_CATALOG:
            for name in names:
                if f"{prefix}_{name}" == voice_id:
                    return f"{name.upper()} · {label}"
        return voice_id.upper()

    def _cover_url(self, theme: str) -> str:
        return f"image://dots/cover/{theme}?{self._cover_generation}"

    @staticmethod
    def _art_url(theme: str) -> str:
        return f"image://dots/cantoria/{theme}"

    def _summary(self) -> dict[str, str]:
        sections = self._chapters.sections
        chosen = [s for s in sections if s.selected]
        words = sum(s.words for s in chosen)
        speed = float(self._values.get("speed", 1.0))
        voice_speed = min(speed, 1.5)  # Kokoro's own speed saturates past this
        minutes = words / float(self._data["wpm"]) / speed
        make = _half_up(
            words / float(self._data["wpm"]) / voice_speed / float(self._data["speedup"])
        )
        hours, mins = divmod(_half_up(minutes), 60)
        return {
            "sections": f"{len(chosen)} OF {len(sections)} SECTIONS",
            "words": f"{words:,} WORDS",
            "audio": f"ABOUT {hours} H {mins:02d} MIN OF AUDIO" if chosen else "NO AUDIO",
            "make": f"ABOUT {make} MIN TO MAKE HERE" if chosen else "NOTHING TO MAKE",
        }

    @staticmethod
    def _name_fixes(names: list[dict[str, Any]], fixes: list[dict[str, str]]) -> dict[str, str]:
        found = {}
        for row in names:
            for fix in fixes:
                if fix["word"].lower() == row["word"].lower():
                    found[row["word"]] = fix["say"]
                    break
        return found

    def _set_fixes(self, fixes: list[dict[str, str]]) -> None:
        self._set("fixes", fixes)
        self._set("nameFixes", self._name_fixes(self._get("names"), fixes))

    def _stop_playing(self) -> None:
        self._set("previewPlaying", False)
        self._set("playingName", "")
        self._set("tryPlaying", False)

    def _on_selection_changed(self) -> None:
        self._set("selectionSummary", self._summary())
        fronts = [s for s in self._chapters.sections if s.front_matter]
        self._set("skipFrontMatter", bool(fronts) and not any(s.selected for s in fronts))

    # -- helpers for tests and screenshots (Python only) -----------------------------------------

    def set_stage(self, stage: str) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown stage {stage!r}")
        self._set("stage", stage)

    def set_error(self, message: str) -> None:
        self._set("errorMessage", message)

    def set_reduce_motion(self, on: bool) -> None:
        self._set("reduceMotion", on)

    def set_speed_label(self, label: str) -> None:
        self._set("speedLabel", label)

    def set_download_note(self, text: str) -> None:
        self._set("downloadNote", text)

    def set_premium_note(self, text: str) -> None:
        """The muted line under the premium voices (the real backend's wording)."""
        self._set("premiumNote", text)

    def set_gpu(self, available: bool, name: str = "") -> None:
        """Pretend a graphics driver is (not) installed, and which card it would use."""
        self._set("gpuAvailable", available)
        self._set("gpuName", name)

    def set_gpu_note(self, text: str) -> None:
        """Show a measured speed-up under "Use graphics card" (the real backend's wording)."""
        self._set("gpuNote", text)

    def set_loading(self, on: bool) -> None:
        self._set("loading", on)

    def set_preview_available(self, available: bool) -> None:
        self._set("previewAvailable", available)

    def set_warnings(self, warnings: list[str]) -> None:
        self._set("warnings", list(warnings))

    def set_book_has_pages(self, on: bool) -> None:
        self._set("bookHasPages", on)
        if not on:
            self._set("aiLayout", False)
            self._set("aiLayoutBusy", False)
        self._set("aiLayoutNote", LAYOUT_NOTES["off"] if on else "")

    def set_ai_layout(self, state: str) -> None:
        """Show the AI layout pass "off", "downloading", "reading" (page 37 of 192) or
        "done", as in the mockup."""
        busy = state in ("downloading", "reading")
        self._set("aiLayout", state != "off")
        self._set("aiLayoutBusy", busy)
        self._set("aiLayoutPages", LAYOUT_PAGES if state != "off" else 0)
        done = {"downloading": 0, "reading": 36, "done": LAYOUT_PAGES}.get(state, 0)
        self._set("aiLayoutPagesDone", done)
        self._set("aiLayoutNote", LAYOUT_NOTES[state])

    def set_ai_step(self, step: str) -> None:
        """Show "Tidy up with AI" as in the mockup's state: "off", "consent", "working" (chapter
        4 of 12, about 2 min left) or "done" (what it left out, one line put back)."""
        self._set("aiCleanup", step != "off")
        self._set("aiStep", step)
        story = len([s for s in self._chapters.sections if not s.front_matter])
        if step == "working":
            self._set("aiChaptersTotal", story)
            self._set("aiChaptersDone", 3)
            self._set("aiProgressLabel", f"AI PASS · CHAPTER 4 OF {story} · ABOUT 2 MIN LEFT")
        if step == "done":
            rows = [
                {
                    "text": text,
                    "count": f"{count}\u00d7",
                    "lines": count,
                    "where": where,
                    "back": text == "THE END",
                }
                for text, count, where in AI_DEMO_LEFT_OUT
            ]
            self._set("aiLeftOut", rows)
            self._set("aiLeftOutLabel", "LEFT OUT BY THE AI PASS · 37 LINES · 1 PUT BACK")

    def show_ai_step(self, step: str) -> None:
        """Show "Tidy up with AI" at ``step`` on an EPUB, as in the mockup (no "Skip page
        numbers")."""
        self.set_book_has_pages(False)
        self.set_ai_step(step)

    def set_names(self, names: list[list[Any]]) -> None:
        """Pretend the name finder found these ``[word, count]`` pairs (none: no Names step)."""
        self._set("names", name_rows(names))
        self._set("nameFixes", self._name_fixes(self._get("names"), self._get("fixes")))

    def set_fixes(self, fixes: list[dict[str, str]]) -> None:
        self._set_fixes([dict(fix) for fix in fixes])

    def set_scan(self, state: str) -> None:
        """Show a scan on the drop screen as design 2A does (scan-A.html, with Alice as a
        192-page scan): ``"question"`` (s1), ``"reading"`` (s2: page 37, page 12 unread),
        ``"downloading"`` (s2 before page 1) or ``""`` (no scan)."""
        values: dict[str, Any] = dict(NO_SCAN)
        if state == "question":
            values |= {
                "scanState": "question",
                "scanTitle": "THIS PDF IS A SCAN",
                "scanFacts": f"{SCAN_FILE} · 192 PAGES · ABOUT 40 MIN HERE",
                "scanModelLine": f"MINICPM-OCR · {SCAN_DOWNLOAD} DOWNLOAD ONCE · APACHE 2.0",
            }
        elif state in ("reading", "downloading"):
            values |= {
                "scanState": "reading",
                "scanTitle": "READING PAGE 37 OF 192",
                "scanStatus": "ABOUT 32 MIN LEFT · 1 PAGE COULDN\u2019T BE READ",
                "scanPages": 192,
                "scanDone": 36,
                "scanCurrent": 36,
                "scanUnread": [11],
                "scanFile": SCAN_FILE,
            }
            if state == "downloading":
                values |= {
                    "scanTitle": f"DOWNLOADING THE OCR MODEL ONCE · 45% OF {SCAN_DOWNLOAD}",
                    "scanStatus": "ABOUT 40 MIN LEFT",
                    "scanDone": 0,
                    "scanCurrent": -1,
                    "scanUnread": [],
                }
        elif state:
            raise ValueError(f"unknown scan state {state!r}")
        for name, value in values.items():
            self._set(name, value)
        if state:
            self._set("screen", "drop")

    def show(self, screen: str, theme: str | None = None) -> None:
        """Jump straight to any screen (and theme), opening Alice first if needed.

        Unlike ``goTo`` this ignores which moves the app allows, for tests and screenshots.
        """
        if screen not in SCREENS:
            raise ValueError(f"unknown screen {screen!r}")
        if theme is not None:
            self.setThemeSetting(theme)
        if screen != "drop" and not self._get("bookLoaded"):
            self._load_book()
        if screen != self._get("screen"):
            self._stop_playing()
        self._set("screen", screen)

    def _load_book(self) -> None:
        self._cover_generation += 1
        self._set("coverSource", self._cover_url(self._get("theme")))
        self._set("loading", False)
        self._set("bookLoaded", True)

    # -- App ------------------------------------------------------------------------------------

    @Slot(str)
    def setThemeSetting(self, name: str) -> None:
        self._record("setThemeSetting", name)
        if name not in ("system", "dark", "light"):
            return
        self._set("themeSetting", name)
        theme = "dark" if name == "system" else name
        self._set("theme", theme)
        if self._get("coverSource"):
            self._set("coverSource", self._cover_url(theme))
        self._set("artSource", self._art_url(theme))

    @Slot(str)
    def goTo(self, screen: str) -> None:
        """Back buttons and Next: "drop" (closing the book) from anywhere but converting,
        "voice" with a section."""
        self._record("goTo", screen)
        current = self._get("screen")
        if screen not in SCREENS or current == "converting":
            return
        if screen == "voice" and not any(s.selected for s in self._chapters.sections):
            self._set("errorMessage", "Tick at least one section to make an audiobook.")
            return
        if screen == "names" and (current != "voice" or not self._get("names")):
            return
        if screen != current:
            self._stop_playing()
        if screen == "drop" and current != "drop":  # Back to the drop screen closes the book
            self._set("bookLoaded", False)
            self._set("coverSource", "")
        self._set("screen", screen)

    @Slot(result=str)
    def chooseBookFolder(self) -> str:
        self._record("chooseBookFolder")
        return QUrl.fromLocalFile(str(Path.home())).toString()

    @Slot()
    def dismissError(self) -> None:
        self._record("dismissError")
        self._set("errorMessage", "")

    # -- Book -----------------------------------------------------------------------------------

    @Slot("QVariant")
    def openBook(self, url: QUrl | str) -> None:
        """A QUrl (file dialog, drop) or a string; any local file "opens" as Alice."""
        self._record("openBook", url)
        qurl = url if isinstance(url, QUrl) else QUrl(str(url))
        path = qurl.toLocalFile() if qurl.isLocalFile() else str(url)
        if not path:
            self._set("errorMessage", "That doesn't look like a file Tomecast can read.")
            return
        self._load_book()
        self._set("screen", "chapters")

    @Slot(int, bool)
    def setChapterSelected(self, row: int, selected: bool) -> None:
        self._record("setChapterSelected", row, selected)
        self._chapters.set_selected(row, selected)

    @Slot(bool)
    def setSkipFrontMatter(self, on: bool) -> None:
        self._record("setSkipFrontMatter", on)
        for row, section in enumerate(self._chapters.sections):
            if section.front_matter:
                self._chapters.set_selected(row, not on)
        self._set("skipFrontMatter", on)

    @Slot(bool)
    def setSkipPageNumbers(self, on: bool) -> None:
        self._record("setSkipPageNumbers", on)
        self._set("skipPageNumbers", on)

    @Slot(bool)
    def setFootnotesAtEnd(self, on: bool) -> None:
        self._record("setFootnotesAtEnd", on)
        self._set("footnotesAtEnd", on)

    @Slot(bool)
    def setAiLayout(self, on: bool) -> None:
        """On: the pass starts reading (shown at page 37 of 192, as in the mockup); off stops
        it, or goes back to the rules' reading."""
        self._record("setAiLayout", on)
        if self._get("bookHasPages"):
            self.set_ai_layout("reading" if on else "off")

    @Slot()
    def stopAiLayout(self) -> None:
        self._record("stopAiLayout")
        if self._get("aiLayoutBusy"):
            self.set_ai_layout("off")

    # -- The AI pass ----------------------------------------------------------------------------

    @Slot(bool)
    def setAiCleanup(self, on: bool) -> None:
        self._record("setAiCleanup", on)
        self.set_ai_step("consent" if on else "off")

    @Slot()
    def acceptAiDownload(self) -> None:
        self._record("acceptAiDownload")
        self.set_ai_step("working")

    @Slot()
    def openAiLicence(self) -> None:
        self._record("openAiLicence")

    @Slot()
    def stopAiCleanup(self) -> None:
        self._record("stopAiCleanup")
        self.set_ai_step("off")

    @Slot(int)
    def restoreAiLine(self, row: int) -> None:
        self._record("restoreAiLine", row)
        rows = [dict(r) for r in self._get("aiLeftOut")]
        rows[row]["back"] = True
        self._set("aiLeftOut", rows)

    @Slot(int)
    def leaveOutAiLine(self, row: int) -> None:
        self._record("leaveOutAiLine", row)
        rows = [dict(r) for r in self._get("aiLeftOut")]
        rows[row]["back"] = False
        self._set("aiLeftOut", rows)

    @Slot(bool)
    def setAiListShown(self, on: bool) -> None:
        self._record("setAiListShown", on)
        self._set("aiListShown", on)

    # -- Voice ----------------------------------------------------------------------------------

    @Slot(str)
    def setVoice(self, voice_id: str) -> None:
        self._record("setVoice", voice_id)
        self._set("voice", voice_id)
        self._set("voiceLabel", self._label_for(voice_id))

    @Slot(float)
    def setSpeed(self, value: float) -> None:
        self._record("setSpeed", value)
        steps = round((min(MAX_SPEED, max(MIN_SPEED, value)) - MIN_SPEED) / SPEED_STEP)
        self._set("speed", round(MIN_SPEED + steps * SPEED_STEP, 2))
        self._set("selectionSummary", self._summary())

    @Slot(str)
    def setOutputFormat(self, name: str) -> None:
        self._record("setOutputFormat", name)
        if name in ("m4b", "mp3"):
            self._set("outputFormat", name)

    @Slot(bool)
    def setUseGpu(self, on: bool) -> None:
        self._record("setUseGpu", on)
        self._set("useGpu", on)
        self._set("gpuNote", GPU_NOTE_ON if on else GPU_NOTE_OFF)

    @Slot()
    def togglePreview(self) -> None:
        self._record("togglePreview")
        playing = self._get("previewPlaying")
        self._stop_playing()
        if not playing and self._get("previewAvailable"):
            self._set("previewPlaying", True)

    # -- Names ----------------------------------------------------------------------------------

    @Slot(str, str)
    def setNameFix(self, word: str, say: str) -> None:
        self._record("setNameFix", word, say)
        say = say.strip()
        fixes = [dict(f) for f in self._get("fixes")]
        current = next((f for f in fixes if f["word"].lower() == word.lower()), None)
        if not say:
            fixes = [f for f in fixes if f is not current]
        elif current is not None:
            current["say"] = say
        else:
            fixes.append({"word": word, "say": say, "scope": "book"})
        self._set_fixes(fixes)

    @Slot(str, str)
    def removeFix(self, scope: str, word: str) -> None:
        self._record("removeFix", scope, word)
        fixes = [f for f in self._get("fixes") if (f["scope"], f["word"]) != (scope, word)]
        self._set_fixes([dict(f) for f in fixes])

    @Slot(str, str)
    def toggleFixScope(self, scope: str, word: str) -> None:
        self._record("toggleFixScope", scope, word)
        fixes = [dict(f) for f in self._get("fixes")]
        for fix in fixes:
            if (fix["scope"], fix["word"]) == (scope, word):
                fix["scope"] = "all" if scope == "book" else "book"
        self._set_fixes(fixes)

    @Slot(str)
    def playName(self, word: str) -> None:
        self._record("playName", word)
        playing = self._get("playingName") == word
        self._stop_playing()
        if not playing and self._get("previewAvailable"):
            self._set("playingName", word)

    @Slot(str)
    def playText(self, text: str) -> None:
        self._record("playText", text)
        same = self._get("tryPlaying") and text.strip() == self._try_text
        self._stop_playing()
        if not same and text.strip() and self._get("previewAvailable"):
            self._try_text = text.strip()
            self._set("tryPlaying", True)

    @Slot()
    def startConversion(self) -> None:
        self._record("startConversion")
        self._stop_playing()
        self._set("paused", False)
        self._set("stage", "voicing")
        self._set("screen", "converting")

    # -- Converting -----------------------------------------------------------------------------

    @Slot()
    def pauseConversion(self) -> None:
        self._record("pauseConversion")
        self._set("paused", True)

    @Slot()
    def resumeConversion(self) -> None:
        self._record("resumeConversion")
        self._set("paused", False)

    @Slot()
    def cancelConversion(self) -> None:
        self._record("cancelConversion")
        self._set("paused", False)
        self._set("screen", "voice")
        self._set("errorMessage", "Stopped. Start again to continue where you left off.")

    # -- Done -----------------------------------------------------------------------------------

    @Slot()
    def openOutputFolder(self) -> None:
        self._record("openOutputFolder")

    # -- A scan ---------------------------------------------------------------------------------

    @Slot()
    def readScannedPages(self) -> None:
        self._record("readScannedPages")
        self.set_scan("reading")

    @Slot()
    def cancelScan(self) -> None:
        self._record("cancelScan")
        self.set_scan("question")

    @Slot()
    def dismissScan(self) -> None:
        self._record("dismissScan")
        self.set_scan("")

    @Slot()
    def convertAnother(self) -> None:
        self._record("convertAnother")
        self._set("bookLoaded", False)
        self._set("coverSource", "")
        self._set("screen", "drop")

    # -- properties -----------------------------------------------------------------------------

    def _chapters_model(self) -> QObject:
        return self._chapters

    @property
    def chapter_model(self) -> DemoChapterModel:
        return self._chapters

    screen = Property(str, lambda self: self._get("screen"), notify=screenChanged)
    themeSetting = Property(str, lambda self: self._get("themeSetting"), notify=themeSettingChanged)
    theme = Property(str, lambda self: self._get("theme"), notify=themeChanged)
    reduceMotion = Property(
        bool, lambda self: self._get("reduceMotion"), notify=reduceMotionChanged
    )
    hardwareLabel = Property(
        str, lambda self: self._get("hardwareLabel"), notify=hardwareLabelChanged
    )
    gpuAvailable = Property(
        bool, lambda self: self._get("gpuAvailable"), notify=gpuAvailableChanged
    )
    useGpu = Property(bool, lambda self: self._get("useGpu"), notify=useGpuChanged)
    gpuName = Property(str, lambda self: self._get("gpuName"), notify=gpuNameChanged)
    gpuNote = Property(str, lambda self: self._get("gpuNote"), notify=gpuNoteChanged)
    errorMessage = Property(str, lambda self: self._get("errorMessage"), notify=errorMessageChanged)
    engineLabel = Property(str, lambda self: ENGINE_LABEL, constant=True)
    bookLoaded = Property(bool, lambda self: self._get("bookLoaded"), notify=bookLoadedChanged)
    loading = Property(bool, lambda self: self._get("loading"), notify=loadingChanged)
    bookTitle = Property(str, lambda self: self._get("bookTitle"), notify=bookTitleChanged)
    bookAuthors = Property(str, lambda self: self._get("bookAuthors"), notify=bookAuthorsChanged)
    coverSource = Property(str, lambda self: self._get("coverSource"), notify=coverSourceChanged)
    artSource = Property(str, lambda self: self._get("artSource"), notify=artSourceChanged)
    formatsLabel = Property(str, lambda self: self._get("formatsLabel"), notify=formatsLabelChanged)
    chapters = Property(QObject, _chapters_model, notify=chaptersChanged)
    skipFrontMatter = Property(
        bool, lambda self: self._get("skipFrontMatter"), notify=skipFrontMatterChanged
    )
    bookHasPages = Property(
        bool, lambda self: self._get("bookHasPages"), notify=bookHasPagesChanged
    )
    skipPageNumbers = Property(
        bool, lambda self: self._get("skipPageNumbers"), notify=skipPageNumbersChanged
    )
    footnotesAtEnd = Property(
        bool, lambda self: self._get("footnotesAtEnd"), notify=footnotesAtEndChanged
    )
    aiLayout = Property(bool, lambda self: self._get("aiLayout"), notify=aiLayoutChanged)
    aiLayoutNote = Property(str, lambda self: self._get("aiLayoutNote"), notify=aiLayoutNoteChanged)
    aiLayoutBusy = Property(
        bool, lambda self: self._get("aiLayoutBusy"), notify=aiLayoutBusyChanged
    )
    aiLayoutPages = Property(
        int, lambda self: self._get("aiLayoutPages"), notify=aiLayoutPagesChanged
    )
    aiLayoutPagesDone = Property(
        int, lambda self: self._get("aiLayoutPagesDone"), notify=aiLayoutPagesDoneChanged
    )
    selectionSummary = Property(
        dict, lambda self: self._get("selectionSummary"), notify=selectionSummaryChanged
    )
    voiceGroups = Property(list, lambda self: self._get("voiceGroups"), notify=voiceGroupsChanged)
    voice = Property(str, lambda self: self._get("voice"), notify=voiceChanged)
    voiceLabel = Property(str, lambda self: self._get("voiceLabel"), notify=voiceLabelChanged)
    speed = Property(float, lambda self: self._get("speed"), notify=speedChanged)
    outputFormat = Property(str, lambda self: self._get("outputFormat"), notify=outputFormatChanged)
    minSpeed = Property(float, lambda self: MIN_SPEED, constant=True)
    maxSpeed = Property(float, lambda self: MAX_SPEED, constant=True)
    speedStep = Property(float, lambda self: SPEED_STEP, constant=True)
    previewText = Property(str, lambda self: self._get("previewText"), notify=previewTextChanged)
    previewPlaying = Property(
        bool, lambda self: self._get("previewPlaying"), notify=previewPlayingChanged
    )
    previewAvailable = Property(
        bool, lambda self: self._get("previewAvailable"), notify=previewAvailableChanged
    )
    names = Property(list, lambda self: self._get("names"), notify=namesChanged)
    nameFixes = Property(dict, lambda self: self._get("nameFixes"), notify=nameFixesChanged)
    fixes = Property(list, lambda self: self._get("fixes"), notify=fixesChanged)
    bookListName = Property(str, lambda self: self._get("bookListName"), notify=bookListNameChanged)
    playingName = Property(str, lambda self: self._get("playingName"), notify=playingNameChanged)
    tryPlaying = Property(bool, lambda self: self._get("tryPlaying"), notify=tryPlayingChanged)
    downloadNote = Property(str, lambda self: self._get("downloadNote"), notify=downloadNoteChanged)
    premiumNote = Property(str, lambda self: self._get("premiumNote"), notify=premiumNoteChanged)
    stage = Property(str, lambda self: self._get("stage"), notify=stageChanged)
    downloadLabel = Property(
        str, lambda self: self._get("downloadLabel"), notify=downloadLabelChanged
    )
    chunksDone = Property(int, lambda self: self._get("chunksDone"), notify=chunksDoneChanged)
    chunksTotal = Property(int, lambda self: self._get("chunksTotal"), notify=chunksTotalChanged)
    chapterLabel = Property(str, lambda self: self._get("chapterLabel"), notify=chapterLabelChanged)
    timeLeft = Property(str, lambda self: self._get("timeLeft"), notify=timeLeftChanged)
    progressLabel = Property(
        str, lambda self: self._get("progressLabel"), notify=progressLabelChanged
    )
    speedLabel = Property(str, lambda self: self._get("speedLabel"), notify=speedLabelChanged)
    nowSpeaking = Property(str, lambda self: self._get("nowSpeaking"), notify=nowSpeakingChanged)
    paused = Property(bool, lambda self: self._get("paused"), notify=pausedChanged)
    outputPath = Property(str, lambda self: self._get("outputPath"), notify=outputPathChanged)
    audioLength = Property(str, lambda self: self._get("audioLength"), notify=audioLengthChanged)
    doneSummary = Property(str, lambda self: self._get("doneSummary"), notify=doneSummaryChanged)
    warnings = Property(list, lambda self: self._get("warnings"), notify=warningsChanged)
    aiCleanup = Property(bool, lambda self: self._get("aiCleanup"), notify=aiCleanupChanged)
    aiStep = Property(str, lambda self: self._get("aiStep"), notify=aiStepChanged)
    aiNote = Property(str, lambda self: self._get("aiNote"), notify=aiNoteChanged)
    aiProgressLabel = Property(
        str, lambda self: self._get("aiProgressLabel"), notify=aiProgressLabelChanged
    )
    aiChaptersDone = Property(
        int, lambda self: self._get("aiChaptersDone"), notify=aiChaptersDoneChanged
    )
    aiChaptersTotal = Property(
        int, lambda self: self._get("aiChaptersTotal"), notify=aiChaptersTotalChanged
    )
    aiLeftOut = Property(list, lambda self: self._get("aiLeftOut"), notify=aiLeftOutChanged)
    aiLeftOutLabel = Property(
        str, lambda self: self._get("aiLeftOutLabel"), notify=aiLeftOutLabelChanged
    )
    aiListShown = Property(bool, lambda self: self._get("aiListShown"), notify=aiListShownChanged)
    aiExplanation = Property(str, lambda self: AI_EXPLANATION, constant=True)
    aiModelLine = Property(str, lambda self: AI_MODEL_LINE, constant=True)
    aiLicenceLine = Property(str, lambda self: AI_LICENCE_LINE, constant=True)
    scanState = Property(str, lambda self: self._get("scanState"), notify=scanStateChanged)
    scanTitle = Property(str, lambda self: self._get("scanTitle"), notify=scanTitleChanged)
    scanFacts = Property(str, lambda self: self._get("scanFacts"), notify=scanFactsChanged)
    scanModelLine = Property(
        str, lambda self: self._get("scanModelLine"), notify=scanModelLineChanged
    )
    scanStatus = Property(str, lambda self: self._get("scanStatus"), notify=scanStatusChanged)
    scanPages = Property(int, lambda self: self._get("scanPages"), notify=scanPagesChanged)
    scanDone = Property(int, lambda self: self._get("scanDone"), notify=scanDoneChanged)
    scanCurrent = Property(int, lambda self: self._get("scanCurrent"), notify=scanCurrentChanged)
    scanUnread = Property(list, lambda self: self._get("scanUnread"), notify=scanUnreadChanged)
    scanFile = Property(str, lambda self: self._get("scanFile"), notify=scanFileChanged)


# -- registration -------------------------------------------------------------------------------

_backend: DemoBackend | None = None


def register(engine: QQmlEngine | None = None) -> DemoBackend:
    """Register the demo as the ``Backend`` singleton under ``TomecastNative`` 1.0.

    Qt can't unregister a singleton instance, so there is one demo backend per process:
    later calls reset it and return the same object.

    The first call must come before any QML engine exists: with PySide6 6.12, registering a
    singleton instance after an engine was created breaks that engine's type checks ("Cannot
    assign object of type QQuickItem to list property data"). So pass ``None`` the first time;
    later calls may pass the engine they're preparing, which is then fine.
    """
    global _backend
    if _backend is None:
        if engine is not None:
            raise RuntimeError(
                "Register the demo Backend before creating the QML engine "
                "(PySide6 breaks an engine that existed before the registration)."
            )
        _backend = DemoBackend()
        QQmlEngine.setObjectOwnership(_backend, QQmlEngine.ObjectOwnership.CppOwnership)
        # PySide6's stub says the name is bytes; at runtime only str is accepted.
        qmlRegisterSingletonInstance(DemoBackend, QML_URI, 1, 0, "Backend", _backend)  # type: ignore[arg-type]
    else:
        _backend.reset()
    return _backend


# -- DotGrid and the dots image provider ---------------------------------------------------------

_STAND_IN_DOTGRID = """\
// Throwaway stand-in for tomecast.gui.dotgrid.DotGrid (screenshots before it existed).
import QtQuick

Canvas {
    property int total: 0
    property int done: 0
    property int columns: 70
    property real dotSize: 5
    property real gap: 3
    property color doneColor: "white"
    property color currentColor: "blue"
    property color waitColor: "grey"
    property bool complete: false
    readonly property string description: done + " of " + total + " pieces voiced"
    readonly property int rows: total > 0 ? Math.ceil(total / columns) : 0

    implicitWidth: Math.max(0, Math.min(columns, total) * (dotSize + gap) - gap)
    implicitHeight: Math.max(0, rows * (dotSize + gap) - gap)
    onTotalChanged: requestPaint()
    onDoneChanged: requestPaint()
    onColumnsChanged: requestPaint()
    onCompleteChanged: requestPaint()
    onDoneColorChanged: requestPaint()
    onWaitColorChanged: requestPaint()
    onPaint: {
        const ctx = getContext("2d")
        ctx.reset()
        const pitch = dotSize + gap
        for (let i = 0; i < total; ++i) {
            const lit = complete || i < done
            ctx.fillStyle = lit ? doneColor : (i === done ? currentColor : waitColor)
            ctx.beginPath()
            ctx.ellipse((i % columns) * pitch, Math.floor(i / columns) * pitch, dotSize, dotSize)
            ctx.fill()
        }
    }
}
"""

_stand_in_dir: tempfile.TemporaryDirectory[str] | None = None
_dotgrid_kind: str | None = None


def register_dot_grid() -> str:
    """Register ``DotGrid``: the real one if ``tomecast.gui.dotgrid`` exists, else a stand-in.

    Returns ``"real"`` or ``"stand-in"``.
    """
    global _stand_in_dir, _dotgrid_kind
    if _dotgrid_kind is not None:
        return _dotgrid_kind
    try:
        from tomecast.gui import dotgrid
    except ImportError:
        _stand_in_dir = tempfile.TemporaryDirectory(prefix="tomecast-dotgrid-")
        qml_file = Path(_stand_in_dir.name) / "DotGrid.qml"
        qml_file.write_text(_STAND_IN_DOTGRID, encoding="utf-8")
        url = QUrl.fromLocalFile(str(qml_file))
        # PySide6's stub says the names are bytes; at runtime only str is accepted.
        qmlRegisterType(url, QML_URI, 1, 0, "DotGrid")  # type: ignore[call-overload]
        _dotgrid_kind = "stand-in"
    else:
        dotgrid.register_types()
        _dotgrid_kind = "real"
    return _dotgrid_kind


class GreyImageProvider(QQuickImageProvider):
    """Plain grey placeholders for ``image://dots/...`` when the real provider is missing."""

    def __init__(self) -> None:
        super().__init__(QQuickImageProvider.ImageType.Image)

    def requestImage(self, id: str, size: QSize, requestedSize: QSize) -> QImage:
        width = requestedSize.width() if requestedSize.width() > 0 else 240
        ratio = 1.49 if id.startswith("cantoria") else 1.38
        image = QImage(width, round(width * ratio), QImage.Format.Format_RGB32)
        image.fill(QColor("#7E7E7E"))
        size.setWidth(image.width())
        size.setHeight(image.height())
        return image


def make_image_provider(cover: bytes | None = None) -> tuple[QQuickImageProvider, str]:
    """The ``dots`` provider: the real ``DotImageProvider`` if it exists, else grey images.

    ``cover`` (image file bytes) is given to the real provider as the book cover.
    Returns the provider and ``"real"`` or ``"grey"``.
    """
    try:
        from tomecast.gui.images import DotImageProvider
    except ImportError:
        return GreyImageProvider(), "grey"
    provider = DotImageProvider()
    provider.set_cover(cover)
    return provider, "real"
