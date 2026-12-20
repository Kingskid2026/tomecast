"""Judgment calls by a small local model: which lines to drop and where chapters start.

The model never writes book text, and it's only asked about lines it could change. A line can
only be dropped if something on it marks it as junk a narrator skips (its "sign", see
:func:`junk_signs`), and only short headings can start a chapter, so those are the only lines
it labels; every other line is kept without asking. Each request shows a run of numbered
lines, with a few lines of context around the ones asked about, and the model answers with
**one label per line asked about, keyed by its number**, as JSON that llama.cpp forces into a
fixed schema::

    {"1": "drop", "3": "chapter_start", "4": "keep"}

The grammar allows exactly those keys, in order, each with one of ``keep``, ``drop`` and
``chapter_start``, so the model decides on every line it's asked about, and the key in
front of each label keeps it on the right line. (Earlier versions asked for the numbers of
the lines to drop, then for a plain list of labels for every line; LFM3-1.7B named every
line in the first, and lost its place in the second.) The app then makes the edits itself
(:func:`apply_verdicts`) and checks the result (:func:`check_edit`): every kept line must be
byte-for-byte the line it was, in the same order, and the only lines missing must be the
ones dropped. So a model mistake can at worst drop a whole line, and the guards below limit
which lines it may drop:

- **Only a line with a sign of junk can be dropped.** The model can't tell a short line of
  real text (a line of verse, a dedication, "Dear Sir", "Epilogue") from junk, so its "drop"
  only counts on a line that is plainly junk on its own: a page number ("12", "xiv"), the
  heading of a contents list or a list of illustrations, an entry in one ("I. Down the
  Rabbit-Hole 1", in a list under such a heading), a running header with the page's own
  number at the top or bottom of the page, in a book laid out in pages ("THE POOL OF TEARS
  13"), an editor's note in brackets ("[Illustration:" and the lines inside it), or an ebook
  producer's note in the words producers use ("Transcriber's note", "End of Project
  Gutenberg's", "Produced by"). The model decides which of those really are junk; on every
  other line, a "drop" is refused. A scene break ("* * *") has no sign: it speaks no word,
  but the audiobook pauses there. A line of real text can look like junk
  ("Monday, March 12", "Harvard 12", "THE GUTENBERG BIBLE"), so each sign asks for more
  than the line itself: a heading over the list, the page it's on, the producer's words.
- **Only short lines can be dropped.** A drop on a line longer than
  :attr:`JudgeOptions.max_drop_words` words is refused (the line is kept) and reported.
- **Sentences are never dropped**, however short: a line with lowercase letters that ends like
  a sentence or a piece of one (".", "!", "?", "…", ",", ":", ";", a dash, maybe inside
  quotes), or opens with a quotation mark, such as "“Yes.”" or "“But your client—”", is
  kept (:func:`looks_like_sentence`), even if it has a sign of junk.
- **Chapter headings are never dropped**: a line the cleanup rules read as a chapter heading
  ("CHAPTER II.", "I. A SCANDAL IN BOHEMIA"), a capital roman numeral alone, or a play's act
  or scene is kept, since its words are spoken (:func:`looks_like_heading`). So is the name
  on the line after a bare "CHAPTER I.", and a signature ("F. W. P.", "—Thomas Wentworth
  Higginson").
- **Only short headings can start a chapter.** A chapter start is refused on a blank line, a
  long line, a signature ("—Thomas Wentworth Higginson": the text under it isn't a new
  chapter, and a short section there could be left out by cleanup as front matter), a line
  that reads as a sentence, a contents entry (a title followed by a page number, such as
  "Heading to Chapter IV. 18"), a note in brackets ("[Illustration:"), a line of fewer than
  4 letters ("OF") and a line that isn't in capitals or title case (a line of verse),
  unless the rules read it as a heading ("II"). Nor can one start anywhere in a contents
  list, a list of illustrations or an index, however much its entries look like headings
  ("CHAPTER II. Strong Temptations"), or on a page number or running header that cleanup
  removes (:func:`start_bars`).
- **Lines cleanup removes as page furniture aren't asked about**, and stay page furniture
  (:attr:`Block.furniture`) in the judged book, so the AI pass can't make cleanup read out
  a running header it would have left out.
- **The judged book never reads out what the rules alone leave out, and a chapter start
  never makes it leave out text.** It's cleaned with every rule on and compared with the
  book cleaned by the rules alone (and, for the starts, with the same drops and no starts),
  and the edits that make it worse are taken back (:func:`judge_book`).
- **Anything unexpected keeps the text.** A reply that isn't valid JSON or has the wrong
  keys is asked again, then those lines are kept as they were. A request that takes too long
  is given up and its lines kept (:func:`request_timeout`); if that keeps happening, or the
  model stops, the AI pass stops (:class:`JudgeStopped`) and the book is converted without
  it.

Long lines are shortened in the prompt (:attr:`JudgeOptions.preview_chars`), which keeps the
prompt small, but the edits are always made on the full, original lines.

A book with a layout (a PDF: :attr:`Book.raw`) is judged block by block, and the edits are
made to its layout, because :func:`tomecast.cleanup.clean` rebuilds such a book's chapters
from the layout. So the judge runs after reading and before cleanup for every format.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from tomecast.book import MARKER_END, MARKER_START, Block, Book, Chapter, RawChapter
from tomecast.cleanup import (
    NUMBER_PATTERN,
    CleanupOptions,
    CleanupResult,
    Matter,
    clean,
    find_furniture,
    is_chapter_heading,
    is_numbered_chapter,
    is_page_number,
    join_lines,
)


class Verdict(StrEnum):
    """What to do with one line. The values are the labels the model answers with."""

    KEEP = "keep"
    DROP = "drop"
    CHAPTER_START = "chapter_start"  # the line is a chapter heading: a new chapter starts here


class JudgeOutputError(ValueError):
    """The model's reply wasn't the JSON the schema asks for."""


class EditCheckError(AssertionError):
    """An edit would change or lose text it must keep. This is a bug, never a model mistake."""


class ModelError(RuntimeError):
    """The model couldn't answer: its engine stopped, or answered with an error."""


class ModelTimeout(ModelError):
    """The model took longer than the request's time limit."""


class JudgeStopped(RuntimeError):
    """The AI pass stopped before the end (the model kept timing out, or stopped working).

    The message says why, in words for the user. ``verdicts`` holds what the model said
    about the lines it judged before that, by 0-based index; every other line is kept.
    """

    def __init__(self, message: str, verdicts: Mapping[int, Verdict] | None = None) -> None:
        super().__init__(message)
        self.verdicts: dict[int, Verdict] = dict(verdicts or {})


@dataclass(frozen=True, slots=True)
class Reply:
    """What a model returned for one request, with llama.cpp's timings when it reports them."""

    text: str
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prompt_ms: float = 0.0
    generated_ms: float = 0.0


Message = Mapping[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}


class JsonModel(Protocol):
    """A model that answers a chat with JSON matching a schema (llama.cpp enforces it)."""

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, object],
        max_tokens: int,
        timeout: float,
    ) -> Reply:
        """Answer the chat. Raises :class:`ModelTimeout` after ``timeout`` seconds, and
        :class:`ModelError` if the model can't answer at all."""
        ...


@dataclass(frozen=True, slots=True)
class JudgeOptions:
    """Limits on what the model may do, and how lines are shown to it."""

    max_drop_words: int = 12  # a drop on a longer line is refused
    keep_sentences: bool = True  # a drop on a line that looks like a sentence is refused
    max_heading_words: int = 12  # a chapter start on a longer line is refused
    preview_chars: int = 160  # longer lines are shortened in the prompt (never in the book)
    window_lines: int = 40  # the lines asked about in one request span at most this many lines
    context_lines: int = 3  # lines shown before and after them, for context
    retries: int = 1  # a bad reply is asked again this many times, then the window is kept
    example: bool = True  # show the model a worked example first (few-shot)
    # Time limits. Before any reply, a request may take as long as these speeds allow (a slow
    # CPU); after that, ``timeout_factor`` times what the measured speeds predict.
    slowest_prompt_speed: float = 10.0  # prompt tokens per second
    slowest_generate_speed: float = 2.0  # generated tokens per second
    timeout_factor: float = 4.0
    min_timeout: float = 60.0  # seconds
    max_timeouts: int = 2  # this many timed-out requests in a row stop the AI pass


@dataclass(frozen=True, slots=True)
class Refusal:
    """A verdict the guards refused, so the line was kept as it was."""

    line: int  # 0-based index into the lines judged
    verdict: Verdict
    reason: str


@dataclass(frozen=True, slots=True)
class Section:
    """A run of kept lines. ``heading`` is the line that started it, if a chapter start did."""

    heading: str | None
    lines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Edit:
    """The edits for one sequence of lines, as made by the app (never by the model)."""

    original: tuple[str, ...]
    sections: tuple[Section, ...]
    dropped: tuple[int, ...]  # 0-based, ascending
    starts: tuple[int, ...]  # 0-based, ascending: the lines that became headings
    refused: tuple[Refusal, ...] = ()
    signs: tuple[str | None, ...] = ()  # each line's sign of junk (:func:`junk_signs`)


@dataclass(slots=True)
class Stats:
    """Totals over every request, for the speed tests and the time limits."""

    requests: int = 0
    failed_requests: int = 0  # requests whose lines were kept: bad replies or a timeout
    timeouts: int = 0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prompt_ms: float = 0.0
    generated_ms: float = 0.0
    errors: list[str] = field(default_factory=list)
    lines_asked: int = 0  # lines the model was asked to label (once each, retries aside)
    timeouts_in_a_row: int = 0  # across requests and chapters: too many stop the AI pass

    def add(self, reply: Reply) -> None:
        self.requests += 1
        self.prompt_tokens += reply.prompt_tokens
        self.generated_tokens += reply.generated_tokens
        self.prompt_ms += reply.prompt_ms
        self.generated_ms += reply.generated_ms

    @property
    def prompt_speed(self) -> float | None:
        """Measured prompt tokens per second, once a reply has reported its timings."""
        return self.prompt_tokens / (self.prompt_ms / 1000) if self.prompt_ms > 0 else None

    @property
    def generate_speed(self) -> float | None:
        """Measured generated tokens per second, once a reply has reported its timings."""
        if self.generated_ms <= 0:
            return None
        return self.generated_tokens / (self.generated_ms / 1000)


SYSTEM_PROMPT = """\
You prepare books for audiobook narration. You get numbered lines from a book, and label \
the lines you are asked about with one word each.

keep: the book's own text, read aloud: the story, dialogue (even one word), letters and \
their signatures, poems and their titles, quotations, stage directions, a preface or \
introduction, and headings inside a chapter.

drop: lines a narrator skips: page numbers; running headers and footers (the book's or \
chapter's title repeated at the top or bottom of a page, maybe with a page number); entries \
in a table of contents or a list of illustrations (a title followed by a page number, even \
in quotation marks); notes like "[Illustration]" or "[Illustration:" and every line inside \
them up to the closing "]"; transcriber's or scanner's notes; a footnote number alone on a \
line.

chapter_start: a heading in the text that begins a new chapter, like "CHAPTER III.", \
"Chapter 3", "III. THE STORM" or "BOOK TWO". A chapter title listed in a table of contents \
is drop.

Long lines are shortened and end in "…": they are always the book's own text. When unsure, \
keep."""

# The worked example shown before every request: the opening of Alice's Adventures in
# Wonderland (Lewis Carroll, 1865, public domain), with the junk an ebook or a scan leaves.
EXAMPLE: tuple[tuple[str, Verdict], ...] = (
    ("CONTENTS", Verdict.DROP),
    ("I. Down the Rabbit-Hole 1", Verdict.DROP),
    ("II. The Pool of Tears 11", Verdict.DROP),
    ("“Who are you?” 47", Verdict.DROP),
    ("CHAPTER I.", Verdict.CHAPTER_START),
    ("Down the Rabbit-Hole", Verdict.KEEP),
    ("[Illustration]", Verdict.DROP),
    (
        "Alice was beginning to get very tired of sitting by her sister on the bank, and of "
        "having nothing to do: once or twice she had peeped into the book her sister was "
        "reading, but it had no pictures or conversations in it, “and what is the use of a "
        "book,” thought Alice “without pictures or conversations?”",
        Verdict.KEEP,
    ),
    (
        "So she was considering in her own mind (as well as she could, for the hot day made "
        "her feel very sleepy and stupid), whether the pleasure of making a daisy-chain would "
        "be worth the trouble of getting up and picking the daisies, when suddenly a White "
        "Rabbit with pink",
        Verdict.KEEP,
    ),
    ("2", Verdict.DROP),  # the scan's page number, where the page broke the sentence
    ("eyes ran close by her.", Verdict.KEEP),
    ("[Illustration:", Verdict.DROP),
    ("The White Rabbit", Verdict.DROP),
    ("]", Verdict.DROP),
    ("Down, down, down.", Verdict.KEEP),
    ("* * * * *", Verdict.KEEP),  # a scene break: a pause in the audiobook
    ("“Curiouser and curiouser!” cried Alice.", Verdict.KEEP),
    ("CHAPTER II.", Verdict.CHAPTER_START),
    ("The Pool of Tears", Verdict.KEEP),
    ("“Yes.”", Verdict.KEEP),
    ("THE POOL OF TEARS 13", Verdict.DROP),
)


def schema(numbers: Sequence[int]) -> dict[str, object]:
    """The JSON schema for a reply about the lines with these numbers: one label for each,
    keyed by its number, in order.

    llama.cpp turns it into a grammar, so the model can only answer with those keys.
    """
    label = {"type": "string", "enum": [verdict.value for verdict in Verdict]}
    keys = [str(number) for number in numbers]
    return {
        "type": "object",
        "properties": dict.fromkeys(keys, label),
        "required": keys,
        "additionalProperties": False,
    }


_LABELS = frozenset(verdict.value for verdict in Verdict)

# Gutenberg-style emphasis ("_never_"), which only distracts the model.
_EMPHASIS = re.compile(r"(?<![^\W_])_+|_+(?![^\W_])")
# Footnote markers a reader wrapped in tomecast.book's private-use marks ("Della1").
_MARKERS = re.compile(f"{MARKER_START}[^{MARKER_END}]*{MARKER_END}|[{MARKER_START}{MARKER_END}]")


def preview(line: str, limit: int) -> str:
    """How a line is shown to the model: emphasis marks left out, whitespace collapsed, and
    shortened to about ``limit`` characters."""
    line = _MARKERS.sub("", line)
    flat = " ".join(_EMPHASIS.sub("", line).split()) or " ".join(line.split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0] or flat[:limit]
    return f"{cut} …"


def prompt(lines: Sequence[str], numbers: Sequence[int], options: JudgeOptions) -> str:
    """The user message: the lines, numbered from 1, then which of them to label."""
    shown = "\n".join(
        f"[{number}] {preview(line, options.preview_chars)}"
        for number, line in enumerate(lines, start=1)
    )
    if len(numbers) == 1:
        return f"{shown}\n\nLabel line {numbers[0]}."
    return f"{shown}\n\nLabel lines {', '.join(str(number) for number in numbers)}."


def answer(labels: Mapping[int, Verdict]) -> str:
    """A reply in the schema's shape, as the worked example's answer."""
    return json.dumps({str(number): label.value for number, label in labels.items()})


def can_change(line: str, sign: str | None, options: JudgeOptions, *, barred: bool = False) -> bool:
    """Whether the guards could let the model change this line, so it's worth asking about:
    a short line with a sign of junk that doesn't read as a sentence (it could be dropped),
    or a short line that could be a heading (it could start a chapter). ``sign`` is the
    line's sign of junk (:func:`junk_signs`), and ``barred`` says no chapter can start there
    because of where it is (:func:`start_bars`). Every other line is kept without asking."""
    if not line.strip() or words(line) > max(options.max_drop_words, options.max_heading_words):
        return False
    could_drop = (
        sign is not None
        and words(line) <= options.max_drop_words
        and not (options.keep_sentences and looks_like_sentence(line))
    )
    could_start = (
        not barred and words(line) <= options.max_heading_words and _start_refusal(line) is None
    )
    return could_drop or could_start


@dataclass(frozen=True, slots=True)
class Request:
    """One request: the run of lines shown, and the lines in it the model labels."""

    shown: range  # 0-based indices into the lines
    asked: tuple[int, ...]  # 0-based indices into the lines, all in ``shown``, ascending


def requests(
    lines: Sequence[str],
    options: JudgeOptions,
    signs: Sequence[str | None] | None = None,
    bars: Collection[int] | None = None,
) -> list[Request]:
    """Group the lines worth asking about (:func:`can_change`) into requests.

    Lines asked about together span at most ``window_lines`` lines, and are close enough that
    their context runs together; each request shows ``context_lines`` lines before and after
    them. Every line worth asking about is asked about exactly once, in order. ``signs`` are
    the lines' signs of junk, and ``bars`` the lines where no chapter can start
    (:func:`start_bars`); both are worked out from the lines alone when not given.
    """
    signs = junk_signs(lines) if signs is None else signs
    bars = start_bars(lines) if bars is None else bars
    asked = [
        index
        for index, line in enumerate(lines)
        if can_change(line, signs[index], options, barred=index in bars)
    ]
    gap = 2 * options.context_lines + 1  # further apart than this, the context wouldn't touch
    groups: list[list[int]] = []
    for index in asked:
        group = groups[-1] if groups else None
        if group and index - group[-1] <= gap and index - group[0] < options.window_lines:
            group.append(index)
        else:
            groups.append([index])
    return [
        Request(
            range(
                max(0, group[0] - options.context_lines),
                min(len(lines), group[-1] + options.context_lines + 1),
            ),
            tuple(group),
        )
        for group in groups
    ]


def example_signs() -> tuple[str | None, ...]:
    """The worked example's signs of junk (:func:`junk_signs`). Its last line is a running
    header: in the scan it comes from, it's at the top of page 13."""
    return junk_signs([line for line, _ in EXAMPLE], layout={len(EXAMPLE) - 1: RUNNING_HEADER})


def _example(options: JudgeOptions) -> list[dict[str, str]]:
    """The worked example as a user message and the assistant's answer."""
    lines = [line for line, _ in EXAMPLE]
    signs = example_signs()
    bars = start_bars(lines)
    asked = [
        i for i, line in enumerate(lines) if can_change(line, signs[i], options, barred=i in bars)
    ]
    labels = {index + 1: EXAMPLE[index][1] for index in asked}
    return [
        {"role": "user", "content": prompt(lines, list(labels), options)},
        {"role": "assistant", "content": answer(labels)},
    ]


def messages(
    lines: Sequence[str], numbers: Sequence[int], options: JudgeOptions
) -> list[dict[str, str]]:
    """The chat for one request: the instructions, the worked example, then the lines, of
    which the ones numbered ``numbers`` (from 1) are to be labelled."""
    chat = [{"role": "system", "content": SYSTEM_PROMPT}]
    if options.example:
        chat.extend(_example(options))
    chat.append({"role": "user", "content": prompt(lines, numbers, options)})
    return chat


def max_tokens(count: int) -> int:
    """A cap on the reply's length: enough for ``count`` keys with the longest label."""
    return 16 + 12 * count


def request_timeout(
    chat: Sequence[Message], reply_tokens: int, stats: Stats, options: JudgeOptions
) -> float:
    """How long one request may take, in seconds. It grows with the request's size.

    Tokens are estimated from characters (about 3 per token, on the safe side). Before any
    reply has been timed, the limit is what the slowest supported speeds allow; after that,
    it's :attr:`JudgeOptions.timeout_factor` times what the measured speeds predict, so one
    slow request on a busy machine doesn't count as a failure.
    """
    prompt_tokens = sum(len(message["content"]) for message in chat) / 3
    measured_prompt, measured_generate = stats.prompt_speed, stats.generate_speed
    if measured_prompt and measured_generate:
        expected = prompt_tokens / measured_prompt + reply_tokens / measured_generate
        return max(options.min_timeout, options.timeout_factor * expected)
    slowest = (
        prompt_tokens / options.slowest_prompt_speed + reply_tokens / options.slowest_generate_speed
    )
    return max(options.min_timeout, slowest)


def parse_reply(text: str, numbers: Sequence[int]) -> dict[int, Verdict]:
    """Read a reply about the lines with these numbers (from 1) into verdicts, by number.

    Only lines labelled "drop" or "chapter_start" are in the result; the rest are kept.

    Raises:
        JudgeOutputError: if the reply isn't the expected JSON, or doesn't have exactly one
            known label for each number.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise JudgeOutputError(f"the reply isn't JSON: {error}") from None
    if not isinstance(payload, dict):
        raise JudgeOutputError("the reply must be a JSON object")
    if set(payload) != {str(number) for number in numbers}:
        raise JudgeOutputError(
            f"the reply labels lines {', '.join(payload)}, not {', '.join(map(str, numbers))}"
        )
    verdicts: dict[int, Verdict] = {}
    for number in numbers:
        label = payload[str(number)]
        if not isinstance(label, str) or label not in _LABELS:
            raise JudgeOutputError(f"line {number}'s label is {label!r}, which isn't a label")
        if label != Verdict.KEEP:
            verdicts[number] = Verdict(label)
    return verdicts


def words(line: str) -> int:
    """How many words a line has (runs of non-space characters)."""
    return len(line.split())


# A sentence, or a piece of one, ends with one of these: a full stop, a question or an
# exclamation, an ellipsis, or a comma, colon, semicolon or dash where it carries on.
_SENTENCE_END = frozenset(".!?…,:;\u2014\u2013-")
# Closing quotes (curly and straight), a bracket and emphasis marks after the punctuation.
_CLOSERS = "\u201d\u2019\"')_*"
_OPENING_QUOTES = "\u201c\u2018\"'"
_PAGE_NUMBER_END = re.compile(r"\s(?:\d+|[ivxlcdm]+)$", re.IGNORECASE)


def looks_like_sentence(line: str) -> bool:
    """Whether a line reads as a sentence or part of one, so it must never be dropped.

    It needs a lowercase letter, and either ends with sentence punctuation (".", "!", "?",
    "…", or "," ":" ";" "—" where it carries on), perhaps followed by closing quotes, or
    opens with a quotation mark (dialogue, even in capitals, like a letter's signature
    "“VIOLET HUNTER.”") without ending in a page number, or starts with
    a lowercase word and has more words after it (the rest of a sentence). A line wholly in
    brackets is a sentence if what's inside is, like a play's "[Exit Ghost.]", unless it's an
    editor's note ("[Illustration: …]", "[Transcriber's note: …]"). "“Yes.”",
    "So Della did it.", "“Very truly yours,", "“But your client—”", "farther
    recommending to us" and "[_The cock crows._]" are sentences;
    "12", "THE GIFT OF THE MAGI", "Mr. and Mrs. Bennet 5", "“The arrival” 9" (a list of
    illustrations), "[Illustration:" and "[Illustration.]" aren't.
    """
    text = line.strip()
    if text and text[0] in _OPENING_QUOTES and not _PAGE_NUMBER_END.search(text):
        return any(char.isalpha() for char in text)  # dialogue, even in capitals: "“BALLARAT.”"
    if not any(char.islower() for char in text):
        return False  # no lowercase: a heading or a number
    if text.startswith("["):
        inside = _EMPHASIS.sub("", text[1:].rstrip("]")).strip()
        if not text.endswith("]") or "[" in inside or "]" in inside or _EDITORS_NOTE.match(inside):
            return False  # "[Illustration:", "[1] A footnote.", "[Illustration.]"
        return looks_like_sentence(inside)  # "[_Exit Ghost._]"
    if text[0].islower() and words(text) > 1:
        return True  # carries on a sentence from the line before ("farther recommending to us")
    text = text.rstrip(_CLOSERS).rstrip()
    return bool(text) and text[-1] in _SENTENCE_END


# How an editor's note in brackets opens, rather than the book's own text: words only an
# editor or a transcriber puts there ("[Illustration", "[Transcriber's note", "[Pg 12]",
# "[Blank Page]", a picture credit "[_Copyright 1894"), or a word for a picture followed by a
# colon or its number ("[Picture: Title page]", "[Plate IV"). A word that a play's stage
# direction can open with doesn't count on its own: "[Music.]", "[Page brings a letter.]",
# "[Note the hour.]" are the book's own text, and so is "[Greek: …]", the words it stands for.
# A plain-text "[Footnote 1: …]" or "[Sidenote: …]" is the book's own note, not an editor's:
# footnotes are left to the cleanup rules and the "Read footnotes at chapter end" switch.
_EDITORS_NOTE = re.compile(
    r"(?:(?:illustrations?|frontispiece|transcriber|copyright)\b|"
    r"blank\s+page|(?:pg|page|p\.)\s*(?:\d+|[ivxlc]+\b)|"
    r"(?:image|picture|plate|figure|fig\.?)\s*(?::|\d|[ivxlc]+\b))",
    re.IGNORECASE,
)


# Initials ("F. W. P.") or a dash and a name ("—Thomas Wentworth Higginson"): the signature
# under a letter or a preface, or the name under a quotation.
_SIGNATURE = re.compile(
    r"^\s*(?:(?:[A-Z]\.\s*){2,4}|[-\u2014\u2013]{1,3}\s*[A-Z][\w.'\u2019]*(?:\s+[A-Z][\w.'\u2019]*){0,4}\.?)\s*$"
)


def looks_like_signature(line: str) -> bool:
    """Whether a line reads as a signature or an attribution: initials ("F. W. P.", "R. L.
    S.") or a dash before a name ("---Thomas Wentworth Higginson", "—Shakespeare.")."""
    return bool(_SIGNATURE.match(line))


# A page number in a contents list or on a page: up to 3 figures (4 are more likely a year,
# as in "THE DEATH OF PARNELL 6th October 1891"), or a lowercase roman numeral. A capital one
# numbers a chapter ("PART II"), and only real numerals count, so "ill" and "civil" don't.
_PAGE_FIGURE = r"(?:\d{1,3}|(?=[ivxlc])c{0,3}(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3}))"
# A title, then dots or a space, then a page number: "Mr. and Mrs. Bennet 5", "Preface .... xi".
# The end is looked for first, then a letter before it, so a long paragraph is quick to rule
# out (one pattern for both took time that grew with the square of the line's length).
_ENTRY_END = re.compile(rf"(?:\.{{2,}}|\s)\s*{_PAGE_FIGURE}\s*$")
_LETTER = re.compile(r"[^\W\d_]")


def looks_like_contents_entry(line: str) -> bool:
    """Whether a line reads as an entry in a contents page or a list of illustrations: words
    followed by a page number ("I. Down the Rabbit-Hole 1", "Heading to Chapter IV. 18"), but
    not a chapter heading such as "Chapter 12" or "Letter 4"."""
    text = line.strip()
    end = _ENTRY_END.search(text)
    return (
        end is not None
        and _LETTER.search(text, 0, end.start()) is not None
        and not is_chapter_heading(text)
        and not _BARE_HEADING.match(text)
    )


def looks_like_heading(line: str) -> bool:
    """Whether the line reads as a chapter heading: one Tomecast's own rules see
    ("CHAPTER II.", "I. A SCANDAL IN BOHEMIA", "Part Two"), a capital roman numeral alone or
    before a title ("II", "IV Young Night-Thought": a chapter or a poem), or an act or scene
    of a play ("ACT I", "SCENE II. A room in the Castle."). Not a page number ("12", "xiv")
    or a contents entry ("I. Down the Rabbit-Hole 1")."""
    text = line.strip()
    if looks_like_contents_entry(text):
        return False
    if _CHAPTER_NUMERAL.match(text) or _PLAY_HEADING.match(text):
        return True
    if is_page_number(text):
        return False
    return is_chapter_heading(text) or is_numbered_chapter(text)


# A capital roman numeral alone on a line, or before a title: a chapter or poem number ("II",
# "IV Young Night-Thought"), not a page number, which would be in figures or small roman
# numerals.
_CHAPTER_NUMERAL = re.compile(r"^\s*[IVXLC]+\.?(?:\s*$|\s+[A-Z])")
# An act or a scene of a play: "ACT I", "Scene 2", "SCENE III. A room in the Castle."
_PLAY_HEADING = re.compile(rf"^\s*(?:act|scene)\s+{NUMBER_PATTERN}\b", re.IGNORECASE)
# A heading with no name of its own: "CHAPTER I.", "Chapter 3", "II", "Part Two", "Letter 4".
_BARE_HEADING = re.compile(
    rf"^\s*(?:(?:chapter|chap\.|part|book|stave|section|letter)\s+)?{NUMBER_PATTERN}\s*[.:]?\]?\s*$",
    re.IGNORECASE,
)


def _names_a_chapter(
    lines: Sequence[str], verdicts: Mapping[int, Verdict], index: int, title: str
) -> bool:
    """Whether the line comes right after a chapter heading that has no name of its own
    ("CHAPTER I." then "A NARROW ESCAPE"), so it's most likely the chapter's name. ``title``
    is the heading the lines come under, if any. A page number, a contents entry or an
    editor's note ("[Illustration]") there isn't a name."""
    if index == 0:
        heading = title
    elif looks_like_heading(lines[index - 1]) or verdicts.get(index - 1) is Verdict.CHAPTER_START:
        heading = lines[index - 1]
    else:
        return False
    text = lines[index].strip()
    return (
        bool(_BARE_HEADING.match(heading))
        and bool(text)
        and not text.startswith("[")
        and not is_page_number(text)
        and not looks_like_contents_entry(text)
    )


# --- Signs of junk: the only lines that may be dropped ---

# What marks a line as junk a narrator skips. A line with none of these is never dropped,
# whatever the model says: short real lines (a line of verse, a dedication, "Dear Sir",
# "Epilogue") look like junk to the model, but have none of these.
PAGE_NUMBER = "a page number"
CONTENTS_HEADING = "the heading of a contents list"
CONTENTS_ENTRY = "an entry in a contents list"
RUNNING_HEADER = "a running header with a page number"
EDITORS_NOTE = "an editor's note in brackets"
INSIDE_NOTE = "a line inside an editor's note in brackets"
PRODUCERS_NOTE = "an ebook producer's note"

# A page number on its own: "12", "xiv", "- 12 -", "Page 12", "p. 12", "[12]", "Page 3 of 9".
_PAGE_LINE = re.compile(
    rf"^[\s\-\u2013\u2014(\[|]*(?:(?i:page)\s+|[Pp]\.\s*)?({_PAGE_FIGURE})"
    r"(?:\s+of\s+\d{1,5})?[\s\-\u2013\u2014)\]|]*$"
)
# The heading of a contents list or a list of illustrations.
_CONTENTS_HEADING = re.compile(
    r"^\s*(?:(?:table\s+of\s+)?contents|(?:list\s+of\s+)?(?:illustrations|plates|figures|maps))"
    r"\s*[.:]?\s*$",
    re.IGNORECASE,
)
# Such a heading in an editor's note: "[Illustration: List of Illustrations.]".
_LIST_NOTE = re.compile(r"^\[\s*illustration\s*:\s*(.*?)\s*\]?$", re.IGNORECASE)
# The "PAGE" over a contents list's column of page numbers.
_PAGE_COLUMN = re.compile(r"^\s*page\s*$", re.IGNORECASE)
# Dots between a title and its page number: "Preface .... xi", "I. One Dollar ........ 1".
_LEADERS = re.compile(rf"(?:\.\s?){{3,}}\s*{_PAGE_FIGURE}\s*$")
# The page number at the end of a contents entry.
_ENTRY_PAGE = re.compile(rf"(?<!\w)({_PAGE_FIGURE})\s*$")
# A page number at the start or the end of a line with words: "12 THE GIFT", "THE GIFT 13".
_LEADING_NUMBER = re.compile(rf"\s*({_PAGE_FIGURE})\s+[^\W\d_]")
_TRAILING_NUMBER = re.compile(rf"\s({_PAGE_FIGURE})\s*$")
# What ebook producers and transcribers add, in the words they use: "Transcriber's Note",
# "End of Project Gutenberg's …", "The Project Gutenberg EBook of …", "Project Gutenberg's
# Hamlet, by William Shakespeare", the old licence's "SMALL PRINT", "Typographical Errors
# corrected in Project Gutenberg edition", "Produced by … and the Online Distributed
# Proofreading Team", "This ebook is …", a copyright line ("Copyright, 1916,", "© 1925 by
# …"), "All rights reserved", an ISBN, or a web address on its own. Only these phrases
# count: "THE GUTENBERG BIBLE", "My Ebook Diary", "Copyright is theft, he cried" and a play's
# "Produced by Mr. Charles Frohman" are the book's own text, and so are the headings of a
# book about Project Gutenberg ("PROJECT GUTENBERG'S PRACTICES", "EVOLUTION IN
# PROOFREADING: DISTRIBUTED PROOFREADERS"), and its author's byline ("CEO Project Gutenberg
# Literary Archive Foundation"): the name alone isn't a producer's note. The licence that
# names the Foundation is long sentences in the back matter, which cleanup leaves out.
_PRODUCERS_NOTE = re.compile(
    r"\b(?:end|start)\s+of\s+(?:the\s+|this\s+)?project\s+gutenberg|"
    r"^\W*project\s+gutenberg['\u2019]s\s.*,\s+by\s|"
    r"project\s+gutenberg(?:['\u2019]s)?[\s-]+(?:tm\b|licen[cs]e\b)|"
    r"project\s+gutenberg\s+(?:of\s+)?(?:australia|canada)\s+e-?(?:book|text)|"
    r"project\s+gutenberg\W*small\s+print|"
    r"\bin\s+(?:the\s+|this\s+)?project\s+gutenberg\s+(?:edition|e-?text|version)\b|"
    r"gutenberg(?:-tm|['\u2019]?s?\s+e-?(?:book|text))|"
    r"transcriber['\u2019]?s?['\u2019]?\s+notes?\b|scanner['\u2019]?s?['\u2019]?\s+notes?\b|"
    r"^\W*(?:produced|scanned|prepared)\s+by\b.*\b(?:proof-?read\w*|e-?texts?|e-?books?|"
    r"scans?|page\s+images|images|internet\s+archive|hathitrust|google)\b|"
    r"\be-?text\s+prepared\s+by\b|"
    r"distributed\s+proof-?read\w*\s+(?:team|canada|europe|at\b)|"
    r"\bthis\s+(?:particular\s+)?e-?(?:book|text)\b|\be-?(?:book|text)\s+(?:no\.|#)\s*\d|"
    r"\bstandard\s+ebooks\b|"
    r"^\W*(?:copyright|\u00a9|\(c\))\s*,?\s*(?:\u00a9\s*|\(c\)\s*)?(?:\d{4}|by\b)|"
    r"all\s+rights\s+reserved|\bisbn(?:-1[03])?\s*:?\s*[\dx][\dx\s-]{8,}|"
    r"^\W*(?:https?://|www\.)\S+\W*$",
    re.IGNORECASE,
)
_ROMAN_WORD = re.compile(r"\b[ivxlcdm]+\b")
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
# How many times a running header must come up, with its page number going up with the page,
# and the most words it can have.
_HEADER_REPEATS = 3
_HEADER_WORDS = 12
# The most lines between a contents heading and its list's first entry, and between two
# entries of one list. A list that doesn't start right under its heading needs at least
# _LONG_LIST entries.
_LIST_GAP = 2
_LONG_LIST = 3
# Entries with dot leaders count on their own (with no heading over them) in a run of this
# many: one line "Wait.... 12" may be a line of verse.
_LEADER_RUN = 2
# The most lines after "[Illustration:" before its closing "]" for them to count as inside it.
_NOTE_LINES = 4


def plain(line: str) -> str:
    """A line without the footnote markers a reader wrapped in private-use marks."""
    return _MARKERS.sub("", line)


def _note_opens(text: str) -> bool:
    """Whether the line opens an editor's note in brackets: "[Illustration", "[_Copyright"."""
    return text.startswith("[") and bool(_EDITORS_NOTE.match(_EMPHASIS.sub("", text[1:]).lstrip()))


def header_key(line: str) -> str:
    """A line's words with numbers (figures or roman), case and punctuation ignored, so a
    running header with different page numbers ("12 THE GIFT", "THE GIFT 13") is one key."""
    folded = re.sub(r"\d+", " ", plain(line).casefold())
    folded = _ROMAN_WORD.sub(" ", folded)
    return " ".join(re.sub(r"[\W_]+", " ", folded).split())


def page_value(number: str) -> tuple[int, int]:
    """A page number ("12", "xiv") as something to sort by: front matter's roman numerals
    come before the figures, so "xxv" comes before "1"."""
    if number.isdigit():
        return 1, int(number)
    values = [_ROMAN_VALUES[char] for char in number.casefold()]
    total = sum(
        -value if position + 1 < len(values) and value < values[position + 1] else value
        for position, value in enumerate(values)
    )
    return 0, total


def heads_a_list(line: str) -> bool:
    """Whether a line is the heading of a contents list or a list of illustrations:
    "CONTENTS", "List of Illustrations", "[Illustration: List of Illustrations.]"."""
    text = plain(line).strip()
    note = _LIST_NOTE.match(text)
    return bool(_CONTENTS_HEADING.match(text) or (note and _CONTENTS_HEADING.match(note[1])))


def _filler(text: str) -> bool:
    """Whether a line can come between a contents heading and its first entry: nothing, a
    "PAGE" over the page numbers, a page number, or a line with no words."""
    return not any(char.isalnum() for char in text) or bool(
        _PAGE_COLUMN.match(text) or _PAGE_LINE.match(text)
    )


@dataclass(frozen=True, slots=True)
class ContentsLists:
    """What :func:`find_contents_lists` found: the entries of contents lists and lists of
    illustrations, the headings over them, and the page numbers on lines of their own
    among them (a list printed in two columns, its page numbers read as lines of their own).
    ``spans`` holds every line of each list, from its heading (or its first entry) to its
    last entry, the lines between entries included."""

    entries: frozenset[int]
    headings: frozenset[int]
    page_numbers: frozenset[int]
    spans: frozenset[int] = frozenset()


def find_contents_lists(lines: Sequence[str], *, title: str = "") -> ContentsLists:
    """The contents lists and lists of illustrations among the lines, with their headings.

    A line reads as an entry if it's words and a page number (:func:`looks_like_contents_entry`),
    but so do lines of real text: "Monday, March 12", "Harvard 12", "The clock struck 12". So
    an entry only counts if it's in a list under a contents heading, or in a run of entries
    with dot leaders ("Preface .... xi", "I. One Dollar ........ 1"). A list is entries with
    at most 2 lines between each one and the next, no sentence or chapter heading among those
    lines, and page numbers that never go down (roman numerals before figures). It must start
    right under a contents heading ("CONTENTS", "List of Illustrations", or the chapter's
    title), with only "PAGE" or page numbers between, or have at least 3 entries and start
    within 2 lines of one. A heading counts only over a list it heads: "CONTENTS" with no list
    under it may be the name of a poem.
    """
    texts = [plain(line).strip() for line in lines]
    candidates = [index for index, text in enumerate(texts) if looks_like_contents_entry(text)]
    runs: list[list[int]] = []
    for index in candidates:
        run = runs[-1] if runs else None
        if (
            run is not None
            and index - run[-1] <= _LIST_GAP + 1
            and not any(
                looks_like_sentence(texts[between]) or looks_like_heading(texts[between])
                for between in range(run[-1] + 1, index)
            )
            and _entry_page(texts[run[-1]]) <= _entry_page(texts[index])
        ):
            run.append(index)
        else:
            runs.append([index])
    entries: set[int] = set()
    headings: set[int] = set()
    page_numbers: set[int] = set()
    spans: set[int] = set()
    heads = [index for index, text in enumerate(texts) if heads_a_list(text)]
    for run in runs:
        start = run[0]
        heading = max(
            (index for index in heads if index < start),
            default=-1 if heads_a_list(title) else None,  # the chapter's title heads the list
        )
        under = (
            heading is not None
            and start - heading - 1 <= _LIST_GAP
            and (
                len(run) >= _LONG_LIST or all(_filler(text) for text in texts[heading + 1 : start])
            )
        )
        led = [index for index in run if _LEADERS.search(texts[index])]
        if under:
            assert heading is not None
            entries.update(run)
            if heading >= 0:
                headings.add(heading)
            headings.update(
                index for index in range(heading + 1, start) if _PAGE_COLUMN.match(texts[index])
            )
            span = range(heading + 1, run[-1])
            spans.update(range(max(heading, 0), run[-1] + 1))
        elif len(led) >= _LEADER_RUN:
            entries.update(led)
            span = range(led[0], led[-1])
            spans.update(range(led[0], led[-1] + 1))
        else:
            continue
        page_numbers.update(index for index in span if _PAGE_LINE.match(texts[index]))
    return ContentsLists(
        frozenset(entries), frozenset(headings), frozenset(page_numbers), frozenset(spans)
    )


def contents_entries(lines: Sequence[str], *, title: str = "") -> frozenset[int]:
    """The lines that are entries in a contents list or a list of illustrations
    (:func:`find_contents_lists`)."""
    return find_contents_lists(lines, title=title).entries


# The title of an index, as cleanup reads one: "INDEX", "General Index", "Subject Index."
_INDEX_TITLE = re.compile(r"^\W*(?:general\s+|subject\s+)?index\b", re.IGNORECASE)


def listed_lines(lines: Sequence[str], *, title: str = "") -> frozenset[int]:
    """The lines in a contents list, a list of illustrations or an index: every line of a
    chapter titled as one ("CONTENTS", "ILLUSTRATIONS", "List of Plates", "INDEX"), and
    every line of a list :func:`find_contents_lists` finds, from its heading (or its first
    entry) to its last entry. Their entries often read as headings ("CHAPTER II. Strong
    Temptations", with no page number, in a chapter titled "CONTENTS"), and so do the titles
    in a list of illustrations ("Aunt Polly Beguiled") and an index's names ("Cardan,
    184")."""
    if heads_a_list(title) or _INDEX_TITLE.match(plain(title)):
        return frozenset(range(len(lines)))
    return find_contents_lists(lines, title=title).spans


# Why no chapter can start on a line, because of where it is (see :func:`start_bars`).
IN_A_LIST = "it's in a contents list, a list of illustrations or an index"
PAGE_FURNITURE = "cleanup removes it as a page number or a running header"


def start_bars(
    lines: Sequence[str], *, title: str = "", furniture: Iterable[int] = ()
) -> dict[int, str]:
    """The lines where no chapter can start because of where they are, by index, with why.

    - **In a contents list, a list of illustrations or an index** (:func:`listed_lines`):
      splitting one into chapters would make each entry a chapter of its own, so cleanup,
      which leaves such a list out whole, would read them all out, and the audiobook would
      have a chapter for each.
    - **The page furniture cleanup removes** (``furniture``, the indices of the lines that
      :func:`tomecast.cleanup.find_furniture` finds): a running header made a chapter's
      title would be read out.
    """
    bars = dict.fromkeys(sorted(listed_lines(lines, title=title)), IN_A_LIST)
    bars.update(dict.fromkeys(furniture, PAGE_FURNITURE))
    return bars


def _header_number(text: str) -> str | None:
    """The page number at the start or the end of a line with words, if it has one."""
    leading = _LEADING_NUMBER.match(text)
    if leading:
        return leading[1]
    trailing = _TRAILING_NUMBER.search(text)
    if trailing and _LETTER.search(text, 0, trailing.start()):
        return trailing[1]
    return None


def _entry_page(text: str) -> tuple[int, int]:
    """The page number at the end of a contents entry, to sort by (:func:`page_value`)."""
    match = _ENTRY_PAGE.search(text)
    return page_value(match[1]) if match else (0, 0)


def _page_figure(text: str) -> str | None:
    """The number on a line that is only a page number ("12", "- 12 -", "Page xiv")."""
    match = _PAGE_LINE.match(text)
    return match[1] if match and match[1] else None


def layout_signs(book: Book) -> tuple[dict[int, str], ...]:
    """For each chapter the judge reads (:func:`judged_lines`), the blocks that are the
    pages' own furniture: page numbers and running headers or footers with a page number
    ("12", "THE POOL OF TEARS 13", "14 THE POOL OF TEARS"), by block, with their sign.

    Only a book laid out in pages (:attr:`Book.has_pages`) has them: in an EPUB, a line like
    "Monday, March 12" that comes up again and again is the book's own text. A block counts
    if it's at the top or bottom of its page (the first or last block on it, or set apart in
    a band) and its number goes up with the page, the same way, on at least 3 pages: the
    page's own number. A running header also needs more than one word besides its number
    ("Day 3" is a heading), the same words each time. So a poem's number at the top of a page
    ("12"), or a numbered heading ("Psalm 23"), isn't a page number.
    """
    if not book.has_pages:
        return tuple({} for _ in judged_lines(book))
    first: dict[int, tuple[int, int]] = {}
    last: dict[int, tuple[int, int]] = {}
    for chapter_index, chapter in enumerate(book.raw):
        for block_index, block in enumerate(chapter.blocks):
            if block.page is not None:
                first.setdefault(block.page, (chapter_index, block_index))
                last[block.page] = (chapter_index, block_index)
    edges = set(first.values()) | set(last.values())
    groups: dict[tuple[str, int, int], list[tuple[int, int]]] = {}
    for chapter_index, chapter in enumerate(book.raw):
        for block_index, block in enumerate(chapter.blocks):
            place = (chapter_index, block_index)
            if block.page is None or (block.band is None and place not in edges):
                continue
            text = block_text(block).strip()
            if words(text) > _HEADER_WORDS:
                continue  # a paragraph, not page furniture
            figure = _page_figure(text)
            if figure is not None:
                key = ""
            else:
                figure, key = _header_number(text), header_key(text)
                if figure is None or len(key.split()) < 2:
                    continue
            kind, number = page_value(figure)
            groups.setdefault((key, kind, number - block.page), []).append(place)
    found = {
        place: PAGE_NUMBER if key == "" else RUNNING_HEADER
        for (key, _, _), places in groups.items()
        if len(places) >= _HEADER_REPEATS
        for place in places
    }
    return tuple(
        {block: sign for (chapter, block), sign in found.items() if chapter == index}
        for index in range(len(book.raw))
    )


def running_headers(book: Book) -> tuple[frozenset[int], ...]:
    """For each chapter the judge reads, the blocks that are running headers or footers with
    the page's number (:func:`layout_signs`)."""
    return tuple(
        frozenset(block for block, sign in signs.items() if sign == RUNNING_HEADER)
        for signs in layout_signs(book)
    )


def _ends_sentence(text: str) -> bool:
    """Whether a line ends a sentence: ".", "!", "?" or "…", maybe before closing quotes."""
    stripped = text.rstrip(_CLOSERS).rstrip()
    return bool(stripped) and stripped[-1] in ".!?…"


# How near another number alone on its line may be for a number to still count as a page
# number in running prose: a page has far more lines than this.
_PAGE_NUMBER_GAP = 3


def _splits_a_sentence(texts: Sequence[str], index: int) -> bool:
    """Whether the line comes in the middle of running prose: the line before it is prose
    (4 words or more) that doesn't end a sentence, and the line after it carries the
    sentence on in lowercase (3 words or more): "…when suddenly a White Rabbit with pink",
    "2", "eyes ran close by her.". A page number left in an ebook made from a scan sits
    there; a section's number never does, and nor does a number in a table or a list, set
    a line to itself between short lines ("a", "1", "b", "2" in *War and Peace*, or a
    gardening book's "Plantdiepte:", "10", "c.M.;"), after a label ending in a colon, or
    with another number alone a line or two away ("24", "guns of the artillery of the
    Guards", "30", "guns of Campan's division, and", "8", in *War and Peace*)."""
    before = next((texts[i] for i in range(index - 1, -1, -1) if texts[i]), "")
    after = next((texts[i] for i in range(index + 1, len(texts)) if texts[i]), "")
    first = next((char for char in after if char.isalpha()), "")
    near = range(max(0, index - _PAGE_NUMBER_GAP), min(len(texts), index + _PAGE_NUMBER_GAP + 1))
    return (
        len(before.split()) >= 4
        and not _ends_sentence(before)
        and not before.rstrip().endswith(":")
        and len(after.split()) >= 3
        and first.islower()
        and not any(other != index and _PAGE_LINE.match(texts[other]) for other in near)
    )


def junk_signs(
    lines: Sequence[str],
    *,
    title: str = "",
    layout: Mapping[int, str] | None = None,
    pages: bool = False,
) -> tuple[str | None, ...]:
    """For each line, what marks it as junk a narrator skips, or None if nothing does.

    Only a line with a sign may be dropped (the model decides whether it really is junk), and
    then only if no other guard keeps it. A line's shape alone is never enough, since short
    lines of real text look like junk too (a poem's number "12", a poem called "Contents", a
    stage direction "[Music.]"). Each sign is something more:

    - **Where it is on the page** (``layout``, found by :func:`layout_signs`: only a book laid
      out in pages has it): a page number, or a running header with the page's number, at
      the top or bottom of its page, its number going up with the page.
    - **A list around it**: a contents list or a list of illustrations
      (:func:`find_contents_lists`): its entries, its heading, and page numbers among them.
    - **A page number in the middle of a sentence** ("…a White Rabbit with pink", "2", "eyes
      ran close by her."), where a scan's page broke, in a text without pages only. In a
      book laid out in pages (``pages``), a page number needs ``layout``: there, a number
      alone between prose and a line in lowercase is most often part of a formula (an
      exponent, a numerator: "We now have 100 operations…; or", "100", "yn = …").
    - **An editor's words**: an editor's note in brackets that opens the way only editors'
      notes do ("[Illustration]", "[Transcriber's note", "[Pg 12]", "[_Copyright 1894 by
      George Allen._]"), and the lines inside one that's split over lines, up to its "]".
    - **A producer's words**: an ebook producer's or transcriber's note in the phrases they
      use ("Transcriber's Note", "End of the Project Gutenberg EBook", "Produced by …
      Distributed Proofreading", "This ebook", a copyright line, an ISBN), not just a name
      such as "Project Gutenberg" in a heading.

    A line with no letters or figures ("* * *", "* * * * *") has no sign of its own: it
    speaks no word, but the conversion makes it a scene break's pause, which dropping it
    would lose. Inside an editor's note ("]" closing "[Illustration:"), it's part of the
    note.

    ``title`` is the title of the chapter the lines are in: when it's "Contents", the entries
    at the top of the chapter are in a contents list. ``layout`` maps the indices of the
    lines that are the pages' furniture to their sign, and ``pages`` says the lines come from
    a book laid out in pages (:attr:`Book.has_pages`).
    """
    texts = [plain(line).strip() for line in lines]
    lists = find_contents_lists(texts, title=title)
    layout = layout or {}
    signs: list[str | None] = []
    for index, text in enumerate(texts):
        if not text:
            sign = None
        elif index in layout:
            sign = layout[index]
        elif not any(char.isalnum() for char in text):
            sign = None  # a scene break ("* * *"): a pause, not junk
        elif index in lists.headings:
            sign = CONTENTS_HEADING
        elif _note_opens(text):
            sign = EDITORS_NOTE
        elif _PRODUCERS_NOTE.search(text):
            sign = PRODUCERS_NOTE
        elif index in lists.entries:
            sign = CONTENTS_ENTRY
        elif _PAGE_LINE.match(text) and (
            index in lists.page_numbers or (not pages and _splits_a_sentence(texts, index))
        ):
            sign = PAGE_NUMBER
        else:
            sign = None
        signs.append(sign)
    # The lines of a note split over lines ("[Illustration:", "The White Rabbit", "]"), when
    # its closing bracket comes soon after it.
    for index, text in enumerate(texts):
        if not _note_opens(text) or "]" in text:
            continue
        for after in range(index + 1, min(len(texts), index + 1 + _NOTE_LINES)):
            if texts[after].startswith("["):
                break
            if "]" in texts[after]:
                for inside in range(index + 1, after + 1):
                    signs[inside] = signs[inside] or INSIDE_NOTE
                break
    return tuple(signs)


# Words a title leaves in lowercase: "Down the Rabbit-Hole", "Advice from a Caterpillar".
_SMALL_WORDS = frozenset({
    "a", "an", "and", "as", "at", "but", "by", "de", "del", "der", "des", "di", "du", "en",
    "for", "from", "in", "into", "la", "le", "nor", "of", "on", "onto", "or", "over", "the",
    "to", "up", "upon", "van", "von", "vs", "with", "y"
})  # fmt: skip


def looks_like_title(line: str) -> bool:
    """Whether a line is set like a heading: in capitals ("THE POOL OF TEARS"), or in title
    case ("Down the Rabbit-Hole", "The Pool of Tears"). A line of verse or prose, in
    sentence case ("And the sky was blue"), isn't."""
    text = _EMPHASIS.sub("", plain(line)).strip()
    if not any(char.isalpha() for char in text):
        return False
    if not any(char.islower() for char in text):
        return True
    named = [word.strip("\"'“”‘’()[]") for word in text.split()]  # noqa: RUF001
    named = [word for word in named if any(char.isalpha() for char in word)]
    return all(
        not word[0].isalpha()
        or word[0].isupper()
        or (position > 0 and word.casefold() in _SMALL_WORDS)
        for position, word in enumerate(named)
    )


# A number, then a word in lowercase: "1 us when we reach…".
_NUMBER_THEN_WORD = re.compile(r"^\s*\d+\.?\s+([^\W\d_])")


def _start_refusal(line: str) -> str | None:
    """Why a chapter can't start at this line, or None if it can (length aside)."""
    if not line.strip():
        return "a blank line can't be a heading"
    if looks_like_signature(line):
        # The text under a signature isn't a chapter: a new one there would make a short
        # section that cleanup could leave out as front matter, like the poem after the
        # preface's "—Thomas Wentworth Higginson".
        return "it looks like a signature"
    after_number = _NUMBER_THEN_WORD.match(line)
    if after_number and after_number[1].islower() and looks_like_sentence(line):
        # A number, then a sentence in lowercase: the rest of a sentence that a formula's
        # number begins ("1 us when we reach the chapter on integrating."), not "1 Purpose".
        return "it reads as a sentence, not a heading"
    if looks_like_heading(line):
        return None
    if looks_like_contents_entry(line):
        return "it looks like a contents entry"
    if looks_like_sentence(line):
        return "it reads as a sentence, not a heading"
    if line.strip()[0] in "[(":
        return "a note in brackets isn't a heading"
    if sum(char.isalpha() for char in line) < 4:
        return "it's too short to be a heading"
    if not looks_like_title(line):
        return "it isn't set like a heading (in capitals or title case)"
    return None


def guard(
    lines: Sequence[str],
    verdicts: Mapping[int, Verdict],
    options: JudgeOptions,
    *,
    title: str = "",
    signs: Sequence[str | None] | None = None,
    bars: Mapping[int, str] | None = None,
) -> tuple[dict[int, Verdict], list[Refusal]]:
    """Refuse the verdicts that could lose real text or make a bad chapter. Refused lines
    are kept as they are. ``title`` is the chapter title the lines come under, if any,
    ``signs`` the lines' signs of junk (:func:`junk_signs`) and ``bars`` the lines where no
    chapter can start (:func:`start_bars`), both worked out from the lines and the title when
    not given."""
    signs = junk_signs(lines, title=title) if signs is None else signs
    bars = start_bars(lines, title=title) if bars is None else bars
    allowed: dict[int, Verdict] = {}
    refused: list[Refusal] = []
    for index in sorted(verdicts):
        verdict = verdicts[index]
        line = lines[index]
        count = words(line)
        reason: str | None = None
        if verdict is Verdict.DROP:
            if count > options.max_drop_words:
                reason = f"{count} words is too long to drop"
            elif options.keep_sentences and looks_like_sentence(line):
                reason = "it looks like a sentence"
            elif looks_like_heading(line):
                reason = "it looks like a chapter heading"
            elif _names_a_chapter(lines, verdicts, index, title):
                reason = "it's the title under a chapter heading"
            elif looks_like_signature(line):
                reason = "it looks like a signature"
            elif signs[index] is None:
                reason = "nothing marks it as junk (a page number, a contents entry, a note…)"
        elif verdict is Verdict.CHAPTER_START:
            if count > options.max_heading_words:
                reason = f"{count} words is too long for a heading"
            elif index in bars:
                reason = bars[index]
            else:
                reason = _start_refusal(line)
        else:
            continue
        if reason is None:
            allowed[index] = verdict
        else:
            refused.append(Refusal(index, verdict, reason))
    return allowed, refused


def apply_verdicts(
    lines: Sequence[str],
    verdicts: Mapping[int, Verdict],
    options: JudgeOptions | None = None,
    *,
    title: str = "",
    signs: Sequence[str | None] | None = None,
    bars: Mapping[int, str] | None = None,
) -> Edit:
    """Make the edits: leave out dropped lines and split at chapter starts.

    The verdicts go through :func:`guard` first, and the result through :func:`check_edit`,
    so this never returns an edit that changes a kept line. ``title`` is the chapter title
    the lines come under, if any: a chapter start on the first line would only repeat it,
    so it's refused. ``signs`` are the lines' signs of junk (:func:`junk_signs`) and
    ``bars`` the lines where no chapter can start (:func:`start_bars`), both worked out from
    the lines and the title when not given.
    """
    options = options or JudgeOptions()
    original = tuple(lines)
    signs = tuple(junk_signs(original, title=title) if signs is None else signs)
    if len(signs) != len(original):
        raise ValueError(f"{len(signs)} signs for {len(original)} lines")
    allowed, refused = guard(original, verdicts, options, title=title, signs=signs, bars=bars)
    if title and allowed.get(0) is Verdict.CHAPTER_START:
        del allowed[0]
        refused.append(Refusal(0, Verdict.CHAPTER_START, "the chapter already starts here"))
    sections: list[Section] = []
    heading: str | None = None
    run: list[str] = []
    for index, line in enumerate(original):
        verdict = allowed.get(index, Verdict.KEEP)
        if verdict is Verdict.DROP:
            continue
        if verdict is Verdict.CHAPTER_START:
            if heading is not None or run:
                sections.append(Section(heading, tuple(run)))
            heading, run = line, []
        else:
            run.append(line)
    if heading is not None or run:
        sections.append(Section(heading, tuple(run)))
    edit = Edit(
        original=original,
        sections=tuple(sections),
        dropped=tuple(i for i in sorted(allowed) if allowed[i] is Verdict.DROP),
        starts=tuple(i for i in sorted(allowed) if allowed[i] is Verdict.CHAPTER_START),
        refused=tuple(sorted(refused, key=lambda refusal: refusal.line)),
        signs=signs,
    )
    check_edit(edit, options)
    return edit


def _same(a: str, b: str) -> bool:
    """Byte-for-byte equality (lone surrogates included, so nothing is normalised away)."""
    return a.encode("utf-8", "surrogatepass") == b.encode("utf-8", "surrogatepass")


def check_edit(edit: Edit, options: JudgeOptions | None = None) -> None:
    """Prove the edit only removed whole dropped lines, and changed nothing it kept.

    Rebuilds the text from the sections (each heading, then its lines) and compares it, line
    by line and byte by byte, with the original minus the dropped lines. Also checks that
    every dropped line was short enough to drop, wasn't a sentence or a heading, and had a
    sign of junk (:attr:`Edit.signs`), and that every word of the original is either kept or
    in a dropped line.

    Raises:
        EditCheckError: if any of that doesn't hold.
    """
    options = options or JudgeOptions()
    dropped = set(edit.dropped)
    if len(dropped) != len(edit.dropped) or not dropped <= set(range(len(edit.original))):
        raise EditCheckError("the dropped lines must be distinct lines of the original")
    expected = [line for index, line in enumerate(edit.original) if index not in dropped]
    rebuilt: list[str] = []
    for section in edit.sections:
        if section.heading is not None:
            rebuilt.append(section.heading)
        rebuilt.extend(section.lines)
    if len(rebuilt) != len(expected):
        raise EditCheckError(
            f"{len(expected)} lines should be kept, but the edit has {len(rebuilt)}"
        )
    for position, (got, want) in enumerate(zip(rebuilt, expected, strict=True)):
        if not _same(got, want):
            raise EditCheckError(f"kept line {position + 1} changed: {want!r} became {got!r}")
    for index in edit.dropped:
        line = edit.original[index]
        if words(line) > options.max_drop_words:
            raise EditCheckError(f"line {index + 1} is too long to have been dropped")
        if options.keep_sentences and looks_like_sentence(line):
            raise EditCheckError(f"line {index + 1} is a sentence, so it can't be dropped")
        if looks_like_heading(line):
            raise EditCheckError(f"line {index + 1} is a chapter heading, so it can't be dropped")
        if len(edit.signs) != len(edit.original) or edit.signs[index] is None:
            raise EditCheckError(f"line {index + 1} had no sign of junk, so it can't be dropped")
    before = [word for line in edit.original for word in line.split()]
    after = [word for line in rebuilt for word in line.split()]
    gone = [word for index in edit.dropped for word in edit.original[index].split()]
    if len(after) + len(gone) != len(before):
        raise EditCheckError("words were lost outside the dropped lines")


def judge_lines(
    lines: Sequence[str],
    model: JsonModel,
    options: JudgeOptions | None = None,
    stats: Stats | None = None,
    *,
    signs: Sequence[str | None] | None = None,
    bars: Collection[int] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict[int, Verdict]:
    """Ask the model about the lines worth asking about, a request at a time (see
    :func:`requests`). Returns its verdicts by 0-based index (unguarded:
    :func:`apply_verdicts` applies the guards). Lines it isn't asked about are kept.
    ``signs`` are the lines' signs of junk (:func:`junk_signs`) and ``bars`` the lines where
    no chapter can start (:func:`start_bars`), both worked out from the lines alone when not
    given. ``cancelled`` is asked before each request: when it returns True, the pass stops
    (:class:`JudgeStopped`).

    A request whose replies keep failing, or that times out, gets no verdicts, so its lines
    are kept, and the next request is asked.

    Raises:
        JudgeStopped: after :attr:`JudgeOptions.max_timeouts` timeouts in a row, or if the
            model stops working. It carries the verdicts so far.
    """
    options = options or JudgeOptions()
    stats = stats if stats is not None else Stats()
    verdicts: dict[int, Verdict] = {}
    for request in requests(lines, options, signs, bars):
        if cancelled is not None and cancelled():
            raise JudgeStopped("The AI pass was stopped.", verdicts)
        shown = [lines[index] for index in request.shown]
        numbers = [index - request.shown.start + 1 for index in request.asked]
        chat = messages(shown, numbers, options)
        reply_tokens = max_tokens(len(numbers))
        where = f"lines {request.asked[0] + 1}-{request.asked[-1] + 1}"
        stats.lines_asked += len(numbers)
        for attempt in range(options.retries + 1):
            timeout = request_timeout(chat, reply_tokens, stats, options)
            try:
                reply = model.generate_json(chat, schema(numbers), reply_tokens, timeout)
            except ModelTimeout:
                stats.timeouts += 1
                stats.failed_requests += 1
                stats.errors.append(f"{where}: no answer within {timeout:.0f} seconds")
                stats.timeouts_in_a_row += 1
                if stats.timeouts_in_a_row >= options.max_timeouts:
                    raise JudgeStopped(
                        f"The AI pass stopped: the model took too long {stats.timeouts_in_a_row} "
                        "times in a row, so this computer is too slow or too busy for it. "
                        "The rest of the book is converted without it.",
                        verdicts,
                    ) from None
                break  # keep these lines as they are, and carry on
            except ModelError as error:
                raise JudgeStopped(
                    f"The AI pass stopped: the model stopped working ({error}). "
                    "The rest of the book is converted without it.",
                    verdicts,
                ) from None
            stats.timeouts_in_a_row = 0
            stats.add(reply)
            try:
                found = parse_reply(reply.text, numbers)
            except JudgeOutputError as error:
                stats.errors.append(f"{where}: {error}")
                if attempt == options.retries:
                    stats.failed_requests += 1
                continue
            verdicts.update(
                {request.shown.start + number - 1: verdict for number, verdict in found.items()}
            )
            break
    return verdicts


@dataclass(frozen=True, slots=True)
class LeftOut:
    """Lines the AI pass left out, grouped by their text, for the user to look over: the
    same running header or page label left out on many pages is one group."""

    text: str  # the line, as it was in the book
    places: tuple[tuple[int, int], ...]  # (chapter, line) of each, as in :attr:`JudgedBook.edits`
    chapters: tuple[str, ...]  # the titles of the chapters they were in, each once, in order


# Why an edit was taken back after the edits were made (see :func:`judge_book`).
START_LOSES_TEXT = "cleanup would leave out text around it as front matter"
START_READS_JUNK = "cleanup would read out text the rules alone leave out"
DROP_READS_JUNK = "without it, cleanup would read out text the rules alone leave out"
DROP_LOSES_TEXT = "without it, cleanup would leave out text the rules alone read"


@dataclass(frozen=True, slots=True)
class JudgedBook:
    """A book after the judge, with each chapter's edit (in the original chapter order: the
    chapters of :attr:`Book.raw` for a book with a layout).

    ``stopped`` is set, to a message for the user, when the AI pass stopped early; the
    chapters it didn't reach are as they were. ``source`` is the book as it was read, and
    ``verdicts`` what the model said about each chapter's lines, so the edits can be made
    again with some dropped lines put back (:meth:`restore`).
    """

    book: Book
    edits: tuple[Edit, ...]
    stopped: str | None = None
    source: Book | None = None
    verdicts: tuple[Mapping[int, Verdict], ...] = ()
    options: JudgeOptions = field(default_factory=JudgeOptions)
    restored: frozenset[tuple[int, int]] = frozenset()  # (chapter, line) put back by the user

    @property
    def dropped(self) -> int:
        return sum(len(edit.dropped) for edit in self.edits)

    @property
    def refused(self) -> int:
        return sum(len(edit.refused) for edit in self.edits)

    def left_out(self) -> list[LeftOut]:
        """Every line the AI pass left out or the user put back, grouped by its text, the
        groups that come up most first (then in the order they first come up)."""
        titles = [title for title, _ in judged_lines(self.source)] if self.source else []
        groups: dict[str, list[tuple[int, int]]] = {}
        for unit, edit in enumerate(self.edits):
            restored = sorted(line for chapter, line in self.restored if chapter == unit)
            for index in sorted({*edit.dropped, *restored}):
                key = " ".join(edit.original[index].split())
                groups.setdefault(key, []).append((unit, index))
        result = [
            LeftOut(
                text,
                tuple(places),
                tuple(
                    dict.fromkeys(titles[unit] if unit < len(titles) else "" for unit, _ in places)
                ),
            )
            for text, places in groups.items()
        ]
        return sorted(result, key=lambda group: -len(group.places))

    def restore(self, places: Iterable[tuple[int, int]]) -> JudgedBook:
        """The book made again from the model's verdicts, with the dropped lines at
        ``places`` ((chapter, line), as in :attr:`edits`) kept. Lines put back earlier and
        not in ``places`` are left out again. Every result is checked, as in
        :func:`judge_book`."""
        if self.source is None:
            raise ValueError("this judged book has no source to make again")
        chosen = frozenset(places)
        verdicts = [
            {
                index: verdict
                for index, verdict in found.items()
                if not (verdict is Verdict.DROP and (unit, index) in chosen)
            }
            for unit, found in enumerate(self.verdicts)
        ]
        book, edits = _rebuild(self.source, verdicts, self.options)
        return replace(self, book=book, edits=edits, restored=chosen)


def chapters_from(chapter: Chapter, edit: Edit) -> list[Chapter]:
    """The chapters one chapter becomes: the first keeps its title, and each chapter start
    begins a new chapter titled by its heading line."""
    result: list[Chapter] = []
    for position, section in enumerate(edit.sections):
        if section.heading is None:
            if position == 0 and (chapter.title or section.lines):
                result.append(Chapter(chapter.title, section.lines))
            continue
        if position == 0 and chapter.title:
            # The chapter's own title comes before the first heading; it stays, on its own.
            result.append(Chapter(chapter.title, ()))
        result.append(Chapter(section.heading, section.lines))
    if not edit.sections and chapter.title:
        result.append(Chapter(chapter.title, ()))
    return result


def check_chapters(before: Chapter, edit: Edit, after: Sequence[Chapter]) -> None:
    """Prove the chapters made from ``before`` speak exactly its text minus the dropped lines.

    Raises:
        EditCheckError: if a kept line or the title changed, moved or went missing.
    """
    expected = ([before.title] if before.title else []) + [
        line for index, line in enumerate(edit.original) if index not in set(edit.dropped)
    ]
    spoken = [text for chapter in after for text in chapter.spoken_paragraphs()]
    if len(spoken) != len(expected) or not all(
        _same(got, want) for got, want in zip(spoken, expected, strict=True)
    ):
        raise EditCheckError(f"the chapters made from {before.title!r} don't match its text")


def block_text(block: Block) -> str:
    """A block of a book's layout as the judge reads it: one line, without footnote markers."""
    return plain(join_lines(block.lines))


def _as_furniture(block: Block) -> Block:
    """The block marked as page furniture (:attr:`Block.furniture`)."""
    return block if block.furniture else replace(block, furniture=True)


def raw_chapters_from(
    chapter: RawChapter, edit: Edit, furniture: Collection[int] = ()
) -> list[RawChapter]:
    """The chapters of a book's layout that one chapter becomes, judged block by block
    (``edit.original`` holds :func:`block_text` of each block). Dropped blocks are left out,
    and each chapter start begins a new chapter titled by its block's text; every other block
    is kept as it is, page, band and role included, so cleanup still sees the layout.

    The blocks at ``furniture`` (the page numbers and running headers cleanup finds in the
    book as read: :func:`tomecast.cleanup.find_furniture`) are marked as page furniture
    (:attr:`Block.furniture`), so cleanup still removes them whatever was left out around
    them: cleanup counts a running header as one only if it comes up on 3 pages or more, so
    one left out on some pages but not others would otherwise be read out on the rest."""
    dropped, starts = set(edit.dropped), set(edit.starts)
    parts: list[tuple[str, list[Block]]] = [(chapter.title, [])]
    for index, block in enumerate(chapter.blocks):
        if index in dropped:
            continue
        if index in starts:
            parts.append((edit.original[index], []))
        else:
            parts[-1][1].append(_as_furniture(block) if index in furniture else block)
    if not parts[0][0] and not parts[0][1]:
        parts.pop(0)
    return [RawChapter(title, tuple(blocks)) for title, blocks in parts]


def check_raw_chapters(
    before: RawChapter,
    edit: Edit,
    after: Sequence[RawChapter],
    furniture: Collection[int] = (),
) -> None:
    """Prove the layout's chapters made from ``before`` hold exactly its blocks minus the
    dropped ones, in order and unchanged, with the chapter starts' text as titles, and with
    the blocks at ``furniture`` marked as page furniture and otherwise unchanged (see
    :func:`raw_chapters_from`).

    Raises:
        EditCheckError: if a block or a title changed, moved or went missing.
    """
    dropped, starts = set(edit.dropped), set(edit.starts)
    if len(edit.original) != len(before.blocks):
        raise EditCheckError(f"the edit of {before.title!r} isn't one line per block")
    expected: list[str | Block] = [before.title] if before.title else []
    for index, block in enumerate(before.blocks):
        if index in starts:
            expected.append(edit.original[index])
        elif index not in dropped:
            expected.append(_as_furniture(block) if index in furniture else block)
    got: list[str | Block] = []
    for chapter in after:
        if chapter.title:
            got.append(chapter.title)
        got.extend(chapter.blocks)

    def matches(got: str | Block, want: str | Block) -> bool:
        if isinstance(want, Block):  # the very block, or a copy only marked as furniture
            return got is want or (want.furniture and got == want)
        return isinstance(got, str) and _same(got, want)

    same = len(got) == len(expected) and all(
        matches(a, b) for a, b in zip(got, expected, strict=True)
    )
    if not same:
        raise EditCheckError(f"the layout made from {before.title!r} doesn't match its blocks")


def judged_lines(book: Book) -> list[tuple[str, tuple[str, ...]]]:
    """Each chapter's title and the lines the judge reads in it: its paragraphs, or for a
    book with a layout (:attr:`Book.raw`), the text of each block of the layout."""
    if book.raw:
        return [
            (chapter.title, tuple(block_text(block) for block in chapter.blocks))
            for chapter in book.raw
        ]
    return [(chapter.title, chapter.paragraphs) for chapter in book.chapters]


def edge_ranges(book: Book, edges: int | None) -> list[list[range]]:
    """Which lines of each chapter to judge (:func:`judged_lines`): the first and last
    ``edges`` lines of the whole book, counted across chapters, or every line when ``edges``
    is None or the book is that short. Front matter, "About the author", previews of other
    books and the real start of chapter 1 are near the ends."""
    counts = [len(lines) for _, lines in judged_lines(book)]
    total = sum(counts)
    if edges is None or total <= 2 * edges:
        return [[range(count)] if count else [] for count in counts]
    result: list[list[range]] = []
    start = 0  # the chapter's first line, counted across the book
    for count in counts:
        parts: list[range] = []
        if start < edges:
            parts.append(range(0, min(count, edges - start)))
        tail = max(0, total - edges - start)
        if tail < count:
            if parts and parts[-1].stop >= tail:
                parts[-1] = range(parts[-1].start, count)
            else:
                parts.append(range(tail, count))
        result.append([part for part in parts if part])
        start += count
    return result


@dataclass(frozen=True, slots=True)
class _Unit:
    """One chapter as the judge reads it (:func:`judged_lines`), with what it knows of its
    lines."""

    title: str
    lines: tuple[str, ...]
    signs: tuple[str | None, ...]  # each line's sign of junk (:func:`junk_signs`)
    bars: Mapping[int, str]  # the lines where no chapter can start (:func:`start_bars`)
    furniture: frozenset[int]  # the blocks cleanup removes as page furniture


def _units(book: Book) -> list[_Unit]:
    """Each chapter the judge reads, with its lines' signs of junk and bars to a chapter
    start.

    The blocks cleanup removes as page numbers and running headers
    (:func:`tomecast.cleanup.find_furniture`) are left to it. They have no sign of junk, so
    they're never dropped (putting one back would change nothing: cleanup still removes it),
    and no chapter starts on one, so the model isn't asked about them at all. With the "page
    numbers" rule off, they're read, as the user asked.
    """
    on_pages: dict[int, set[int]] = {}
    for chapter, block in find_furniture(book.raw) if book.raw else ():
        on_pages.setdefault(chapter, set()).add(block)
    layout = layout_signs(book)
    units: list[_Unit] = []
    for number, (title, lines) in enumerate(judged_lines(book)):
        furniture = frozenset(on_pages.get(number, ()))
        signs = junk_signs(lines, title=title, layout=layout[number], pages=book.has_pages)
        units.append(
            _Unit(
                title,
                lines,
                tuple(None if index in furniture else sign for index, sign in enumerate(signs)),
                start_bars(lines, title=title, furniture=furniture),
                furniture,
            )
        )
    return units


def judge_book(
    book: Book,
    model: JsonModel,
    options: JudgeOptions | None = None,
    stats: Stats | None = None,
    progress: Callable[[int, int], None] | None = None,
    *,
    edges: int | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> JudgedBook:
    """Run the judge over the book and rebuild it from the edits. Run it on the book as its
    reader made it, before :func:`tomecast.cleanup.clean`.

    Each chapter is judged on its own, its paragraphs as the numbered lines. A book with a
    layout (:attr:`Book.raw`) is judged on its layout, one line per block, and the edits
    are made there: :func:`tomecast.cleanup.clean` rebuilds such a book's chapters from its
    layout, so edits made only to ``chapters`` would be lost. Its ``chapters`` are then
    rebuilt from the edited layout, as its reader builds them. Page numbers and running
    headers are found across the whole book's layout (:func:`layout_signs`); those cleanup
    removes anyway aren't asked about, and stay page furniture in the judged layout
    (:func:`raw_chapters_from`). The reader's :attr:`Book.warnings` are kept.

    The judged book must never be worse, once cleaned, than the book cleaned by the rules
    alone. A chapter start splits a chapter, and cleanup leaves out short sections before
    the first numbered chapter as front matter, so a start in the wrong place (on a
    speaker's name in a verse play, say) could make cleanup leave out real text; and an edit
    can change what cleanup finds, so that it reads out what it would have left out (a
    contents list split into chapters, or with only some of its lines left out, may no
    longer read as one). So the edits are cleaned with every rule on, and:

    - if the judged book reads out a word more often than the rules alone do, where the
      rules alone leave it out, the edits in the chapters that text is in are taken back:
      their chapter starts (refused with :data:`START_READS_JUNK`), then their drops
      (:data:`DROP_READS_JUNK`), or every chapter's if that can't be told;
    - if the judged book speaks a word less often than the rules alone do, beyond the words
      of the lines it dropped, and the same book with no chapter starts does too, the drops
      did it: leaving a line out changes the section cleanup's front matter finder judges
      (an opening section can fall under its word count, or a book stop reading as all
      front matter), so it can leave out real text. The drops in the chapters that held the
      lost text are taken back (refused with :data:`DROP_LOSES_TEXT`), and then all of them
      if that isn't enough;
    - if any word the book would have spoken without the chapter starts isn't spoken with
      them, the starts in the chapters that lost it are taken back (refused with
      :data:`START_LOSES_TEXT`), and then all of them if that isn't enough. So is every
      start, if the book still speaks a word less often than the rules alone do, and that
      can't be put down to the drops or to the starts in some chapters.

    With ``edges``, only the first and last ``edges`` lines of the book are judged (see
    :func:`edge_ranges`); the rest are kept as they are. Every result is checked
    (:func:`check_edit`, and :func:`check_chapters` or :func:`check_raw_chapters`) before
    it's used. ``progress`` is called with the chapters done and the total after each
    chapter, and ``cancelled`` before each request: when it returns True, the pass stops as
    if the model had (:attr:`JudgedBook.stopped`). It's also checked while the edits are
    checked against cleanup; a stop then keeps none of them (the book as it was read).

    The AI pass never stops the conversion: if the model keeps timing out or stops working,
    the chapters judged so far keep their edits, the rest are kept as they were, and
    :attr:`JudgedBook.stopped` says why.
    """
    options = options or JudgeOptions()
    stats = stats if stats is not None else Stats()  # one for the book: timeouts add up
    units = _units(book)
    found_verdicts: list[dict[int, Verdict]] = []
    stopped: str | None = None
    for number, (unit, parts) in enumerate(zip(units, edge_ranges(book, edges), strict=True)):
        verdicts: dict[int, Verdict] = {}
        for part in parts:
            if stopped is None and cancelled is not None and cancelled():
                stopped = "The AI pass was stopped."
            if stopped is not None:
                break
            try:
                found = judge_lines(
                    unit.lines[part.start : part.stop],
                    model,
                    options,
                    stats,
                    signs=unit.signs[part.start : part.stop],
                    bars={index - part.start for index in unit.bars if index in part},
                    cancelled=cancelled,
                )
            except JudgeStopped as error:
                stopped = str(error)
                found = error.verdicts
            verdicts.update({part.start + index: verdict for index, verdict in found.items()})
        found_verdicts.append(verdicts)
        if progress is not None:
            progress(number + 1, len(units))
    try:
        # A stop while the model was asked has been heard: the edits made so far are kept.
        judged, edits = _rebuild(
            book, found_verdicts, options, units, cancelled if stopped is None else None
        )
    except JudgeStopped as error:  # stopped while the edits were checked: none are kept
        stopped = str(error)
        found_verdicts = [{} for _ in units]
        judged, edits = _build(book, units, found_verdicts, options, {}, {})
    return JudgedBook(judged, edits, stopped, book, tuple(found_verdicts), options)


def _spoken_words(
    result: CleanupResult, headings_alone: frozenset[str] = frozenset()
) -> tuple[Counter[str], Counter[str]]:
    """Every word a cleaned book speaks, with how many times, and the words of the headings
    cleanup left out with nothing under them that may go unspoken (``headings_alone``,
    stripped): a heading the book already had ("Contents" over a list that was dropped),
    or a line with a sign of junk, which could have been dropped. Any other line the model
    made a heading that's left alone ("Richard Sympson.", a signature the model took for a
    heading, that cleanup then left out as front matter) is the book's text."""
    chapters = result.book.chapters
    spoken = Counter(
        word
        for index in result.kept
        for paragraph in chapters[index].spoken_paragraphs()
        for word in paragraph.split()
    )
    headings = Counter(
        word
        for index in result.skipped
        if not chapters[index].paragraphs and chapters[index].title.strip() in headings_alone
        for word in chapters[index].title.split()
    )
    return spoken, headings


_MATTER = frozenset(Matter)


def _left_out(result: CleanupResult) -> set[str]:
    """Everything a cleaned book leaves out, stripped: the paragraphs and titles of the
    sections cleanup skipped (front and back matter), and what its rules removed from the
    rest (page numbers and running headers, captions, footnotes, web addresses…)."""
    chapters = result.book.chapters
    texts = {
        text.strip() for index in result.skipped for text in chapters[index].spoken_paragraphs()
    }
    texts.update(removal.text.strip() for removal in result.removed if removal.rule not in _MATTER)
    return texts


def _build(
    book: Book,
    units: Sequence[_Unit],
    verdicts: Sequence[Mapping[int, Verdict]],
    options: JudgeOptions,
    starts_back: Mapping[int, str],
    drops_back: Mapping[int, str],
) -> tuple[Book, tuple[Edit, ...]]:
    """Make and check the edits, with the chapter starts in the chapters (by number) in
    ``starts_back``, and the drops in those in ``drops_back``, taken back: refused, with the
    reason each maps to.

    Every chapter start (or drop) the model gave in such a chapter is taken back, not only
    those the guards let through the first time: a guard can depend on another verdict (a
    drop under a chapter start is the chapter's name, so it's refused), so with one taken
    back, another could pass that didn't before. Each time a chapter's edits are taken back,
    that chapter then has none of that kind left, so :func:`_rebuild` always ends."""
    chapters: list[Chapter] = []
    layout: list[RawChapter] = []
    edits: list[Edit] = []
    for number, unit in enumerate(units):
        found = verdicts[number] if number < len(verdicts) else {}
        edit = apply_verdicts(
            unit.lines, found, options, title=unit.title, signs=unit.signs, bars=unit.bars
        )
        back = {
            index: starts_back[number] if verdict is Verdict.CHAPTER_START else drops_back[number]
            for index, verdict in found.items()
            if (verdict is Verdict.CHAPTER_START and number in starts_back)
            or (verdict is Verdict.DROP and number in drops_back)
        }
        if back:
            # A line the guards refused the first time keeps the guards' reason; a line
            # they let through is refused with the reason it's taken back.
            guarded = [refusal for refusal in edit.refused if refusal.line in back]
            taken_back = [
                Refusal(index, found[index], reason)
                for index, reason in back.items()
                if index in edit.starts or index in edit.dropped
            ]
            kept = {index: verdict for index, verdict in found.items() if index not in back}
            edit = apply_verdicts(
                unit.lines, kept, options, title=unit.title, signs=unit.signs, bars=unit.bars
            )
            refused = sorted(
                [*edit.refused, *guarded, *taken_back], key=lambda refusal: refusal.line
            )
            edit = replace(edit, refused=tuple(refused))
        if book.raw:
            made_raw = raw_chapters_from(book.raw[number], edit, unit.furniture)
            check_raw_chapters(book.raw[number], edit, made_raw, unit.furniture)
            layout.extend(made_raw)
        else:
            made = chapters_from(book.chapters[number], edit)
            check_chapters(book.chapters[number], edit, made)
            chapters.extend(made)
        edits.append(edit)
    judged = Book(
        title=book.title,
        authors=book.authors,
        language=book.language,
        chapters=tuple(chapters),
        cover=book.cover,
        raw=tuple(layout),
        warnings=book.warnings,  # what the reader couldn't read is still said
    )
    if book.raw:
        # The chapters as found, from the edited layout: what the PDF reader makes.
        found_chapters = clean(judged, CleanupOptions.keep_everything()).book.chapters
        judged = replace(judged, chapters=found_chapters)
    return judged, tuple(edits)


def _rebuild(
    book: Book,
    verdicts: Sequence[Mapping[int, Verdict]],
    options: JudgeOptions,
    units: Sequence[_Unit] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> tuple[Book, tuple[Edit, ...]]:
    """Make the edits, taking back those that make the book, cleaned with every rule on,
    read out what the rules alone leave out, drops that make it leave out text the rules
    alone read, or chapter starts that make it leave out text it reads without them (see
    :func:`judge_book`).

    Each round takes back a kind of edit (starts or drops) in at least one more chapter
    (:func:`_build` takes back all of them), so it ends after at most two rounds a chapter.
    A round that takes back nothing new would be a bug: it raises :class:`EditCheckError`
    rather than loop, and the pass's edits are thrown away. ``cancelled`` is checked before
    each round: when it returns True, this raises :class:`JudgeStopped`."""
    units = _units(book) if units is None else units
    starts_back: dict[int, str] = {}
    drops_back: dict[int, str] = {}
    judged, edits = _build(book, units, verdicts, options, starts_back, drops_back)
    if not any(edit.starts or edit.dropped for edit in edits):
        return judged, edits  # the book as it was
    rules = clean(book)
    rules_spoken, _ = _spoken_words(rules)
    rules_left_out = _left_out(rules)
    left_out_words = {word for text in rules_left_out for word in text.split()}
    headings_alone = frozenset(
        {unit.title.strip() for unit in units}
        | {
            line.strip()
            for unit in units
            for line, sign in zip(unit.lines, unit.signs, strict=True)
            if sign is not None
        }
    )
    # The book with no chapter starts, by the chapters with drops taken back.
    baselines: dict[frozenset[int], _Cleaned] = {}

    def baseline() -> _Cleaned:
        key = frozenset(drops_back)
        if key not in baselines:
            every = dict.fromkeys(range(len(units)), START_LOSES_TEXT)
            made, made_edits = _build(book, units, verdicts, options, every, drops_back)
            baselines[key] = _Cleaned.of(clean(made), made_edits, headings_alone)
        return baselines[key]

    while True:
        if cancelled is not None and cancelled():
            raise JudgeStopped("The AI pass was stopped.", {})
        taken = (set(starts_back), set(drops_back))
        result = clean(judged)
        cleaned = _Cleaned.of(result, edits, headings_alone)
        spoken, headings = cleaned.spoken, cleaned.headings
        if any(word in left_out_words for word in spoken - rules_spoken):
            # It reads out what the rules alone leave out: take back the edits around it.
            culprits = _junk_culprits(rules, rules_left_out, result, units, edits)
            if not culprits:  # it can't be told where from: every edit could be
                culprits = [
                    number for number, edit in enumerate(edits) if edit.starts or edit.dropped
                ]
            with_starts = [number for number in culprits if edits[number].starts]
            if with_starts:
                starts_back.update(dict.fromkeys(with_starts, START_READS_JUNK))
            elif culprits:
                drops_back.update(dict.fromkeys(culprits, DROP_READS_JUNK))
            else:
                raise EditCheckError("the book as read reads out what the rules leave out")
        elif cleaned.lost(rules_spoken):
            # It leaves out what the rules alone speak, beyond the lines it dropped: take back
            # the drops if they do it alone, else the starts.
            alone = baseline() if any(edit.starts for edit in edits) else cleaned
            if alone.lost(rules_spoken):
                culprits = _drop_culprits(alone, rules_spoken, units)
                drops_back.update(dict.fromkeys(culprits, DROP_LOSES_TEXT))
            else:  # the starts do it, here or with the drops
                culprits = _culprits(result, units, edits) or [
                    number for number, edit in enumerate(edits) if edit.starts
                ]
                starts_back.update(dict.fromkeys(culprits, START_LOSES_TEXT))
        elif any(edit.starts for edit in edits) and result.skipped:
            if not baseline().spoken - spoken - headings:
                return judged, edits
            culprits = _culprits(result, units, edits) or [
                number for number, edit in enumerate(edits) if edit.starts
            ]
            starts_back.update(dict.fromkeys(culprits, START_LOSES_TEXT))
        else:
            return judged, edits
        if (set(starts_back), set(drops_back)) == taken:
            raise EditCheckError("the AI pass's edits couldn't be settled")
        judged, edits = _build(book, units, verdicts, options, starts_back, drops_back)


@dataclass(frozen=True, slots=True)
class _Cleaned:
    """A judged book, cleaned with every rule on: the words it speaks (:func:`_spoken_words`),
    and the words of the lines it dropped."""

    result: CleanupResult
    edits: tuple[Edit, ...]
    spoken: Counter[str]
    headings: Counter[str]  # the words of headings left alone that may go unspoken
    dropped: Counter[str]

    @classmethod
    def of(
        cls, result: CleanupResult, edits: Sequence[Edit], headings_alone: frozenset[str]
    ) -> _Cleaned:
        spoken, headings = _spoken_words(result, headings_alone)
        dropped = Counter(
            word
            for edit in edits
            for index in edit.dropped
            for word in edit.original[index].split()
        )
        return cls(result, tuple(edits), spoken, headings, dropped)

    def lost(self, rules_spoken: Counter[str]) -> Counter[str]:
        """The words the rules alone speak that this book speaks fewer times, beyond the
        words of the lines it dropped and of headings left alone.

        Cleanup can take a web address out of a line and leave the marks around it: the
        rules alone read ".]" where a reference list's line was
        "https://doi.org/10.1093/biosci/biz045.]". Marks with no letter or digit that are
        part of a dropped word are that line's, so they aren't lost."""
        lost = rules_spoken - self.spoken - self.headings - self.dropped
        for token in [token for token in lost if not any(char.isalnum() for char in token)]:
            pieces = sum(count for word, count in self.dropped.items() if token in word)
            lost[token] -= min(lost[token], pieces)
        return +lost


def _drop_culprits(
    cleaned: _Cleaned, rules_spoken: Counter[str], units: Sequence[_Unit]
) -> list[int]:
    """The chapters (as in ``cleaned.edits``) whose drops to take back when ``cleaned``
    leaves out text the rules alone speak: those with drops whose title or lines are in a
    section cleanup left out that holds a word lost, or every chapter with drops if none
    is. A drop can make cleanup leave out a section other than its own (the book no longer
    reads as all front matter), so a chapter's text may be lost when another's drop did it;
    each round takes back the drops in at least one more chapter, so this always ends."""
    lost = cleaned.lost(rules_spoken)
    chapters = cleaned.result.book.chapters
    left_out: set[str] = set()
    for index in cleaned.result.skipped:
        texts = [chapters[index].title, *chapters[index].paragraphs]
        if any(word in lost for text in texts for word in text.split()):
            left_out.update(text.strip() for text in texts)
    with_drops = [number for number, edit in enumerate(cleaned.edits) if edit.dropped]
    found = [
        number
        for number in with_drops
        if units[number].title.strip() in left_out
        or any(line.strip() in left_out for line in units[number].lines)
    ]
    return found or with_drops


def _culprits(result: CleanupResult, units: Sequence[_Unit], edits: Sequence[Edit]) -> list[int]:
    """The chapters (as in ``edits``) with chapter starts whose text cleanup left out: a
    section left out has their title, a start's heading or one of their lines."""
    left_out: set[str] = set()
    for index in result.skipped:
        chapter = result.book.chapters[index]
        left_out.add(chapter.title.strip())
        left_out.update(paragraph.strip() for paragraph in chapter.paragraphs)
    return [
        number
        for number, (unit, edit) in enumerate(zip(units, edits, strict=True))
        if edit.starts
        and (unit.title.strip() in left_out or any(line.strip() in left_out for line in unit.lines))
    ]


def _junk_culprits(
    rules: CleanupResult,
    rules_left_out: set[str],
    result: CleanupResult,
    units: Sequence[_Unit],
    edits: Sequence[Edit],
) -> list[int]:
    """The chapters (as in ``edits``) with edits that hold a line the judged book
    (``result``) reads out more often than the rules alone (``rules``) do, and that the
    rules alone leave out (``rules_left_out``, :func:`_left_out`): an entry of a contents
    list made a chapter's title, say. A line that's in one chapter only points at it, so if
    any do, only the chapters they're in are given: the same short line can be in a
    contents list and in the text ("30 B.C. to 641 A.D."), and a chapter's starts shouldn't
    be taken back for a list elsewhere."""

    def read(cleaned: CleanupResult) -> Counter[str]:
        chapters = cleaned.book.chapters
        return Counter(
            text.strip() for index in cleaned.kept for text in chapters[index].spoken_paragraphs()
        )

    junk = {line for line in read(result) - read(rules) if line in rules_left_out}
    owners: dict[str, set[int]] = {}
    for number, unit in enumerate(units):
        for text in (unit.title, *unit.lines):
            if text.strip() in junk:
                owners.setdefault(text.strip(), set()).add(number)
    edited = {number for number, edit in enumerate(edits) if edit.starts or edit.dropped}
    alone = {number for found in owners.values() if len(found) == 1 for number in found}
    return sorted((alone & edited) or {n for found in owners.values() for n in found} & edited)
