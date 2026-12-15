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
  only counts on a line that is plainly junk on its own: a page number ("12", "xiv"), a line
  with no words ("* * *"), the heading of a contents list or a list of illustrations, an
  entry in one ("I. Down the Rabbit-Hole 1", in a list under such a heading), a running
  header with the page's own number at the top or bottom of the page, in a book laid out in
  pages ("THE POOL OF TEARS 13"), an editor's note in brackets ("[Illustration:" and the
  lines inside it), or an ebook producer's note in the words producers use ("Transcriber's
  note", "Project Gutenberg", "Produced by"). The model decides which of those really are
  junk; on every other line, a "drop" is refused. A line of real text can look like junk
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
  unless the rules read it as a heading ("II").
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
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from tomecast.book import MARKER_END, MARKER_START, Block, Book, Chapter, RawChapter
from tomecast.cleanup import (
    NUMBER_PATTERN,
    CleanupOptions,
    clean,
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
them up to the closing "]"; transcriber's or scanner's notes; decorative lines like \
"* * *"; a footnote number alone on a line.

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
        "Rabbit with pink eyes ran close by her.",
        Verdict.KEEP,
    ),
    ("[Illustration:", Verdict.DROP),
    ("The White Rabbit", Verdict.DROP),
    ("]", Verdict.DROP),
    ("2", Verdict.DROP),
    ("Down, down, down.", Verdict.KEEP),
    ("* * * * *", Verdict.DROP),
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


def can_change(line: str, sign: str | None, options: JudgeOptions) -> bool:
    """Whether the guards could let the model change this line, so it's worth asking about:
    a short line with a sign of junk that doesn't read as a sentence (it could be dropped),
    or a short line that could be a heading (it could start a chapter). ``sign`` is the
    line's sign of junk (:func:`junk_signs`). Every other line is kept without asking."""
    if not line.strip() or words(line) > max(options.max_drop_words, options.max_heading_words):
        return False
    could_drop = (
        sign is not None
        and words(line) <= options.max_drop_words
        and not (options.keep_sentences and looks_like_sentence(line))
    )
    return could_drop or (words(line) <= options.max_heading_words and _start_refusal(line) is None)


@dataclass(frozen=True, slots=True)
class Request:
    """One request: the run of lines shown, and the lines in it the model labels."""

    shown: range  # 0-based indices into the lines
    asked: tuple[int, ...]  # 0-based indices into the lines, all in ``shown``, ascending


def requests(
    lines: Sequence[str], options: JudgeOptions, signs: Sequence[str | None] | None = None
) -> list[Request]:
    """Group the lines worth asking about (:func:`can_change`) into requests.

    Lines asked about together span at most ``window_lines`` lines, and are close enough that
    their context runs together; each request shows ``context_lines`` lines before and after
    them. Every line worth asking about is asked about exactly once, in order. ``signs`` are
    the lines' signs of junk (worked out from the lines alone when not given).
    """
    signs = junk_signs(lines) if signs is None else signs
    asked = [index for index, line in enumerate(lines) if can_change(line, signs[index], options)]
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
    return junk_signs([line for line, _ in EXAMPLE], headers={len(EXAMPLE) - 1})


def _example(options: JudgeOptions) -> list[dict[str, str]]:
    """The worked example as a user message and the assistant's answer."""
    lines = [line for line, _ in EXAMPLE]
    signs = example_signs()
    asked = [i for i, line in enumerate(lines) if can_change(line, signs[i], options)]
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


# The first word of an editor's note in brackets, rather than the book's own text.
_EDITORS_NOTE = re.compile(
    r"(?:illustration|frontispiece|copyright|transcriber|footnote|sidenote|note|pg|page|blank|"
    r"editor|greek|hebrew|arabic|music|image|picture|plate|figure|fig)\b",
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
NO_WORDS = "a line with no words"
CONTENTS_HEADING = "the heading of a contents list"
CONTENTS_ENTRY = "an entry in a contents list"
RUNNING_HEADER = "a running header with a page number"
EDITORS_NOTE = "an editor's note in brackets"
INSIDE_NOTE = "a line inside an editor's note in brackets"
PRODUCERS_NOTE = "an ebook producer's note"

# A page number on its own: "12", "xiv", "- 12 -", "Page 12", "p. 12", "[12]", "Page 3 of 9".
_PAGE_LINE = re.compile(
    rf"^[\s\-\u2013\u2014(\[|]*(?:(?i:page)\s+|[Pp]\.\s*)?{_PAGE_FIGURE}"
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
# "End of Project Gutenberg's …", "Produced by …", "This ebook is …", a copyright line
# ("Copyright, 1916,", "© 1925 by …"), "All rights reserved", an ISBN, or a web address on its
# own. Only these phrases count: "THE GUTENBERG BIBLE", "My Ebook Diary" and "Copyright is
# theft, he cried" are the book's own text.
_PRODUCERS_NOTE = re.compile(
    r"project\s+gutenberg|gutenberg(?:-tm|['\u2019]?s?\s+e-?(?:book|text))|"
    r"transcriber['\u2019]?s?['\u2019]?\s+notes?\b|scanner['\u2019]?s?['\u2019]?\s+notes?\b|"
    r"^\W*(?:produced|scanned)\s+by\b|\be-?text\s+prepared\s+by\b|distributed\s+proof-?read|"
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


def contents_entries(lines: Sequence[str], *, title: str = "") -> frozenset[int]:
    """The lines that are entries in a contents list or a list of illustrations.

    A line reads as an entry if it's words and a page number (:func:`looks_like_contents_entry`),
    but so do lines of real text: "Monday, March 12", "Harvard 12", "The clock struck 12". So
    an entry only counts if it has dot leaders ("Preface .... xi"), or if it's in a list
    under a contents heading. A list is entries with at most 2 lines between each one and
    the next, no sentence or chapter heading among those lines, and page numbers that never
    go down (roman numerals before figures). It must start right under a contents heading
    ("CONTENTS", "List of Illustrations", or the chapter's title), with only "PAGE" or page
    numbers between, or have at least 3 entries and start within 2 lines of one.
    """
    texts = [plain(line).strip() for line in lines]
    entries = [index for index, text in enumerate(texts) if looks_like_contents_entry(text)]
    found = {index for index in entries if _LEADERS.search(texts[index])}
    runs: list[list[int]] = []
    for index in entries:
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
    headings = [index for index, text in enumerate(texts) if heads_a_list(text)]
    for run in runs:
        start = run[0]
        heading = max(
            (index for index in headings if index < start),
            default=-1 if heads_a_list(title) else None,  # the chapter's title heads the list
        )
        if heading is None or start - heading - 1 > _LIST_GAP:
            continue
        if len(run) >= _LONG_LIST or all(_filler(text) for text in texts[heading + 1 : start]):
            found.update(run)
    return frozenset(found)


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


def running_headers(book: Book) -> tuple[frozenset[int], ...]:
    """For each chapter the judge reads (:func:`judged_lines`), the lines that are running
    headers or footers with a page number ("THE POOL OF TEARS 13", "14 THE POOL OF TEARS").

    Only a book laid out in pages (:attr:`Book.has_pages`) has them: in an EPUB, a line like
    "Monday, March 12" that comes up again and again is the book's own text. A block of the
    layout counts if it's at the top or bottom of its page (the first or last block on it,
    or set apart in a band), it has more than one word besides its number ("Day 3" is a
    heading), and its words come up at least 3 times at the top or bottom of a page with a
    number that goes up with the page, the same way each time: the page's own number.
    """
    if not book.has_pages:
        return tuple(frozenset() for _ in judged_lines(book))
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
                continue  # a paragraph, not a running header
            found_number = _header_number(text)
            key = header_key(text)
            if found_number is None or len(key.split()) < 2:
                continue
            kind, number = page_value(found_number)
            groups.setdefault((key, kind, number - block.page), []).append(place)
    found = {
        place for places in groups.values() if len(places) >= _HEADER_REPEATS for place in places
    }
    return tuple(
        frozenset(block for chapter, block in found if chapter == index)
        for index in range(len(book.raw))
    )


def junk_signs(
    lines: Sequence[str], *, title: str = "", headers: Collection[int] = frozenset()
) -> tuple[str | None, ...]:
    """For each line, what marks it as junk a narrator skips, or None if nothing does.

    Only a line with a sign may be dropped (the model decides whether it really is junk), and
    then only if no other guard keeps it. The signs: a page number ("12", "xiv", "[12]"); a
    line with no letters or figures ("* * *", "]"); the heading of a contents list or a list
    of illustrations; an entry in one (:func:`contents_entries`); a running header with a
    page number (``headers``, found by :func:`running_headers`: only a book laid out in pages
    has them); an editor's note in brackets ("[Illustration]", "[_Copyright 1894 by George
    Allen._]"), and the lines inside one that's split over lines, up to its "]"; and an
    ebook producer's or transcriber's note, in the words they use ("Transcriber's Note",
    "Project Gutenberg", "Produced by").

    ``title`` is the title of the chapter the lines are in: when it's "Contents", the entries
    at the top of the chapter are in a contents list. ``headers`` are the indices of the
    lines that are running headers.
    """
    texts = [plain(line).strip() for line in lines]
    entries = contents_entries(texts, title=title)
    signs: list[str | None] = []
    for index, text in enumerate(texts):
        if not text:
            sign = None
        elif _PAGE_LINE.match(text):
            sign = PAGE_NUMBER
        elif not any(char.isalnum() for char in text):
            sign = NO_WORDS
        elif _CONTENTS_HEADING.match(text):
            sign = CONTENTS_HEADING
        elif _note_opens(text):
            sign = EDITORS_NOTE
        elif _PRODUCERS_NOTE.search(text):
            sign = PRODUCERS_NOTE
        elif index in entries:
            sign = CONTENTS_ENTRY
        elif index in headers:
            sign = RUNNING_HEADER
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


def _start_refusal(line: str) -> str | None:
    """Why a chapter can't start at this line, or None if it can (length aside)."""
    if not line.strip():
        return "a blank line can't be a heading"
    if looks_like_signature(line):
        # The text under a signature isn't a chapter: a new one there would make a short
        # section that cleanup could leave out as front matter, like the poem after the
        # preface's "—Thomas Wentworth Higginson".
        return "it looks like a signature"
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
) -> tuple[dict[int, Verdict], list[Refusal]]:
    """Refuse the verdicts that could lose real text or make a bad chapter. Refused lines
    are kept as they are. ``title`` is the chapter title the lines come under, if any, and
    ``signs`` the lines' signs of junk (:func:`junk_signs`, worked out from the lines alone
    when not given)."""
    signs = junk_signs(lines, title=title) if signs is None else signs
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
) -> Edit:
    """Make the edits: leave out dropped lines and split at chapter starts.

    The verdicts go through :func:`guard` first, and the result through :func:`check_edit`,
    so this never returns an edit that changes a kept line. ``title`` is the chapter title
    the lines come under, if any: a chapter start on the first line would only repeat it,
    so it's refused. ``signs`` are the lines' signs of junk (:func:`junk_signs`, worked out
    from the lines alone when not given).
    """
    options = options or JudgeOptions()
    original = tuple(lines)
    signs = tuple(junk_signs(original, title=title) if signs is None else signs)
    if len(signs) != len(original):
        raise ValueError(f"{len(signs)} signs for {len(original)} lines")
    allowed, refused = guard(original, verdicts, options, title=title, signs=signs)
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
) -> dict[int, Verdict]:
    """Ask the model about the lines worth asking about, a request at a time (see
    :func:`requests`). Returns its verdicts by 0-based index (unguarded:
    :func:`apply_verdicts` applies the guards). Lines it isn't asked about are kept.
    ``signs`` are the lines' signs of junk (:func:`junk_signs`, worked out from the lines
    alone when not given).

    A request whose replies keep failing, or that times out, gets no verdicts, so its lines
    are kept, and the next request is asked.

    Raises:
        JudgeStopped: after :attr:`JudgeOptions.max_timeouts` timeouts in a row, or if the
            model stops working. It carries the verdicts so far.
    """
    options = options or JudgeOptions()
    stats = stats if stats is not None else Stats()
    verdicts: dict[int, Verdict] = {}
    timeouts_in_a_row = 0
    for request in requests(lines, options, signs):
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
                timeouts_in_a_row += 1
                if timeouts_in_a_row >= options.max_timeouts:
                    raise JudgeStopped(
                        f"The AI pass stopped: the model took too long {timeouts_in_a_row} "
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
            timeouts_in_a_row = 0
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
class JudgedBook:
    """A book after the judge, with each chapter's edit (in the original chapter order: the
    chapters of :attr:`Book.raw` for a book with a layout).

    ``stopped`` is set, to a message for the user, when the AI pass stopped early; the
    chapters it didn't reach are as they were.
    """

    book: Book
    edits: tuple[Edit, ...]
    stopped: str | None = None

    @property
    def dropped(self) -> int:
        return sum(len(edit.dropped) for edit in self.edits)

    @property
    def refused(self) -> int:
        return sum(len(edit.refused) for edit in self.edits)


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


def raw_chapters_from(chapter: RawChapter, edit: Edit) -> list[RawChapter]:
    """The chapters of a book's layout that one chapter becomes, judged block by block
    (``edit.original`` holds :func:`block_text` of each block). Dropped blocks are left out,
    and each chapter start begins a new chapter titled by its block's text; every other block
    is kept as it is, page, band and role included, so cleanup still sees the layout."""
    dropped, starts = set(edit.dropped), set(edit.starts)
    parts: list[tuple[str, list[Block]]] = [(chapter.title, [])]
    for index, block in enumerate(chapter.blocks):
        if index in dropped:
            continue
        if index in starts:
            parts.append((edit.original[index], []))
        else:
            parts[-1][1].append(block)
    if not parts[0][0] and not parts[0][1]:
        parts.pop(0)
    return [RawChapter(title, tuple(blocks)) for title, blocks in parts]


def check_raw_chapters(before: RawChapter, edit: Edit, after: Sequence[RawChapter]) -> None:
    """Prove the layout's chapters made from ``before`` hold exactly its blocks minus the
    dropped ones, in order and unchanged, with the chapter starts' text as titles.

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
            expected.append(block)
    got: list[str | Block] = []
    for chapter in after:
        if chapter.title:
            got.append(chapter.title)
        got.extend(chapter.blocks)
    same = len(got) == len(expected) and all(
        (a is b) if isinstance(a, Block) else (isinstance(b, str) and _same(a, b))
        for a, b in zip(got, expected, strict=True)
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


def judge_book(
    book: Book,
    model: JsonModel,
    options: JudgeOptions | None = None,
    stats: Stats | None = None,
    progress: Callable[[int, int], None] | None = None,
    *,
    edges: int | None = None,
) -> JudgedBook:
    """Run the judge over the book and rebuild it from the edits. Run it on the book as its
    reader made it, before :func:`tomecast.cleanup.clean`.

    Each chapter is judged on its own, its paragraphs as the numbered lines. A book with a
    layout (a PDF) is judged on its layout (:attr:`Book.raw`), one line per block, and the
    edits are made there: :func:`tomecast.cleanup.clean` rebuilds such a book's chapters
    from its layout, so edits made only to ``chapters`` would be lost. Its ``chapters`` are
    then rebuilt from the edited layout, as its reader builds them. Running headers are
    found across the whole book's layout (:func:`running_headers`). The reader's
    :attr:`Book.warnings` are kept.

    With ``edges``, only the first and last ``edges`` lines of the book are judged (see
    :func:`edge_ranges`); the rest are kept as they are. Every result is checked
    (:func:`check_edit`, and :func:`check_chapters` or :func:`check_raw_chapters`) before
    it's used.

    The AI pass never stops the conversion: if the model keeps timing out or stops working,
    the chapters judged so far keep their edits, the rest are kept as they were, and
    :attr:`JudgedBook.stopped` says why.
    """
    options = options or JudgeOptions()
    units = judged_lines(book)
    headers = running_headers(book)
    chapters: list[Chapter] = []
    layout: list[RawChapter] = []
    edits: list[Edit] = []
    stopped: str | None = None
    for number, ((title, lines), parts) in enumerate(
        zip(units, edge_ranges(book, edges), strict=True)
    ):
        signs = junk_signs(lines, title=title, headers=headers[number])
        verdicts: dict[int, Verdict] = {}
        for part in parts:
            if stopped is not None:
                break
            try:
                found = judge_lines(
                    lines[part.start : part.stop],
                    model,
                    options,
                    stats,
                    signs=signs[part.start : part.stop],
                )
            except JudgeStopped as error:
                stopped = str(error)
                found = error.verdicts
            verdicts.update({part.start + index: verdict for index, verdict in found.items()})
        edit = apply_verdicts(lines, verdicts, options, title=title, signs=signs)
        if book.raw:
            made_raw = raw_chapters_from(book.raw[number], edit)
            check_raw_chapters(book.raw[number], edit, made_raw)
            layout.extend(made_raw)
        else:
            made = chapters_from(book.chapters[number], edit)
            check_chapters(book.chapters[number], edit, made)
            chapters.extend(made)
        edits.append(edit)
        if progress is not None:
            progress(number + 1, len(units))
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
    return JudgedBook(judged, tuple(edits), stopped)
