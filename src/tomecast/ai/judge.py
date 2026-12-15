"""Judgment calls by a small local model: which lines to drop and where chapters start.

The model never writes book text. It sees numbered lines and answers with **one label per
line**, as JSON that llama.cpp forces into a fixed schema::

    {"labels": ["drop", "chapter_start", "keep", "keep", "drop"]}

The grammar allows exactly as many labels as there are lines, each one of ``keep``, ``drop``
and ``chapter_start``, so the model has to decide on every line. (An earlier version asked
for the numbers of the lines to drop; LFM3-1.7B then named every line.) The app then makes
the edits itself (:func:`apply_verdicts`) and checks the result (:func:`check_edit`): every
kept line must be byte-for-byte the line it was, in the same order, and the only lines
missing must be the ones dropped. So a model mistake can at worst drop a whole line, and the
guards below limit which lines it may drop:

- **Only short lines can be dropped.** A drop on a line longer than
  :attr:`JudgeOptions.max_drop_words` words is refused (the line is kept) and reported. Page
  numbers, running headers, contents entries and footnote markers are short; a paragraph of
  the story is not. So the worst a confused model can do is drop a short line.
- **Sentences are never dropped**, however short: a line with lowercase letters that ends like
  a sentence or a piece of one (".", "!", "?", "…", ",", ":", ";", a dash, maybe inside
  quotes), or opens with a quotation mark, such as "“Yes.”" or "“But your client—”", is
  kept (:func:`looks_like_sentence`). Junk rarely looks like that: page numbers and contents
  entries end in a number, running headers have no punctuation, and notes like
  "[Illustration]" end in a bracket.
- **Chapter headings are never dropped**: a line the cleanup rules read as a chapter heading
  ("CHAPTER II.", "I. A SCANDAL IN BOHEMIA") is kept, since its words are spoken as the
  chapter's title (:func:`looks_like_heading`).
- **Only short headings can start a chapter.** A chapter start is refused on a blank line, a
  long line, a line that reads as a sentence, and a contents entry (a title followed by a page
  number, such as "Heading to Chapter IV. 18").
- **Anything unexpected keeps the text.** A reply that isn't valid JSON or has the wrong
  number of labels is asked again, then that window of lines is left as it was. A request
  that takes too long is given up and its window kept (:func:`request_timeout`); if that
  keeps happening, or the model stops, the AI pass stops (:class:`JudgeStopped`) and the
  book is converted without it.

Long lines are shortened in the prompt (:attr:`JudgeOptions.preview_chars`), which keeps the
prompt small, but the edits are always made on the full, original lines.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from tomecast.book import Book, Chapter
from tomecast.cleanup import (
    NUMBER_PATTERN,
    is_chapter_heading,
    is_numbered_chapter,
    is_page_number,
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
    window_lines: int = 40  # lines per request
    window_chars: int = 7_000  # and at most this many prompt characters of lines per request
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


@dataclass(slots=True)
class Stats:
    """Totals over every request, for the speed tests and the time limits."""

    requests: int = 0
    failed_windows: int = 0  # windows kept as they were: bad replies or a timeout
    timeouts: int = 0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prompt_ms: float = 0.0
    generated_ms: float = 0.0
    errors: list[str] = field(default_factory=list)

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
You prepare books for audiobook narration. You get numbered lines from a book. Label every \
line with one word, in order.

keep: the book's own text, read aloud: the story, dialogue (even one word), letters and \
their signatures, poems, quotations, a preface or introduction, and headings inside a \
chapter.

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
    ("ALICE’S ADVENTURES IN WONDERLAND", Verdict.DROP),  # noqa: RUF001
    ("Down, down, down.", Verdict.KEEP),
    ("* * * * *", Verdict.DROP),
    ("“Curiouser and curiouser!” cried Alice.", Verdict.KEEP),
    ("CHAPTER II.", Verdict.CHAPTER_START),
    ("The Pool of Tears", Verdict.KEEP),
    ("“Yes.”", Verdict.KEEP),
    ("THE POOL OF TEARS 13", Verdict.DROP),
)


def schema(count: int) -> dict[str, object]:
    """The JSON schema for a reply about ``count`` lines: exactly one label per line.

    llama.cpp turns it into a grammar, so the model can only answer with ``count`` labels.
    """
    return {
        "type": "object",
        "properties": {
            "labels": {
                "type": "array",
                "items": {"type": "string", "enum": [verdict.value for verdict in Verdict]},
                "minItems": count,
                "maxItems": count,
            }
        },
        "required": ["labels"],
        "additionalProperties": False,
    }


_LABELS = frozenset(verdict.value for verdict in Verdict)

# Gutenberg-style emphasis ("_never_"), which only distracts the model.
_EMPHASIS = re.compile(r"(?<![^\W_])_+|_+(?![^\W_])")


def preview(line: str, limit: int) -> str:
    """How a line is shown to the model: emphasis marks left out, whitespace collapsed, and
    shortened to about ``limit`` characters."""
    flat = " ".join(_EMPHASIS.sub("", line).split()) or " ".join(line.split())
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0] or flat[:limit]
    return f"{cut} …"


def prompt(lines: Sequence[str], options: JudgeOptions) -> str:
    """The user message: the lines, numbered from 1."""
    numbered = "\n".join(
        f"[{number}] {preview(line, options.preview_chars)}"
        for number, line in enumerate(lines, start=1)
    )
    return f"Label each of these {len(lines)} lines.\n{numbered}"


def answer(verdicts: Sequence[Verdict]) -> str:
    """A reply in the schema's shape, as the worked example's answer."""
    return json.dumps({"labels": [verdict.value for verdict in verdicts]})


def messages(lines: Sequence[str], options: JudgeOptions) -> list[dict[str, str]]:
    """The chat for one request: the instructions, the worked example, then the lines."""
    chat = [{"role": "system", "content": SYSTEM_PROMPT}]
    if options.example:
        chat.append({"role": "user", "content": prompt([line for line, _ in EXAMPLE], options)})
        chat.append({"role": "assistant", "content": answer([label for _, label in EXAMPLE])})
    chat.append({"role": "user", "content": prompt(lines, options)})
    return chat


def max_tokens(count: int) -> int:
    """A cap on the reply's length: enough for ``count`` of the longest label, plus the key."""
    return 16 + 9 * count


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


def parse_reply(text: str, count: int) -> dict[int, Verdict]:
    """Read a reply about ``count`` lines into verdicts, by 0-based line index.

    Only lines labelled "drop" or "chapter_start" are in the result; the rest are kept.

    Raises:
        JudgeOutputError: if the reply isn't the expected JSON, or doesn't have exactly one
            known label per line.
    """
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise JudgeOutputError(f"the reply isn't JSON: {error}") from None
    if not isinstance(payload, dict) or set(payload) != {"labels"}:
        raise JudgeOutputError("the reply must have exactly the key labels")
    labels = payload["labels"]
    if not isinstance(labels, list):
        raise JudgeOutputError("labels must be a list")
    if len(labels) != count:
        raise JudgeOutputError(f"there are {len(labels)} labels for {count} lines")
    verdicts: dict[int, Verdict] = {}
    for index, label in enumerate(labels):
        if not isinstance(label, str) or label not in _LABELS:
            raise JudgeOutputError(f"label {index + 1} is {label!r}, which isn't a label")
        if label != Verdict.KEEP:
            verdicts[index] = Verdict(label)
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
    opens with a quotation mark (dialogue) without ending in a page number, or starts with
    a lowercase word and has more words after it (the rest of a sentence). "“Yes.”",
    "So Della did it.", "“Very truly yours,", "“But your client—”" and "farther
    recommending to us" are sentences;
    "12", "THE GIFT OF THE MAGI", "Mr. and Mrs. Bennet 5", "“The arrival” 9" (a list of
    illustrations), "[Illustration:" and "[Illustration.]" aren't.
    """
    text = line.strip()
    if not any(char.islower() for char in text) or text.startswith("["):
        return False  # no lowercase: a heading or a number; "[...": an editor's note
    if text[0] in _OPENING_QUOTES and not _PAGE_NUMBER_END.search(text):
        return True
    if text[0].islower() and words(text) > 1:
        return True  # carries on a sentence from the line before ("farther recommending to us")
    text = text.rstrip(_CLOSERS).rstrip()
    return bool(text) and text[-1] in _SENTENCE_END


# A title, then dots or a space, then a page number: "Mr. and Mrs. Bennet 5", "Preface .... xi".
# Roman page numbers are lowercase; a capital one ends a heading ("PART II").
_CONTENTS_ENTRY = re.compile(r"[^\W\d_].*?(?:\.{2,}|\s)\s*(?:\d{1,4}|[ivxlc]{1,6})\s*$")


def looks_like_contents_entry(line: str) -> bool:
    """Whether a line reads as an entry in a contents page or a list of illustrations: words
    followed by a page number ("I. Down the Rabbit-Hole 1", "Heading to Chapter IV. 18"), but
    not a chapter heading such as "Chapter 12"."""
    text = line.strip()
    return bool(_CONTENTS_ENTRY.search(text)) and not is_chapter_heading(text)


def looks_like_heading(line: str) -> bool:
    """Whether the line reads as a chapter heading: one Tomecast's own rules see
    ("CHAPTER II.", "I. A SCANDAL IN BOHEMIA", "Part Two"), a capital roman numeral alone
    ("II", a chapter or poem number), or an act or scene of a play ("ACT I", "SCENE II. A
    room in the Castle."). Not a page number ("12", "xiv") or a contents entry ("I. Down the
    Rabbit-Hole 1")."""
    text = line.strip()
    if _CHAPTER_NUMERAL.match(text) or _PLAY_HEADING.match(text):
        return True
    if is_page_number(text):
        return False
    return is_chapter_heading(text) or (
        is_numbered_chapter(text) and not looks_like_contents_entry(text)
    )


# A capital roman numeral alone on a line: a chapter number ("II"), not a page number, which
# would be in figures or small roman numerals.
_CHAPTER_NUMERAL = re.compile(r"^\s*[IVXLC]+\.?\s*$")
# An act or a scene of a play: "ACT I", "Scene 2", "SCENE III. A room in the Castle."
_PLAY_HEADING = re.compile(rf"^\s*(?:act|scene)\s+{NUMBER_PATTERN}\b", re.IGNORECASE)
# A heading with no name of its own: "CHAPTER I.", "Chapter 3", "II", "Part Two".
_BARE_HEADING = re.compile(
    rf"^\s*(?:(?:chapter|chap\.|part|book|stave|section)\s+)?{NUMBER_PATTERN}\s*[.:]?\]?\s*$",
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


def guard(
    lines: Sequence[str],
    verdicts: Mapping[int, Verdict],
    options: JudgeOptions,
    *,
    title: str = "",
) -> tuple[dict[int, Verdict], list[Refusal]]:
    """Refuse the verdicts that could lose real text or make a bad chapter. Refused lines
    are kept as they are. ``title`` is the chapter title the lines come under, if any."""
    allowed: dict[int, Verdict] = {}
    refused: list[Refusal] = []
    for index in sorted(verdicts):
        verdict = verdicts[index]
        line = lines[index]
        count = words(line)
        if verdict is Verdict.DROP and count > options.max_drop_words:
            refused.append(Refusal(index, verdict, f"{count} words is too long to drop"))
        elif verdict is Verdict.DROP and options.keep_sentences and looks_like_sentence(line):
            refused.append(Refusal(index, verdict, "it looks like a sentence"))
        elif verdict is Verdict.DROP and looks_like_heading(line):
            refused.append(Refusal(index, verdict, "it looks like a chapter heading"))
        elif verdict is Verdict.DROP and _names_a_chapter(lines, verdicts, index, title):
            refused.append(Refusal(index, verdict, "it's the title under a chapter heading"))
        elif verdict is Verdict.CHAPTER_START and not line.strip():
            refused.append(Refusal(index, verdict, "a blank line can't be a heading"))
        elif verdict is Verdict.CHAPTER_START and count > options.max_heading_words:
            refused.append(Refusal(index, verdict, f"{count} words is too long for a heading"))
        elif verdict is Verdict.CHAPTER_START and not looks_like_heading(line):
            if looks_like_contents_entry(line):
                refused.append(Refusal(index, verdict, "it looks like a contents entry"))
            elif looks_like_sentence(line):
                refused.append(Refusal(index, verdict, "it reads as a sentence, not a heading"))
            else:
                allowed[index] = verdict
        elif verdict is not Verdict.KEEP:
            allowed[index] = verdict
    return allowed, refused


def apply_verdicts(
    lines: Sequence[str],
    verdicts: Mapping[int, Verdict],
    options: JudgeOptions | None = None,
    *,
    title: str = "",
) -> Edit:
    """Make the edits: leave out dropped lines and split at chapter starts.

    The verdicts go through :func:`guard` first, and the result through :func:`check_edit`,
    so this never returns an edit that changes a kept line. ``title`` is the chapter title
    the lines come under, if any: a chapter start on the first line would only repeat it,
    so it's refused.
    """
    options = options or JudgeOptions()
    original = tuple(lines)
    allowed, refused = guard(original, verdicts, options, title=title)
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
    every dropped line was short enough to drop, and that every word of the original is
    either kept or in a dropped line.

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
    before = [word for line in edit.original for word in line.split()]
    after = [word for line in rebuilt for word in line.split()]
    gone = [word for index in edit.dropped for word in edit.original[index].split()]
    if len(after) + len(gone) != len(before):
        raise EditCheckError("words were lost outside the dropped lines")


def windows(lines: Sequence[str], options: JudgeOptions) -> list[range]:
    """Split the lines into requests of at most ``window_lines`` lines and about
    ``window_chars`` characters (always at least one line each)."""
    spans: list[range] = []
    start = 0
    size = 0
    for index, line in enumerate(lines):
        shown = len(preview(line, options.preview_chars)) + 8
        if index > start and (
            index - start >= options.window_lines or size + shown > options.window_chars
        ):
            spans.append(range(start, index))
            start, size = index, 0
        size += shown
    if start < len(lines):
        spans.append(range(start, len(lines)))
    return spans


def judge_lines(
    lines: Sequence[str],
    model: JsonModel,
    options: JudgeOptions | None = None,
    stats: Stats | None = None,
) -> dict[int, Verdict]:
    """Ask the model about every line, a window at a time. Returns its verdicts by 0-based
    index (unguarded: :func:`apply_verdicts` applies the guards).

    A window whose replies keep failing, or whose request times out, gets no verdicts, so all
    its lines are kept, and the next window is asked.

    Raises:
        JudgeStopped: after :attr:`JudgeOptions.max_timeouts` timeouts in a row, or if the
            model stops working. It carries the verdicts so far.
    """
    options = options or JudgeOptions()
    stats = stats if stats is not None else Stats()
    verdicts: dict[int, Verdict] = {}
    timeouts_in_a_row = 0
    for span in windows(lines, options):
        chunk = [lines[index] for index in span]
        chat = messages(chunk, options)
        reply_tokens = max_tokens(len(chunk))
        where = f"lines {span.start + 1}-{span.stop}"
        for attempt in range(options.retries + 1):
            timeout = request_timeout(chat, reply_tokens, stats, options)
            try:
                reply = model.generate_json(chat, schema(len(chunk)), reply_tokens, timeout)
            except ModelTimeout:
                stats.timeouts += 1
                stats.failed_windows += 1
                stats.errors.append(f"{where}: no answer within {timeout:.0f} seconds")
                timeouts_in_a_row += 1
                if timeouts_in_a_row >= options.max_timeouts:
                    raise JudgeStopped(
                        f"The AI pass stopped: the model took too long {timeouts_in_a_row} "
                        "times in a row, so this computer is too slow or too busy for it. "
                        "The rest of the book is converted without it.",
                        verdicts,
                    ) from None
                break  # keep this window as it is, and carry on
            except ModelError as error:
                raise JudgeStopped(
                    f"The AI pass stopped: the model stopped working ({error}). "
                    "The rest of the book is converted without it.",
                    verdicts,
                ) from None
            timeouts_in_a_row = 0
            stats.add(reply)
            try:
                found = parse_reply(reply.text, len(chunk))
            except JudgeOutputError as error:
                stats.errors.append(f"{where}: {error}")
                if attempt == options.retries:
                    stats.failed_windows += 1
                continue
            verdicts.update({span.start + index: verdict for index, verdict in found.items()})
            break
    return verdicts


@dataclass(frozen=True, slots=True)
class JudgedBook:
    """A book after the judge, with each chapter's edit (in the original chapter order).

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


def edge_ranges(book: Book, edges: int | None) -> list[list[range]]:
    """Which paragraphs of each chapter to judge: the first and last ``edges`` paragraphs of
    the whole book, counted across chapters, or every paragraph when ``edges`` is None or the
    book is that short. Front matter, "About the author", previews of other books and the
    real start of chapter 1 are near the ends."""
    counts = [len(chapter.paragraphs) for chapter in book.chapters]
    total = sum(counts)
    if edges is None or total <= 2 * edges:
        return [[range(count)] if count else [] for count in counts]
    result: list[list[range]] = []
    start = 0  # the chapter's first paragraph, counted across the book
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
    """Run the judge over the chapters' paragraphs and rebuild the book from the edits.

    Each chapter is judged on its own, its paragraphs as the numbered lines. With ``edges``,
    only the first and last ``edges`` paragraphs of the book are judged (see
    :func:`edge_ranges`); the rest are kept as they are. Every result is checked
    (:func:`check_edit` and :func:`check_chapters`) before it's used.

    The AI pass never stops the conversion: if the model keeps timing out or stops working,
    the chapters judged so far keep their edits, the rest are kept as they were, and
    :attr:`JudgedBook.stopped` says why.
    """
    options = options or JudgeOptions()
    chapters: list[Chapter] = []
    edits: list[Edit] = []
    stopped: str | None = None
    for number, (chapter, parts) in enumerate(
        zip(book.chapters, edge_ranges(book, edges), strict=True)
    ):
        verdicts: dict[int, Verdict] = {}
        for part in parts:
            if stopped is not None:
                break
            try:
                lines = chapter.paragraphs[part.start : part.stop]
                found = judge_lines(lines, model, options, stats)
            except JudgeStopped as error:
                stopped = str(error)
                found = error.verdicts
            verdicts.update({part.start + index: verdict for index, verdict in found.items()})
        edit = apply_verdicts(chapter.paragraphs, verdicts, options, title=chapter.title)
        made = chapters_from(chapter, edit)
        check_chapters(chapter, edit, made)
        chapters.extend(made)
        edits.append(edit)
        if progress is not None:
            progress(number + 1, len(book.chapters))
    judged = Book(
        title=book.title,
        authors=book.authors,
        language=book.language,
        chapters=tuple(chapters),
        cover=book.cover,
        raw=book.raw,
    )
    return JudgedBook(judged, tuple(edits), stopped)
