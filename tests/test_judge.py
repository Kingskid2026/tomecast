"""The judge: reading the model's reply, the guards, the edits and the check that proves no
kept line changed. No model runs here: a fake one answers with canned JSON."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pytest

from tomecast.ai import judge as judge_module
from tomecast.ai.judge import (
    CONTENTS_ENTRY,
    CONTENTS_HEADING,
    DROP_LOSES_TEXT,
    DROP_READS_JUNK,
    EDITORS_NOTE,
    EXAMPLE,
    IN_A_LIST,
    INSIDE_NOTE,
    PAGE_FURNITURE,
    PAGE_NUMBER,
    PRODUCERS_NOTE,
    RUNNING_HEADER,
    START_LOSES_TEXT,
    START_READS_JUNK,
    SYSTEM_PROMPT,
    Edit,
    EditCheckError,
    JudgedBook,
    JudgeOptions,
    JudgeOutputError,
    JudgeStopped,
    Message,
    ModelError,
    ModelTimeout,
    Reply,
    Section,
    Stats,
    Verdict,
    apply_verdicts,
    block_text,
    can_change,
    chapters_from,
    check_chapters,
    check_edit,
    check_raw_chapters,
    edge_ranges,
    example_signs,
    judge_book,
    judge_lines,
    judged_lines,
    junk_signs,
    layout_signs,
    listed_lines,
    looks_like_contents_entry,
    looks_like_heading,
    looks_like_sentence,
    looks_like_title,
    max_tokens,
    messages,
    parse_reply,
    preview,
    prompt,
    raw_chapters_from,
    request_timeout,
    requests,
    running_headers,
    schema,
    start_bars,
)
from tomecast.book import Band, Block, Book, Chapter, RawChapter, Role
from tomecast.cleanup import CleanupOptions, CleanupResult, clean, find_furniture

# Public domain: O. Henry, "The Gift of the Magi" (1905), with the junk a PDF or a scanned
# text leaves behind.
STORY = (
    "[Illustration: Della at the mirror]",  # 0 an illustration note
    "One dollar and eighty-seven cents. That was all. And sixty cents of it was in",
    "12",  # a page number, where the scan's page broke the sentence
    "pennies. Pennies saved one and two at a time by bulldozing the grocer and the vegetable "
    "man and the butcher until one's cheeks burned with the silent imputation of parsimony that "
    "such close dealing implied.",
    "[Pg 13]",  # 4 an editor's page marker
    "CHAPTER II.",  # 5 chapter heading
    "There was clearly nothing to do but flop down on the shabby little couch and howl.",
    "So Della did it.",
)


# A canned reply: raw text, the numbers (from 1, as shown in the request) of the lines to
# label "drop" and "chapter_start" (every other line asked about is "keep"), or an error.
Canned = str | Mapping[str, Sequence[int]] | Exception
DROP_EVERYTHING = "drop every line asked about"  # the worst a model can do
START_EVERYTHING = "start a chapter at every line asked about"


def labelled(
    asked: Sequence[int], drop: Sequence[int] = (), chapter_start: Sequence[int] = ()
) -> str:
    """A reply with one label for each line asked about, keyed by its number."""
    assert set(drop) <= set(asked) and set(chapter_start) <= set(asked), "only asked lines"
    labels = dict.fromkeys(map(str, asked), "keep")
    for number in drop:
        labels[str(number)] = "drop"
    for number in chapter_start:
        labels[str(number)] = "chapter_start"
    return json.dumps(labels)


class FakeModel:
    """Answers each request with the next canned reply, and records the requests."""

    def __init__(self, replies: Sequence[Canned]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []
        self.schemas: list[Mapping[str, object]] = []
        self.timeouts: list[float] = []

    def asked(self, request: int = -1) -> list[int]:
        """The numbers of the lines a request asked about."""
        properties = self.schemas[request]["properties"]
        assert isinstance(properties, dict)
        return [int(key) for key in properties]

    def asked_lines(self) -> list[str]:
        """The lines every request asked about, as shown to the model."""
        return lines_asked(self.prompts, self.schemas)

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, object],
        max_tokens: int,
        timeout: float,
    ) -> Reply:
        assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert messages[-1]["role"] == "user"
        assert max_tokens > 0 and timeout > 0
        self.prompts.append(messages[-1]["content"])
        self.schemas.append(schema)
        self.timeouts.append(timeout)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if reply == DROP_EVERYTHING:
            reply = labelled(self.asked(), drop=self.asked())
        elif reply == START_EVERYTHING:
            reply = labelled(self.asked(), chapter_start=self.asked())
        elif not isinstance(reply, str):
            reply = labelled(self.asked(), reply.get("drop", ()), reply.get("chapter_start", ()))
        return Reply(reply, prompt_tokens=10, generated_tokens=3, prompt_ms=100, generated_ms=300)


def lines_asked(prompts: Sequence[str], schemas: Sequence[Mapping[str, object]]) -> list[str]:
    """The lines the requests asked about, as shown to the model."""
    lines: list[str] = []
    for text, request in zip(prompts, schemas, strict=True):
        shown = dict(re.findall(r"^\[(\d+)\] (.*)$", text, re.MULTILINE))
        properties = request["properties"]
        assert isinstance(properties, dict)
        lines += [shown[key] for key in properties]
    return lines


class RandomModel:
    """Labels every line it's asked about keep, drop or chapter start, at random (seeded):
    the reviews' stand-in for a model that's often wrong."""

    def __init__(self, seed: int, labels: Sequence[Verdict] = tuple(Verdict)) -> None:
        self.random = random.Random(seed)
        self.labels = [label.value for label in labels]
        self.prompts: list[str] = []
        self.schemas: list[Mapping[str, object]] = []

    def generate_json(
        self,
        messages: Sequence[Message],
        schema: Mapping[str, object],
        max_tokens: int,
        timeout: float,
    ) -> Reply:
        self.prompts.append(messages[-1]["content"])
        self.schemas.append(schema)
        properties = schema["properties"]
        assert isinstance(properties, dict)
        return Reply(json.dumps({key: self.random.choice(self.labels) for key in properties}))


def spoken(edit: Edit) -> list[str]:
    out: list[str] = []
    for section in edit.sections:
        if section.heading is not None:
            out.append(section.heading)
        out.extend(section.lines)
    return out


# --- the reply ---


def test_parse_reply_reads_one_label_per_asked_line_by_its_number() -> None:
    reply = '{"1": "drop", "3": "keep", "4": "drop", "6": "chapter_start", "7": "keep"}'
    verdicts = parse_reply(reply, [1, 3, 4, 6, 7])
    assert verdicts == {1: Verdict.DROP, 4: Verdict.DROP, 6: Verdict.CHAPTER_START}


def test_parse_reply_with_every_line_kept_keeps_everything() -> None:
    assert parse_reply('{"2": "keep", "5": "keep", "9": "keep"}', [2, 5, 9]) == {}


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"2": "keep", "5": "keep"}',  # a line missing
        '{"2": "keep", "5": "keep", "9": "keep", "10": "drop"}',  # a line not asked about
        '{"2": "keep", "5": "keep", "8": "drop"}',  # the wrong line
        '{"2": "keep", "5": "keep", "9": "rewrite"}',  # not a label
        '{"2": "keep", "5": "keep", "9": 1}',
        '{"2": "keep", "5": "keep", "9": null}',
        '{"labels": ["keep", "keep", "keep"]}',  # the old format
        '["keep", "keep", "keep"]',
    ],
)
def test_parse_reply_refuses_anything_but_the_schema(text: str) -> None:
    with pytest.raises(JudgeOutputError):
        parse_reply(text, [2, 5, 9])


def test_schema_asks_for_one_known_label_for_each_line_asked_about_in_order() -> None:
    shape = schema([2, 5, 9])
    label = {"type": "string", "enum": ["keep", "drop", "chapter_start"]}
    assert shape["properties"] == {"2": label, "5": label, "9": label}
    assert list(shape["properties"]) == ["2", "5", "9"]
    assert shape["required"] == ["2", "5", "9"]
    assert shape["additionalProperties"] is False


def test_max_tokens_is_enough_to_label_every_line_with_the_longest_label() -> None:
    longest = json.dumps({str(number): "chapter_start" for number in range(1, 41)})
    assert max_tokens(40) >= len(longest) // 2  # a token is at least one character, often 2-3


# --- the prompt ---


def test_prompt_numbers_lines_from_one_shortens_long_ones_and_says_which_to_label() -> None:
    text = prompt(STORY, [1, 3, 5, 6], JudgeOptions(preview_chars=60))
    lines = text.splitlines()
    assert lines[0] == "[1] [Illustration: Della at the mirror]"
    assert lines[2] == "[3] 12"
    assert lines[3].startswith("[4] pennies. Pennies saved one") and lines[3].endswith(" …")
    assert len(lines[3]) < 70
    assert lines[-2:] == ["", "Label lines 1, 3, 5, 6."]
    assert prompt(STORY[:3], [3], JudgeOptions()).endswith("\n\nLabel line 3.")


def test_preview_collapses_whitespace_and_never_cuts_short_lines() -> None:
    assert preview("  CHAPTER\tII. ", 160) == "CHAPTER II."
    assert preview("word " * 100, 20) == "word word word word …"
    assert preview("x" * 30, 10) == "x" * 10 + " …"


def test_preview_leaves_out_emphasis_marks_but_not_underscores_in_words() -> None:
    assert preview("_I suppose, however,_ that _Pride_ and snake_case", 160) == (
        "I suppose, however, that Pride and snake_case"
    )
    assert preview("___", 160) == "___"  # nothing else on the line: shown as it is


def asked_lines(
    lines: Sequence[str],
    options: JudgeOptions | None = None,
    signs: Sequence[str | None] | None = None,
) -> list[int]:
    """The lines (0-based) the model would be asked about."""
    signs = junk_signs(lines) if signs is None else signs
    return [i for i, line in enumerate(lines) if can_change(line, signs[i], options or OPTIONS)]


OPTIONS = JudgeOptions()


def test_the_chat_is_instructions_then_the_worked_example_then_the_lines() -> None:
    options = JudgeOptions()
    chat = messages(STORY, [1, 3], options)
    assert [message["role"] for message in chat] == ["system", "user", "assistant", "user"]
    assert chat[0]["content"] == SYSTEM_PROMPT
    example_lines = [line for line, _ in EXAMPLE]
    asked = [i + 1 for i in asked_lines(example_lines, signs=example_signs())]
    assert chat[1]["content"] == prompt(example_lines, asked, options)
    assert chat[3]["content"] == prompt(STORY, [1, 3], options)
    # The example's answer is itself a valid reply, labelling each line it asks about.
    example = parse_reply(chat[2]["content"], asked)
    assert example == {
        number: EXAMPLE[number - 1][1] for number in asked if EXAMPLE[number - 1][1] != "keep"
    }
    assert {label for _, label in EXAMPLE if label} >= {"keep", "drop", "chapter_start"}
    chat = messages(STORY, [1], JudgeOptions(example=False))
    assert [m["role"] for m in chat] == ["system", "user"]


def test_the_worked_example_shows_each_label_and_survives_the_guards() -> None:
    lines = [line for line, _ in EXAMPLE]
    verdicts = {i: label for i, (_, label) in enumerate(EXAMPLE) if label != "keep"}
    assert set(verdicts.values()) == {Verdict.DROP, Verdict.CHAPTER_START}
    edit = apply_verdicts(lines, verdicts, signs=example_signs())
    assert edit.refused == ()  # the example never asks for something the guards refuse
    # Every line it labels drop or chapter_start is one the model would be asked about.
    assert set(verdicts) <= set(asked_lines(lines, signs=example_signs()))
    # Its last line is a running header (at the top of a page in the scan).
    assert example_signs()[-1] == RUNNING_HEADER


# --- which lines are asked about ---


@pytest.mark.parametrize(
    ("line", "asked"),
    [
        ("12", False),  # a number alone may be a poem's: it needs a page break or a list
        ("[Pg 12]", True),  # a page number an editor marked
        ("THE GIFT OF THE MAGI", True),  # it could be a heading
        ("CHAPTER II.", True),  # a heading: it could start a chapter
        ("CHAPTER I. The Rabbit Hole.", True),  # a heading, even one that ends like a sentence
        ("[Illustration]", True),
        ("* * *", False),  # a scene break: a pause in the audiobook, never dropped
        ("Transcriber's Note", True),
        ("And the sky was blue", False),  # a line of verse: no sign of junk, not a heading
        ("Because I could not stop for Death", False),
        ("Oh my God", False),
        ("Yes", False),
        ("So Della did it.", False),  # a sentence: never dropped, never a heading
        ("“Yes.”", False),
        ("", False),
        ("   ", False),
        (STORY[3], False),  # too long to drop or to be a heading
        ("ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN", False),
    ],
)
def test_only_lines_the_guards_could_let_change_are_asked_about(line: str, asked: bool) -> None:
    assert (asked_lines([line]) == [0]) is asked


def test_every_line_worth_asking_about_is_asked_once_in_order_with_context() -> None:
    sentence = "It was a dark and stormy night."
    lines = [sentence] * 100
    for index in (0, 1, 5, 30, 31, 70, 99):
        lines[index] = f"[Pg {index}]"
    found = requests(lines, JudgeOptions(context_lines=3, window_lines=40))
    assert [request.asked for request in found] == [(0, 1, 5), (30, 31), (70,), (99,)]
    assert [request.shown for request in found] == [
        range(0, 9),
        range(27, 35),
        range(67, 74),
        range(96, 100),
    ]
    for request in found:
        assert all(index in request.shown for index in request.asked)


def test_requests_keep_what_they_ask_about_within_the_window() -> None:
    lines = [f"[Pg {i}]" for i in range(250)]  # every line is a page number an editor marked
    found = requests(lines, JudgeOptions(window_lines=100, context_lines=0))
    assert [len(request.asked) for request in found] == [100, 100, 50]
    assert [i for request in found for i in request.asked] == list(range(250))
    assert all(request.shown == range(request.asked[0], request.asked[-1] + 1) for request in found)


def test_a_book_of_sentences_needs_no_requests() -> None:
    assert requests([STORY[1], STORY[3], STORY[6], STORY[7]], JudgeOptions()) == []
    model = FakeModel([])
    assert judge_lines([STORY[1], STORY[3]], model) == {}
    assert model.prompts == []


# --- the edits and the check ---


def test_apply_drops_only_named_lines_and_keeps_the_rest_byte_for_byte() -> None:
    verdicts = {0: Verdict.DROP, 2: Verdict.DROP, 4: Verdict.DROP, 5: Verdict.CHAPTER_START}
    edit = apply_verdicts(STORY, verdicts)
    assert edit.dropped == (0, 2, 4)
    assert edit.starts == (5,)
    assert edit.sections == (
        Section(None, (STORY[1], STORY[3])),
        Section("CHAPTER II.", (STORY[6], STORY[7])),
    )
    kept = [line for i, line in enumerate(STORY) if i not in {0, 2, 4}]
    assert spoken(edit) == kept


def test_a_drop_on_a_long_line_is_refused_and_the_line_kept() -> None:
    edit = apply_verdicts(STORY, {0: Verdict.DROP, 1: Verdict.DROP, 3: Verdict.DROP})
    assert edit.dropped == (0,)  # 5 words
    assert [r.line for r in edit.refused] == [1, 3]  # 16 and 31 words
    assert all("too long to drop" in r.reason for r in edit.refused)
    assert STORY[1] in spoken(edit) and STORY[3] in spoken(edit)


def test_the_drop_limit_counts_words() -> None:
    options = JudgeOptions(max_drop_words=3)
    edit = apply_verdicts(STORY, {0: Verdict.DROP, 7: Verdict.DROP}, options)
    assert edit.dropped == ()  # the note is 5 words, "So Della did it." is 4
    edit = apply_verdicts(STORY, {2: Verdict.DROP, 4: Verdict.DROP}, options)
    assert edit.dropped == (2, 4)


def test_long_or_blank_lines_cant_start_a_chapter() -> None:
    lines = ("Para one.", "", STORY[3])
    edit = apply_verdicts(lines, {1: Verdict.CHAPTER_START, 2: Verdict.CHAPTER_START})
    assert edit.starts == ()
    assert len(edit.refused) == 2
    assert spoken(edit) == list(lines)


def test_a_chapter_start_on_the_first_line_of_a_titled_chapter_is_refused() -> None:
    edit = apply_verdicts(STORY[5:], {0: Verdict.CHAPTER_START}, title="Chapter Two")
    assert edit.starts == ()
    assert edit.refused[0].reason == "the chapter already starts here"
    edit = apply_verdicts(STORY[5:], {0: Verdict.CHAPTER_START})
    assert edit.starts == (0,)
    assert edit.sections == (Section("CHAPTER II.", STORY[6:]),)


def test_check_edit_catches_a_changed_word() -> None:
    edit = apply_verdicts(STORY, {2: Verdict.DROP})
    changed = Section(None, (STORY[0], STORY[1].replace("dollar", "dollars"), *STORY[3:]))
    bad = Edit(edit.original, (changed,), edit.dropped, edit.starts)
    with pytest.raises(EditCheckError, match="changed"):
        check_edit(bad)


def test_check_edit_catches_a_lost_line() -> None:
    edit = apply_verdicts(STORY, {2: Verdict.DROP})
    short = Section(None, (STORY[0], STORY[1], *STORY[4:]))  # STORY[3] missing
    with pytest.raises(EditCheckError):
        check_edit(Edit(edit.original, (short,), edit.dropped, edit.starts))


def test_check_edit_catches_reordered_lines() -> None:
    swapped = Section(None, (STORY[1], STORY[0], *STORY[2:]))
    with pytest.raises(EditCheckError, match="changed"):
        check_edit(Edit(STORY, (swapped,), (), ()))


def test_check_edit_catches_invisible_changes() -> None:
    lines = ("café au lait",)
    decomposed = Section(None, ("café au lait",))  # looks the same, isn't the same bytes
    with pytest.raises(EditCheckError):
        check_edit(Edit(lines, (decomposed,), (), ()))
    spaced = Section(None, ("café  au lait",))
    with pytest.raises(EditCheckError):
        check_edit(Edit(lines, (spaced,), (), ()))


def test_check_edit_catches_a_long_line_dropped_past_the_guard() -> None:
    rest = Section(None, tuple(line for i, line in enumerate(STORY) if i != 3))
    with pytest.raises(EditCheckError, match="too long"):
        check_edit(Edit(STORY, (rest,), (3,), ()))


def test_check_edit_catches_a_dropped_index_that_doesnt_exist() -> None:
    with pytest.raises(EditCheckError):
        check_edit(Edit(STORY, (Section(None, STORY),), (99,), ()))


# --- signs of junk: only these lines can be dropped ---


@pytest.mark.parametrize(
    "line",
    [
        # Short lines of real text the model labels drop (the review of PR #63): verse, headings
        # inside a chapter, a letter's greeting and closing, a dedication, short dialogue.
        "Because I could not stop for Death",
        "He kindly stopped for me",
        "And the sky was blue",
        "The Pool of Tears",
        "PROLOGUE",
        "Epilogue",
        "Acknowledgements",
        "Dear Sir",
        "Your loving son",
        "To my mother",
        "Oh my God",
        "Never again",
        "Yes",
        # From the EPUBs in the gold set.
        "Success is counted sweetest",
        "Once again to Zelda",
        "Yours truly",
        "Meyer Wolfshiem",
        "Your affectionate brother, R. Walton",
        "6:00",
        "Work",
        "General Resolves",
        "MUNICIPAL ELECTIONS",
        "DEATH OF A LADY AT SYDNEY PARADE",
        "THE DEATH OF PARNELL 6th October 1891",  # ends in a year, not a page number
        "Psalm 23",  # one line ending in a number isn't a contents list
        "Then he fell ill",  # "ill" isn't a roman numeral
        "VIVID",
        "[Exeunt]",  # a stage direction in brackets isn't an editor's note
        # The second review of PR #63: the real model dropped these, and the first signs of
        # junk let it (a line ending in a number next to another, a key that came up 3
        # times with a number, a word like "Gutenberg" or "copyright" anywhere in a line).
        "Monday, March 12",
        "Monday, April 2",
        "Harvard 12",
        "The clock struck 12",
        "And all the bells rang 3",
        "THE GUTENBERG BIBLE",
        "My Ebook Diary",
        "Copyright is theft, he cried",
        "—Thomas Wentworth Higginson",
    ],
)
def test_a_short_real_line_is_never_dropped_whatever_the_model_says(line: str) -> None:
    lines = ["It was a dark and stormy night.", line, "The rain fell in torrents."]
    edit = apply_verdicts(lines, {1: Verdict.DROP})
    assert edit.dropped == ()
    assert spoken(edit) == lines


def test_the_second_reviews_book_loses_nothing_whatever_the_model_says() -> None:
    """The book from the second review of PR #63, as the EPUB reader makes it (one line a
    paragraph). The real LFM3-1.7B dropped every short line in it, and nothing refused."""
    diary = (
        "Monday, March 12",
        "We walked to the river and back.",
        "Monday, March 19",
        "It rained all day, and we stayed in.",
        "Monday, March 26",
        "Nothing happened.",
        "Monday, April 2",
        "The results came in at last.",
        "Harvard 12",
        "Yale 6",
        "Princeton 3",
        "THE GUTENBERG BIBLE",
        "We saw it in the library.",
    )
    verse = (
        "My Ebook Diary",
        "The clock struck 12",
        "And all the bells rang 3",
        "Copyright is theft, he cried",
        "And no one listened.",
    )
    chapters = (Chapter("March", diary), Chapter("Poems", verse), Chapter("April", diary))
    book = Book("Diary", (), "en", chapters)
    judged = judge_book(book, FakeModel([DROP_EVERYTHING] * 10))
    assert judged.dropped == 0
    assert judged.book.chapters == chapters


def test_the_reviews_lines_all_at_once_are_kept() -> None:
    lines = [
        "Because I could not stop for Death",
        "He kindly stopped for me",
        "And the sky was blue",
        "The Pool of Tears",
        "PROLOGUE",
        "Epilogue",
        "Acknowledgements",
        "Dear Sir",
        "Your loving son",
        "To my mother",
        "Oh my God",
        "Never again",
        "Yes",
    ]
    edit = apply_verdicts(lines, dict.fromkeys(range(len(lines)), Verdict.DROP))
    assert edit.dropped == ()
    assert all(r.reason.startswith("nothing marks it as junk") for r in edit.refused)
    # The model isn't even asked about the lines of verse: only about the lines that could
    # be headings, since they could start a chapter.
    assert [lines[i] for i in asked_lines(lines)] == [
        "The Pool of Tears",
        "PROLOGUE",
        "Epilogue",
        "Acknowledgements",
        "Dear Sir",
    ]


@pytest.mark.parametrize(
    ("line", "sign"),
    [
        # A line's shape alone is no sign (the third review of PR #63): a number may be a
        # poem's or a section's, "Contents" a poem's title, "Preface .... xi" a line of verse.
        ("12", None),
        ("xiv", None),
        ("- 12 -", None),
        ("Page 12", None),
        ("[12]", None),
        ("CONTENTS", None),
        ("Table of Contents", None),
        ("List of Illustrations", None),
        ("Preface .... xi", None),
        ("Produced by Mr. Charles Frohman", None),  # a play's first production
        # Stage directions and the book's own words in brackets.
        ("[Music.]", None),
        ("[Music within.]", None),
        ("[Page brings a letter.]", None),
        ("[Note the hour.]", None),
        ("[Picture discovered.]", None),
        ("[Greek: kai]", None),  # the words it stands for
        # No words: a scene break, which the audiobook makes a pause, so it's never dropped.
        ("* * *", None),
        ("* * * * *", None),
        ("]", None),
        ("\u2020", None),
        # What only an editor or a producer writes.
        ("[Illustration]", EDITORS_NOTE),
        ("[Illustration:", EDITORS_NOTE),
        ("[_Copyright 1894 by George Allen._]]", EDITORS_NOTE),
        ("[Pg 12]", EDITORS_NOTE),
        ("[Page xiv]", EDITORS_NOTE),
        ("[Blank Page]", EDITORS_NOTE),
        ("[Picture: Title page]", EDITORS_NOTE),
        ("[Plate IV.]", EDITORS_NOTE),
        ("[Transcriber's note: obvious typos have been corrected.]", EDITORS_NOTE),
        ("TRANSCRIBER'S NOTE", PRODUCERS_NOTE),
        ("Transcriber\u2019s Notes", PRODUCERS_NOTE),
        ("End of Project Gutenberg's Tom Swift, by Victor Appleton", PRODUCERS_NOTE),
        ("The Project Gutenberg EBook of Hamlet", PRODUCERS_NOTE),
        ("Produced by Greg Weeks and the Online Distributed Proofreading Team", PRODUCERS_NOTE),
        ("Produced by Judith Boss. HTML version by Al Haines.", None),  # no producer's word
        ("E-text prepared by the Online Distributed Proofreading Team", PRODUCERS_NOTE),
        ("Copyright 1894 by George Allen", PRODUCERS_NOTE),
        ("COPYRIGHT, 1916, BY HENRY HOLT", PRODUCERS_NOTE),
        ("\u00a9 1925 Charles Scribner's Sons", PRODUCERS_NOTE),
        ("All rights reserved", PRODUCERS_NOTE),
        ("ISBN 978-0-14-143951-8", PRODUCERS_NOTE),
        ("http://www.gutenberg.org", PRODUCERS_NOTE),
        ("Project Gutenberg's Hamlet, by William Shakespeare", PRODUCERS_NOTE),
        ("*** START OF THIS PROJECT GUTENBERG EBOOK HAMLET ***", PRODUCERS_NOTE),
        ("*** END OF THE PROJECT GUTENBERG EBOOK HAMLET ***", PRODUCERS_NOTE),
        ("End of the Project Gutenberg EBook of Hamlet", PRODUCERS_NOTE),
        ("Project Gutenberg-tm", PRODUCERS_NOTE),
        ("Distributed Proofreading Team at http://www.pgdp.net", PRODUCERS_NOTE),
        ("Distributed Proofreaders Canada", PRODUCERS_NOTE),
        ("A Project Gutenberg of Australia eBook", PRODUCERS_NOTE),
        ("PROJECT GUTENBERG \u201dSMALL PRINT\u201d", PRODUCERS_NOTE),
        ("Typographical Errors corrected in Project Gutenberg edition", PRODUCERS_NOTE),
        # The book's own text, with one of those words in it.
        ("THE GUTENBERG BIBLE", None),
        ("PROJECT GUTENBERG\u2019S PRACTICES", None),  # a book about Project Gutenberg
        ("EVOLUTION IN PROOFREADING: DISTRIBUTED PROOFREADERS", None),
        ("Project Gutenberg", None),
        ("Urbana, Illinois: Project Gutenberg", None),  # a reference in a bibliography
        ("My Ebook Diary", None),
        ("Copyright is theft, he cried", None),
        ("The transcriber looked up", None),
        ("Produce by the bushel", None),
        ("Monday, March 12", None),  # one line ending in a number isn't a contents list
        ("Harvard 12", None),
        ("1776", None),  # a year, not a page number
        ("6:00", None),
        ("Psalm 23", None),
        ("THE GIFT OF THE MAGI", None),
        ("Epilogue", None),
        ("", None),
    ],
)
def test_signs_of_junk_on_a_line_alone(line: str, sign: str | None) -> None:
    assert junk_signs([line]) == (sign,)


def test_a_contents_entry_needs_a_list_under_a_contents_heading() -> None:
    lines = ["CONTENTS", "Down the Rabbit-Hole 1", "The Pool of Tears 11", "Text.", "Psalm 23"]
    assert junk_signs(lines) == (CONTENTS_HEADING, CONTENTS_ENTRY, CONTENTS_ENTRY, None, None)
    alone = ["Text."] * 6 + ["Psalm 23"] + ["Text."] * 6
    assert set(junk_signs(alone)) == {None}
    # Under a chapter titled "Contents", the first entries are in its list.
    assert junk_signs(["The Gift 1", "Text."], title="Contents") == (CONTENTS_ENTRY, None)
    assert junk_signs(["The Gift 1", "Text."], title="Chapter One") == (None, None)
    # A list of illustrations under a heading in a note, with "PAGE" over its numbers.
    lines = ["[Illustration: List of Illustrations.]", "PAGE", "Frontispiece iv", "Title-page v"]
    assert junk_signs(lines) == (CONTENTS_HEADING, CONTENTS_HEADING) + (CONTENTS_ENTRY,) * 2
    # A longer list may start a little below its heading (Franklin's list of illustrations).
    lines = [
        "ILLUSTRATIONS",
        "Franklin at the Court of Louis XVI _Frontispiece_",
        '"He was therefore feasted and invited to all the court parties."',
        "PAGE Portrait of Franklin vii",
        "First page of _The New England Courant_ 33",
        "Father Abraham in his study 330",
    ]
    assert junk_signs(lines)[3:] == (CONTENTS_ENTRY,) * 3
    assert set(junk_signs(lines[:5])[3:]) == {None}  # 2 entries there aren't enough


def test_lines_of_real_text_that_end_in_a_number_arent_contents_entries() -> None:
    """From the review of PR #63: the real model dropped every one of these when a single
    nearby line ending in a number was enough to make a contents list."""
    diary = [
        "Monday, March 12",
        "We walked to the river and back.",
        "Monday, March 19",
        "It rained all day.",
        "Monday, March 26",
        "Nothing happened.",
        "Monday, April 2",
    ]
    assert set(junk_signs(diary)) == {None}
    results = ["The results were read out.", "Harvard 12", "Yale 6", "Princeton 3"]
    assert set(junk_signs(results)) == {None}
    verse = ["The clock struck 12", "And all the bells rang 3", "And no one came."]
    assert set(junk_signs(verse)) == {None}
    # Not even under a contents heading: a list's page numbers never go down, it ends at a
    # chapter heading or a sentence, and an entry 3 lines below a heading must be in a list.
    lines = ["CONTENTS", "Bed in Summer 1", "A Thought 2", "CHAPTER I.", "The clock struck 12"]
    assert junk_signs(lines)[3:] == (None, None)
    lines = ["CONTENTS", "Bed in Summer 7", "Harvard 12", "Yale 6", "Princeton 3"]
    assert junk_signs(lines)[3:] == (None, None)
    lines = ["CONTENTS", "Diary", "Monday, March 12", "We walked to the river and back."]
    assert junk_signs(lines)[2] is None


def paged_book(pages: Sequence[Sequence[str]], *, split: int | None = None) -> Book:
    """A book laid out in pages, as the PDF reader makes it: each line a block on its page,
    in one chapter, or two when ``split`` says which page the second starts on."""
    blocks = [
        (number, Block((line,), page=number)) for number, page in enumerate(pages) for line in page
    ]
    raw: tuple[RawChapter, ...]
    if split is None:
        raw = (RawChapter("The Pool of Tears", tuple(block for _, block in blocks)),)
    else:
        raw = (
            RawChapter("One", tuple(block for number, block in blocks if number < split)),
            RawChapter("Two", tuple(block for number, block in blocks if number >= split)),
        )
    found = clean(Book("Alice", (), "en", (), None, raw), CleanupOptions.keep_everything())
    return Book("Alice", (), "en", found.book.chapters, None, raw)


NIGHT = "It was a dark and stormy night."


def headers_found(book: Book) -> list[str]:
    """The text of the blocks :func:`running_headers` finds, in order."""
    return [
        block_text(book.raw[chapter].blocks[block])
        for chapter, blocks in enumerate(running_headers(book))
        for block in sorted(blocks)
    ]


def test_a_running_header_is_at_the_edge_of_a_page_with_that_pages_number() -> None:
    pages = [
        ["The Pool of Tears", NIGHT],  # the real heading: no page number
        ["THE POOL OF TEARS 13", NIGHT],
        [NIGHT, "14 THE POOL OF TEARS"],  # at the foot of the page
        ["THE POOL OF TEARS 15", NIGHT],
    ]
    assert headers_found(paged_book(pages)) == [
        "THE POOL OF TEARS 13",
        "14 THE POOL OF TEARS",
        "THE POOL OF TEARS 15",
    ]
    # Counted across the whole book: each chapter needn't have 3.
    assert len(headers_found(paged_book(pages, split=2))) == 3
    assert headers_found(paged_book(pages[:3])) == []  # twice isn't enough
    # In the middle of the page, it's the book's own text.
    assert headers_found(paged_book([[NIGHT, *page, NIGHT] for page in pages])) == []
    # A number that doesn't go up with the page isn't the page's number: diary entries that
    # happen to start at the top of a page.
    diary = [["Monday, March 12", NIGHT], ["Monday, March 19", NIGHT], ["Monday, March 26"]]
    assert headers_found(paged_book([[NIGHT], *diary])) == []
    # A word and a number are a numbered heading ("Psalm 1"), not a running header.
    psalms = [[f"Psalm {number + 1}", NIGHT] for number in range(4)]
    assert headers_found(paged_book(psalms)) == []


def test_a_page_number_is_at_the_edge_of_its_page_and_goes_up_with_it() -> None:
    """A bare number counts as a page number in a book laid out in pages only where pages'
    numbers go: at the top or bottom of the page, going up with the page, 3 times or more."""
    pages = [[NIGHT, str(number + 7)] for number in range(4)]
    book = paged_book(pages)
    assert layout_signs(book) == ({1: PAGE_NUMBER, 3: PAGE_NUMBER, 5: PAGE_NUMBER, 7: PAGE_NUMBER},)
    # A poem's number at the top of each page isn't: it doesn't go up with the page.
    poems = [[str(number * 2 + 1), NIGHT, NIGHT] for number in range(4)]
    assert layout_signs(paged_book(poems)) == ({},)
    # Nor is one in the middle of a page.
    middle = [[NIGHT, str(number + 7), NIGHT] for number in range(4)]
    assert layout_signs(paged_book(middle)) == ({},)
    # And only a book laid out in pages has page numbers by where they are.
    lines = tuple(line for page in pages for line in page)
    assert layout_signs(Book("T", (), "en", (Chapter("One", lines),))) == ({},)


def test_a_page_number_needs_more_than_its_shape() -> None:
    """From the review of PR #63: "12" alone may be a poem's number, "CONTENTS" a poem's
    name, "[Music.]" a stage direction. Each needs something more to be dropped."""
    # A number between two parts of one sentence: a scan's page broke it there.
    assert junk_signs(["When the White Rabbit with pink", "2", "eyes ran by."])[1] == PAGE_NUMBER
    assert junk_signs(["The end of a poem.", "2", "The next poem"])[1] is None
    assert junk_signs(["XII", "12", "When I was one-and-twenty"])[1] is None
    # From the corpus sweep: a number in a table or a list, on a line of its own between
    # short lines, or after a label, is the book's own. War and Peace (Standard Ebooks), and
    # a Dutch gardening book (Project Gutenberg #76005): "planting depth: 10 cm".
    letters = ["in which the first nine letters", "a", "1", "b", "2", "c", "3"]
    assert [junk_signs(letters)[i] for i in (2, 4, 6)] == [None, None, None]
    assert junk_signs(["Hyacinthen:", "Plantdiepte:", "10", "c.M.;"])[2] is None
    assert junk_signs(["The bulbs are set at a depth of:", "10", "centimetres or so"])[1] is None
    guns = [
        "24",
        "guns of the artillery of the Guards",
        "30",
        "guns of Campan\u2019s division, and",
        "8",
        "guns of Friant\u2019s and Dessaix\u2019s divisions",
        "in all 62 guns.",
    ]
    assert [junk_signs(guns)[i] for i in (0, 2, 4)] == [None, None, None]
    # The heading of a contents list only counts over a list.
    assert junk_signs(["CONTENTS", "I wrote it all down."]) == (None, None)
    assert junk_signs(["List of Illustrations", "Text."]) == (None, None)
    # A page number on a line of its own inside a list (an entry too long for one line) is
    # part of it, and so is the "PAGE" over the list's numbers.
    lines = ["CONTENTS", "PAGE", "Down the Rabbit-Hole 1", "The Pool of Tears", "11", "Bill 22"]
    signs = junk_signs(lines)
    assert signs[0] == signs[1] == CONTENTS_HEADING and signs[4] == PAGE_NUMBER
    assert signs[3] is None  # the entry's words, without its number
    # Entries with dot leaders count with no heading over them, but only in a run.
    lines = ["Preface .... xi", "I. One Dollar ........ 1", "II. The Combs ...... 9"]
    assert junk_signs(lines) == (CONTENTS_ENTRY,) * 3
    assert junk_signs(["Wait.... 12", "Text."]) == (None, None)


@pytest.mark.parametrize(
    "line",
    [
        "To Edwin J. Ellis",  # a dedication
        "A Dramatic Poem in Two Scenes",
        "From the Gaelic",
        "First Shepherd",  # a speaker in a verse play
        "Goes.",  # a stage direction
        "[Music.]",
        "[Exit Ghost.]",
        "CONTENTS",  # a poem's name
        "Epilogue",
        "XII",
        "12",
        "Produced by Mr. Charles Frohman",  # a play's programme
        # The story's own editor's note, at the end of Chambers's "The Repairer of
        # Reputations" (The King in Yellow, 1895)
        "[EDITOR\u2019S NOTE.\u2014Mr. Castaigne died yesterday in the Asylum for Criminal "
        "Insane.]",
        # A plain-text book's own footnotes and sidenotes: left to the footnote rules.
        "[Footnote 1: Pope.]",
        "[Footnote 2: The author was then living at Highbury.]",
        "[Sidenote: The king returns]",
    ],
)
def test_short_real_lines_are_kept_whatever_the_model_says(line: str) -> None:
    """The review's finding (a): a drop needs evidence, not a short line's shape."""
    lines = ["The verse before it", line, "And the verse after it"]
    for verdict in (Verdict.DROP, Verdict.CHAPTER_START):
        assert 1 not in apply_verdicts(lines, {1: verdict}).dropped
    judged = judge_book(
        Book("Poems", (), "en", (Chapter("Poems", tuple(lines)),)), FakeModel([DROP_EVERYTHING])
    )
    assert judged.dropped == 0


def test_a_book_without_pages_has_no_running_headers() -> None:
    """In an EPUB, a line with a number that comes up again and again is the book's text."""
    lines = (
        "THE POOL OF TEARS 13",
        NIGHT,
        "THE POOL OF TEARS 14",
        NIGHT,
        "THE POOL OF TEARS 15",
        NIGHT,
    )
    book = Book("Alice", (), "en", (Chapter("The Pool of Tears", lines),))
    assert running_headers(book) == (frozenset(),)
    assert set(junk_signs(lines)) == {None}
    judged = judge_book(book, FakeModel([DROP_EVERYTHING]))
    assert judged.dropped == 0


def test_the_lines_inside_an_editors_note_split_over_lines() -> None:
    lines = ["[Illustration:", "The White Rabbit", "]", "Down, down, down."]
    assert junk_signs(lines) == (EDITORS_NOTE, INSIDE_NOTE, INSIDE_NOTE, None)
    lines = ["[Illustration:", "Alice", "“Who are you?” ]", "Text."]
    assert junk_signs(lines)[1:3] == (INSIDE_NOTE, INSIDE_NOTE)
    # With no closing bracket soon after, the lines after it are the book's own.
    lines = ["[Illustration:", "And the sky was blue", "Text.", "More.", "Then more.", "]"]
    assert junk_signs(lines)[1] is None
    # A note that isn't an editor's ("[Published in") marks nothing.
    lines = ['[Published in "A Masque of Poets"', "at the request of a friend.]"]
    assert junk_signs(lines) == (None, None)


def test_a_footnote_split_over_lines_is_never_half_left_out() -> None:
    """A plain-text footnote is the book's own: none of it has a sign of junk, so a model
    that drops everything can't leave out its opening and have the rest read alone."""
    lines = (
        "It was a fine day.",
        "[Footnote 4: This is a longer note",
        "that goes over two lines of text",
        "and ends here]",
        "[Sidenote: The king",
        "returns]",
        "The end.",
    )
    assert set(junk_signs(lines)) == {None}
    book = Book("Notes", (), "en", (Chapter("Notes", lines),))
    judged = judge_book(book, FakeModel([DROP_EVERYTHING]))
    assert judged.dropped == 0
    assert judged.book.chapters[0].paragraphs == lines


@pytest.mark.parametrize(
    ("line", "title"),
    [
        ("THE POOL OF TEARS", True),
        ("The Pool of Tears", True),
        ("Down the Rabbit-Hole", True),
        ("Advice from a Caterpillar", True),
        ("Epilogue", True),
        ("Alice’s Evidence", True),
        ("And the sky was blue", False),
        ("Because I could not stop for Death", False),
        ("Rise from bed", False),
        ("12", False),
        ("", False),
    ],
)
def test_looks_like_title(line: str, title: bool) -> None:
    assert looks_like_title(line) is title


def test_a_line_of_verse_cant_start_a_chapter() -> None:
    lines = ["Text.", "And the sky was blue", "More text."]
    edit = apply_verdicts(lines, {1: Verdict.CHAPTER_START})
    assert edit.starts == ()
    assert edit.refused[0].reason.startswith("it isn't set like a heading")


def test_check_edit_catches_a_dropped_line_with_no_sign_of_junk() -> None:
    lines = ("Text.", "Dear Sir", "More text.")
    kept = Section(None, ("Text.", "More text."))
    with pytest.raises(EditCheckError, match="no sign of junk"):
        check_edit(Edit(lines, (kept,), (1,), (), signs=(None, None, None)))
    with pytest.raises(EditCheckError, match="no sign of junk"):
        check_edit(Edit(lines, (kept,), (1,), ()))  # no signs at all
    check_edit(Edit(lines, (kept,), (1,), (), signs=(None, PAGE_NUMBER, None)))


# --- asking the model ---

NO_CONTEXT = JudgeOptions(context_lines=0)


def test_judge_lines_maps_request_numbers_back_to_the_whole_text() -> None:
    lines = [f"[Pg {i}]" for i in range(5)]
    model = FakeModel([{"drop": [2]}, {"drop": [1], "chapter_start": [2]}])
    verdicts = judge_lines(lines, model, JudgeOptions(window_lines=3, context_lines=0))
    assert verdicts == {1: Verdict.DROP, 3: Verdict.DROP, 4: Verdict.CHAPTER_START}
    assert model.prompts[1] == "[1] [Pg 3]\n[2] [Pg 4]\n\nLabel lines 1, 2."
    assert [model.asked(i) for i in range(2)] == [[1, 2, 3], [1, 2]]


def test_judge_lines_shows_context_but_only_asks_about_short_non_sentences() -> None:
    lines = [STORY[1], STORY[3], STORY[6], "[Pg 12]", STORY[7], STORY[1], STORY[3]]
    model = FakeModel([{"drop": [3]}])
    stats = Stats()
    verdicts = judge_lines(lines, model, JudgeOptions(context_lines=2), stats)
    assert verdicts == {3: Verdict.DROP}
    assert model.asked() == [3]  # "[Pg 12]", the 4th line, is the 3rd line shown
    shown = model.prompts[0].splitlines()
    assert len(shown) == 7  # 5 lines, a blank line, the question
    assert shown[0].startswith("[1] pennies.") and shown[4].startswith("[5] One dollar")
    assert shown[-1] == "Label line 3."
    assert stats.lines_asked == 1 and stats.requests == 1


def test_a_bad_reply_is_asked_again_then_the_lines_are_kept() -> None:
    lines = ["[Pg 12]", "[Illustration]"]
    model = FakeModel(["oops", '{"1": "drop", "2": "keep"}'])
    stats = Stats()
    assert judge_lines(lines, model, stats=stats) == {0: Verdict.DROP}
    assert stats.requests == 2 and stats.failed_requests == 0 and len(stats.errors) == 1

    model = FakeModel(["oops", '{"1": "drop"}'])
    stats = Stats()
    assert judge_lines(lines, model, stats=stats) == {}
    assert stats.failed_requests == 1
    assert stats.prompt_tokens == 20 and stats.generated_tokens == 6


def test_a_timed_out_request_is_kept_and_the_next_one_is_asked() -> None:
    lines = [f"[Pg {i}]" for i in range(6)]
    model = FakeModel([{"drop": [1]}, ModelTimeout("slow"), {"drop": [2]}])
    stats = Stats()
    verdicts = judge_lines(lines, model, JudgeOptions(window_lines=2, context_lines=0), stats)
    assert verdicts == {0: Verdict.DROP, 5: Verdict.DROP}  # lines 2 and 3 kept as they were
    assert stats.timeouts == 1 and stats.failed_requests == 1
    assert "lines 3-4: no answer within" in stats.errors[0]


def test_timeouts_in_a_row_stop_the_pass_with_what_it_had_so_far() -> None:
    lines = [f"[Pg {i}]" for i in range(8)]
    model = FakeModel([{"drop": [1]}, ModelTimeout("slow"), ModelTimeout("slow")])
    with pytest.raises(JudgeStopped, match="took too long 2 times in a row") as stopped:
        judge_lines(lines, model, JudgeOptions(window_lines=2, context_lines=0))
    assert stopped.value.verdicts == {0: Verdict.DROP}
    assert "converted without it" in str(stopped.value)


def test_a_timeout_between_answers_doesnt_count_towards_stopping() -> None:
    lines = [f"[Pg {i}]" for i in range(8)]
    model = FakeModel([ModelTimeout("slow"), {}, ModelTimeout("slow"), {"drop": [2]}])
    verdicts = judge_lines(lines, model, JudgeOptions(window_lines=2, context_lines=0))
    assert verdicts == {7: Verdict.DROP}


def test_a_model_that_stops_working_stops_the_pass() -> None:
    model = FakeModel([{"drop": [1]}, ModelError("llama-server isn't running")])
    with pytest.raises(JudgeStopped, match="stopped working") as stopped:
        judge_lines(
            ["[Pg 12]", "[Pg 13]", "[Pg 14]"], model, JudgeOptions(window_lines=2, context_lines=0)
        )
    assert stopped.value.verdicts == {0: Verdict.DROP}


def test_the_time_limit_grows_with_the_request_and_follows_measured_speeds() -> None:
    options = JudgeOptions()
    small = messages(["x"] * 5, [1, 2, 3, 4, 5], options)
    large = messages(["word " * 30] * 40, list(range(1, 41)), options)
    fresh = Stats()
    # Before any reply: what the slowest supported speeds allow.
    assert request_timeout(large, 336, fresh, options) > request_timeout(small, 56, fresh, options)
    assert request_timeout(small, 56, fresh, options) >= options.min_timeout
    # After replies: a multiple of what the measured speeds predict, never under the minimum.
    fast = Stats(
        requests=1, prompt_tokens=1000, prompt_ms=10_000, generated_tokens=100, generated_ms=4_000
    )  # 100 and 25 tokens a second
    chars = sum(len(message["content"]) for message in large)
    expected = (chars / 3) / 100 + 336 / 25
    assert request_timeout(large, 336, fast, options) == pytest.approx(4 * expected)
    assert request_timeout(small, 56, fast, options) == options.min_timeout
    assert request_timeout(large, 336, fast, options) < request_timeout(large, 336, fresh, options)


def test_judge_lines_passes_the_time_limit_to_the_model() -> None:
    model = FakeModel([{}, {}])
    judge_lines(
        [f"[Pg {i}]" for i in range(4)], model, JudgeOptions(window_lines=2, context_lines=0)
    )
    assert all(timeout >= JudgeOptions().min_timeout for timeout in model.timeouts)


# --- whole books ---


def test_judge_book_splits_chapters_and_proves_every_kept_line_is_spoken() -> None:
    book = Book(
        title="The Gift of the Magi",
        authors=("O. Henry",),
        language="en",
        chapters=(Chapter("CHAPTER I.", STORY),),
    )
    model = FakeModel([{"drop": [1, 3, 5], "chapter_start": [6]}])
    judged = judge_book(book, model)
    assert [c.title for c in judged.book.chapters] == ["CHAPTER I.", "CHAPTER II."]
    assert judged.book.chapters[0].paragraphs == (STORY[1], STORY[3])
    assert judged.book.chapters[1].paragraphs == (STORY[6], STORY[7])
    assert judged.dropped == 3 and judged.refused == 0
    every_word = " ".join(c for ch in judged.book.chapters for c in ch.spoken_paragraphs())
    for i, line in enumerate(STORY):
        if i not in {0, 2, 4}:
            assert line in every_word


def test_a_chapter_start_that_would_make_cleanup_leave_out_text_is_taken_back() -> None:
    """Cleanup leaves out a short dedication before the first numbered chapter as front
    matter. Under a "Dedication" heading that the story runs on from, a chapter start at
    "CHAPTER II." would make the story's opening such a section, so it's taken back, and
    every line is still spoken. (Since #155, a short opening titled like the book, or with
    no title, is read when it holds text of its own, so those no longer lose it.)"""
    book = Book("The Gift of the Magi", (), "en", (Chapter("Dedication", STORY),))
    split = (Chapter("Dedication", STORY[:5]), Chapter("CHAPTER II.", STORY[6:]))
    assert clean(book).skipped == frozenset()
    assert clean(replace(book, chapters=split)).skipped == {0}  # what the start would do
    judged = judge_book(book, FakeModel([{"drop": [1, 3, 5], "chapter_start": [6]}]))
    assert judged.edits[0].starts == ()
    assert [(r.line, r.reason) for r in judged.edits[0].refused] == [(5, START_LOSES_TEXT)]
    assert judged.dropped == 3
    spoken_lines = spoken_after_cleanup(judged.book)
    assert all(spoken_lines[line] for i, line in enumerate(STORY) if i not in {0, 2, 4})
    # In a book that starts with a numbered chapter, nothing is front matter: it stays.
    numbered = Book("T", (), "en", (Chapter("CHAPTER I.", STORY),))
    judged = judge_book(numbered, FakeModel([{"drop": [1, 3, 5], "chapter_start": [6]}]))
    assert judged.edits[0].starts == (5,)


def test_a_signature_made_a_heading_that_cleanup_would_leave_out_is_taken_back() -> None:
    """After Gulliver's Travels (Standard Ebooks): a start on the signature "Richard Sympson"
    at the end of a short introduction would make it a heading with nothing under it, in the
    book's opening run, where cleanup leaves an empty section out as front matter. The rules
    alone speak it, so the start is taken back. (A heading the book already had may go
    unspoken: it heads nothing.)"""
    letter = tuple(f"Sentence {n} of the letter, {' '.join(['word'] * 9)}." for n in range(5))
    book = Book("Gulliver\u2019s Travels", (), "en", (
        Chapter("Introduction", ("The Publisher to the Reader",
                                 "[As given in the original edition.]", *letter,
                                 "Richard Sympson")),
        Chapter("Preface", ("A Letter from Captain Gulliver to His Cousin Sympson",
                            "Written in the Year 1727", *letter, "April 2, 1727")),
        Chapter("Part I: A Voyage to Lilliput", ()),
        Chapter("I", tuple(f"Story {n}, {' '.join(['word'] * 9)}." for n in range(30))),
    ))  # fmt: skip
    judged = judge_book(book, FakeModel([START_EVERYTHING] * 4))
    assert [r.line for r in judged.edits[0].refused if r.reason == START_LOSES_TEXT] == [7]
    assert judged.edits[1].starts == (1, 7)  # here cleanup keeps both: they stay
    assert spoken_after_cleanup(book) - spoken_after_cleanup(judged.book) == Counter()


ORCHARD_PROLOGUE = (
    "Before the first frost the old orchard behind the mill was a place of wonder. The apples "
    "hung low and red, and the children of the village came every evening to gather the "
    "windfalls. Old Martin, who kept the mill, let them take what they wanted, so long as they "
    "left the young trees alone. He would sit on the step with his pipe and watch them, and "
    "tell them stories of the years when he was a boy and the orchard was new and green and "
    "very small."
)


def orchard() -> Book:
    """A Gutenberg-style text, as the TXT reader reads it: an untitled opening with the title,
    the byline, the producers' note and an 89-word prologue, then three chapters."""
    body = tuple(
        f"This is paragraph {n} of the chapter, and it tells of the long summer days in the "
        "valley when the river ran low and slow."
        for n in range(8)
    )
    opening = (
        "THE ORCHARD",
        "By A. Writer",
        "Produced by Jane Doe and the Online Distributed Proofreading Team",
        ORCHARD_PROLOGUE,
    )
    chapters = [Chapter("", opening)]
    for numeral in ("I", "II", "III"):
        chapters.append(Chapter(f"CHAPTER {numeral}", ("[Illustration]", *body)))
    return Book("The Orchard", ("A. Writer",), "en", tuple(chapters))


def test_the_reviews_opening_loses_no_text_when_its_producers_note_is_dropped() -> None:
    """From the review of PR #63, checked with the real LFM3-1.7B: leaving out the producers'
    note took the untitled opening under 100 words, so cleanup left it out as front matter,
    the 89-word prologue with it. Since #155, cleanup reads a short untitled opening that
    holds text of its own, so the prologue is spoken and the drop can stay. Whatever cleanup
    does, the judged book loses no word the rules alone speak beyond its dropped lines (the
    next tests are cases that still would, and take the drops back)."""
    book = orchard()
    assert len(ORCHARD_PROLOGUE.split()) == 89
    assert clean(book).skipped == frozenset()  # the rules alone speak the prologue
    judged = judge_book(book, FakeModel([DROP_EVERYTHING] * 4))
    assert [edit.dropped for edit in judged.edits] == [(2,), (0,), (0,), (0,)]
    lost = words_after_cleanup(book) - words_after_cleanup(judged.book) - dropped_words(judged)
    assert lost == Counter()
    assert spoken_after_cleanup(judged.book)[ORCHARD_PROLOGUE] == 1


def test_a_drop_that_stops_a_book_reading_as_all_front_matter_is_taken_back() -> None:
    """From the review of PR #63 (a fuzzer's small books): a book that's all front matter
    has none, so cleanup reads all of it. Leaving out the preface's "All rights reserved"
    makes the preface read as text, so the section before it, titled like the book and with
    its own notice, becomes a copyright page, and its two real sentences go unspoken. The
    section that lost them holds no drop, so the drops are taken back wherever they are
    (DROP_LOSES_TEXT), and every word is spoken."""
    rain = "The rain came down on the hills all night, and nobody slept in the house."
    fire = "They talked of the war and of the harvest until the fire burned low."
    preface = tuple(
        f"Sentence {n} of the preface, which tells how the book came to be written in the old mill."
        for n in range(8)
    )
    book = Book("The Orchard", ("A. Writer",), "en", (
        Chapter("THE ORCHARD", (rain, "All rights reserved", fire)),
        Chapter("Preface", (*preface, "All rights reserved")),
    ))  # fmt: skip
    assert clean(book).skipped == frozenset()
    without = replace(book, chapters=(book.chapters[0], Chapter("Preface", preface)))
    assert clean(without).skipped == {0}  # what the drop alone would do
    judged = judge_book(book, FakeModel([{}, DROP_EVERYTHING]))  # the preface's notice only
    assert judged.dropped == 0
    assert [(r.line, r.reason) for r in judged.edits[1].refused] == [(8, DROP_LOSES_TEXT)]
    assert words_after_cleanup(judged.book) == words_after_cleanup(book)


def test_only_the_drops_in_the_section_that_lost_text_are_taken_back() -> None:
    """From the review of PR #63: when a drop makes cleanup leave out a section, only the
    drops in the chapters that held its text are taken back. Cleanup leaves out a section
    titled "Epigraph" as front matter when it's under 100 words. This one is 102 with the
    producers' note, so it's read; without the note it's 92, and its passage would go
    unspoken. That drop is taken back (DROP_LOSES_TEXT). The "[Illustration]" dropped in
    chapter I cost nothing, so it stays left out."""
    passage = (
        "To my mother, who kept the old mill and the orchard behind it, and who taught me to "
        "love the apples, the river and the long summer evenings. She would sit on the step "
        "with her sewing and watch us gather the windfalls, and tell us stories of the years "
        "when she was a girl and the orchard was new and green and very small. This book is "
        "hers, as the orchard was, and everything else I have. I write it down now, in the "
        "winter, so that the children will know."
    )
    note = "Produced by Jane Doe and the Online Distributed Proofreading Team"
    body = tuple(
        f"This is paragraph {n} of the chapter, and it tells of the long summer days in the "
        "valley when the river ran low and slow."
        for n in range(8)
    )
    book = Book("The Orchard", ("A. Writer",), "en", (
        Chapter("Epigraph", (passage, note)),
        Chapter("CHAPTER I", ("[Illustration]", *body)),
        Chapter("CHAPTER II", body),
    ))  # fmt: skip
    assert len(passage.split()) + len(note.split()) == 102
    assert clean(book).skipped == frozenset()
    without = replace(book, chapters=(Chapter("Epigraph", (passage,)), *book.chapters[1:]))
    assert clean(without).skipped == {0}  # what the drop alone would do
    judged = judge_book(book, FakeModel([DROP_EVERYTHING] * 3))
    assert [(r.line, r.reason) for r in judged.edits[0].refused] == [(1, DROP_LOSES_TEXT)]
    assert [edit.dropped for edit in judged.edits] == [(), (0,), ()]
    assert spoken_after_cleanup(judged.book)[passage] == 1
    lost = words_after_cleanup(book) - words_after_cleanup(judged.book) - dropped_words(judged)
    assert lost == Counter()


def test_marks_cleanup_leaves_of_a_dropped_web_address_are_not_text_lost() -> None:
    """From the corpus sweep (a USGS fact sheet's reference list): cleanup takes the web
    address out of "https://doi.org/10.1093/biosci/biz045.]" and reads the ".]" left. The
    judged book, with the line dropped, doesn't, but those marks were the dropped line's,
    not text lost, so the drop stays."""
    lines = (
        "Rivers carry sand to the sea, and the sea gives it back to the shore.",
        "https://doi.org/10.1093/biosci/biz045.]",
    )
    book = Book("Sand", (), "en", (Chapter("CHAPTER I", lines),))
    assert words_after_cleanup(book)[".]"] == 1
    judged = judge_book(book, FakeModel([DROP_EVERYTHING]))
    assert judged.edits[0].dropped == (1,) and judged.edits[0].refused == ()


def test_small_books_lose_no_text_whatever_the_model_says() -> None:
    """A fuzz of small books of front matter, chapters, junk lines and sentences, with a
    model that labels each line at random. Cleaned, every judged book speaks every word the
    rules alone speak, but those of the lines it dropped and of headings left alone (the
    review of PR #63 found 49 such books in 6,000 losing real sentences to drops alone)."""
    sentences = (
        "The rain came down on the hills all night, and nobody slept in the house.",
        "She opened the letter slowly and read it twice before she spoke.",
        "It was the best of times, it was the worst of times.",
        "He walked to the river and sat on the stone wall for an hour.",
    )
    junk = (
        "Copyright 1916 by Foo", "[Illustration]", "All rights reserved", "[Pg 12]",
        "Produced by Jane Doe and the Online Distributed Proofreading Team",
        "Transcriber's Note", "CHAPTER I .... 1", "The Storm 14", "12", "THE ORCHARD",
    )  # fmt: skip
    titles = ("", "Preface", "Contents", "Introduction", "Prologue", "CHAPTER I", "CHAPTER II")
    for seed in range(400):
        rng = random.Random(seed)
        chapters = []
        for _ in range(rng.randint(1, 5)):
            lines = []
            for _ in range(rng.randint(0, 10)):
                roll = rng.random()
                if roll < 0.35:
                    lines.append(rng.choice(junk))
                elif roll < 0.5:
                    lines.append(rng.choice(titles[1:]))
                else:
                    lines.append(" ".join(rng.sample(sentences, rng.randint(1, 3))))
            chapters.append(Chapter(rng.choice(titles), tuple(lines)))
        book = Book("The Orchard", ("A. Writer",), "en", tuple(chapters))
        judged = judge_book(book, RandomModel(seed))
        cleaned = clean(judged.book)
        alone = {title.strip() for title, _ in judged_lines(book)} | {
            edit.original[index].strip()
            for edit in judged.edits
            for index, sign in enumerate(edit.signs)
            if sign
        }
        headings = Counter(
            word
            for index in cleaned.skipped
            if not cleaned.book.chapters[index].paragraphs
            and cleaned.book.chapters[index].title.strip() in alone
            for word in cleaned.book.chapters[index].title.split()
        )
        lost = (
            words_after_cleanup(book)
            - words_after_cleanup(judged.book)
            - dropped_words(judged)
            - headings
        )
        assert lost == Counter(), (seed, lost)


def test_left_out_lines_are_grouped_and_any_can_be_put_back() -> None:
    chapters = (
        Chapter("The Pool", ("[Illustration]", "Text one.", "[Pg 12]")),
        Chapter("The Rabbit", ("[Illustration]", "Text two.")),
    )
    book = Book("T", (), "en", chapters)
    judged = judge_book(book, FakeModel([DROP_EVERYTHING, DROP_EVERYTHING]))
    assert judged.dropped == 3
    groups = judged.left_out()
    assert [(g.text, g.places, g.chapters) for g in groups] == [
        ("[Illustration]", ((0, 0), (1, 0)), ("The Pool", "The Rabbit")),  # the most first
        ("[Pg 12]", ((0, 2),), ("The Pool",)),
    ]
    # Put one back: the book is made again with it, and it's still listed.
    restored = judged.restore([(1, 0)])
    assert [c.paragraphs for c in restored.book.chapters] == [
        ("Text one.",),
        ("[Illustration]", "Text two."),
    ]
    assert restored.dropped == 2 and restored.restored == {(1, 0)}
    assert [g.places for g in restored.left_out()] == [((0, 0), (1, 0)), ((0, 2),)]
    # Leave it out again.
    again = restored.restore([])
    assert again.book == judged.book and again.dropped == 3
    # Only dropped lines can be put back: anything else is kept as it was anyway.
    assert judged.restore([(0, 1)]).book == judged.book


def test_judge_book_keeps_a_title_whose_lines_were_all_dropped() -> None:
    chapter = Chapter("I. THE GIFT", ("[Illustration]", "[Pg 12]", "CHAPTER II.", "Text."))
    model = FakeModel([{"drop": [1, 2], "chapter_start": [3]}])
    judged = judge_book(Book("T", (), None, (chapter,)), model)
    assert [(c.title, c.paragraphs) for c in judged.book.chapters] == [
        ("I. THE GIFT", ()),
        ("CHAPTER II.", ("Text.",)),
    ]


def test_judge_book_with_an_untitled_chapter_starting_with_a_heading() -> None:
    chapter = Chapter("", ("CHAPTER I.", "Text."))
    model = FakeModel([{"drop": [], "chapter_start": [1]}])
    judged = judge_book(Book("T", (), None, (chapter,)), model)
    assert [(c.title, c.paragraphs) for c in judged.book.chapters] == [("CHAPTER I.", ("Text.",))]


def test_judge_book_never_stops_the_conversion_when_the_model_does() -> None:
    chapters = (
        Chapter("One", ("[Pg 12]", "Text one.")),
        Chapter("Two", ("[Pg 13]", "Text two.")),
        Chapter("Three", ("[Pg 14]", "Text three.")),
    )
    model = FakeModel([{"drop": [1]}, ModelError("gone")])
    judged = judge_book(Book("T", (), None, chapters), model)
    assert judged.stopped is not None and "stopped working" in judged.stopped
    assert [c.paragraphs for c in judged.book.chapters] == [
        ("Text one.",),  # judged before the model stopped
        ("[Pg 13]", "Text two."),  # the rest is kept as it was
        ("[Pg 14]", "Text three."),
    ]
    assert judged.dropped == 1


def test_judge_book_can_judge_only_the_ends_of_the_book() -> None:
    chapters = tuple(Chapter(f"C{i}", ("[Pg 12]", f"Text {i}.")) for i in range(4))
    model = FakeModel([{"drop": [1]}, {"drop": [1]}])
    judged = judge_book(Book("T", (), None, chapters), model, edges=2)
    assert [c.paragraphs for c in judged.book.chapters] == [
        ("Text 0.",),
        ("[Pg 12]", "Text 1."),
        ("[Pg 12]", "Text 2."),
        ("Text 3.",),
    ]
    assert judged.stopped is None and len(model.prompts) == 2


def test_edge_ranges_count_paragraphs_across_chapters() -> None:
    def book(*sizes: int) -> Book:
        return Book("T", (), None, tuple(Chapter("", ("x",) * n) for n in sizes))

    assert edge_ranges(book(3, 4), None) == [[range(3)], [range(4)]]
    assert edge_ranges(book(3, 4), 4) == [[range(3)], [range(4)]]  # short enough: all of it
    assert edge_ranges(book(3, 0, 10, 3), 4) == [
        [range(3)],
        [],
        [range(0, 1), range(9, 10)],
        [range(3)],
    ]
    assert edge_ranges(book(20), 5) == [[range(0, 5), range(15, 20)]]
    # Every paragraph is in at most one range, and the ranges cover exactly 2 x edges.
    ranges = edge_ranges(book(7, 1, 30, 2, 9), 6)
    assert sum(len(part) for parts in ranges for part in parts) == 12


def test_check_chapters_catches_a_lost_title() -> None:
    chapter = Chapter("Contents", ("The Gift 1", "Text."))
    edit = apply_verdicts(chapter.paragraphs, {0: Verdict.DROP}, title=chapter.title)
    assert chapters_from(chapter, edit) == [Chapter("Contents", ("Text.",))]
    with pytest.raises(EditCheckError):
        check_chapters(chapter, edit, [Chapter("", ("Text.",))])


def test_a_model_that_drops_everything_only_loses_short_lines() -> None:
    """The worst case: the model drops every line it's asked about. Only short lines that
    aren't sentences or headings go."""
    chapter = Chapter("", STORY)
    model = FakeModel([DROP_EVERYTHING])
    judged = judge_book(Book("T", (), None, (chapter,)), model)
    kept = [p for c in judged.book.chapters for p in c.spoken_paragraphs()]
    # Every sentence stays, and so does the chapter heading.
    assert kept == [STORY[1], STORY[3], "CHAPTER II.", STORY[6], STORY[7]]
    assert [line for line in STORY if line not in kept] == [STORY[0], "12", "[Pg 13]"]
    assert judged.refused == 1  # the heading: the sentences weren't even asked about
    assert model.asked() == [1, 3, 5, 6]


@pytest.mark.parametrize(
    ("line", "heading"),
    [
        ("CHAPTER II.", True),
        ("I. A SCANDAL IN BOHEMIA", True),
        ("Part Two", True),
        ("II", True),  # a chapter number: capital roman numerals
        ("XIV.", True),  # a poem's number
        ("IV Young Night-Thought", True),  # and its title
        ("ACT I", True),  # a play's acts and scenes
        ("SCENE II. Elsinore. A room of state in the Castle.", True),
        ("12", False),  # a page number
        ("xiv", False),  # a page number in the front matter
        ("THE GIFT OF THE MAGI", False),  # a running header
        ("Heading to Chapter I. 1", False),
        ("Actually", False),
    ],
)
def test_looks_like_heading(line: str, heading: bool) -> None:
    assert looks_like_heading(line) is heading


@pytest.mark.parametrize(
    ("line", "sentence"),
    [
        ("“Yes.”", True),
        ("So Della did it.", True),
        ("“Is anyone there?” she called.", True),
        ("Well…", True),
        ("_She stopped._", True),
        ("(See the note.)", True),
        ("“But your client—”", True),
        ("“Precisely so. But how—”", True),
        ("“Very truly yours,", True),
        ("I took the paper from him and read as follows:", True),
        ("“He came down to see the place”", True),  # dialogue, even with no full stop
        ("“VIOLET HUNTER.”", True),  # a letter's signature, in capitals, in quotes
        ("“‘JEPHRO RUCASTLE.’", True),
        ("“I’m the tallest” 9", False),  # a list of illustrations: ends in a page number
        ("[Illustration:", False),
        ("[_Exit Ghost._]", True),  # a play's stage direction
        ("[Enter Lane.]", True),
        ("[Illustration.]", False),  # an editor's note
        ("[_Copyright 1894 by George Allen._]]", False),
        ("[Transcriber's note: see the end.]", False),
        ("[1] A small landowner.", False),  # a footnote, with its number
        ("Heading to Chapter XXX. 209", False),
        ("Frontispiece iv", False),
        ("12", False),
        ("THE GIFT OF THE MAGI", False),
        ("CHAPTER II.", False),  # no lowercase: a heading
        ("PREFACE.", False),
        ("Mr. and Mrs. Bennet 5", False),
        ("[Illustration: The arrival.]", False),
        ("[_Copyright 1894 by George Allen._]]", False),
        ("*", False),
        ("", False),
    ],
)
def test_looks_like_sentence(line: str, sentence: bool) -> None:
    assert looks_like_sentence(line) is sentence


def test_a_short_sentence_is_never_dropped_unless_the_guard_is_off() -> None:
    edit = apply_verdicts(STORY, {7: Verdict.DROP})
    assert edit.dropped == () and edit.refused[0].reason == "it looks like a sentence"
    # With the guard off, a sentence still needs a sign of junk to go.
    edit = apply_verdicts(STORY, {7: Verdict.DROP}, JudgeOptions(keep_sentences=False))
    assert edit.dropped == () and edit.refused[0].reason.startswith("nothing marks it as junk")
    lines = [STORY[1], "Copyright, 1916,"]
    assert apply_verdicts(lines, {1: Verdict.DROP}).dropped == ()
    edit = apply_verdicts(lines, {1: Verdict.DROP}, JudgeOptions(keep_sentences=False))
    assert edit.dropped == (1,)


@pytest.mark.parametrize(
    ("line", "entry"),
    [
        ("I. Down the Rabbit-Hole 1", True),
        ("Heading to Chapter IV. 18", True),
        ("Mr. and Mrs. Bennet 5", True),
        ("Preface .... xi", True),
        ("Frontispiece iv", True),
        ("Chapter 12", False),  # a heading, not an entry
        ("CHAPTER III. The Pool of Tears 21", False),
        ("PART II", False),  # a capital roman numeral ends a heading, not a page number
        ("THE LAST DAY OF CIVIL", False),
        ("12", False),
    ],
)
def test_looks_like_contents_entry(line: str, entry: bool) -> None:
    assert looks_like_contents_entry(line) is entry


def test_contents_entries_can_go_even_when_they_start_with_a_chapter_number() -> None:
    assert not looks_like_heading("I. Down the Rabbit-Hole 1")
    edit = apply_verdicts(["CONTENTS", "I. Down the Rabbit-Hole 1"], {1: Verdict.DROP})
    assert edit.dropped == (1,)


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("Heading to Chapter IV. 18", "it looks like a contents entry"),
        ("“The apothecary came” 43", "it looks like a contents entry"),
        ("So Della did it.", "it reads as a sentence, not a heading"),
        # A formula's number, then the rest of the sentence (Calculus Made Easy, from its
        # PDF): not a numbered chapter such as "1 Purpose".
        ("1 us when we reach the chapter on integrating.", "it reads as a sentence, not a heading"),
        ("[Illustration:", "a note in brackets isn't a heading"),
        ("OF", "it's too short to be a heading"),
        ("\u2014-Thomas Wentworth Higginson", "it looks like a signature"),
        ("F. W. P.", "it looks like a signature"),
        ("C. L. D.", "it looks like a signature"),  # not a chapter numbered "C."
    ],
)
def test_a_chapter_start_on_a_contents_entry_or_a_sentence_is_refused(
    line: str, reason: str
) -> None:
    edit = apply_verdicts(["Text.", line, "More text."], {1: Verdict.CHAPTER_START})
    assert edit.starts == ()
    assert edit.refused[0].reason == reason


@pytest.mark.parametrize("line", ["1 Purpose", "1. The Storm.", "12 Years a Slave", "2 Kings"])
def test_a_numbered_heading_can_still_start_a_chapter(line: str) -> None:
    edit = apply_verdicts(["Text.", line, "More text."], {1: Verdict.CHAPTER_START})
    assert edit.starts == (1,)


@pytest.mark.parametrize(
    ("line", "signature"),
    [
        ("F. W. P.", True),
        ("---Thomas Wentworth Higginson", True),
        ("\u2014Shakespeare.", True),
        ("[Illustration]", False),
        ("[Pg 12]", False),
        ("Transcriber's Note", False),
    ],
)
def test_signatures_are_never_dropped(line: str, signature: bool) -> None:
    edit = apply_verdicts(["Yours truly,", line], {1: Verdict.DROP})
    assert (edit.dropped == ()) is signature


def test_a_chapter_start_on_an_unnumbered_heading_is_allowed() -> None:
    lines = ["Text.", "Down the Rabbit-Hole", "Alice was beginning to get very tired."]
    edit = apply_verdicts(lines, {1: Verdict.CHAPTER_START})
    assert edit.starts == (1,)


def test_the_title_under_a_chapter_heading_is_never_dropped() -> None:
    lines = ["CHAPTER I.", "A NARROW ESCAPE", "Text.", "II", "BEGINNING LIFE AS A PRINTER"]
    verdicts = {1: Verdict.DROP, 4: Verdict.DROP}
    edit = apply_verdicts(lines, verdicts)
    assert edit.dropped == ()
    assert [r.reason for r in edit.refused] == ["it's the title under a chapter heading"] * 2
    lines = ["Text.", "IV", "THE RABBIT SENDS IN A LITTLE BILL"]  # a number the model found
    edit = apply_verdicts(lines, {1: Verdict.CHAPTER_START, 2: Verdict.DROP})
    assert edit.dropped == ()
    # A page number in figures doesn't name the line after it.
    lines = ["Text.", "1", "TRANSCRIBER'S NOTE", "More text."]
    signs = (None, PAGE_NUMBER, PRODUCERS_NOTE, None)  # "1" at the edge of its page
    edit = apply_verdicts(lines, {1: Verdict.DROP, 2: Verdict.DROP}, signs=signs)
    assert edit.dropped == (1, 2)
    # A chapter's own title counts as the heading before its first line.
    edit = apply_verdicts(["A NARROW ESCAPE", "Text."], {0: Verdict.DROP}, title="CHAPTER I.")
    assert edit.dropped == ()
    # Under a heading that has a name already, a short line with a sign of junk can go.
    lines = ["I. A SCANDAL IN BOHEMIA", "TRANSCRIBER'S NOTE", "Text."]
    assert apply_verdicts(lines, {1: Verdict.DROP}).dropped == (1,)
    edit = apply_verdicts(STORY, {0: Verdict.DROP}, title="The Gift of the Magi")
    assert edit.dropped == (0,)
    # But a page number, a contents entry or an editor's note under a heading can go.
    lines = ["CHAPTER II.", "[Illustration]", "Text.", "CHAPTER III.", "[Pg 14]"]
    edit = apply_verdicts(lines, {1: Verdict.DROP, 4: Verdict.DROP})
    assert edit.dropped == (1, 4)
    lines = ["The Gift ..... 1", "The Combs ..... 9", "Text."]
    edit = apply_verdicts(lines, {0: Verdict.DROP, 1: Verdict.DROP}, title="CHAPTER I.")
    assert edit.dropped == (0, 1)


def test_the_rest_of_a_sentence_on_its_own_line_is_never_dropped() -> None:
    assert looks_like_sentence("farther recommending to us")
    assert looks_like_sentence("smiles, with sniffles predominating")
    assert not looks_like_sentence("xiv")  # a page number in lowercase roman numerals
    assert not looks_like_sentence("p")


# --- books with a layout (PDF) ---


def laid_out_book() -> Book:
    """A book as the PDF reader makes it: its layout in ``raw``, and ``chapters`` built from
    the layout with every block kept."""
    blocks = (
        Block(("TRANSCRIBER'S NOTE",), page=0),
        Block(("One dollar and eighty-seven cents. That was all",), page=0),
        Block(("12",), page=0, band=Band.BOTTOM),
        Block(("and sixty cents of it was in pennies.",), page=1, continues=True),
        Block(("CHAPTER II.",), page=1),
        Block(("There was clearly nothing to do but flop down on the couch.",), page=1),
        Block(("So Della did it.",), role=Role.BODY, page=1),
    )
    raw = (RawChapter("I. THE GIFT OF THE MAGI", blocks),)
    found = clean(Book("T", (), None, (), None, raw), CleanupOptions.keep_everything())
    return Book("T", (), None, found.book.chapters, None, raw)


def test_a_book_with_a_layout_keeps_the_judges_edits_through_cleanup() -> None:
    """Cleanup rebuilds a PDF's chapters from its layout, so the edits go into the layout."""
    book = laid_out_book()
    assert "TRANSCRIBER'S NOTE" in clean(book).book.chapters[0].paragraphs  # the rules miss it
    model = FakeModel([{"drop": [1], "chapter_start": [5]}])
    judged = judge_book(book, model)
    assert judged.dropped == 1 and judged.refused == 0
    # The note and the heading. The page number is cleanup's, so the model isn't asked.
    assert model.asked() == [1, 5]
    # The judged book's layout has the edits, so cleanup keeps them.
    cleaned = clean(judged.book).book
    spoken_text = [p for chapter in cleaned.chapters for p in chapter.spoken_paragraphs()]
    assert spoken_text == [
        "I. THE GIFT OF THE MAGI",
        "One dollar and eighty-seven cents. That was all and sixty cents of it was in pennies.",
        "CHAPTER II.",
        "There was clearly nothing to do but flop down on the couch.",
        "So Della did it.",
    ]  # the rules still remove the page number, and join the paragraph it split
    # Its chapters are rebuilt from the edited layout, as the PDF reader builds them.
    found = clean(Book("T", (), None, (), None, judged.book.raw), CleanupOptions.keep_everything())
    assert judged.book.chapters == found.book.chapters
    # Every block kept is the very block it was, page, band and all, but the page number:
    # cleanup removes it, so it's marked as page furniture, and cleanup still does.
    kept = [block for chapter in judged.book.raw for block in chapter.blocks]
    original = [block for i, block in enumerate(book.raw[0].blocks) if i not in {0, 4}]
    assert kept[1] == replace(original[1], furniture=True) and not original[1].furniture
    assert [id(block) for i, block in enumerate(kept) if i != 1] == [
        id(block) for i, block in enumerate(original) if i != 1
    ]


def test_judge_book_keeps_the_readers_warnings() -> None:
    """What the reader couldn't read must still be said: convert.py starts its warnings
    from the book's, and cleanup passes them on."""
    warning = "Page 3 couldn't be read."
    chapter = Chapter(
        "One", ("And sixty cents of it was in", "12", "pennies, saved one at a time.")
    )
    book = Book("T", ("A",), "en", (chapter,), warnings=(warning,))
    judged = judge_book(book, FakeModel([DROP_EVERYTHING]))
    assert judged.dropped == 1
    assert judged.book.warnings == (warning,)
    assert clean(judged.book).book.warnings == (warning,)
    laid_out = replace(laid_out_book(), warnings=(warning,))
    judged = judge_book(laid_out, FakeModel([DROP_EVERYTHING]))
    assert judged.dropped == 1  # the note: the page number is left to cleanup
    assert judged.book.warnings == (warning,)
    assert clean(judged.book).book.warnings == (warning,)


def test_a_book_without_a_layout_has_none_after_the_judge() -> None:
    chapter = Chapter("The Gift of the Magi", ("TRANSCRIBER'S NOTE", "Text."))
    judged = judge_book(Book("T", (), None, (chapter,)), FakeModel([DROP_EVERYTHING]))
    assert judged.book.raw == ()
    assert clean(judged.book).book.chapters[0].paragraphs == ("Text.",)


def test_check_raw_chapters_catches_a_changed_or_lost_block() -> None:
    raw = laid_out_book().raw[0]
    lines = [" ".join(block.lines) for block in raw.blocks]
    edit = apply_verdicts(lines, {0: Verdict.DROP}, title=raw.title)
    made = raw_chapters_from(raw, edit)
    check_raw_chapters(raw, edit, made)
    assert made == [RawChapter(raw.title, raw.blocks[1:])]
    changed = Block(("One dollar and eighty-seven cents.",), page=0)
    with pytest.raises(EditCheckError):
        check_raw_chapters(raw, edit, [RawChapter(raw.title, (changed, *raw.blocks[2:]))])
    with pytest.raises(EditCheckError):
        check_raw_chapters(raw, edit, [RawChapter(raw.title, raw.blocks[2:])])
    with pytest.raises(EditCheckError):
        check_raw_chapters(raw, edit, [RawChapter("Another title", raw.blocks[1:])])


def test_judge_book_finds_running_headers_across_the_whole_book() -> None:
    raw = tuple(
        RawChapter(
            f"Chapter {page}",
            (
                Block((f"THE GIFT OF THE MAGI {11 + page}",), page=page),
                Block((f"Text {page}.",), page=page),
            ),
        )
        for page in range(3)
    )
    found = clean(Book("T", (), None, (), None, raw), CleanupOptions.keep_everything())
    book = Book("T", (), None, found.book.chapters, None, raw)
    judged = judge_book(book, FakeModel([DROP_EVERYTHING] * 3))
    assert judged.dropped == 3  # once a chapter, three times in the book
    alone = Book("T", (), None, found.book.chapters[:1], None, raw[:1])
    assert judge_book(alone, FakeModel([DROP_EVERYTHING])).dropped == 0  # once: no sign


def test_edge_ranges_count_the_blocks_of_a_book_with_a_layout() -> None:
    assert edge_ranges(laid_out_book(), 2) == [[range(0, 2), range(5, 7)]]


# --- the judged book is never worse, cleaned, than the rules alone make it ---

HEADER = "CH. I] EGYPTIAN AND PHOENICIAN MATHEMATICS {}"


def headed_book(pages: int = 8) -> Book:
    """After Rouse Ball's *A Short Account of the History of Mathematics* (1908), read from
    a PDF: a running header with the page's number at the top of every page, set apart in
    a band, so cleanup removes it, and a word broken over every page break ("geome-", the
    header, "try")."""
    blocks: list[Block] = []
    for page in range(pages):
        blocks.append(Block((HEADER.format(page + 2),), page=page, band=Band.TOP))
        if page:
            text = f"try was their art on page {page}, and they measured the land after floods."
            blocks.append(Block((text,), page=page, continues=True))
        blocks.append(Block(("[Illustration]",), page=page))
        if page < pages - 1:
            text = "The priests kept the records of the fields, and the history of geome-"
        else:
            text = "So ends the first chapter."
        blocks.append(Block((text,), page=page))
    raw = (RawChapter("CHAPTER I.", tuple(blocks)),)
    found = clean(Book("History", (), "en", (), None, raw), CleanupOptions.keep_everything())
    return Book("History", (), "en", found.book.chapters, None, raw)


def words_after_cleanup(book: Book) -> Counter[str]:
    """Every word cleanup has spoken (titles included), with how many times."""
    result = clean(book)
    return Counter(
        word
        for index in result.kept
        for text in result.book.chapters[index].spoken_paragraphs()
        for word in text.split()
    )


def dropped_words(judged: JudgedBook) -> Counter[str]:
    return Counter(word for e in judged.edits for i in e.dropped for word in e.original[i].split())


def test_a_running_header_cleanup_removes_is_never_read_out_whatever_the_model_does() -> None:
    """From the review of PR #63: on Rouse Ball's *History of Mathematics*, the model left out
    a running header on 5 pages and kept it on 2, so it no longer came up often enough for
    cleanup to remove it, and the book read out "geome-", the header, "try". Lines cleanup
    removes as page furniture aren't asked about now, and stay page furniture in the judged
    book, so a model that drops lines at random never makes cleanup read one out."""
    book = headed_book()
    rules = words_after_cleanup(book)
    # The rules remove the header, and join the word over each of the 7 page breaks.
    assert rules["EGYPTIAN"] == 0 and rules["geometry"] == 7
    for seed in range(8):
        model = RandomModel(seed)
        judged = judge_book(book, model)
        asked = lines_asked(model.prompts, model.schemas)
        assert asked and not any("EGYPTIAN" in line for line in asked)
        headers = [b for chapter in judged.book.raw for b in chapter.blocks if b.band is Band.TOP]
        assert len(headers) == 8 and all(header.furniture for header in headers)
        after = words_after_cleanup(judged.book)
        assert after - rules == Counter()  # nothing the rules leave out is read
        assert rules - after - dropped_words(judged) == Counter()  # nor lost


def test_page_furniture_stays_furniture_when_only_some_of_it_is_left_out() -> None:
    """The judged layout marks the blocks cleanup found as page furniture in the book as
    read (:attr:`Block.furniture`), so leaving out a running header on some pages can't
    leave too few of it on the rest for cleanup to count it as one."""
    book = headed_book()
    raw = book.raw[0]
    lines = [block_text(block) for block in raw.blocks]
    headers = [i for i, block in enumerate(raw.blocks) if block.band is Band.TOP]
    furniture = {block for _, block in find_furniture(book.raw)}
    assert furniture == set(headers)
    signs = [RUNNING_HEADER if i in headers else None for i in range(len(lines))]
    # Left out on every page but 2, as the model did on Rouse Ball's pages 3, 4, 6, 7 and 8.
    verdicts = {headers[page]: Verdict.DROP for page in (1, 2, 4, 5, 6, 7)}
    edit = apply_verdicts(lines, verdicts, title=raw.title, signs=signs)
    assert len(edit.dropped) == 6

    def read(chapters: Sequence[RawChapter]) -> str:
        cleaned = clean(Book("History", (), "en", (), None, tuple(chapters))).book
        return " ".join(text for chapter in cleaned.chapters for text in chapter.paragraphs)

    marked = raw_chapters_from(raw, edit, furniture)
    check_raw_chapters(raw, edit, marked, furniture)
    assert "EGYPTIAN" not in read(marked) and read(marked).count("geometry") == 7
    # Unmarked, the 2 left come up too few times to count, and are read out, breaking
    # "geome-" and "try" apart: what the review found.
    unmarked = raw_chapters_from(raw, edit)
    assert read(unmarked).count("EGYPTIAN") == 2 and read(unmarked).count("geometry") == 6
    # The check knows the furniture must be marked, and nothing else changed.
    with pytest.raises(EditCheckError):
        check_raw_chapters(raw, edit, unmarked, furniture)
    changed = [
        replace(marked[0], blocks=(replace(marked[0].blocks[0], page=99), *marked[0].blocks[1:]))
    ]
    with pytest.raises(EditCheckError):
        check_raw_chapters(raw, edit, changed, furniture)


TOM_SAWYER = "The Adventures of Tom Sawyer"
# Tom Sawyer's contents and list of illustrations (Project Gutenberg's EPUB, pg74): no page
# numbers, and entries that read as headings.
ENTRIES = (
    "CHAPTER I. Tom Plays\u2014The Fence\u2014A Trick",
    "CHAPTER II. Strong Temptations\u2014Strategic Movements",
    "CHAPTER III. Tom as a General\u2014Triumph and Reward",
    "CHAPTER IV. Mental Acrobatics\u2014Attending Sunday\u2014School",
    "CHAPTER V. A Useful Minister\u2014In Church\u2014The Climax",
)
PICTURES = ("Tom at Home", "Aunt Polly Beguiled", "A Good Opportunity", "Who\u2019s Afraid")


def tom_sawyer(*front: Chapter) -> Book:
    story = tuple(
        Chapter(
            f"CHAPTER {numeral}",
            tuple(
                f"Sentence {n} of chapter {numeral}, {' '.join(['word'] * 9)}." for n in range(3)
            ),
        )
        for numeral in ("I", "II", "III", "IV", "V")
    )
    return Book(TOM_SAWYER, ("Mark Twain",), "en", (*front, *story))


def test_a_contents_list_never_becomes_chapters() -> None:
    """From the review of PR #63: a model that starts a chapter at every line it may made
    each entry of Tom Sawyer's contents a chapter of its own ("CHAPTER II. Strong
    Temptations"), and each title in its list of illustrations, so cleanup read them all
    out, and the audiobook had 52 extra chapters. No chapter starts in a chapter titled as a
    contents list, a list of illustrations or an index, so the model isn't even asked."""
    index = Chapter("INDEX", ("Aunt Polly, 3", "Becky Thatcher, 12", "Injun Joe, 40"))
    book = tom_sawyer(Chapter("CONTENTS", ENTRIES), Chapter("ILLUSTRATIONS", PICTURES))
    book = replace(book, chapters=(*book.chapters, index))
    model = FakeModel([START_EVERYTHING] * 10)
    judged = judge_book(book, model)
    assert model.prompts == []
    assert judged.book == book
    titles = [c.title for c in clean(judged.book).book.chapters if c.title.startswith("CHAPTER")]
    assert titles == ["CHAPTER I", "CHAPTER II", "CHAPTER III", "CHAPTER IV", "CHAPTER V"]
    # Even when it's asked about them for another reason, a start there is refused.
    starts = dict.fromkeys(range(len(ENTRIES)), Verdict.CHAPTER_START)
    edit = apply_verdicts(ENTRIES, starts, title="CONTENTS")
    assert edit.starts == () and {r.reason for r in edit.refused} == {IN_A_LIST}


def test_no_chapter_starts_anywhere_in_a_contents_list_found_in_a_chapter() -> None:
    """A list found under a contents heading bars chapter starts on every line of it, from
    its heading to its last entry, lines between entries included; the text after it is
    the book's."""
    lines = (
        "CONTENTS",
        "PAGE",
        "I. Down the Rabbit-Hole 1",
        "The Pool of Tears 11",
        "The Caucus-Race",  # a line between entries
        "Advice from a Caterpillar 29",
        "CHAPTER I.",
        "Alice was beginning to get very tired.",
    )
    assert listed_lines(lines) == frozenset(range(6))
    edit = apply_verdicts(lines, dict.fromkeys(range(len(lines)), Verdict.CHAPTER_START))
    assert edit.starts == (6,)
    assert [(r.line, r.reason) for r in edit.refused] == [
        *((line, IN_A_LIST) for line in range(6)),
        (7, "it reads as a sentence, not a heading"),
    ]
    # The lines a model isn't asked about: the list's lines can only be dropped.
    model = FakeModel([START_EVERYTHING])
    judge_lines(lines, model)
    assert model.asked_lines() == [*lines[:4], lines[5], lines[6]]


def test_start_bars_say_why_by_where_the_line_is() -> None:
    lines = ("CONTENTS", "Down the Rabbit-Hole 1", "The Pool of Tears 11", "TEXT", "12")
    assert start_bars(lines, furniture=[4]) == {
        0: IN_A_LIST, 1: IN_A_LIST, 2: IN_A_LIST, 4: PAGE_FURNITURE
    }  # fmt: skip
    assert start_bars(("Tom at Home", "Jim"), title="List of Illustrations") == {
        0: IN_A_LIST, 1: IN_A_LIST
    }  # fmt: skip
    assert set(start_bars(("Cardan, 184",), title="General Index.")) == {0}
    assert start_bars(("Tom at Home", "Jim"), title="Tom at Home") == {}


def test_a_start_that_makes_cleanup_read_out_what_the_rules_leave_out_is_taken_back() -> None:
    """A contents list without page numbers on a title page isn't found as a list, so a
    start on each entry passes the guards. But cleanup leaves the title page out, and the
    entries made chapters would be read out (the first, a numbered chapter, would end the
    front matter). So the starts are taken back, and the book reads what the rules read."""
    title_page = Chapter(TOM_SAWYER, ("BY MARK TWAIN", "CONTENTS", *ENTRIES))
    book = tom_sawyer(title_page)
    starts = dict.fromkeys(range(len(title_page.paragraphs)), Verdict.CHAPTER_START)
    allowed = apply_verdicts(title_page.paragraphs, starts, title=TOM_SAWYER).starts
    assert allowed == (1, 2, 3, 4, 5, 6)  # the guards alone let them all through
    judged = judge_book(book, FakeModel([START_EVERYTHING] * 2))
    assert judged.edits[0].starts == ()
    assert [r.line for r in judged.edits[0].refused if r.reason == START_READS_JUNK] == [
        1, 2, 3, 4, 5, 6
    ]  # fmt: skip
    assert spoken_after_cleanup(judged.book) == spoken_after_cleanup(book)


def test_drops_that_make_cleanup_read_out_what_the_rules_leave_out_are_taken_back() -> None:
    """Cleanup tells a contents list by its lines: 3 or more, most of them, end in a page
    number. A model that leaves out the heading and most of the entries, but not all, leaves
    too few for that, and cleanup would read out the rest. So those drops are taken back."""
    numerals = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII")
    entries = tuple(
        f"{numeral}. The Tale of the Long Road Home and Away {page * 9 + 1}"
        for page, numeral in enumerate(numerals)
    )
    contents = Chapter("Of the Road", ("CONTENTS", *entries))
    story = tuple(
        Chapter(
            f"CHAPTER {numeral}",
            tuple(
                f"Sentence {n} of chapter {numeral}, {' '.join(['word'] * 9)}." for n in range(3)
            ),
        )
        for numeral in numerals[:3]
    )
    book = Book("The Long Road", (), "en", (contents, *story))
    assert clean(book).skipped == {0}  # the rules leave the contents out
    model = FakeModel([{"drop": list(range(1, 12))}])  # all but the last 2 entries
    judged = judge_book(book, model)
    assert model.asked() == list(range(1, 14))
    assert judged.edits[0].dropped == ()
    assert [r.reason for r in judged.edits[0].refused] == [DROP_READS_JUNK] * 11
    assert spoken_after_cleanup(judged.book) == spoken_after_cleanup(book)


def test_only_the_chapter_whose_lines_are_read_out_loses_its_starts() -> None:
    """Starts are taken back in the chapter that holds what's read out. A line that's in
    another chapter too ("NEW YORK", on the title page and in the story) doesn't point at
    that chapter, so its starts stay."""
    title_page = Chapter("The Gift", ("BY O. HENRY", "NEW YORK", "1905"))
    story = Chapter(
        "CHAPTER I",
        (
            *(f"Sentence {n} of the story, {' '.join(['word'] * 9)}." for n in range(3)),
            "NEW YORK",
            *(f"Sentence {n} of the city, {' '.join(['word'] * 9)}." for n in range(3)),
            "THE SECOND PART",
            *(f"Sentence {n} of the end, {' '.join(['word'] * 9)}." for n in range(3)),
        ),
    )
    book = Book("The Gift", ("O. Henry",), "en", (title_page, story))
    judged = judge_book(book, FakeModel([START_EVERYTHING] * 3))
    assert judged.edits[0].starts == ()
    assert {r.reason for r in judged.edits[0].refused} >= {START_READS_JUNK}
    assert judged.edits[1].starts == (3, 7)
    assert spoken_after_cleanup(judged.book) == spoken_after_cleanup(book)


def test_taking_edits_back_always_ends() -> None:
    """From the review of PR #63: a drop the guards refuse under a chapter start (the line
    after a bare "Twelve" is that chapter's name) passes once the start is taken back. It
    used to come back after its chapter's drops were taken back too (only the first edit's
    drops were), so the book was made again and again, for ever. Now every drop and start
    the model gave in such a chapter is taken back, and the rules' book is what's left."""
    front = Chapter(
        "Of the Road",
        (
            "Published by Smith and Sons",
            "Twelve",
            "Produced by Jane Doe and the Online Distributed Proofreading Team",
            "Printed in London",
        ),
    )
    story = tuple(
        Chapter(
            f"CHAPTER {numeral}",
            tuple(
                f"Sentence {n} of chapter {numeral}, {' '.join(['word'] * 9)}." for n in range(3)
            ),
        )
        for numeral in ("I", "II", "III")
    )
    book = Book("The Long Road", (), "en", (front, *story))
    builds = 0
    build = judge_module._build

    def counted(*args: object, **kwargs: object) -> object:
        nonlocal builds
        builds += 1
        assert builds < 20, "the edits are made again and again"
        return build(*args, **kwargs)  # type: ignore[arg-type]

    model = FakeModel([{"chapter_start": [2], "drop": [3]}] + ["{}"] * 3)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(judge_module, "_build", counted)
        judged = judge_book(book, model, cancelled=lambda: False)
    assert builds <= 4
    assert judged.edits[0].starts == () and judged.edits[0].dropped == ()
    assert {r.line for r in judged.edits[0].refused} == {1, 2}
    assert spoken_after_cleanup(judged.book) == spoken_after_cleanup(book)
    # Putting lines back makes the book again the same way, and ends too.
    with pytest.MonkeyPatch.context() as patch:
        builds = 0
        patch.setattr(judge_module, "_build", counted)
        assert judged.restore([]).book == judged.book


def test_a_stop_while_the_edits_are_checked_keeps_none() -> None:
    """Stop is heard while the edits are checked against cleanup, not only while the model
    is asked: the pass ends with the book as it was read."""
    title_page = Chapter(TOM_SAWYER, ("BY MARK TWAIN", "CONTENTS", *ENTRIES))
    book = tom_sawyer(title_page)
    built = 0
    build = judge_module._build

    def counted(*args: object, **kwargs: object) -> object:
        nonlocal built
        built += 1
        return build(*args, **kwargs)  # type: ignore[arg-type]

    model = FakeModel([START_EVERYTHING] * 2)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(judge_module, "_build", counted)
        # Stopped once the model has answered and the edits are made, before they're checked.
        judged = judge_book(book, model, cancelled=lambda: built > 0)
    assert model.prompts and built == 2  # the edits, then the book as it was read
    assert judged.stopped == "The AI pass was stopped."
    assert all(edit.starts == () and edit.dropped == () for edit in judged.edits)
    assert spoken_after_cleanup(judged.book) == spoken_after_cleanup(book)


# Calculus Made Easy (Silvanus P. Thompson, 1914; Project Gutenberg ebook 33283, from its
# PDF): a number alone between prose and a formula line in lowercase is part of the formula
# (an exponent, a numerator), not a page number.
CALCULUS = (
    "We now have 100 operations lasting over the ten years; or",
    "100",
    "yn = \u00a3100 1 +",
    "which works out to \u00a3270, 9s. 7d.",
    "working backwards, we get",
    "1",
    "y = xn+1 + C.",
)


def test_a_number_in_a_pdfs_formula_is_never_a_page_number() -> None:
    """From the review of PR #63: in a book laid out in pages, a page number needs the
    page's edge (:func:`layout_signs`). The sign for a number in the middle of a sentence is
    for texts without pages only, as docs/architecture.md says: in a PDF, a formula's
    exponent or numerator sits just like that."""
    lines = list(CALCULUS)
    assert junk_signs(lines)[1] == PAGE_NUMBER  # without pages, it could be a scan's break
    assert junk_signs(lines, pages=True) == (None,) * len(lines)
    book = paged_book([lines[:4], lines[4:]])
    assert book.has_pages
    model = FakeModel([DROP_EVERYTHING] * 4)
    judged = judge_book(book, model)
    assert judged.dropped == 0
    assert "100" not in model.asked_lines() and "1" not in model.asked_lines()
    assert spoken_after_cleanup(judged.book) == spoken_after_cleanup(book)


def test_a_scene_break_is_kept_for_its_pause() -> None:
    """From the review of PR #63: a line with no words ("* * * * *") speaks nothing, but the
    conversion makes it a scene break's pause. Dropping it would run the scenes together, so
    it has no sign of junk, and the model isn't asked about it."""
    lines = (
        "and he turned away from the window.",
        "* * * * *",
        "When the morning came, the castle was silent.",
        "*       *       *       *       *",
        "The end of the night.",
    )
    book = Book("Dracula", (), "en", (Chapter("CHAPTER II", lines),))
    model = FakeModel([DROP_EVERYTHING] * 2)
    judged = judge_book(book, model)
    assert model.prompts == [] and judged.dropped == 0
    assert judged.book.chapters[0].paragraphs == lines
    # Inside an editor's note, a line with no words is part of the note.
    note = ["[Illustration:", "The castle", "]", "Text."]
    assert junk_signs(note) == (EDITORS_NOTE, INSIDE_NOTE, INSIDE_NOTE, None)
    assert apply_verdicts(note, dict.fromkeys(range(3), Verdict.DROP)).dropped == (0, 1, 2)


def test_a_book_about_project_gutenberg_keeps_its_headings() -> None:
    """From the review of PR #63: "Forty-Five Years of Digitizing Ebooks: Project
    Gutenberg's Practices" (Project Gutenberg ebook 60600) names Project Gutenberg and
    Distributed Proofreaders in its own headings. A producer's note needs the producers'
    wording, not the name."""
    lines = [
        "FORTY-FIVE YEARS OF DIGITIZING EBOOKS",
        "PROJECT GUTENBERG\u2019S PRACTICES",
        "EVOLUTION IN PROOFREADING: DISTRIBUTED PROOFREADERS",
        "From 2002-2004 an important innovation was developed by Charles Franks.",
    ]
    assert junk_signs(lines) == (None,) * 4
    book = Book("Forty-Five Years", (), "en", (Chapter("CHAPTER 1", tuple(lines)),))
    judged = judge_book(book, FakeModel([DROP_EVERYTHING] * 2))
    assert judged.dropped == 0


def test_a_book_about_project_gutenberg_keeps_its_authors_byline() -> None:
    """From the review of PR #63: the same book's byline names the author's job, "CEO
    Project Gutenberg Literary Archive Foundation". It's the book's text, which the rules
    speak, so it has no sign of junk and can't be dropped."""
    lines = [
        "FORTY-FIVE YEARS OF DIGITIZING EBOOKS",
        "By Gregory B. Newby",
        "CEO Project Gutenberg Literary Archive Foundation",
        "From 2002-2004 an important innovation was developed by Charles Franks.",
    ]
    assert junk_signs(lines) == (None,) * 4
    book = Book("Forty-Five Years", (), "en", (Chapter("CHAPTER 1", tuple(lines)),))
    judged = judge_book(book, FakeModel([DROP_EVERYTHING] * 2))
    assert judged.dropped == 0


# --- the gold set (tests/data/judge, public-domain books, labelled by hand) ---

GOLD = Path(__file__).parent / "data" / "judge"


def gold_files() -> list[Path]:
    return sorted(GOLD.glob("*.tsv"))


def read_gold(path: Path) -> list[tuple[str, bool, str]]:
    rows = []
    for row in path.read_text("utf-8").splitlines():
        if row and not row.startswith("#"):
            label, rules, line = row.split("\t", 2)
            rows.append((label, rules == "rules", line))
    return rows


def test_the_gold_files_are_well_formed() -> None:
    assert len(gold_files()) >= 5
    for path in gold_files():
        rows = read_gold(path)
        assert rows, path.name
        assert path.read_text("utf-8").startswith("# "), "each file says where its lines are from"
        for label, _, line in rows:
            assert label in {"keep", "drop", "chapter_start", "either"}, (path.name, line)
            assert line.strip(), (path.name, "no blank lines")


def test_a_model_that_drops_every_gold_line_loses_no_real_line_of_the_books() -> None:
    """The worst case, on real books: the guards alone decide. No line of real text goes,
    not even a short one with no sentence in it (a dedication, a line of verse in an EPUB, a
    heading inside a chapter), because none of them has a sign of junk."""
    lost: list[str] = []
    junk = removed = 0
    for path in gold_files():
        rows = read_gold(path)
        lines = [line for _, _, line in rows]
        edit = apply_verdicts(lines, dict.fromkeys(range(len(lines)), Verdict.DROP))
        lost += [
            f"{path.stem}: {rows[index][2]}"
            for index in edit.dropped
            if rows[index][0] in {"keep", "chapter_start"}
        ]
        junk += sum(1 for label, by_rules, _ in rows if label == "drop" and not by_rules)
        removed += sum(
            1 for index in edit.dropped if rows[index][0] == "drop" and not rows[index][1]
        )
    assert lost == []
    # It still removes a good part of the junk the cleanup rules miss.
    assert removed >= 23 and removed / junk > 0.25


def spoken_after_cleanup(book: Book) -> Counter[str]:
    """Every line cleanup has spoken (titles included), with how many times."""
    result: CleanupResult = clean(book)
    return Counter(
        text for index in result.kept for text in result.book.chapters[index].spoken_paragraphs()
    )


def test_a_model_that_starts_a_chapter_at_every_gold_line_loses_no_real_line_in_cleanup() -> None:
    """The worst case for chapter starts, on real books, run on through cleanup.

    Cleanup leaves out a section of under 100 words before the first numbered chapter as
    front matter, so a wrong chapter start could make it skip real text: one on a speaker's
    name in Yeats's verse play ("First Shepherd") makes each speech a section of its own,
    and one on "—-Thomas Wentworth Higginson" made the poem after Dickinson's preface a
    section of its own. Such starts are taken back (:data:`START_LOSES_TEXT`), so every
    real line the rules keep is still spoken, headings included.
    """
    lost: list[str] = []
    headings: list[str] = []
    for path in gold_files():
        rows = read_gold(path)
        lines = tuple(line for _, _, line in rows)
        book = Book("T", (), "en", (Chapter("", lines),))
        model = FakeModel([START_EVERYTHING] * len(requests(lines, JudgeOptions())))
        judged = judge_book(book, model)
        starts = {lines[index] for index in judged.edits[0].starts}
        spoken_lines = spoken_after_cleanup(judged.book)
        for label, by_rules, line in rows:
            if label in {"keep", "chapter_start"} and not by_rules and not spoken_lines[line]:
                (headings if line in starts else lost).append(f"{path.stem}: {line}")
    assert lost == []
    assert headings == []


def test_a_chapter_name_under_its_number_survives_in_a_book() -> None:
    name = "ANCESTRY AND EARLY YOUTH IN BOSTON"
    chapter = Chapter("I", (name, "Dear son: I have ever had pleasure."))
    model = FakeModel([DROP_EVERYTHING])
    judged = judge_book(Book("T", (), None, (chapter,)), model)
    assert judged.book.chapters[0].paragraphs == chapter.paragraphs
