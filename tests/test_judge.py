"""The judge: reading the model's reply, the guards, the edits and the check that proves no
kept line changed. No model runs here: a fake one answers with canned JSON."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from tomecast.ai.judge import (
    EXAMPLE,
    SYSTEM_PROMPT,
    Edit,
    EditCheckError,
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
    can_change,
    chapters_from,
    check_chapters,
    check_edit,
    edge_ranges,
    judge_book,
    judge_lines,
    looks_like_contents_entry,
    looks_like_heading,
    looks_like_sentence,
    max_tokens,
    messages,
    parse_reply,
    preview,
    prompt,
    request_timeout,
    requests,
    schema,
)
from tomecast.book import Book, Chapter

# Public domain: O. Henry, "The Gift of the Magi" (1905), with the junk a PDF or a scanned
# text leaves behind.
STORY = (
    "THE GIFT OF THE MAGI",  # 0 running header
    "One dollar and eighty-seven cents. That was all. And sixty cents of it was in pennies.",
    "12",  # 2 page number
    "Pennies saved one and two at a time by bulldozing the grocer and the vegetable man and "
    "the butcher until one's cheeks burned with the silent imputation of parsimony that such "
    "close dealing implied.",
    "*",  # 4 footnote marker
    "CHAPTER II.",  # 5 chapter heading
    "There was clearly nothing to do but flop down on the shabby little couch and howl.",
    "So Della did it.",
)


# A canned reply: raw text, the numbers (from 1, as shown in the request) of the lines to
# label "drop" and "chapter_start" (every other line asked about is "keep"), or an error.
Canned = str | Mapping[str, Sequence[int]] | Exception
DROP_EVERYTHING = "drop every line asked about"  # the worst a model can do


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
        elif not isinstance(reply, str):
            reply = labelled(self.asked(), reply.get("drop", ()), reply.get("chapter_start", ()))
        return Reply(reply, prompt_tokens=10, generated_tokens=3, prompt_ms=100, generated_ms=300)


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
    assert lines[0] == "[1] THE GIFT OF THE MAGI"
    assert lines[2] == "[3] 12"
    assert lines[3].startswith("[4] Pennies saved one and two") and lines[3].endswith(" …")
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


def test_the_chat_is_instructions_then_the_worked_example_then_the_lines() -> None:
    options = JudgeOptions()
    chat = messages(STORY, [1, 3], options)
    assert [message["role"] for message in chat] == ["system", "user", "assistant", "user"]
    assert chat[0]["content"] == SYSTEM_PROMPT
    example_lines = [line for line, _ in EXAMPLE]
    asked = [i + 1 for i, line in enumerate(example_lines) if can_change(line, options)]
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
    edit = apply_verdicts(lines, verdicts)
    assert edit.refused == ()  # the example never asks for something the guards refuse
    # Every line it labels drop or chapter_start is one the model would be asked about.
    assert all(can_change(lines[i], JudgeOptions()) for i in verdicts)


# --- which lines are asked about ---


@pytest.mark.parametrize(
    ("line", "asked"),
    [
        ("12", True),  # a page number
        ("THE GIFT OF THE MAGI", True),  # a running header
        ("CHAPTER II.", True),  # a heading: it could start a chapter
        ("CHAPTER I. The Rabbit Hole.", True),  # a heading, even one that ends like a sentence
        ("[Illustration]", True),
        ("* * *", True),
        ("So Della did it.", False),  # a sentence: never dropped, never a heading
        ("“Yes.”", False),
        ("", False),
        ("   ", False),
        (STORY[3], False),  # too long to drop or to be a heading
        ("ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE TEN ELEVEN TWELVE THIRTEEN", False),
    ],
)
def test_only_lines_the_guards_could_let_change_are_asked_about(line: str, asked: bool) -> None:
    assert can_change(line, JudgeOptions()) is asked


def test_every_line_worth_asking_about_is_asked_once_in_order_with_context() -> None:
    sentence = "It was a dark and stormy night."
    lines = [sentence] * 100
    for index in (0, 1, 5, 30, 31, 70, 99):
        lines[index] = f"PAGE {index}"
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
    lines = [f"Line {i}" for i in range(250)]  # every line could be junk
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
    assert edit.dropped == ()  # "THE GIFT OF THE MAGI" is 5 words, "So Della did it." is 4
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


# --- asking the model ---

NO_CONTEXT = JudgeOptions(context_lines=0)


def test_judge_lines_maps_request_numbers_back_to_the_whole_text() -> None:
    lines = [f"Line {i}" for i in range(5)]
    model = FakeModel([{"drop": [2]}, {"drop": [1], "chapter_start": [2]}])
    verdicts = judge_lines(lines, model, JudgeOptions(window_lines=3, context_lines=0))
    assert verdicts == {1: Verdict.DROP, 3: Verdict.DROP, 4: Verdict.CHAPTER_START}
    assert model.prompts[1] == "[1] Line 3\n[2] Line 4\n\nLabel lines 1, 2."
    assert [model.asked(i) for i in range(2)] == [[1, 2, 3], [1, 2]]


def test_judge_lines_shows_context_but_only_asks_about_short_non_sentences() -> None:
    lines = [STORY[1], STORY[3], STORY[6], "* * *", STORY[7], STORY[1], STORY[3]]
    model = FakeModel([{"drop": [3]}])
    stats = Stats()
    verdicts = judge_lines(lines, model, JudgeOptions(context_lines=2), stats)
    assert verdicts == {3: Verdict.DROP}
    assert model.asked() == [3]  # "* * *", the 4th line, is the 3rd line shown
    shown = model.prompts[0].splitlines()
    assert len(shown) == 7  # 5 lines, a blank line, the question
    assert shown[0].startswith("[1] Pennies") and shown[4].startswith("[5] One dollar")
    assert shown[-1] == "Label line 3."
    assert stats.lines_asked == 1 and stats.requests == 1


def test_a_bad_reply_is_asked_again_then_the_lines_are_kept() -> None:
    lines = ["a", "b"]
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
    lines = [f"Line {i}" for i in range(6)]
    model = FakeModel([{"drop": [1]}, ModelTimeout("slow"), {"drop": [2]}])
    stats = Stats()
    verdicts = judge_lines(lines, model, JudgeOptions(window_lines=2, context_lines=0), stats)
    assert verdicts == {0: Verdict.DROP, 5: Verdict.DROP}  # lines 2 and 3 kept as they were
    assert stats.timeouts == 1 and stats.failed_requests == 1
    assert "lines 3-4: no answer within" in stats.errors[0]


def test_timeouts_in_a_row_stop_the_pass_with_what_it_had_so_far() -> None:
    lines = [f"Line {i}" for i in range(8)]
    model = FakeModel([{"drop": [1]}, ModelTimeout("slow"), ModelTimeout("slow")])
    with pytest.raises(JudgeStopped, match="took too long 2 times in a row") as stopped:
        judge_lines(lines, model, JudgeOptions(window_lines=2, context_lines=0))
    assert stopped.value.verdicts == {0: Verdict.DROP}
    assert "converted without it" in str(stopped.value)


def test_a_timeout_between_answers_doesnt_count_towards_stopping() -> None:
    lines = [f"Line {i}" for i in range(8)]
    model = FakeModel([ModelTimeout("slow"), {}, ModelTimeout("slow"), {"drop": [2]}])
    verdicts = judge_lines(lines, model, JudgeOptions(window_lines=2, context_lines=0))
    assert verdicts == {7: Verdict.DROP}


def test_a_model_that_stops_working_stops_the_pass() -> None:
    model = FakeModel([{"drop": [1]}, ModelError("llama-server isn't running")])
    with pytest.raises(JudgeStopped, match="stopped working") as stopped:
        judge_lines(["a", "b", "c"], model, JudgeOptions(window_lines=2, context_lines=0))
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
        [f"Line {i}" for i in range(4)], model, JudgeOptions(window_lines=2, context_lines=0)
    )
    assert all(timeout >= JudgeOptions().min_timeout for timeout in model.timeouts)


# --- whole books ---


def test_judge_book_splits_chapters_and_proves_every_kept_line_is_spoken() -> None:
    book = Book(
        title="The Gift of the Magi",
        authors=("O. Henry",),
        language="en",
        chapters=(Chapter("The Gift of the Magi", STORY),),
    )
    model = FakeModel([{"drop": [1, 3, 5], "chapter_start": [6]}])
    judged = judge_book(book, model)
    assert [c.title for c in judged.book.chapters] == ["The Gift of the Magi", "CHAPTER II."]
    assert judged.book.chapters[0].paragraphs == (STORY[1], STORY[3])
    assert judged.book.chapters[1].paragraphs == (STORY[6], STORY[7])
    assert judged.dropped == 3 and judged.refused == 0
    every_word = " ".join(c for ch in judged.book.chapters for c in ch.spoken_paragraphs())
    for i, line in enumerate(STORY):
        if i not in {0, 2, 4}:
            assert line in every_word


def test_judge_book_keeps_a_title_whose_lines_were_all_dropped() -> None:
    chapter = Chapter("Contents", ("The Gift 1", "The Combs 9", "CHAPTER I.", "Text."))
    model = FakeModel([{"drop": [1, 2], "chapter_start": [3]}])
    judged = judge_book(Book("T", (), None, (chapter,)), model)
    assert [(c.title, c.paragraphs) for c in judged.book.chapters] == [
        ("Contents", ()),
        ("CHAPTER I.", ("Text.",)),
    ]


def test_judge_book_with_an_untitled_chapter_starting_with_a_heading() -> None:
    chapter = Chapter("", ("CHAPTER I.", "Text."))
    model = FakeModel([{"drop": [], "chapter_start": [1]}])
    judged = judge_book(Book("T", (), None, (chapter,)), model)
    assert [(c.title, c.paragraphs) for c in judged.book.chapters] == [("CHAPTER I.", ("Text.",))]


def test_judge_book_never_stops_the_conversion_when_the_model_does() -> None:
    chapters = (
        Chapter("One", ("12", "Text one.")),
        Chapter("Two", ("13", "Text two.")),
        Chapter("Three", ("14", "Text three.")),
    )
    model = FakeModel([{"drop": [1]}, ModelError("gone")])
    judged = judge_book(Book("T", (), None, chapters), model)
    assert judged.stopped is not None and "stopped working" in judged.stopped
    assert [c.paragraphs for c in judged.book.chapters] == [
        ("Text one.",),  # judged before the model stopped
        ("13", "Text two."),  # the rest is kept as it was
        ("14", "Text three."),
    ]
    assert judged.dropped == 1


def test_judge_book_can_judge_only_the_ends_of_the_book() -> None:
    chapters = tuple(Chapter(f"C{i}", ("12", f"Text {i}.")) for i in range(4))
    model = FakeModel([{"drop": [1]}, {"drop": [1]}])
    judged = judge_book(Book("T", (), None, chapters), model, edges=2)
    assert [c.paragraphs for c in judged.book.chapters] == [
        ("Text 0.",),
        ("12", "Text 1."),
        ("12", "Text 2."),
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
    edit = apply_verdicts(chapter.paragraphs, {0: Verdict.DROP})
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
    assert [line for line in STORY if line not in kept] == [STORY[0], "12", "*"]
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
    edit = apply_verdicts(STORY, {7: Verdict.DROP}, JudgeOptions(keep_sentences=False))
    assert edit.dropped == (7,)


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
        ("[Illustration:", "a note in brackets isn't a heading"),
        ("OF", "it's too short to be a heading"),
    ],
)
def test_a_chapter_start_on_a_contents_entry_or_a_sentence_is_refused(
    line: str, reason: str
) -> None:
    edit = apply_verdicts(["Text.", line, "More text."], {1: Verdict.CHAPTER_START})
    assert edit.starts == ()
    assert edit.refused[0].reason == reason


@pytest.mark.parametrize(
    ("line", "signature"),
    [
        ("F. W. P.", True),
        ("---Thomas Wentworth Higginson", True),
        ("\u2014Shakespeare.", True),
        ("THE GIFT OF THE MAGI", False),
        ("- 12 -", False),
        ("* * *", False),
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
    # A page number in figures doesn't name the line after it: that's a running header.
    lines = ["Text.", "1", "THE GIFT OF THE MAGI", "More text."]
    assert apply_verdicts(lines, {1: Verdict.DROP, 2: Verdict.DROP}).dropped == (1, 2)
    # A chapter's own title counts as the heading before its first line.
    edit = apply_verdicts(["A NARROW ESCAPE", "Text."], {0: Verdict.DROP}, title="CHAPTER I.")
    assert edit.dropped == ()
    # Under a heading that has a name already, a short line can go (a running header).
    lines = ["I. A SCANDAL IN BOHEMIA", "THE ADVENTURES OF SHERLOCK HOLMES", "Text."]
    assert apply_verdicts(lines, {1: Verdict.DROP}).dropped == (1,)
    edit = apply_verdicts(STORY, {0: Verdict.DROP}, title="The Gift of the Magi")
    assert edit.dropped == (0,)
    # But a page number, a contents entry or an editor's note under a heading can go.
    lines = ["CHAPTER II.", "[Illustration]", "Text.", "CHAPTER III.", "14"]
    edit = apply_verdicts(lines, {1: Verdict.DROP, 4: Verdict.DROP})
    assert edit.dropped == (1, 4)
    edit = apply_verdicts(["The Gift 1", "Text."], {0: Verdict.DROP}, title="CHAPTER I.")
    assert edit.dropped == (0,)


def test_the_rest_of_a_sentence_on_its_own_line_is_never_dropped() -> None:
    assert looks_like_sentence("farther recommending to us")
    assert looks_like_sentence("smiles, with sniffles predominating")
    assert not looks_like_sentence("xiv")  # a page number in lowercase roman numerals
    assert not looks_like_sentence("p")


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


def test_a_model_that_drops_every_gold_line_loses_no_sentence_of_the_books() -> None:
    """The worst case, on real books: the guards alone decide. Every line of real text that
    reads as a sentence stays; the only real lines that can go are short ones with no
    sentence in them (a dedication)."""
    lost: list[str] = []
    for path in gold_files():
        rows = read_gold(path)
        lines = [line for _, _, line in rows]
        edit = apply_verdicts(lines, dict.fromkeys(range(len(lines)), Verdict.DROP))
        for index in edit.dropped:
            label, _, line = rows[index]
            assert label != "chapter_start", line  # a heading is never dropped
            if label == "keep":
                assert not looks_like_sentence(line), line
                assert len(line.split()) <= JudgeOptions().max_drop_words
                lost.append(line)
    # A dedication's lines: short, no sentence, so only the model can keep them. (A play's
    # stage directions, "[_Exit Ghost._]", are sentences in brackets, poem titles under their
    # numbers are headings, and "F. W. P." is a signature, so the guards keep those.)
    assert sorted(lost) == ["From Her Boy", "To Alison Cunningham"]


def test_a_chapter_name_under_its_number_survives_in_a_book() -> None:
    name = "ANCESTRY AND EARLY YOUTH IN BOSTON"
    chapter = Chapter("I", (name, "Dear son: I have ever had pleasure."))
    model = FakeModel([DROP_EVERYTHING])
    judged = judge_book(Book("T", (), None, (chapter,)), model)
    assert judged.book.chapters[0].paragraphs == chapter.paragraphs
