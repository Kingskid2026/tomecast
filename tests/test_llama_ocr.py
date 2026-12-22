"""MiniCPM-OCR on llama.cpp (tomecast.llama_ocr): its settings, its requests, and reading
blocks through the shared llama-server runner.

No model runs here: a stand-in server (tests/fake_llama.py) streams back canned text, the way
the real one does.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest
from fake_llama import fake_server

from tomecast import downloads, manifest
from tomecast.book import MARKER_END, MARKER_START, Book, Chapter
from tomecast.cleanup import clean
from tomecast.engines.llamacpp import LlamaServer, LlamaServerError, server_command
from tomecast.llama_ocr import PROMPT, LlamaOcrReader, minicpm_ocr, request_body
from tomecast.ocr_latex import PlainText, plain_text, raised_as_text
from tomecast.readers.scanned import Crop, OcrUnavailable, loop_reason
from tomecast.textprep_en import EnglishRules

CROP = Crop(3, 1, 1, b"\x89PNG")


def _never(text: str) -> str | None:
    return None


def test_the_request_sends_the_block_as_a_png_with_the_ocr_prompt() -> None:
    body = request_body(CROP, PROMPT, max_tokens=512, temperature=0.0)
    content = body["messages"][0]["content"]
    assert content[0]["image_url"]["url"] == "data:image/png;base64,iVBORw=="
    assert content[1] == {"type": "text", "text": "Text Recognition:"}
    assert body["max_tokens"] == 512 and body["cache_prompt"] is False
    assert (body["temperature"], body["top_k"]) == (0.0, 1)
    warmer = request_body(CROP, PROMPT, max_tokens=512, temperature=0.4)
    assert (warmer["temperature"], warmer["top_k"], warmer["top_p"]) == (0.4, 40, 0.95)


def _installed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(downloads, "is_installed", lambda asset, root: True)


def test_ocr_is_refused_cleanly_until_it_is_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = fake_server(tmp_path)
    with pytest.raises(OcrUnavailable, match="needs the OCR add-on, which isn't downloaded"):
        minicpm_ocr(tmp_path, server)
    _installed(monkeypatch)
    with pytest.raises(OcrUnavailable, match=r"needs llama\.cpp"):
        minicpm_ocr(tmp_path, None)
    with pytest.raises(OcrUnavailable, match=r"needs llama\.cpp"):
        minicpm_ocr(tmp_path, tmp_path / "missing")


def test_the_model_runs_on_the_cpu_or_wholly_on_the_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _installed(monkeypatch)
    server = fake_server(tmp_path)
    config = minicpm_ocr(tmp_path, server, threads=2)
    assert config.model == tmp_path / manifest.MINICPM_OCR.path
    assert config.mmproj == tmp_path / manifest.MINICPM_OCR_VISION.path
    assert (config.executable, config.threads, config.gpu_layers, config.device) == (
        server,
        2,
        0,
        None,
    )
    command = server_command(config, 8123)
    assert command[-5:] == ["--cache-ram", "0", "--jinja", "--reasoning", "off"]
    assert "--no-mmproj-offload" in command and "--device" in command
    on_card = minicpm_ocr(tmp_path, server, device="Vulkan0")
    assert (on_card.gpu_layers, on_card.device) == (99, "Vulkan0")


def _reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **env: str) -> LlamaServer:
    _installed(monkeypatch)
    config = minicpm_ocr(tmp_path, fake_server(tmp_path))
    return LlamaServer(replace(config, extra_env=env))


def test_a_block_is_read_through_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with _reader(tmp_path, monkeypatch, FAKE_PIECES='["So Della ", "did it."]') as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.stopped) == ("So Della did it.", None)
    assert (result.prompt_tokens, result.generated_tokens) == (786, 2)


def test_the_reader_stops_a_loop_and_marks_a_reply_cut_at_the_token_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = json.dumps(["and the "] * 300)
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(
            CROP, max_tokens=4096, temperature=0.0, guard=lambda text: loop_reason(text, 9999)
        )
    assert result.stopped == "it kept repeating 'and the'" and len(result.text) < 300
    with _reader(tmp_path, monkeypatch, FAKE_PIECES='["One"]', FAKE_FINISH="length") as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=2, temperature=0.0, guard=_never)
    assert result.stopped == "it reached the token limit"


def test_a_reply_that_fails_or_breaks_off_is_an_error_naming_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with (
        _reader(tmp_path, monkeypatch, FAKE_PIECES='["Della "]', FAKE_ERROR="slot failed") as s,
        pytest.raises(LlamaServerError, match=r"page 4: .*slot failed"),
    ):
        LlamaOcrReader(s).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    with (
        _reader(tmp_path, monkeypatch, FAKE_PIECES='["Della "]', FAKE_FINISH="none") as s,
        pytest.raises(LlamaServerError, match=r"page 4: .*broke off"),
    ):
        LlamaOcrReader(s).read(CROP, max_tokens=64, temperature=0.0, guard=_never)


def test_the_ocr_files_are_pinned_and_opt_in() -> None:
    for asset in manifest.OCR_ASSETS:
        assert asset.opt_in and len(asset.sha256) == 64 and asset.size > 100_000_000
        assert "/resolve/" in asset.url and asset.url.startswith("https://huggingface.co/")
    assert not set(manifest.OCR_ASSETS) & set(manifest.ASSETS)


# --- LaTeX in the model's replies ----------------------------------------------------------------
#
# Real MiniCPM-OCR replies, read on an RTX 3090 from public-domain scans: O. Henry's *The Four
# Million* (1906, page 137) and Halsted's 1905 translation of Poincaré's *Science and
# Hypothesis* (clean, degraded and skewed scans of its first pages).
REAL_REPLIES = [
    (
        "and we was under the wire at the Reverend's at 9.30\\(\\frac{1}{2}\\). She's up",
        "and we was under the wire at the Reverend's at 9.30½. She's up",
    ),
    (
        "there is still one resource left to us: we may class them among \\(\\hat{a}\\) priori "
        "synthetic views.",
        "there is still one resource left to us: we may class them among a priori synthetic views.",
    ),
    ("\\( 1 + 1 = 2; \\)", "1 + 1 = 2;"),
    (
        "(1)  \\( 1 + 1 = 2; \\quad (2) \\quad 2 + 1 = 3; \\quad (3) \\quad 3 + 1 = 4; \\)",
        "(1)  1 + 1 = 2; (2) 2 + 1 = 3; (3) 3 + 1 = 4;",
    ),
    ("(4)  \\( x + 2 = (x + 1) + 1. \\)", "(4)  x + 2 = (x + 1) + 1."),
    ("\\)", ""),
    ("whence  \\( 2 + 2 = 4 \\) , Q.E.D.", "whence  2 + 2 = 4 , Q.E.D."),
    (
        "(1) \\(x + a = \\left[x + (a - 1)\\right] + 1.\\)",
        "(1) x + a = [x + (a \u2212 1)] + 1.",
    ),
    (
        "Assume the theorem true for \\( c = \\gamma \\), I say that it will be true for "
        "\\( c = \\gamma + 1 \\). Let",
        "Assume the theorem true for c = γ, I say that it will be true for c = γ + 1. Let",
    ),
    ("(2) \\( a \\times b = [a \\times (b - 1)] + a. \\)", "(2) a × b = [a × (b \u2212 1)] + a."),
    (
        "the incommensurable number \\(\\sqrt{2}\\) is nothing but the symbol",
        "the incommensurable number √2 is nothing but the symbol",
    ),
    (
        "with respect to the order  \\( 1 + \\epsilon \\) , however small  \\( \\epsilon \\)  "
        "may be.",
        "with respect to the order  1 + ε , however small  ε  may be.",
    ),
    (
        "we have\n\\[\n\\mathrm{A} = \\mathrm{B}, \\quad \\mathrm{B} = \\mathrm{C}, \\quad "
        "\\mathrm{A} <   \\mathrm{C}.\n\\]\nwhich",
        "we have\nA = B, B = C, A less than C.\nwhich",  # eSpeak says nothing for "<"
    ),
    (
        "\\[\n\\left[ (a + b) + \\gamma \\right] + 1 = "
        "\\left[ a + (b + \\gamma) \\right] + 1;\n\\]",
        "[ (a + b) + γ ] + 1 = [ a + (b + γ) ] + 1;",
    ),
    # A footnote marker and its note's label: the numbers, as the scanned reader writes them.
    (
        "John Stuart Mill asserted\\(^{1}\\) that every definition contains an axiom",
        "John Stuart Mill asserted 1 that every definition contains an axiom",
    ),
    (
        "\\(^{1}\\) Logic, c. viii., cf. Definitions, §5–6.—[TR.]",
        "1 Logic, c. viii., cf. Definitions, §5–6.—[TR.]",
    ),
    (
        "if it is true for \\( a = \\alpha \\), it will be true for \\( a = \\alpha + 1 \\).",
        "if it is true for a = α, it will be true for a = α + 1.",
    ),
]


def _read(reply: str) -> PlainText:
    """``reply`` as the scanned reader ends up with it: through plain_text, then raised_as_text,
    which writes a raised part plain_text left in marker brackets as plain text."""
    plain = plain_text(reply)
    return replace(plain, text=raised_as_text(plain.text))


@pytest.mark.parametrize(("reply", "plain"), REAL_REPLIES)
def test_the_latex_in_real_replies_becomes_plain_text(reply: str, plain: str) -> None:
    assert _read(reply) == PlainText(plain)


def _characters(text: str) -> str:
    """The letters and digits of ``text`` in order, accents aside ("â" is "a", "½" is "12",
    the cube root sign, said "cube root", is the "3" of "\\sqrt[3]", and a power's "squared"
    and "cubed" are its "2" and "3")."""
    text = re.sub(r"\bsquared\b", "2", re.sub(r"\bcubed\b", "3", text.replace("∛", "3")))
    text = unicodedata.normalize("NFKD", text)
    return "".join(char for char in text if char.isalnum() and not unicodedata.combining(char))


def _within(wanted: str, text: str) -> bool:
    """Whether ``wanted``'s characters are all in ``text``, in the same order."""
    rest = iter(text)
    return all(char in rest for char in wanted)


MORE = [
    "\\foo{bar}",
    "\\( \\foo{bar} \\)",
    "\\( x^{n+1}_{i} + \\frac{a+1}{b} + \\frac{3}{32} - \\sqrt{y} \\)",
    "caf\\'e, na\\\"{i}ve gar\\c{c}on and \\'{\\i}",
    "\\( \\mathbb{R} \\to \\mathcal{C}: \\operatorname{sgn}(x) \\in \\{-1, 0, 1\\} \\)",
    "\\(\\begin{array}{cc} a & b \\\\ c & d \\end{array}\\)",
    "$x^{2}$ and $5 and $$\\alpha + \\beta$$",
    "\\( \\text{if } a \\leq b \\text{ and } b \\neq c \\)",
    "\\( \\sqrt[4]{2} + f^{\\prime}(x) + f'(x) + |x| + \\|v\\| \\)",
    "\\( a \\mid b, \\S 3, \\pounds 5, x^{\\dagger}, f \\circ g, 90^{\\circ} \\)",
    "it\\'s here, don\\'t, he said \\\"Hello\\\" to me",
    "The weight was 2\\(\\cdot\\)5 lb. \\( \\cdot \\quad \\cdot \\)",
    "will be true for \\( a = \\gamma + 1 \\).\\( ^{1} \\) Now, and \\(x^{2}\\) then",
]


@pytest.mark.parametrize("reply", [reply for reply, _ in REAL_REPLIES] + MORE)
def test_no_word_or_number_of_a_reply_is_lost(reply: str) -> None:
    """Every letter and digit outside the markup is still there, in order, in plain text.
    A line break's extra space ("\\\\[4pt]") is markup too. A top limit written before the
    bottom one ("\\int^{1}_{0}") is read after it ("∫_0 to 1"), so either order counts."""
    markup = r"\\(?:begin|end)\{[^}]*\}(?:\{c+\})?|\\\\ *\[[-\d. ]+[a-z]{2} *\]|\\[A-Za-z]+|\\."
    plain = _characters(_read(reply).text)
    script = r"(\{[^{}]*\}|[^\s{}\\])"
    bottom_first = re.sub(rf"\^{script}\s*_{script}", r"_\2^\1", reply)
    assert any(
        _within(_characters(re.sub(markup, " ", written)), plain)
        for written in (reply, bottom_first)
    )


def test_a_command_it_does_not_know_keeps_its_text_and_is_named_if_it_has_none() -> None:
    assert plain_text("\\foo{bar}") == plain_text("\\(\\foo{bar}\\)")
    assert plain_text("\\(\\foo{bar}\\)").text == "bar"
    lone = plain_text("by \\(\\Wobble x\\) here, and \\( a } \\)")
    assert lone.text == "by Wobble x here, and a }"
    assert lone.unresolved == ("\\Wobble", "}")


def test_text_with_no_latex_is_left_as_it_is() -> None:
    for text in (
        "The “Dillingham” had been flung to the breeze when its possessor was being paid $30 "
        "per week. Now, when the income was shrunk to $20, the letters looked blurred.",
        "you had $5,000 in cash.” and dinners were $1.05",
        "Save it to C:\\Users\\della\\temp and \\\\server\\share.",
        "a {brace}, a caret ^ and an_underscore stay outside formulas",
        # Money with the sign after, or cents with no dollar: not a formula between them.
        "it costs 5$, or 6$ at most",
        "cost $.50/$.75 each",
        # Outside the delimiters, a backslash before a word keeps the word.
        "He wrote C:\\Users\\in\\left\\right and \\it on paper.",
        "Save it to C:\\",
    ):
        assert plain_text(text).text == text and not plain_text(text).unresolved


def test_text_prep_says_the_plain_text_without_markup() -> None:
    rules = EnglishRules()
    four = rules.body(plain_text("at the Reverend's at 9.30\\(\\frac{1}{2}\\).").text)
    assert "\\" not in four and four.endswith("at nine thirty and a half.")
    sums = rules.body(plain_text("(1)  \\( 1 + 1 = 2; \\)").text)
    assert sums == "(one)  one + one = two;"


def test_the_reader_returns_plain_text_and_names_markup_it_cannot_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markup it can't turn into words is the read's problem, not a failed read: the text is
    kept and the page flagged, never read again (see test_scanned's
    test_a_read_with_markup_left_is_kept_and_flagged_not_read_again)."""
    pieces = json.dumps(["at 9.30", "\\(\\frac{1}", "{2}\\)."])
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.stopped, result.problem) == ("at 9.30½.", None, None)
    # Measured on what the model wrote (the ninth review): markup isn't a read stopped early.
    assert result.written == len("at 9.30\\(\\frac{1}{2}\\).")
    pieces = json.dumps(["So Della did it."])
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.written) == ("So Della did it.", 0)
    pieces = json.dumps(["by \\(\\Wobble\\) here"])
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.stopped) == ("by Wobble here", None)
    assert result.problem == "it wrote formula markup that couldn't be turned into words (\\Wobble)"


def test_the_reader_returns_a_table_as_plain_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No tag of the model's table markup reaches the voice, and LaTeX in a cell is read. The
    tags aren't text, so what the model wrote is measured without them."""
    pieces = json.dumps(["<otsl><fcel>Ha", "y<ecel><fcel>\\(\\frac{1}{2}\\)<n", "l></otsl>"])
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.problem) == ("Hay, \u00bd.", None)
    assert result.written == len("Hay, \\(\\frac{1}{2}\\).")
    pieces = json.dumps(["<fcel>Hay<zcel>", "Oats<nl>"])
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.written) == ("Hay, Oats.", 0)
    assert result.problem == "it wrote table markup that isn't known (<zcel>)"


def test_a_row_of_blank_cells_isn_t_a_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Thirty blank cells are 180 characters of one repeated tag. The tags aren't text: the
    guard sees a mark for each, and doesn't count them toward what the box can hold."""
    pieces = json.dumps(["<fcel>Hay", *["<ecel>"] * 30, "<nl><fcel>Oats<nl>"])
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(
            CROP, max_tokens=4096, temperature=0.0, guard=lambda text: loop_reason(text, 60)
        )
    assert (result.text, result.stopped) == ("Hay.\nOats.", None)


# What the review of the first version found, each against the eSpeak Tomecast ships
# (tests/test_espeak_marks.py measures them).
SAID_IN_WORDS = [
    # eSpeak says nothing for "∜" or a prime, nor any of the bars, so "\sqrt[4]{2}" was "two".
    ("\\(\\sqrt[4]{2}\\)", "root 4 of 2"),
    ("\\(\\sqrt[5]{x}\\)", "root 5 of x"),
    ("\\(\\sqrt[3]{2}\\)", "∛2"),
    ("\\(f^{\\prime}(x)\\)", "f prime (x)"),
    ("\\(A^{\\prime} B^{\\prime}\\)", "A prime B prime"),
    ("\\(f'(x) = f''(y)\\)", "f prime (x) = f double prime (y)"),
    ("\\(5^{\\prime}\\)", "5′"),  # after a number, feet or minutes, as text prep reads it
    ("\\(a \\mid b\\)", "a bar b"),
    ("\\(\\vert x \\vert\\)", "bar x bar"),
    ("\\(\\left| x \\right|\\)", "bar x bar"),
    ("\\(\\|v\\|\\)", "double bar v double bar"),
    # "\circ" is degrees only raised or after a number.
    ("\\(f \\circ g\\)", "f composed with g"),
    ("\\(90^{\\circ}\\) and \\(45^\\circ\\)", "90° and 45°"),
    # A raised dot between two digits stays the dot the book printed: an old book's decimal
    # point or a product, and nothing tells which (it was "2.5"). Between letters or spaced
    # out it's "times"; a row of them is dots.
    ("The weight was 2\\(\\cdot\\)5 lb.", "The weight was 2·5 lb."),
    ("\\(2\\cdot5\\)", "2·5"),
    ("\\(a \\cdot b\\) and \\(2 \\cdot 5\\)", "a × b and 2 × 5"),
    ("\\( \\cdot \\quad \\cdot \\quad \\cdot \\)", "· · ·"),
    # Book marks, not unknown commands (which would read the block again and flag the page).
    ("\\( \\S 3 \\) and \\(\\P 2\\)", "§ 3 and ¶ 2"),
    ("\\(\\pounds 5\\)", "£ 5"),
    ("see note \\dagger below, and \\(\\ddagger\\)", "see note † below, and ‡"),
    ("\\(\\bullet\\) and \\(\\star\\)", "• and ∗"),
    # Layout commands go with their lengths and colours.
    ("a\\hspace{1cm}b and \\(x \\hspace*{2em} y\\)", "a b and x y"),
    ("\\(\\textcolor{red}{x}\\) \\(\\color{red} y\\) \\(\\colorbox{blue}{z}\\)", "x y z"),
    # Outside a formula, an escaped apostrophe or quote mark stays one.
    ("it\\'s here, don\\'t", "it's here, don't"),
    ('he said \\"Hello\\" to me', 'he said "Hello" to me'),
    ("caf\\'e and na\\\"ive", "café and naïve"),
    # One accented letter alone: the model's "\hat{a}" for a printed "à".
    ("among \\(\\hat{a}\\) priori", "among a priori"),
    ("caf\\(\\acute{e}\\)", "café"),
    # Powers are said as powers (eSpeak says nothing for "^"), and an ordinal is one word.
    (
        "\\(x^{2}\\) then \\(10^{6}\\) square \\(x^{2} + 1\\)",
        "x squared then 10 to the power of 6 square x squared + 1",
    ),
    ("the \\(4^{th}\\) of July", "the 4th of July"),
]


@pytest.mark.parametrize(("reply", "plain"), SAID_IN_WORDS)
def test_symbols_the_voice_skips_are_words_and_nothing_is_flagged(reply: str, plain: str) -> None:
    assert plain_text(reply) == PlainText(plain)


def test_only_a_formula_of_nothing_but_a_raised_part_keeps_marker_brackets() -> None:
    """The scanned reader's note finder counts a formula of nothing but a raised label as a
    note's marker, as it does in a reply that wasn't read this way, so plain_text leaves that
    one in marker brackets; the reader writes it as plain text after (raised_as_text). Any
    other raised part with nothing to raise is plain text already: the note finder never took
    one for a marker, and nor does it now."""
    real = "will be true for \\( a = \\gamma + 1 \\).\\( ^{1} \\) Now, it is true"
    assert plain_text(real).text == f"will be true for a = γ + 1.{_marker('1')} Now, it is true"
    assert plain_text("word\\(^{\\dagger}\\) next").text == f"word{_marker('†')} next"
    assert plain_text("\\( ^{1} \\) For the proof").text == f"{_marker('1')} For the proof"
    assert plain_text("asserted\\({}^{1}\\,\\) that").text == f"asserted{_marker('1')} that"
    assert plain_text("by \\(^{^{1}}\\)").text == f"by {_marker('1')}"  # one raised part
    # After a stop or a sign in the formula, before more of it, or after a "\\text" word.
    assert plain_text("\\( a = \\gamma + 1.^{1} \\) Now").text == "a = γ + 1. 1 Now"
    assert plain_text("\\(a = ^{1}\\)").text == "a = 1"
    assert plain_text("the isotope \\(^{3}\\mathrm{He}\\)").text == "the isotope 3 He"
    assert plain_text("\\(\\text{Smith}^{2}\\) said").text == "Smith 2 said"
    # An ordinal's ending stays with its number, and a power's base is in the formula.
    assert plain_text("the 4\\(^{th}\\) day").text == "the 4th day"
    assert plain_text("\\(word^{2} = 4\\)").text == "word squared = 4"


def test_the_last_four_million_repro_is_said_as_a_time() -> None:
    reply = "and we was under the wire at the Reverend's at 9.30\\(\\frac{1}{2}\\). She's up"
    spoken = EnglishRules().body(plain_text(reply).text)
    assert "at the Reverend's at nine thirty and a half. She's up" in spoken


@pytest.mark.parametrize("reply", [reply for reply, _ in REAL_REPLIES + SAID_IN_WORDS] + MORE)
def test_plain_text_is_already_plain(reply: str) -> None:
    """A page loaded from the cache goes through plain_text again: that changes nothing."""
    once = plain_text(reply).text
    assert plain_text(once) == PlainText(once)


# The second review: an apostrophe in a command's text was taken for a prime ("Euler prime s"),
# a footnote marker that ended the reply was written as a power ("said dot one"), and a raised
# number after a unit was taken for a marker, which cleanup removes ("five centimetres").
SECOND_REVIEW = [
    ("\\(\\text{Euler's}\\) formula", "Euler's formula"),
    ("\\textit{don't} go", "don't go"),
    ("\\emph{O'Brien} said", "O'Brien said"),
    ("\\(\\text{Mill's law}\\)", "Mill's law"),
    ("\\(\\text{l'Hôpital}\\)", "l'Hôpital"),
    ("\\(\\text{Mr.~O'Brien}\\)", "Mr. O'Brien"),
    ("\\(\\text{the students'}\\) books", "the students' books"),
    # A prime is still a prime in a formula, and in a math font's argument.
    ("\\(f'(x)\\) and \\(\\mathrm{f'}\\)", "f prime (x) and f prime"),
    # A raised part with nothing to raise is its plain text, a number of its own (see
    # SIXTH_REVIEW): never a power, and never removed. Inside the formula, with its base, it's
    # a power.
    ("as Mill said.\\(^{1}\\)", "as Mill said. 1"),
    ("by Smith\\(^{1}\\)", "by Smith 1"),
    ("said.\\(^{*}\\)", "said.*"),
    ("an area of 5 cm\\(^{2}\\).", "an area of 5 cm 2."),
    ("an area of 10 cm\\(^{2}\\) and", "an area of 10 cm 2 and"),
    ("energy mc\\(^{2}\\) is", "energy mc 2 is"),
    ("the product \\(xy^{2}\\).", "the product xy squared."),
    # A line over a formula's points (a segment, an arc) has primes, never apostrophes, and so
    # does a math font's argument: "\overline{A'B'}" was "A'B prime", said "A tick B prime".
    ("the line \\(\\overline{A'B'}\\) is equal", "the line A prime B prime is equal"),
    ("\\(\\widehat{A'B'}\\)", "A prime B prime"),
    ("\\(\\mathbf{A'B'C'}\\)", "A prime B prime C prime"),
    ("\\(\\overline{P'Q}\\)", "P prime Q"),
    ("\\(\\mathbf{x'y'}\\)", "x prime y prime"),
    ("\\(\\underline{a'b}\\)", "a prime b"),
    ("\\(\\mathrm{f'g}\\)", "f prime g"),
    # A math font is math wherever its letters spell a word, as LaTeX prints it (with a prime):
    # guessing an apostrophe from the letters around it dropped real primes (fourth review).
    # The model writes words in a formula with \text, which keeps them, and so does prose
    # underlined outside a formula.
    ("\\(\\mathrm{Mr.~O'Brien}\\)", "Mr. O prime Brien"),
    ("\\(\\mathrm{d'Alembert}\\)", "d prime Alembert"),
    ("\\(\\text{d'Alembert}\\)", "d'Alembert"),
    ("\\(\\mathrm{Bishops'}\\) palace", "Bishops prime palace"),
    ("\\(\\text{Bishops'}\\) palace", "Bishops' palace"),
    ("\\(\\textit{rock 'n' roll}\\)", "rock 'n' roll"),
    ("\\underline{don't} go", "don't go"),
]


@pytest.mark.parametrize(("reply", "plain"), SECOND_REVIEW)
def test_words_in_text_commands_notes_at_the_end_and_units_keep_their_meaning(
    reply: str, plain: str
) -> None:
    assert _read(reply) == PlainText(plain)


@pytest.mark.parametrize("reply", [reply for reply, _ in SECOND_REVIEW])
def test_no_word_or_number_is_lost_from_the_second_reviews_cases(reply: str) -> None:
    test_no_word_or_number_of_a_reply_is_lost(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "\\(" + "{" * 500 + "\\)",
        "\\(x" + "^{" * 250 + "\\)",
        "\\(" + "\\sqrt{" * 600 + "x" + "}" * 600 + "\\)",
        "\\(" + "\\frac{" * 600 + "\\)",
    ],
)
def test_markup_nested_too_deep_fails_the_read_instead_of_raising(reply: str) -> None:
    plain = plain_text(reply)
    assert plain.text == reply and plain.unresolved == ("markup nested too deep",)


@pytest.mark.parametrize(("closing", "fails"), [("", True), ("\\)", False)])
def test_a_long_run_of_backslashes_is_read_in_one_pass(closing: str, fails: bool) -> None:
    # A looping read can write backslash after backslash. When a backslash could be read in a
    # pair or alone either way, each two more tripled the time: 38 took about 12 seconds.
    reply = "\\(" + "\\" * 38 + " x" + closing
    started = time.monotonic()
    plain = plain_text(reply)
    assert time.monotonic() - started < 2
    assert "x" in plain.text and bool(plain.unresolved) == fails  # closed: 19 line breaks


# The third review: a "-" in a formula was a hyphen, which eSpeak skips or reads as a range
# ("x^2-3x" was "x two three x", "2-3" "two to three"); a prime after a subscript's digit was
# kept as the prime sign, which eSpeak skips ("c one"); "\quad" outside delimiters was said
# "backslash quad"; and a footnote marker after a possessive or a "\text" word was a power.
THIRD_REVIEW = [
    # A minus is the minus sign, which eSpeak says. Prose keeps its hyphens.
    ("\\[ x^{3}+x^{2}-3x+9=0. \\]", "x cubed+x squared\u22123x+9=0."),
    ("\\(y^{3}+12y^{2}-32y-256=0\\)", "y cubed+12y squared\u221232y\u2212256=0"),
    ("\\(2-3=-1\\)", "2\u22123=\u22121"),
    ("\\(n - 1\\)", "n \u2212 1"),
    ("\\(x - \\alpha_{1}\\)", "x \u2212 \u03b1_1"),
    ("\\(a - bi\\)", "a \u2212 bi"),
    ("\\(\\text{well-known}\\) and \\(\\text{self-evident}\\)", "well-known and self-evident"),
    ("\\(\\mathrm{A-B}\\) and \\(\\mathrm{self-evident}\\)", "A\u2212B and self\u2212evident"),
    # A prime after a subscript is the word; after a number on its own it's feet or minutes.
    ("\\(c_{1}^{\\prime}x^{n-2}\\)", "c_1 prime x to the power of (n\u22122)"),
    ("\\(c_{1}^{\\prime}\\) and", "c_1 prime and"),
    ("\\(a_{2}'\\) is", "a_2 prime is"),
    ("\\(a_1\\prime\\)", "a_1 prime"),
    ("\\(f^{'}(x)\\) and \\(f^{''}\\)", "f prime (x) and f double prime"),
    ("\\(5\\prime\\) and \\(5^{\\prime}\\)", "5\u2032 and 5\u2032"),
    # Outside delimiters: spacing that's never a word, and "\left" and "\right" at a bracket.
    ("A B B C A C\nA = B, \\quad B = C, \\quad A < C.", "A B B C A C\nA = B,   B = C,   A < C."),
    ("a \\left[ x \\right] b", "a [ x ] b"),
    # Nothing to raise after a possessive, a prose command's word or a unit after a number:
    # the number, a word of its own (see SIXTH_REVIEW).
    ("in Mill's\\(^{1}\\) Logic", "in Mill's 1 Logic"),
    ("\\(\\text{Euler's}\\)\\(^{1}\\) formula", "Euler's 1 formula"),
    ("\\(\\text{Smith}^{2}\\) said", "Smith 2 said"),
    ("a plate of 6 in\\(^{2}\\) is", "a plate of 6 in 2 is"),
    ("1 mi\\(^{2}\\) of land", "1 mi 2 of land"),
    ("\\(x y^{2}\\) and \\(\\mathrm{d}x^{2}\\)", "x y squared and d x squared"),
    # A name's argument stays a word apart from the letter after it.
    ("\\(\\phi=\\operatorname{am}u,(\\operatorname{mod.}\\kappa)\\)", "\u03c6=am u,(mod.\u03ba)"),
]


@pytest.mark.parametrize(("reply", "plain"), THIRD_REVIEW)
def test_minus_signs_primes_spacing_and_notes_read_as_meant(reply: str, plain: str) -> None:
    assert _read(reply) == PlainText(plain)


@pytest.mark.parametrize("reply", [reply for reply, _ in THIRD_REVIEW + SECOND_REVIEW])
def test_no_word_or_number_is_lost_from_the_third_reviews_cases(reply: str) -> None:
    test_no_word_or_number_of_a_reply_is_lost(reply)
    test_plain_text_is_already_plain(reply)


# The real reads cut off in a formula (each of the 45 real blocks, of 11,678, with a "\(" or
# "\[" that never closes came from a read already stopped) and the review's model that forgets
# a "\)". The opener goes, what follows is read as
# written, and the read counts as failed: it's read again, and the page is flagged if every read
# has it. A backslash and a name after the opener are the model's markup, never said
# "backslash"; a path is kept only where no formula opened ("C:\Users").
UNCLOSED = [
    ("(1) \\( 1 + 1 = 2; \\", "(1)  1 + 1 = 2; ", ("\\(", "\\")),
    ("(1) \\( 1 + 1 = 2; \\qua", "(1)  1 + 1 = 2; qua", ("\\(", "\\qua")),
    ("\\( 2 + 2 \\) , (def. 4);  \n \\", "2 + 2 , (def. 4);  \n ", ("\\",)),
    (
        "(1) \\( 1 + 1 = 2; \\quad (2) \\quad 2 + 1 = 3; la,",
        "(1)  1 + 1 = 2;   (2)   2 + 1 = 3; la,",
        ("\\(",),
    ),
    ("\\[\n\\mathrm{A} = \\mathrm{B},", "A = B,", ("\\[",)),
    # Prose after a "\(" the model forgot to close keeps its apostrophes and hyphens: it was
    # "it prime s the well minus known case of O prime Brien prime s men", with no flag.
    (
        "We have \\(x + 1 and then it's the well-known case of O'Brien's men.",
        "We have x + 1 and then it's the well-known case of O'Brien's men.",
        ("\\(",),
    ),
    (
        "Let \\(a be given; the self-evident rule isn't 'true' here.",
        "Let a be given; the self-evident rule isn't 'true' here.",
        ("\\(",),
    ),
    (
        "we may class them among \\(\\hat{a} priori synthetic judgments. It's a well-known "
        "fact, men's hats cost 1-2 dollars.",
        "we may class them among â priori synthetic judgments. It's a well-known fact, men's "
        "hats cost 1-2 dollars.",
        ("\\(",),
    ),
    # A formula after it doesn't close it: the prose between isn't read as math.
    ("We have \\(x + 1 and it's \\(y\\) here", "We have x + 1 and it's y here", ("\\(",)),
    (
        "so \\[ x - 1 and the well-known \\[ y \\] case",
        "so  x - 1 and the well-known y case",
        ("\\[",),
    ),
]


# A line break ("\\\\") before a bracket isn't a formula opener: such a formula was taken for one
# that never closes. The extra space after a line break ("\\\\[4pt]") isn't spoken.
LINE_BREAKS = [
    ("\\[ \\begin{aligned} a &= 1 \\\\[4pt] b &= 2 \\end{aligned} \\]", "a = 1 b = 2"),
    ("Then \\( \\begin{array}{c} a \\\\[2mm] b \\end{array} \\) holds.", "Then a b holds."),
    ("\\[ a \\\\ [0.5em] b \\\\[-3pt] c \\]", "a b c"),
    ("\\[ \\begin{aligned} x &= 1 \\\\(y) &= 2 \\end{aligned} \\]", "x = 1 (y) = 2"),
    ("\\[ a \\\\[x+1] b \\]", "a [x+1] b"),  # not a length: kept
]


@pytest.mark.parametrize(("reply", "plain"), LINE_BREAKS)
def test_a_line_break_before_a_bracket_does_not_open_a_formula(reply: str, plain: str) -> None:
    assert plain_text(reply) == PlainText(plain)
    test_no_word_or_number_of_a_reply_is_lost(reply)
    test_plain_text_is_already_plain(reply)


@pytest.mark.parametrize(("reply", "plain", "unresolved"), UNCLOSED)
def test_a_formula_that_never_closes_keeps_the_text_as_written_and_fails_the_read(
    reply: str, plain: str, unresolved: tuple[str, ...]
) -> None:
    assert plain_text(reply) == PlainText(plain, unresolved)
    test_no_word_or_number_of_a_reply_is_lost(reply)
    test_plain_text_is_already_plain(reply)


# The fourth review. A math font's argument is math, as LaTeX prints it: a guess from the
# letters around a "'" took it for an apostrophe after a command's name ("\alpha"), a bracket or
# a digit, and eSpeak said nothing for it. A root, and any symbol eSpeak names in more than one
# word, lost its last words next to a bracket or a sign ("√(x+1)" was "square x plus one",
# "1/(√a)" "one slash square a"). "<" and ">" were silent ("ac < b^2" and "ac > b^2" were both
# "ac b squared"). A short word after a number was taken for a unit, so a footnote marker after
# it was spoken as a power ("is cubed").
FOURTH_REVIEW = [
    ("\\(\\boldsymbol{\\alpha'}\\)", "α prime"),
    ("\\(\\mathbf{\\gamma'}\\)", "γ prime"),
    ("\\(\\mathbf{(a)'}\\)", "(a) prime"),
    ("\\(\\mathbf{x_1'}\\) and \\(\\mathbf{v_{1}'}\\)", "x_1 prime and v_1 prime"),
    ("\\(\\mathrm{(AB)'}\\)", "(AB) prime"),
    ("\\(\\mathrm{2'}\\)", "2\u2032"),  # after a number, feet or minutes, as text prep reads it
    # A space between the symbol and a bracket or a sign.
    ("\\(\\sqrt{x+1}\\)", "√ (x+1)"),
    ("\\(\\sqrt{b^{2}-4ac}\\)", "√ (b squared\u22124ac)"),
    ("\\( x = \\sqrt{-p} \\)", "x = √ (\u2212p)"),
    ("\\(\\frac{1}{\\sqrt{a}}\\)", "1/( √a)"),
    ("\\(\\sqrt[3]{x+1}\\)", "∛ (x+1)"),
    ("\\(-\\sqrt{2}\\) and \\(\\sqrt{2}\\)", "\u2212 √2 and √2"),
    ("\\(x = \\pm 2\\) and \\(x^{\\pm 1}\\)", "x = ± 2 and x to the power of ( ± 1)"),
    ("\\(\\frac{1}{\\pm a}\\)", "1/( ± a)"),
    ("\\(a\\leq(b)\\) \\(a\\neq(b)\\) \\(a\\equiv-b\\)", "a≤ (b) a≠ (b) a≡ \u2212b"),
    ("\\(x\\to(y)\\) \\(\\neg(p)\\) \\(a\\div(b)\\)", "x→ (y) ¬ (p) a÷ (b)"),
    ("a=\\pm2 outside", "a= ±2 outside"),
    # Signs eSpeak says nothing for, as words. "\left<" is an angle bracket.
    ("\\(ac > b^2\\) and \\(ac < b^2\\)", "ac greater than b squared and ac less than b squared"),
    ("\\(a \\lt b\\) and \\(a \\gt b\\)", "a less than b and a greater than b"),
    ("\\(n!\\) and \\(5! = 120\\)", "n factorial and 5 factorial = 120"),
    ("\\(\\left< x \\right>\\)", "( x )"),
    ("\\(\\text{Hello!}\\) and \\(\\text{a < b}\\)", "Hello! and a < b"),
    # A short word that follows a number, which a guess took for a unit: the raised number is
    # said as the number ("of three"), never as a power ("is cubed"), and never removed.
    ("in 1859 he\\(^{1}\\) wrote", "in 1859 he 1 wrote"),
    ("on page 12 of\\(^{3}\\) the book", "on page 12 of 3 the book"),
    ("the treaty of 1783 is\\(^{3}\\) well", "the treaty of 1783 is 3 well"),
    ("born in 1850 at\\(^{1}\\) Paris", "born in 1850 at 1 Paris"),
    ("a plate of 6 in\\(^{2}\\) is", "a plate of 6 in 2 is"),
    # An operator's name keeps a hyphen, as LaTeX sets it there; "\operatorname*" is the name.
    ("\\(\\operatorname{arg-max} f\\)", "arg-max f"),
    ("\\(\\operatorname*{arg\\,max}_{x} f(x)\\)", "arg max_x f(x)"),
    ("\\(\\operatorname{f'}(x)\\)", "f prime (x)"),
    # Outside a formula, a command's argument is prose unless the command is math only.
    ("\\footnote{It's a well-known fact}", "It's a well-known fact"),
    ("\\(\\text{Smith & Co}\\)", "Smith & Co"),
    ("\\frac{a-b}{2} and \\mathbf{v'}", "(a\u2212b)/2 and v prime "),
]


@pytest.mark.parametrize(("reply", "plain"), FOURTH_REVIEW)
def test_math_fonts_roots_relations_and_units_read_as_meant(reply: str, plain: str) -> None:
    assert _read(reply) == PlainText(plain)
    test_no_word_or_number_of_a_reply_is_lost(reply)
    test_plain_text_is_already_plain(reply)


def test_a_formula_that_never_closes_is_kept_and_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pieces = json.dumps(["We have \\(x + 1 and ", "then it's the well-known case."])
    with _reader(tmp_path, monkeypatch, FAKE_PIECES=pieces) as server:
        result = LlamaOcrReader(server).read(CROP, max_tokens=64, temperature=0.0, guard=_never)
    assert (result.text, result.stopped) == (
        "We have x + 1 and then it's the well-known case.",
        None,
    )
    assert result.problem == "it wrote formula markup that couldn't be turned into words (\\()"


# The fifth review. eSpeak says nothing for "^", and text prep reads a power only as "^" and a
# whole number right after its base, as the PDF reader writes one. Other forms were said as if
# the power weren't there: "x^(-1)" was "x minus one", "sin ^2 x" "sin two x", "2^h + 1" "two h
# plus one", and "\coth^{-1}2" would have been "coth^-12" ("minus twelve") had the bracket just
# gone. So a power is written in words, as text prep says one, and the top of an integral, a sum
# or an evaluation bracket is its upper limit ("∫_4^5" was "four to the power of five"). A raised
# part that's no power (a label, a mark, a derivative's order) keeps its text. A unit's raised
# number with nothing to raise is kept, not taken for a marker, which cleanup removes ("5
# kg^{2}" lost its 2): as the number it is (see SIXTH_REVIEW).
FIFTH_REVIEW = [
    ("\\(x^{-1}\\)", "x to the power of \u22121"),
    ("\\(10^{-6}\\)", "10 to the power of \u22126"),
    ("\\(\\sin^{2} x + \\cos^{2} x = 1\\)", "sin squared x + cos squared x = 1"),
    ("\\(\\tan^{-1} x\\)", "tan to the power of \u22121 x"),
    (
        "\\(\\coth^{-1}2 - \\coth^{-1}3\\)",
        "coth to the power of \u22121 2 \u2212 coth to the power of \u22121 3",
    ),
    ("\\(\\operatorname{gd}^{-1} u\\)", "gd to the power of \u22121 u"),
    ("of the form \\(2^{h} + 1\\).", "of the form 2 to the power of h + 1."),
    ("each of \\(2^{h-1}\\) roots", "each of 2 to the power of (h\u22121) roots"),
    ("\\(c_{0}x^{n}+c_{1}x^{n-1}\\)", "c_0x to the power of n+c_1x to the power of (n\u22121)"),
    ("\\(e^{-x^{2}}\\)", "e to the power of (\u2212x squared)"),
    ("\\(x^{2}\\)y and \\(x^{2}/2\\)", "x squared y and x squared/2"),
    ("\\(x^{\\frac{1}{2}}\\) and \\(x^{2.5}\\)", "x to the power of ½ and x to the power of 2.5"),
    # Limits, not powers. A double bar's raised number is a power: a norm squared.
    ("\\(\\int_{4}^{5} f\\)", "∫_4 to 5 f"),
    ("\\(\\int_{0}^{\\phi} d\\phi\\)", "∫_0 to φ dφ"),
    ("\\(\\int^{b}_{a} f\\)", "∫_a to b f"),  # the bottom limit first (sixth review)
    ("\\(\\sum_{i=1}^{n} a_{i}\\)", "∑_(i=1) to n a_i"),
    ("\\(\\coth^{-1}(x - 2)\\big]_{4}^{5}\\)", "coth to the power of \u22121 (x \u2212 2)]_4 to 5"),
    ("\\(\\left. F(x) \\right|_{a}^{b}\\)", "F(x) bar _a to b"),
    ("\\(\\|x\\|_{2}^{2}\\)", "double bar x double bar _2 squared"),
    # Not powers: they keep their text.
    ("sur l'École Polytechnique, 3 \\( ^{me} \\) Cahier", "sur l'École Polytechnique, 3 me Cahier"),
    ("\\(f^{(n)}(x)\\)", "f(n)(x)"),
    ("\\(z^{*}\\) and \\(x^{+}\\)", "z ∗ and x+"),  # a space: no note's marker (EIGHTH_REVIEW)
    ("the \\(n^{th}\\) term", "the nth term"),
    ("Paris\\(^{a}\\) is", "Paris a is"),
    # Nothing to raise, after a unit, a product of two letters or a word: the number.
    ("a mass of 5 kg\\(^{2}\\) here", "a mass of 5 kg 2 here"),
    (
        "10 lb\\(^{2}\\), 2 cc\\(^{3}\\), 5 ha\\(^{2}\\) and 2 sq\\(^{2}\\)",
        "10 lb 2, 2 cc 3, 5 ha 2 and 2 sq 2",
    ),
    ("3 sec\\(^{2}\\) and 10mol\\(^{2}\\)", "3 sec 2 and 10mol 2"),
    ("by xy\\(^{2}\\) and", "by xy 2 and"),
    ("the law\\(^{2}\\) of", "the law 2 of"),
    # A word a formula starts or ends with stays apart from the word it's stuck to.
    ("x\\(\\in\\)A and f\\(\\circ\\)g", "x in A and f composed with g"),
]


@pytest.mark.parametrize(("reply", "plain"), FIFTH_REVIEW)
def test_a_raised_part_is_a_power_a_limit_or_its_text(reply: str, plain: str) -> None:
    assert _read(reply) == PlainText(plain)
    test_no_word_or_number_of_a_reply_is_lost(reply)
    test_plain_text_is_already_plain(reply)


def _marker(label: str) -> str:
    return f"{MARKER_START}{label}{MARKER_END}"


# The sixth review and after. A formula that's nothing but a raised part ("lived in\(^{1}\)") has
# nothing in it to raise, and nothing in the markup tells a footnote marker there from a power.
# Every guess from the word before it was wrong for some word in some review: "lived in\(^{1}\)"
# was "lived in to the power of one", "et al\(^{2}\)" "et al squared", "M\(^{lle}\)" a power of
# "lle". So it's never written as a power, nor taken for a marker, which cleanup removes: it's
# the plain text it holds, a number or a word of its own, kept a space apart from a word, a
# number or a stop before it and from a letter or a digit after it. A letter on its own stays
# joined to a number after it, as an EPUB's raised number after one is: "x2" is "x two".
SIXTH_REVIEW = [
    # Footnote markers, after any word, number or stop.
    ("the house he lived in\\(^{1}\\).", "the house he lived in 1."),
    ("the faith he believed in\\(^{1}\\) was", "the faith he believed in 1 was"),
    ("some 3 men\\(^{1}\\) came", "some 3 men 1 came"),
    ("There were 300 men\\(^{1}\\) in the army.", "There were 300 men 1 in the army."),
    ("The year 1859 saw\\(^{1}\\) a war.", "The year 1859 saw 1 a war."),
    ("the id\\(^{1}\\) and ego", "the id 1 and ego"),
    ("cf. ch\\(^{1}\\)", "cf. ch 1"),
    ("Fig. 3 top\\(^{1}\\)", "Fig. 3 top 1"),
    ("by Jones et al\\(^{12}\\).", "by Jones et al 12."),
    ("He died in 1859\\(^{1}\\), and", "He died in 1859 1, and"),
    ("page 45\\(^{1}\\) and the year 1000\\(^{1}\\)", "page 45 1 and the year 1000 1"),
    ("I\\(^{2}\\) said, and NATO\\(^{2}\\) did", "I2 said, and NATO 2 did"),
    ("Mill's\\(^{2}\\) Logic and don't\\(^{3}\\)", "Mill's 2 Logic and don't 3"),
    ("Mill\\(^{*}\\) and Mill\\(^{\\dagger}\\)", "Mill* and Mill†"),
    # The real ones with a space before the formula. Spaces and empty groups in the formula
    # raise nothing either.
    (
        "John Stuart Mill asserted \\( ^{1} \\) that every definition contains an axiom",
        "John Stuart Mill asserted 1 that every definition contains an axiom",
    ),
    (
        "17. Multiple Roots. \\( ^{1} \\)  Equalities may occur",
        "17. Multiple Roots. 1  Equalities may occur",
    ),
    ("asserted\\(^{1}\\,\\) and asserted\\({}^{1}\\)", "asserted 1 and asserted 1"),
    # What may be a power, after a unit, a number, a letter or a formula's word: the number
    # too, never words for a power, and never removed.
    (
        "as shown by Smith et al\\(^{2}\\) in their paper",
        "as shown by Smith et al 2 in their paper",
    ),
    ("et al\\(^{3}\\) wrote", "et al 3 wrote"),
    ("lived in\\(^{2}\\) here", "lived in 2 here"),
    ("a plate of 6 in\\(^{2}\\)", "a plate of 6 in 2"),
    ("10\\(^{6}\\) miles and 10\\(^{-6}\\) m", "10 6 miles and 10 \u22126 m"),
    ("In 1859\\(^{2}\\) Darwin published", "In 1859 2 Darwin published"),
    ("1000\\(^{2}\\) and 1859\\(^{0}\\)", "1000 2 and 1859 0"),
    ("where x\\(^{2}\\) is", "where x2 is"),
    ("a speed of 3 m s\\(^{-1}\\) here", "a speed of 3 m s \u22121 here"),  # EIGHTH_REVIEW
    ("(a+b)\\(^{2}\\) and the side AB\\(^{2}\\)", "(a+b) 2 and the side AB 2"),
    ("the area πr\\(^{2}\\) and cos\\(^{2}\\) x", "the area πr 2 and cos 2 x"),
    ("5 kg\\( ^{2} \\)", "5 kg 2"),
    # Letters are a word of their own; an ordinal's ending stays with its number.
    ("t. II., 3\\(^{me}\\) Cahier", "t. II., 3 me Cahier"),
    ("le 1\\(^{er}\\) janvier", "le 1 er janvier"),
    ("M\\(^{lle}\\) Dupont", "M lle Dupont"),
    ("the XIX\\(^{e}\\) siècle", "the XIX e siècle"),
    ("the 4\\(^{th}\\) of July", "the 4th of July"),
    # A prescript is its number, a word apart from the one after it.
    (
        "the isotope \\(^{3}\\mathrm{He}\\) and \\({}^{14}\\mathrm{C}\\)",
        "the isotope 3 He and 14 C",
    ),
    ("the isotope \\(^{14}\\)C and \\( ^{235} \\)U decay", "the isotope 14 C and 235 U decay"),
    # A word written for markup is kept apart from a letter or a digit it touches: they ran
    # together ("a squaredb").
    ("\\(a^{2}\\)\\(b\\)", "a squared b"),
    ("\\(x^{2}\\)\\(y^{3}\\)", "x squared y cubed"),
    ("x\\( \\in \\)A and \\(a\\)\\(\\in B\\)", "x in A and a in B"),
    # Integrals eSpeak says nothing for, which were flagged as unknown, and limits with the
    # bottom one written last ("∫ to 1 _0 f").
    (
        "\\(\\oint_{C} f\\) \\(\\iint_{D} g\\) \\(\\iiint h\\) \\(\\coprod G\\)",
        "contour integral _C f double integral _D g triple integral h coproduct G",
    ),
    ("\\(\\int^{1}_{0} f\\)", "∫_0 to 1 f"),
    ("\\(\\left. F(x) \\right|^{b}_{a}\\)", "F(x) bar _a to b"),
    ("\\(\\|x\\|^{2}_{2}\\)", "double bar x double bar squared _2"),
]

# The seventh review. Kept as printed, a raised number lost digits or its reading: "(in his
# diary)\(^{12}\)" was "two" (eSpeak says one superscript digit), "(1859)\(^{14}\)" and
# "AB\(^{10}\)" nothing, "14th\(^{2}\)" "fourteen T H two", "300\(^{2}\)" "three hundred
# squared". Taken for a marker, it was removed: "120 cm\(^{4}\)" lost its 4, "2\(^{1}\) = 2" its
# 1. As plain text, each is the number it is.
SEVENTH_REVIEW = [
    ("as he wrote (in his diary)\\(^{12}\\) that day", "as he wrote (in his diary) 12 that day"),
    ("born in Paris (1859)\\(^{14}\\) he", "born in Paris (1859) 14 he"),
    ("the AB\\(^{10}\\) side and the πr\\(^{10}\\) term", "the AB 10 side and the πr 10 term"),
    ("the cos\\(^{12}\\) term", "the cos 12 term"),
    ("p. 45 \\(^{12}\\) for", "p. 45 12 for"),
    (
        "he wrote\\(^{1000}\\) that and he wrote\\(^{1859}\\) that",
        "he wrote 1000 that and he wrote 1859 that",
    ),
    ("the meeting on the 14th\\(^{2}\\).", "the meeting on the 14th 2."),
    ("on May 2nd\\(^{3}\\) he", "on May 2nd 3 he"),
    ("the 21st\\(^{2}\\) of May", "the 21st 2 of May"),
    ("there were 300\\(^{2}\\) soldiers", "there were 300 2 soldiers"),
    ("version 3.5\\(^{2}\\) is", "version 3.5 2 is"),
    ("the moment of inertia is 120 cm\\(^{4}\\).", "the moment of inertia is 120 cm 4."),
    ("is 120 in\\(^{4}\\).", "is 120 in 4."),
    ("I = 8.33 × 10\\(^{6}\\) mm\\(^{4}\\)", "I = 8.33 × 10 6 mm 4"),
    (
        "6 mm\\(^{5}\\), 4 kg\\(^{4}\\), 10 mm\\(^{10}\\), xy\\(^{4}\\), ab\\(^{5}\\)",
        "6 mm 5, 4 kg 4, 10 mm 10, xy 4, ab 5",
    ),
    ("so 2\\(^{1}\\) = 2 and 2\\(^{2}\\) = 4", "so 2 1 = 2 and 2 2 = 4"),
    ("the powers 10\\(^{0}\\), 10\\(^{1}\\), 10\\(^{2}\\)", "the powers 10 0, 10 1, 10 2"),
    ("page 12 of\\(^{3}\\) the book", "page 12 of 3 the book"),
    ("he said so\\(^{2}\\) and it is in us\\(^{2}\\).", "he said so 2 and it is in us 2."),
    ("32 ft per sec\\(^{2}\\)", "32 ft per sec 2"),
    # Never run into a number next to it, which would change it ("18591", "1.5", "32,000").
    (
        "in 1859\\(^{1}\\)2 and \\(^{1}\\).5 and 3\\(^{2}\\),000",
        "in 1859 1 2 and 1 .5 and 3 2 ,000",
    ),
]


@pytest.mark.parametrize(("reply", "plain"), SIXTH_REVIEW + SEVENTH_REVIEW)
def test_a_raised_part_with_nothing_to_raise_is_the_number_or_the_word_it_holds(
    reply: str, plain: str
) -> None:
    assert _read(reply) == PlainText(plain)
    test_no_word_or_number_of_a_reply_is_lost(reply)
    test_plain_text_is_already_plain(reply)


@pytest.mark.parametrize(
    ("text", "written"),
    [
        (f"in 1859{_marker('1')}, he", "in 1859 1, he"),
        (f"he said.{_marker('1')}", "he said. 1"),
        (f"{_marker('1')}See", "1 See"),
        (f"{_marker('1')} Logic, c. viii.", "1 Logic, c. viii."),
        (f"in 1859{_marker('1')}2", "in 1859 1 2"),
        (f"{_marker('1')}.5 and {_marker('3')},000", "1 .5 and 3 ,000"),
        (f"Mill's{_marker('2')} Logic", "Mill's 2 Logic"),
        (f"where x{_marker('2')} and (a{_marker('1')}", "where x2 and (a1"),
        (f"({_marker('1')}) and “{_marker('2')}", "(1) and “2"),
        (f"word{_marker('*')} next, and{_marker('†')}", "word* next, and†"),
        (f"3{_marker('me')} Cahier", "3 me Cahier"),
        ("10" + _marker("\u22126") + " m", "10 \u22126 m"),
        (f"both{_marker('1')}{_marker('2')}", "both 1 2"),
        ("no brackets here", "no brackets here"),
    ],
)
def test_raised_as_text_writes_each_raised_part_whole_and_apart(text: str, written: str) -> None:
    """Every character in the brackets is kept, in order, and a raised number is never run
    into a number or a word next to it: "1859" and "1" stay two numbers."""
    assert raised_as_text(text) == written
    assert _characters(written) == _characters(text)
    assert MARKER_START not in written and MARKER_END not in written


@pytest.mark.parametrize(
    "reply",
    [
        reply
        for reply, _ in REAL_REPLIES
        + SAID_IN_WORDS
        + SECOND_REVIEW
        + THIRD_REVIEW
        + LINE_BREAKS
        + FOURTH_REVIEW
        + FIFTH_REVIEW
        + SIXTH_REVIEW
        + SEVENTH_REVIEW
    ]
    + MORE,
)
def test_no_power_is_left_for_the_voice_to_skip(reply: str) -> None:
    """eSpeak says nothing for "^": a formula's power is in words, and a raised part with
    nothing to raise is its plain text, so no "^" is left."""
    assert "^" not in _read(reply).text


def test_text_prep_says_each_power_the_review_found() -> None:
    rules = EnglishRules()
    for reply, said in (
        ("\\(x^{-1}\\)", "x to the power of minus one"),
        ("\\(10^{-6}\\)", "ten to the power of minus six"),
        ("\\(\\sin^{2} x\\)", "sin squared x"),
        ("\\(\\tan^{-1} x\\)", "tan to the power of minus one x"),
        # A unit's power written with its unit in the formula is a power.
        ("a mass of \\(5\\,\\mathrm{kg}^{2}\\) here", "a mass of five kilograms squared here"),
    ):
        assert rules.body(plain_text(reply).text) == said


# Prose that a formula of nothing but a raised number can follow.
_PROSE_ENDS = [
    "the house he lived in",
    "by Smith et al",
    "by Smith et al.",
    "as Mill said.",
    "as Mill said,",
    "(see above)",
    "in 1859",
    "on page 45",
    "version 3.5",
    "the 14th",
    "some 3 men",
    "a plate of 6 in",
    "of 5 cm",
    "3 sec",
    "10mol",
    "where x",
    "where I",
    "the law",
    "Mill's",
    "the side AB",
    "the area πr",
    "John Stuart Mill asserted",
    "\\(a = 1\\)",
    "\\(\\text{Smith}\\)",
]


@pytest.mark.parametrize("prose", _PROSE_ENDS)
@pytest.mark.parametrize("space", ["", " "])
def test_a_raised_number_after_prose_is_the_number_and_never_lost(prose: str, space: str) -> None:
    """Whatever it follows, a formula of nothing but a raised number is left in marker
    brackets by plain_text, for the note finder, and written by raised_as_text as the number
    itself: never words for a power, never gone, and never run into the word or the number
    before it (a letter on its own aside: "x2")."""
    for number in ("1", "2", "3", "4", "9", "12", "123", "0", "1000", "-1", "-12"):
        reply = f"{prose}{space}\\(^{{{number}}}\\) and so on"
        before = plain_text(prose).text + space
        raised = number.replace("-", "\u2212")
        assert plain_text(reply).text == f"{before}{_marker(raised)} and so on", reply
        text = _read(reply).text
        assert not re.search("squared|cubed|power", text), reply
        assert text.endswith(f"{raised} and so on"), reply
        head = text[: -len(f"{raised} and so on")]
        assert head.rstrip() == before.rstrip(), reply  # nothing lost, at most a space added
        last = head[-1:]
        assert last == " " or (last.isalpha() and not head[-2:-1].strip()), reply
        test_no_word_or_number_of_a_reply_is_lost(reply)


def test_text_prep_says_each_raised_number_as_the_number_it_is() -> None:
    """As the scanned reader writes them (raised_as_text), through cleanup and text prep: what
    a review found said as a power, taken out as a marker, or said with digits missing is said
    as the number the model raised."""
    rules = EnglishRules()
    for reply, said in (
        (
            "The house he lived in\\(^{1}\\) is still there.",
            "The house he lived in one is still there.",
        ),
        (
            "John Stuart Mill asserted \\( ^{1} \\) that every definition contains an axiom.",
            "John Stuart Mill asserted one that every definition contains an axiom.",
        ),
        (
            "There were 300 men\\(^{1}\\) in the army.",
            "There were three hundred men one in the army.",
        ),
        (
            "He died in 1859\\(^{1}\\), and was buried.",
            "He died in eighteen fifty-nine one, and was buried.",
        ),
        (
            "As Smith et al\\(^{2}\\) showed, by Jones et al\\(^{12}\\).",
            "As Smith et al two showed, by Jones et al twelve.",
        ),
        (
            "A plate of 6 in\\(^{2}\\) holds 10\\(^{6}\\) grains.",
            "A plate of six in two holds ten six grains.",
        ),
        (
            "He wrote of the id\\(^{1}\\) and ego, and I\\(^{2}\\) said so.",
            "He wrote of the id one and ego, and I2 said so.",
        ),
        (
            "As he wrote (in his diary)\\(^{12}\\) that day, the AB\\(^{10}\\) side and the "
            "cos\\(^{12}\\) term.",
            "As he wrote (in his diary) twelve that day, the AB ten side and the cos twelve term.",
        ),
        (
            "He wrote\\(^{1000}\\) that the moment of inertia is 120 cm\\(^{4}\\).",
            "He wrote one thousand that the moment of inertia is one hundred twenty centimetres "
            "four.",
        ),
        (
            "The meeting on the 14th\\(^{2}\\) was on May 2nd\\(^{3}\\).",
            "The meeting on the fourteenth two was on May second three.",
        ),
        (
            "So 2\\(^{1}\\) = 2 and the powers 10\\(^{0}\\), 10\\(^{1}\\).",
            "So two one = two and the powers ten zero, ten one.",
        ),
        ("Page 12 of\\(^{3}\\) the book.", "Page twelve of three the book."),
    ):
        book = clean(Book("B", (), "en", (Chapter("One", (_read(reply).text,)),))).book
        assert rules.body(book.chapters[0].paragraphs[0]) == said


# The eighth review. A table's rule ("\\hline") and "\\geqq" weren't known, so the read was
# taken for a failed one and read again in halves, which came back worse than the first read
# with no flag (Dickson's synthetic division: minus nine said "to nine", the divisor moved to the
# first row). A table written without its column layout lost its first cell's first digit. A
# raised star run into a letter counted as a note's marker, so a box at the page's
# foot that starts with a star was left out. A raised negative number after a lone letter
# ran into it and read as a subtraction ("x minus one").
DICKSON = (
    "(14) \\(\\begin{array}{ccccc}1 & -9 & 24 & -23 & 15 \\\\ -1 & 6 & -6 & 5 & \\\\ "
    "\\hline 0 & -3 & 18 & -18 & \\end{array}\\) \\(\\begin{array}{c}3 \\\\ "
    "(\\text{divisor})\\end{array}\\)"
)
EIGHTH_REVIEW = [
    (
        DICKSON,
        "(14) 1 \u22129 24 \u221223 15 \u22121 6 \u22126 5 0 \u22123 18 \u221218 3 (divisor)",
    ),
    ("if \\(\\rho^n \\geqq P/(1 - p)\\)", "if ρ to the power of n ≥ P/(1 \u2212 p)"),
    ("\\(a \\leqq b\\)", "a ≤ b"),
    (
        "\\(\\begin{tabular}{|c|c|} \\toprule 1 & 2 \\\\ \\cline{1-2} 3 & 4 \\end{tabular}\\)",
        "1 2 3 4",
    ),
    ("\\(\\begin{array} 12 & 13 \\end{array}\\)", "12 13"),
    ("\\(\\begin{array}\n12 & 13 \\end{array}\\)", "12 13"),
    ("\\(\\begin{array}[t]{cc}12 & 13\\end{array}\\)", "12 13"),
    ("\\(\\begin{tabular*}{5cm}{cc}12 & 13\\end{tabular*}\\)", "12 13"),
    ("The optimum \\(x^{*}\\) is", "The optimum x ∗ is"),
    ("\\(p^*\\) and \\(x \\star y\\) and \\(z^{\\ast}\\)", "p ∗ and x ∗ y and z ∗"),
    ("word\\(\\star\\) and word\\star here", "word ∗ and word ∗ here"),
    ("the value x\\(^{-1}\\) and y\\(^{-2}\\).", "the value x \u22121 and y \u22122."),
    ("where x\\(^{2}\\) is", "where x2 is"),  # an unsigned number stays joined
]


# The ninth review: a table's first cell in brackets or braces was taken for its placement or
# its column layout and lost, with no flag. A raised range with nothing to raise ("^{1-3}",
# notes one to three) was said as a subtraction ("one minus three"). A raised star after a
# "\\text" word ran into it ("see*"), which the note finder takes for a note's marker.
NINTH_REVIEW = [
    ("\\(\\begin{array} [0, 1] & 2 \\\\ 3 & 4 \\end{array}\\)", "[0, 1] 2 3 4"),
    ("\\(\\begin{array}[0, 1] & 2\\end{array}\\)", "[0, 1] 2"),
    ("\\(\\begin{array} {12} & 13\\end{array}\\)", "12 13"),
    ("\\(\\begin{tabular}{1} & 2\\end{tabular}\\)", "1 2"),
    ("\\(\\begin{array}{p{12}} & 2\\end{array}\\)", "p12 2"),
    # A real placement, width and column layout still go.
    ("\\(\\begin{array}[b] {c} 5\\end{array}\\)", "5"),
    ("\\(\\begin{array} [ t ]{rl} 5 & 6\\end{array}\\)", "5 6"),
    ("\\(\\begin{array}{p{2cm}@{}l} 1 & 2\\end{array}\\)", "1 2"),
    ("\\(\\begin{array}{*{3}{c}} 1 & 2 & 3\\end{array}\\)", "1 2 3"),
    ("\\(\\begin{array}{>{\\bfseries}l|m{0.3\\linewidth}} 5 & 6\\end{array}\\)", "5 6"),
    (
        "\\(\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}cc} 1 & 2\\end{tabular*}\\)",
        "1 2",
    ),
    ("as shown by many\\(^{1-3}\\) that", "as shown by many 1-3 that"),
    ("as shown by many \\(^{12-14}\\) that", "as shown by many 12-14 that"),
    ("as shown by many\\(^{1-3,5}\\) that", "as shown by many 1-3,5 that"),
    ("as shown by many\\(^{1 - 3}\\) that", "as shown by many 1 - 3 that"),
    ("as \\(\\text{Smith}^{1-3}\\) said", "as Smith 1-3 said"),
    ("the value x\\(^{-1}\\) here", "the value x \u22121 here"),  # a sign stays one
    ("\\(x^{1-3}\\)", "x to the power of (1\u22123)"),  # a power is math
    ("\\(\\text{see}^{*}\\) and \\(\\text{x}^{*}\\)", "see ∗ and x ∗"),
]


@pytest.mark.parametrize(("reply", "plain"), NINTH_REVIEW)
def test_table_cells_ranges_and_stars_after_words_are_kept(reply: str, plain: str) -> None:
    assert _read(reply) == PlainText(plain)
    test_plain_text_is_already_plain(reply)
    # Every digit outside the markup (and a real layout's widths and counts) is still there,
    # in order.
    outside = re.sub(
        r"\\(?:begin|end)\{[a-z*]+\}|\\[a-z]+|\{[a-z|@>*]*\}|[\d.]+(?:cm|\\linewidth)|\*\{\d\}",
        "",
        reply,
    )
    assert re.findall(r"\d", plain) == re.findall(r"\d", outside)


def test_a_raised_range_is_said_as_a_range() -> None:
    rules = EnglishRules()
    for reply, said in (
        ("as shown by many\\(^{1-3}\\) that", "as shown by many one to three that"),
        ("as shown by many\\(^{12-14}\\) that", "as shown by many twelve to fourteen that"),
    ):
        book = clean(Book("B", (), "en", (Chapter("One", (_read(reply).text,)),))).book
        assert rules.body(book.chapters[0].paragraphs[0]) == said


@pytest.mark.parametrize(("reply", "plain"), EIGHTH_REVIEW)
def test_tables_relations_and_stars_are_read_with_every_digit_and_sign(
    reply: str, plain: str
) -> None:
    assert _read(reply) == PlainText(plain)
    test_plain_text_is_already_plain(reply)


def test_a_table_keeps_every_number_and_sign_in_order() -> None:
    """Dickson's synthetic division as MiniCPM-OCR wrote it: every number with its sign, in
    the order printed, and nothing left to flag."""
    plain = plain_text(DICKSON)
    assert not plain.unresolved and plain.problem is None
    numbers = re.findall(r"[\u2212-]?\d+", plain.text)
    assert numbers == [
        "14", "1", "\u22129", "24", "\u221223", "15", "\u22121", "6", "\u22126", "5",
        "0", "\u22123", "18", "\u221218", "3",
    ]  # fmt: skip


def test_a_star_a_formula_writes_is_said() -> None:
    rules = EnglishRules()
    for reply, said in (
        ("The optimum \\(x^{*}\\) is where", "The optimum x ∗ is where"),
        ("the value x\\(^{-1}\\) here", "the value x minus one here"),
    ):
        book = clean(Book("B", (), "en", (Chapter("One", (_read(reply).text,)),))).book
        assert rules.body(book.chapters[0].paragraphs[0]) == said
