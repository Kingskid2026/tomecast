"""MiniCPM-OCR's LaTeX, as plain text.

MiniCPM-OCR sometimes writes a fraction, an accent or a formula as LaTeX: "9.30\\(\\frac{1}{2}\\)",
"\\(\\hat{a}\\) priori", "\\( 1 + 1 = 2; \\)". Text prep and the voice would read the markup
out, so every reply goes through :func:`plain_text` before it's returned
(:class:`tomecast.llama_ocr.LlamaOcrReader`). A page an older build saved in the OCR cache
goes through it as it's loaded (:class:`tomecast.readers.scanned.OcrCache`), so it's spoken
without markup too, whatever the cache's pipeline version says.

A raised part with nothing in its formula to raise is never guessed to be a power or a
footnote marker: it's written as the plain text it holds, a number or a word of its own
("asserted 1 that"). A formula of nothing but one ("asserted\\(^{1}\\)") is the one thing
:func:`plain_text` leaves marked, in marker brackets, so the scanned reader's note finder sees
it was raised; the reader then writes it as plain text too (:func:`raised_as_text`). Pure
functions, no model.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from tomecast.book import MARKER_END, MARKER_START

# Symbols as the voice reads them. eSpeak says most of these characters ("×" is "times", "γ"
# is "gamma", "≤" is "less or equal to"); for the ones it skips or reads by their code ("∈",
# "⇒", "ℵ"), the words.
_SYMBOLS: dict[str, str] = {
    # Greek: the forms eSpeak names ("ϵ", "ϕ" and "ϑ" it reads by code).
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "varepsilon": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "vartheta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "omicron": "ο",
    "pi": "π",
    "varpi": "π",
    "rho": "ρ",
    "varrho": "ρ",
    "sigma": "σ",
    "varsigma": "ς",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "varphi": "φ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Upsilon": "Υ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    # Operators and relations eSpeak reads.
    "times": "×",
    # eSpeak says nothing for "·"; a raised dot between terms is "times". Between two digits
    # with no space ("2\cdot5", which an old British book prints for 2.5) it's the raised dot
    # as printed, and a formula of nothing but them (a row of dots for a break) is the dots
    # (see plain_text).
    "cdot": "×",
    "div": "÷",
    "pm": "±",
    "leq": "≤",
    "le": "≤",
    "leqslant": "≤",
    "geq": "≥",
    "ge": "≥",
    "geqslant": "≥",
    "geqq": "≥",
    "leqq": "≤",
    "neq": "≠",
    "ne": "≠",
    "approx": "≈",
    "equiv": "≡",
    "propto": "∝",
    "infty": "∞",
    "sum": "∑",
    "int": "∫",
    "partial": "∂",
    "neg": "¬",
    "lnot": "¬",
    "to": "→",
    "rightarrow": "→",
    "surd": "√",
    "circ": "°",  # raised ("90^{\circ}"); anywhere else "composed with" (_Markup.command)
    "degree": "°",
    "ast": "∗",
    "lt": "less than",  # eSpeak says nothing for "<" or ">"
    "gt": "greater than",
    "colon": ":",
    # eSpeak says nothing for "|", "∣" or "‖": "bar" for whichever "|" it is (absolute
    # value, "divides", "such that", "given").
    "vert": "bar",
    "lvert": "bar",
    "rvert": "bar",
    "mid": "bar",
    "|": "double bar",
    "Vert": "double bar",
    "lVert": "double bar",
    "rVert": "double bar",
    "lbrace": "{",
    "rbrace": "}",
    "langle": "(",
    "rangle": ")",
    "lfloor": "(",
    "rfloor": ")",
    "lceil": "(",
    "rceil": ")",
    "ldots": "…",
    "dots": "…",
    "cdots": "…",
    "vdots": "…",
    "ddots": "…",
    "prime": "′",  # "prime", but kept after a number ("5′", feet) (_Markup.prime)
    "imath": "i",
    "jmath": "j",
    "ell": "l",
    "hbar": "h",
    # Book marks. eSpeak says nothing for "†", "‡" or "•", as in a book typed as text; text
    # prep says "§" and "£", eSpeak "¶" and "∗".
    "S": "§",
    "textsection": "§",
    "P": "¶",
    "textparagraph": "¶",
    "dagger": "†",
    "dag": "†",
    "textdagger": "†",
    "ddagger": "‡",
    "ddag": "‡",
    "textdaggerdbl": "‡",
    "pounds": "£",
    "textsterling": "£",
    "star": "∗",
    "bullet": "•",
    "textbullet": "•",
    # The ones eSpeak skips or reads by code: words.
    "mp": "minus or plus",
    "in": "in",
    "notin": "not in",
    "ni": "contains",
    "subset": "subset of",
    "subseteq": "subset of",
    "supset": "superset of",
    "supseteq": "superset of",
    "cup": "union",
    "cap": "intersection",
    "emptyset": "empty set",
    "varnothing": "empty set",
    "forall": "for all",
    "exists": "there exists",
    "Rightarrow": "implies",
    "implies": "implies",
    "Leftarrow": "is implied by",
    "Leftrightarrow": "if and only if",
    "iff": "if and only if",
    "leftarrow": "←",
    "gets": "←",
    "mapsto": "maps to",
    "sim": "~",
    "simeq": "≈",
    "cong": "is congruent to",
    "ll": "much less than",
    "gg": "much greater than",
    "perp": "is perpendicular to",
    "parallel": "is parallel to",
    "angle": "angle",
    "triangle": "triangle",
    "nabla": "del",
    "prod": "product",
    # eSpeak names "∬" ("double integral") but says nothing for "∮", "∭" or "∐".
    "oint": "contour integral",
    "iint": "double integral",
    "iiint": "triple integral",
    "coprod": "coproduct",
    "aleph": "aleph",
    "land": "and",
    "wedge": "and",
    "lor": "or",
    "vee": "or",
    "oplus": "plus",
    "otimes": "times",
    "setminus": "minus",
    "therefore": "therefore",
    "because": "because",
    # Function names, as written.
    **{
        name: name
        for name in (
            "sin cos tan cot sec csc sinh cosh tanh coth arcsin arccos arctan log ln lg "
            "exp lim max min sup inf det dim ker deg gcd arg Pr mod bmod"
        ).split()
    },
    # Letters that take no accent.
    "ss": "ß",
    "o": "ø",
    "O": "Ø",
    "ae": "æ",
    "AE": "Æ",
    "oe": "œ",
    "OE": "Œ",
    "aa": "å",
    "AA": "Å",
    "l": "ł",
    "L": "Ł",
    "i": "i",  # the dotless i and j that an accent goes on ("\\'{\\i}" is "í")
    "j": "j",
    # Spaces.
    "quad": " ",
    "qquad": " ",
    "enspace": " ",
    "thinspace": " ",
    "medspace": " ",
    "thickspace": " ",
    "space": " ",
    "nobreakspace": " ",
}
# A backslash and one character that isn't a letter: a space, or the character itself.
_CONTROL_SYMBOLS: dict[str, str] = {
    ",": " ",
    ";": " ",
    ":": " ",
    ">": " ",
    " ": " ",
    "!": "",
    "\\": " ",
    "{": "{",
    "}": "}",
    "$": "$",
    "%": "%",
    "&": "&",
    "#": "#",
    "_": "_",
    "/": "",
}
# Accents, as combining marks put on the letter ("\hat{a}" is "â").
_ACCENTS: dict[str, str] = {
    "hat": "\u0302",
    "^": "\u0302",
    "acute": "\u0301",
    "'": "\u0301",
    "grave": "\u0300",
    "`": "\u0300",
    "tilde": "\u0303",
    "~": "\u0303",
    "bar": "\u0304",
    "=": "\u0304",
    "dot": "\u0307",
    ".": "\u0307",
    "ddot": "\u0308",
    '"': "\u0308",
    "breve": "\u0306",
    "u": "\u0306",
    "check": "\u030c",
    "v": "\u030c",
    "c": "\u0327",
    "H": "\u030b",
    "r": "\u030a",
    "mathring": "\u030a",
    "k": "\u0328",
    "d": "\u0323",
    "b": "\u0331",
}
# Commands whose argument is the text itself (a font, a box, a line over it).
_KEEP_ARGUMENT = frozenset(
    (
        "mathrm mathbf mathit mathsf mathtt mathcal mathbb mathfrak mathscr mathnormal "
        "boldsymbol bm pmb text textrm textbf textit textsf texttt textup textnormal textsc "
        "emph mbox hbox fbox operatorname overline underline widehat widetilde overbrace "
        "underbrace overrightarrow overleftarrow vec ref eqref"
    ).split()
)
# How an argument is read, as LaTeX reads it. A text command's (_TEXT_ARGUMENT) is prose
# ("\text{Euler's}"): its apostrophes, hyphens and signs stay as written. Those in
# _SAME_AS_AROUND are read as the text around them is (a formula, or prose outside one):
# "\underline{don't}" underlines prose. An operator's name keeps a hyphen (_NAME_MARKS). Every
# other command in _KEEP_ARGUMENT is a math font or a line over a formula, whose argument is
# math wherever it is, so "\mathbf{v'}" and "\overline{A'B'}" have primes, as LaTeX prints
# them. (The model writes words in a formula with \text: all 17 real ones held words, and none
# of the 53 real math fonts held an apostrophe or a hyphen.)
_TEXT_ARGUMENT = frozenset(
    ("text textrm textbf textit textsf texttt textup textnormal textsc emph mbox hbox fbox").split()
)
_SAME_AS_AROUND = frozenset(("underline", "ref", "eqref"))
# Marks prose keeps as written. In a formula they're signs: "'" a prime, "-" a minus, "&" a
# column's edge, "|" a bar, and "<", ">" and "!" the words below.
_PROSE_MARKS = frozenset("'\u2032-&|<>!")
# An operator's name is math, but LaTeX sets a "-" in it as a hyphen: "\operatorname{arg-max}".
# A "'" there is still said "prime".
_NAME_MARKS = frozenset("-")
_NO_MARKS: frozenset[str] = frozenset()
# Signs eSpeak says nothing for in a formula ("ac < b^2" was "ac b squared", "n!" just "n").
_SIGN_WORDS = {"<": "less than", ">": "greater than", "!": "factorial"}
# Symbols eSpeak names in more than one word. It says the whole name only with a letter, a digit
# or a space on each side: next to a bracket or another sign it says the first word ("√(x+1)" is
# "square x plus one", "(a)≤b" "a less b", "x=±2" "x equals plus 2"). So in what plain_text
# writes, a space keeps them from any sign or bracket (_spaced).
_MULTI_WORD = "¬±÷←→∑√∛∝≠≡≤≥"
_TOUCHING = re.compile(rf"(?<=[{_MULTI_WORD}])(?=[^\w\s])|(?<=[^\w\s])(?=[{_MULTI_WORD}])")
# Commands that only change how the rest looks or how big a bracket is: dropped, the bracket
# after "\left" and "\right" kept ("\left." is an invisible one).
_DROPPED = frozenset(
    (
        "left right middle big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr "
        "displaystyle textstyle scriptstyle scriptscriptstyle limits nolimits nonumber notag rm "
        "bf it sf tt cal mathstrut strut centering noindent hline toprule midrule bottomrule"
    ).split()
)
_SIZED = frozenset(
    "left right middle big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr".split()
)
_FRACTIONS = frozenset(("frac", "dfrac", "tfrac", "cfrac"))
# Layout commands, whose arguments are lengths or colours, not printed text: they go with
# that many arguments ("\hspace{1cm}" isn't "one centimetre"). "\textcolor{red}{x}" and
# "\colorbox{red}{x}" keep the argument after.
_LAYOUT = {
    "hspace": 1,
    "vspace": 1,
    "phantom": 1,
    "hphantom": 1,
    "vphantom": 1,
    "color": 1,
    "textcolor": 1,
    "colorbox": 1,
    "rule": 2,
    "setlength": 2,
    "addtolength": 2,
    "cline": 1,  # a rule under some of a table's columns ("\cline{2-3}")
}
_LAYOUT_KEEPS_NEXT = frozenset(("textcolor", "colorbox"))
# Spacing commands that are never words, so even outside a formula they're a space: the model
# wrote "A = B, \quad B = C" with no delimiters, which the voice read as "backslash quad".
_SPACES = frozenset("quad qquad enspace thinspace medspace thickspace nobreakspace".split())
# "\left" or "\right" and the bracket it sizes, outside a formula: "\left[ x \right]".
_SIZED_BRACKET = re.compile(r" ?(?:[()\[\]|.<>]|\\[{}|])")
# "\left<" and "\right>": angle brackets, not "less than" and "greater than".
_ANGLE_BRACKETS = {"<": "(", ">": ")"}
# The extra space after a line break in a formula: "a \\[4pt] b". Only a length goes.
_LINE_BREAK_SPACE = re.compile(
    r" *\[ *-?(?:\d+\.?\d*|\.\d+) *(?:pt|mm|cm|in|em|ex|bp|pc|dd|cc|sp|mu) *\]"
)
# eSpeak says nothing for a hyphen between terms ("x^2-3x" is "x two three x"), or reads it as
# a range ("2-3" is "two to three"), but it says the minus sign: in a formula "-" is a minus.
MINUS = "\u2212"
_TAKES_BRACES = frozenset(
    ("sqrt", "binom", "begin", "end", "label", "tag", "not", *_KEEP_ARGUMENT, *_FRACTIONS)
) | frozenset(_LAYOUT)
_VULGAR = {
    ("1", "2"): "½",
    ("1", "3"): "⅓",
    ("2", "3"): "⅔",
    ("1", "4"): "¼",
    ("3", "4"): "¾",
    ("1", "5"): "⅕",
    ("2", "5"): "⅖",
    ("3", "5"): "⅗",
    ("4", "5"): "⅘",
    ("1", "6"): "⅙",
    ("5", "6"): "⅚",
    ("1", "7"): "⅐",
    ("1", "8"): "⅛",
    ("3", "8"): "⅜",
    ("5", "8"): "⅝",
    ("7", "8"): "⅞",
    ("1", "9"): "⅑",
    ("1", "10"): "⅒",
}
FRACTION_SLASH = "\u2044"  # text prep reads "3⁄32" as a fraction ("three thirty-seconds")
# Math between delimiters: \( \), \[ \], $$ $$, and $ $ only as Pandoc takes it (no space just
# inside, and no digit after the closing one). Never with a digit or ".5" after the opening
# one, or a digit before it, so "paid $30 per week. Now ... shrunk to $20", "cost $.50/$.75"
# and "5$, or 6$" stay money. A formula never holds a "\(" or "\[" (a line break's "\\" before
# a bracket, "\\[4pt]", isn't one): one that never closes can't take the prose after it up to
# the next formula's end as math. A backslash goes in a pair ("\\") or alone before anything
# else, never both ways, so a long run of them (a looping read) is read in one pass.
_MATH = re.compile(
    r"\\\((?P<inline>(?:\\\\|(?!\\[\\(\[]).)*?)\\\)"
    r"|\\\[(?P<display>(?:\\\\|(?!\\[\\(\[]).)*?)\\\]"
    r"|(?<![\\$])\$\$(?P<double>[^$]+?)\$\$"
    r"|(?<![\\$\d])\$(?![\s\d$]|\.\d)(?P<single>[^$\n]*?[^\s\\$])\$(?![\d$])",
    re.DOTALL,
)
# What comes after "\begin{array}" or "\begin{tabular}" before the first cell, if the model
# wrote it: a placement, a width ("tabular*") and the column layout's letters. Anything else
# is the first cell's (_Markup.table_layout).
_TABLE_PLACEMENT = re.compile(r"\[\s*[tbc]\s*\]")
_LENGTH = re.compile(
    r"\s*(?:-?(?:\d+\.?\d*|\.\d+)\s*(?:pt|mm|cm|in|em|ex|bp|pc|dd|cc|sp|mu|\\[A-Za-z]+)"
    r"|\\[A-Za-z]+)\s*"
)
_COLUMN_LETTERS = frozenset("lcrXS")
_TOO_DEEP = "markup nested too deep"
_GONE = "\x00"  # stands where markup was taken out, so a line left empty can go too
_NO_EDGES = (False, False)  # a formula with no word written for it at either end
_WHOLE_WORD = re.compile(r"[\w′'∗*.]+")
# A formula of nothing but raised dots (a row of them for a break, "\cdot \quad \cdot"): the
# dots, which the voice passes over as it does printed ones, not "times times times".
_SPACING = re.compile(r"\\(?:quad|qquad|[,;: ])|~")
_ONLY_DOTS = re.compile(r"(?:\s|\\cdot(?![A-Za-z])|\\[lc]?dots(?![A-Za-z])|[.·…])*")
# Ordinals raised after their number: "4^{th}" is "4th". After a letter or a bracket, "th" and
# the like: "n^{th}" is "nth", "(n+1)^{th}" "(n+1)th".
_ORDINAL_ENDINGS = frozenset(("st", "nd", "rd", "th", "d"))
_LETTER_ORDINAL = re.compile(r"(?:(?<![^\W\d_])[^\W\d_]|\))$")
# Signs after which a power's words take no space: "x squared+1".
_OPERATORS = frozenset("=+-\u2212\u00d7\u00b7\u00f7/<>\u2264\u2265\u00b1\u2213\u2260\u2248\u2261~")
# A number on its own at the end of the text before a mark, not a subscript's ("c_1") or a
# power's ("x^2") digits, nor a word's ("x5"): a prime after it is feet or minutes ("5′").
_BARE_NUMBER_END = re.compile(r"(?<![\w.,^])\d+(?:[.,]\d+)*$")
# A raised part with nothing in its formula to raise: a formula of nothing but it
# ("asserted\(^{1}\)", "3 \( ^{me} \)"), one that starts a formula ("\(^{3}\mathrm{He}\)"),
# one after punctuation or a sign in the formula ("\(a = 1.^{1}\)"), or one after a prose
# command's word ("\text{Smith}^{2}"). Nothing in the markup tells a footnote marker there from
# a power of the word before it, and every guess from that word (against lists of units and
# English words, or the PDF reader's test for a formula) lost or changed real numbers in some
# review: "2\(^{1}\) = 2" lost its 1, "120 cm\(^{4}\)" its 4, "(in his diary)\(^{12}\)" was
# said "two", "et al\(^{2}\)" "et al squared". So it's what the model raised, as plain text: a
# number or a word of its own, never a power, and never removed (_Markup.unraised, _written).
# While a reply is read it's in these brackets (in the private-use area, as the marker
# brackets are). A formula of nothing but it keeps marker brackets instead, which the scanned
# reader's note finder counts as a note's marker, as it counts such a formula in a reply that
# wasn't read this way, before the reader writes it as plain text (raised_as_text). Any other
# is written as plain text before plain_text returns: the note finder never took one for a
# marker, and nor does it now.
# A star a formula writes ("x^{*}", "\star", "\ast") is kept a space apart from a letter, a
# number, a stop or a bracket before it: "x ∗", said "x asterisk". Run in ("x∗"), the scanned
# reader's note finder would take it for a note's marker, and leave out a box at the page's
# foot that starts with a star, which it read as text before.
_STUCK_TO = re.compile(r"[\w.,;:!?'\"\u2018\u2019\u201c\u201d)\]}\u2032]")
_STUCK_STAR = re.compile(rf"(?<={_STUCK_TO.pattern})∗")
# A minus sign math reading wrote between two numbers in a raised part with nothing to raise:
# the hyphen of a range ("^{1-3}", "^{12-14}"), as the model raised it (_Markup.unraised).
_RANGE_MINUS = re.compile(rf"(?<=\d)( ?){MINUS}( ?)(?=\d)")
_LONE_START = "\ue002"
_LONE_END = "\ue003"
_LONE = re.compile(f"{_LONE_START}([^{_LONE_START}{_LONE_END}]*){_LONE_END}")
_RAISED = re.compile(f"{MARKER_START}([^{MARKER_START}{MARKER_END}]*){MARKER_END}")
_BRACKETS = str.maketrans(dict.fromkeys(MARKER_START + MARKER_END + _LONE_START + _LONE_END))
# What a raised part kept as plain text isn't kept apart from: an opening bracket or quote mark
# just before it.
_OPENERS = frozenset("([{\u2018\u201c")
_PRIMES = {1: "prime", 2: "double prime", 3: "triple prime"}
# eSpeak says nothing for "^", so a power is written in words, as text prep says one ("x^2" is
# "x squared"): "x^{2}" is "x squared", "x^{-1}" "x to the power of −1", "x^{n+1}" "x to the
# power of (n+1)". "x^(−1)" and "sin ^2", which text prep doesn't read, were said "x minus one"
# and "sin two". A whole number signed with a minus is one word ("−1").
_SIGNED_NUMBER = re.compile(r"[\u2212-]?\d+(?:\.\d+)?")
_POWER_WORDS = {"2": "squared", "3": "cubed"}
# A raised part that's a label, not a power: one group in brackets ("f^{(n)}", the nth
# derivative), as the PDF reader takes a raised "(k)".
_BRACKETED = re.compile(r"\([^()]*\)")
# The top of an integral, a sum or a product, and of an evaluation bracket with its bottom limit
# ("\Big]_{4}^{5}", "\right|_{a}^{b}"), is its upper limit, not a power: "∫_4 to 5". A double
# bar's raised number is a power ("\|x\|_{2}^{2}").
_SCRIPT_ARGUMENT = r"(?:\{(?:[^{}]|\{[^{}]*\})*\}|\\[A-Za-z]+|[^\s{}\\])"
_LIMITS_BEFORE = re.compile(
    r"(?:(?:\\(?:int|iint|iiint|oint|sum|prod|coprod)(?![A-Za-z])|[∫∑∏∮])"
    r"(?:\s*\\(?:no)?limits(?![A-Za-z]))?"
    rf"(?:\s*_\s*{_SCRIPT_ARGUMENT})?"
    r"|(?:\\(?:right|[bB]igg?r?)\s*)?(?:\]|(?<!\\)\||\\r?vert(?![A-Za-z]))"
    rf"\s*_\s*{_SCRIPT_ARGUMENT})"
    r"\s*\Z"
)
# An evaluation bracket, which takes limits with the bottom one written after the top one too
# ("\right|^{b}_{a}").
_BRACKET_BEFORE = re.compile(
    r"(?:\\(?:right|[bB]igg?r?)\s*)?(?:\]|(?<!\\)\||\\r?vert(?![A-Za-z]))\s*\Z"
)
_LIMIT_REACH = 160  # how far back the source is searched for what takes limits
# Accents written with a symbol ("\'e") count outside a formula only on a letter that takes
# them in English books' borrowed words: anywhere else "\'" and "\"" are an escaped
# apostrophe or quote mark ("it\'s", "he said \"Hello\""), and stay one.
_ACCENTED_IN_TEXT = frozenset("aeiouyAEIOUY")
_ESCAPED_MARKS = {"'": "'", '"': '"', "`": "`"}


@dataclass(frozen=True, slots=True)
class PlainText:
    """A reply with its LaTeX turned into plain text, and any markup that couldn't be."""

    text: str
    unresolved: tuple[str, ...] = ()

    @property
    def problem(self) -> str | None:
        """Why the text may be garbled, if markup was left (names up to three), else ``None``.
        The text is kept as it is, and the page named: reading the box again can come back
        worse (numbers out of order, a sign lost) with nothing to show it."""
        if not self.unresolved:
            return None
        markup = ", ".join(self.unresolved[:3])
        return f"it wrote formula markup that couldn't be turned into words ({markup})"


def plain_text(reply: str) -> PlainText:
    """``reply`` with the LaTeX MiniCPM-OCR wrote turned into plain text.

    Math delimiters go (``\\(`` ``\\)`` ``\\[`` ``\\]``, ``$$``, and ``$`` around math but not
    money); a line left empty goes too. Between them: ``\\frac{1}{2}`` is "½" (any other
    fraction "a/b", with the fraction slash for digits), accents are put on their letter
    (``\\hat{a}`` is "â", ``\\c{c}`` "ç"), Greek letters and symbols are the characters the voice
    reads (``\\times`` "×", ``\\gamma`` "γ") or words where it reads none (``\\in`` "in",
    ``\\mid`` "bar", ``\\prime`` "prime", "<" "less than", "n!" "n factorial"), ``\\quad`` and
    ``\\,`` are spaces, ``\\left`` and ``\\right`` go and their brackets stay, a power is in
    words, as the voice says nothing for "^" (``x^{2}`` is "x squared", ``x^{-1}`` "x to the
    power of −1"), the top of an integral or a sum is its upper limit (``\\int_{0}^{1}`` is
    "∫_0 to 1"), ``a_{1}`` is "a_1", "-" is the minus sign "−", which the voice says (a hyphen
    it skips or reads as a range), and "'" is "prime". A symbol the voice names in more than
    one word ("√", "≤", "±") is kept apart from any bracket or sign by a space, or the voice
    says only its first word. A raised part with nothing in its formula to raise
    (``\\(a = 1.^{1}\\)``, ``\\text{Smith}^{2}``) is never written as a power, nor guessed to be
    a footnote marker: it's the plain text it holds, kept a space apart from a word or a number
    around it ("a = 1. 1", "Smith 2"; see :func:`raised_as_text`). A formula of nothing but one
    (``asserted\\(^{1}\\)``) is kept in marker brackets, for the scanned reader's note finder:
    :func:`raised_as_text` writes it as plain text after that. A raised label or mark that's no
    power (``f^{(n)}``, ``z^{*}``) keeps its text. A command it doesn't know keeps
    the text of its arguments and loses only its name (``\\foo{bar}`` is "bar"), so no letter is
    lost. One accented letter on its own between delimiters (the model's ``\\(\\hat{a}\\)
    priori`` for "à priori") loses its accent, which the voice would name ("a circumflex"). A
    word written for markup is kept a space apart from a letter or a digit it touches
    ("x\\(\\in\\)A" is "x in A").

    An argument is read as LaTeX reads it: a text command's (``\\text{Euler's}``) is prose and
    keeps its apostrophes, hyphens and signs, a math font's or a fraction's is math wherever it
    is, and any other command's is read as the text around it.

    Outside the delimiters the model rarely writes LaTeX, so little changes there: a command
    with its argument in braces (``\\c{c}``), an accent on a vowel (``caf\\'e``), a command
    that stands for a symbol (``\\gamma``), a spacing command that's never a word
    (``\\quad``), and ``\\left`` or ``\\right`` before a bracket. Any other command whose name
    could be a word (``\\in``, ``\\it``) and a backslash in plain text ("C:\\Users") stay as
    written. ``unresolved`` lists what couldn't be turned into words (a command with no
    argument that it doesn't know, a brace with no partner, a backslash alone at the end),
    left in the text without its backslash, and a ``\\(`` or ``\\[`` that never closes (a read
    cut off, or a model that forgot to close it): that one goes, the text after it is read as
    written, so prose keeps its apostrophes and hyphens, and a backslash and a name after it
    are taken for markup, not a path. Markup nested too deep to read (hundreds of braces) is
    returned as written, with ``unresolved`` naming it. Whatever is in ``unresolved``, the text
    is kept as it is and its page flagged (``problem``): it's not read again, since a second
    read can lose a sign or put numbers out of order with nothing to show it.
    """
    if "\\" not in reply and "$" not in reply:
        return PlainText(reply)
    try:
        return _plain_text(reply)
    except RecursionError:
        return PlainText(reply, (_TOO_DEEP,))


def raised_as_text(text: str) -> str:
    """``text`` from :func:`plain_text` with each raised part it left in marker brackets (a
    formula of nothing but a raised part, "asserted\\(^{1}\\)") written as the plain text it
    holds, as an EPUB's raised number without a note link is read: kept a space apart from a
    number or a word before it, so it's a number or a word of its own ("1859\\(^{1}\\)" is
    "1859 1", never "18591", and "300\\(^{2}\\)" is "300 2"), and from a punctuation mark
    ("said. 1", never "said.1"), and a space apart from a letter or a digit after it. A single
    letter stays joined to a number after it ("x2", "a1"), which eSpeak says with the letter's
    name, and a mark stays joined to the word before it ("word*", as a book prints one).
    Nothing is removed: every character in the brackets is kept, in order."""
    return _written(text, _RAISED) if MARKER_START in text else text


def _written(text: str, brackets: re.Pattern[str]) -> str:
    """``text`` with each raised part in ``brackets`` written as plain text, kept apart from
    what's around it as :func:`raised_as_text` says."""

    def written(match: re.Match[str]) -> str:
        raised = match.group(1)
        before = match.string[max(0, match.start() - 2) : match.start()]
        after = match.string[match.end() : match.end() + 2]
        first, last = raised[:1], raised[-1:]
        number = first.isdigit() or (first in "\u2212-" and raised[1:2].isdigit())
        lead = ""
        if (first.isalnum() or number) and before[-1:] and not before[-1:].isspace():
            # A letter on its own ("x", "(a"), not a word's last ("Mill's", "kg"), stays joined
            # to a number, never to a signed one: "x−1" would be said "x minus one".
            alone = not before[:-1].strip() or before[:-1] in _OPENERS
            joined = first.isdigit() and before[-1:].isalpha() and alone
            if before[-1:] not in _OPENERS and not joined:
                lead = " "
        trail = ""
        if after[:1].isalnum() or (last.isdigit() and after[:1] in ".,:/" and after[1:].isdigit()):
            trail = " "
        return f"{lead}{raised}{trail}"

    return brackets.sub(written, text)


def _plain_text(reply: str) -> PlainText:
    unresolved: list[str] = []
    parts: list[str] = []
    # The parts that are formulas, and whether each starts and ends with a word written for it.
    edges: dict[int, tuple[bool, bool]] = {}
    end = 0
    for match in _MATH.finditer(reply):
        parts.append(_Markup(reply[end : match.start()], unresolved, math=False).text())
        inside = next(group for group in match.groups() if group is not None)
        before = reply[match.start() - 1] if match.start() else ""
        after = reply[match.end()] if match.end() < len(reply) else ""
        converted, words_at_edges = _formula(inside, before, after, parts, unresolved)
        edges[len(parts)] = words_at_edges
        parts.append(converted)
        end = match.end()
    parts.append(_Markup(reply[end:], unresolved, math=False).text())
    text = _spaced("".join(_apart(parts, edges)))
    lines = [
        line.replace(_GONE, "")
        for line in text.split("\n")
        if not (_GONE in line and not line.replace(_GONE, "").strip())
    ]
    text = "\n".join(lines)
    if _LONE_START in text:  # a raised part that isn't a formula of its own: plain text
        text = _written(text, _LONE)
    return PlainText(text, tuple(dict.fromkeys(unresolved)))


def _formula(
    inside: str, before: str, after: str, parts: list[str], unresolved: list[str]
) -> tuple[str, tuple[bool, bool]]:
    """The math ``inside`` a pair of delimiters as plain text, given the characters just
    before and after them and the converted text so far; and whether the text starts and
    ends with a word written for it (" squared", " in "), which :func:`_apart` keeps apart
    from a letter or digit it touches. The spaces just inside the delimiters are the model's
    habit ("\\( a = \\gamma \\)"), not the formula's, so they don't count."""
    if "\\cdot" in inside and _ONLY_DOTS.fullmatch(_SPACING.sub(" ", inside)):
        return _dots(inside, before, after) or _GONE, _NO_EDGES
    so_far = "".join(parts).replace(_GONE, "")
    words = _Markup(
        inside.strip(),
        unresolved,
        math=True,
        preceding=so_far[-40:] if before and not before.isspace() else "",
        following=(" " if inside[-1:].isspace() else "") + after,
        line_before=so_far[so_far.rfind("\n") + 1 :][-80:],
    ).text()
    converted = _lone_letter(_tidy(words), before, after)
    if not converted:
        return _GONE, _NO_EDGES
    if (lone := _LONE.fullmatch(converted)) is not None:  # "asserted\(^{1}\)": for the note finder
        converted = f"{MARKER_START}{lone.group(1)}{MARKER_END}"
    else:
        # A raised mark with nothing to raise in a longer formula ("\(\text{see}^{*}\)") is
        # the star a formula writes, kept apart as any is ("see ∗"), not a note's marker.
        converted = _LONE.sub(_raised_mark, converted)
        converted = _STUCK_STAR.sub(" ∗", converted)
        if converted.startswith("∗") and _STUCK_TO.fullmatch(before):
            converted = " " + converted
    return converted, (words[:1].isspace(), words[-1:].isspace())


def _raised_mark(match: re.Match[str]) -> str:
    """A raised part in ``_LONE`` brackets, with a star in it written "∗" if it holds no letter
    or digit (a mark, which :data:`_STUCK_STAR` keeps apart), else as it is."""
    raised = match.group(1)
    if any(char.isalnum() for char in raised):
        return match.group(0)
    return raised.replace("*", "∗")


def _apart(parts: list[str], edges: dict[int, tuple[bool, bool]]) -> list[str]:
    """``parts`` with a space between a word a formula starts or ends with (``edges``) and a
    letter or digit it touches, in the text around it or in the formula next to it:
    "kg\\(\\in\\)A" is "kg in A" and "\\(a^{2}\\)\\(b\\)" "a squared b", not "kginA" and "a
    squaredb", which the voice runs together. What the formula itself is stuck to stays so:
    "9.30\\(\\frac{1}{2}\\)" is "9.30½"."""
    spaced = list(parts)
    following = [""] * len(spaced)  # the first character after each part
    first = ""
    for index in range(len(spaced) - 1, -1, -1):
        following[index] = first
        first = spaced[index].replace(_GONE, "")[:1] or first
    last = ""  # the last character before the part
    for index, part in enumerate(spaced):
        starts, ends = edges.get(index, _NO_EDGES)
        if starts and last.isalnum():
            part = " " + part
        if ends and following[index].isalnum():
            part += " "
        spaced[index] = part
        last = part.replace(_GONE, "")[-1:] or last
    return spaced


def _tidy(math: str) -> str:
    """Converted math with its spaces tidied, and the lines it took kept apart (a display's
    first and last lines, just inside its delimiters, go)."""
    lines = [" ".join(line.split()) for line in math.split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _spaced(text: str) -> str:
    """``text`` with a space between a symbol the voice names in more than one word and a
    bracket or sign it touches: "1/(√a)" is "1/( √a)", said "one slash square root a", not
    "one slash square a"."""
    return _TOUCHING.sub(" ", text)


def _dots(math: str, before: str, after: str) -> str:
    """A formula of nothing but raised dots and spaces, as the dots: "· · ·". One dot between
    two letters is "times"; between two digits ("2\\(\\cdot\\)5") it stays the raised dot
    the book printed, which the voice passes over ("two five"), as nothing tells a decimal
    point from a product there."""
    dots = re.sub(r"\\[lc]?dots", "…", re.sub(r"\\cdot", "·", _SPACING.sub(" ", math)))
    dots = " ".join(dots.split())
    if dots == "·" and before.isalnum() and after.isalnum():
        return "·" if before.isdigit() and after.isdigit() else _SYMBOLS["cdot"]
    return dots


def _lone_letter(math: str, before: str, after: str) -> str:
    """``math`` without its accent if it's one accented letter standing alone as a word
    (``\\(\\hat{a}\\) priori``): the voice would name the accent ("a circumflex priori"). The
    model wrote it for a printed "à"; "a priori" is what's meant."""
    if len(math) != 1 or before.isalnum() or after.isalnum():
        return math
    letters = unicodedata.normalize("NFD", math)
    if (
        len(letters) > 1
        and letters[0].isalpha()
        and all(unicodedata.combining(mark) for mark in letters[1:])
    ):
        return letters[0]
    return math


def _raisable(math: str) -> bool:
    """Whether the formula's text so far, ``math``, ends in something a raised part powers: a
    letter, a digit or a closing bracket, not punctuation ("\\(a = 1.^{1}\\)")."""
    end = math.rstrip()[-1:]
    return end.isalnum() or end in ")]}"


def _grouped(part: str) -> str:
    """``part`` as one word, in brackets unless it is one already ("n", "−1", "(n+1)")."""
    if _WHOLE_WORD.fullmatch(part) or _SIGNED_NUMBER.fullmatch(part):
        return part
    return f"({part})"


class _Markup:
    """Reads one stretch of a reply: math (between delimiters) or plain text."""

    def __init__(
        self,
        source: str,
        unresolved: list[str],
        *,
        math: bool,
        preceding: str = "",
        following: str = "",
        line_before: str = "",
    ) -> None:
        self.source = source
        self.at = 0
        self.unresolved = unresolved
        self.math = math
        # The converted text just before the math, if it follows a character with no space
        # between ("asserted\(^{1}\)"), and what comes after it.
        self.preceding = preceding
        self.following = following
        # The converted text before the math on its line, space or not ("asserted \( ^{1} \)").
        self.line_before = line_before
        self.raised = False  # reading a superscript's argument
        # The marks kept as written: all of _PROSE_MARKS in prose (text outside a formula, or a
        # text command's argument, "\text{it's}"), none in a formula, where "'" is a prime and
        # "-" a minus.
        self.kept_marks = _NO_MARKS if math else _PROSE_MARKS
        # The command just read was a prose command ("\text{Smith}"): a word, not letters of
        # the formula multiplied together.
        self.prose = False
        # A "\(" or "\[" that never closes was read: a backslash and a name after it are the
        # model's markup, not a path ("\( 1 + 1 = 2; \qua", a read cut off).
        self.stray_opener = False

    def text(self) -> str:
        if not self.math and "\\" not in self.source:
            return self.source
        return self.sequence(top=True)

    def peek(self) -> str:
        return self.source[self.at] if self.at < len(self.source) else ""

    def sequence(self, *, top: bool = False) -> str:
        """Text up to the end, or up to the "}" that closes the group being read."""
        out: list[str] = []
        prose_end: int | None = None  # where in ``out`` a prose command's word ends
        while self.at < len(self.source):
            char = self.source[self.at]
            if char == "\\":
                self.prose = False
                out.append(self.command())
                if self.prose:
                    prose_end = len(out)
            elif not self.math:
                self.at += 1
                out.append(char)
            elif char == "{":
                self.at += 1
                out.append(self.group_rest())
            elif char == "}":
                if not top:
                    return "".join(out)
                self.at += 1
                self.unresolved.append("}")
                out.append("}")
            elif char in "^_":
                self.at += 1
                after_prose = prose_end is not None and not "".join(out[prose_end:]).strip()
                out.append(self.script(char, "".join(out), after_prose=after_prose))
            elif char in self.kept_marks:  # "\text{Euler's}", "well-known"
                self.at += 1
                out.append(char)
            elif char in "&~":
                self.at += 1
                out.append(" ")
            elif char == "|":  # eSpeak says nothing for it
                self.at += 1
                out.append(" bar ")
            elif char == "-":  # eSpeak says "minus" for "−", and skips a hyphen between terms
                self.at += 1
                out.append(MINUS)
            elif char in "'′" and not self.raised:  # "f'(x)": a prime
                start = self.at
                while self.peek() in ("'", "′"):
                    self.at += 1
                out.append(self.prime(self.at - start, "".join(out)))
            elif char in _SIGN_WORDS:  # "ac < b^2", "n!"
                self.at += 1
                out.append(f" {_SIGN_WORDS[char]} ")
            else:
                self.at += 1
                out.append(char)
        return "".join(out)

    def group_rest(self) -> str:
        """The rest of a group whose "{" was just read, up to and past its "}"."""
        inner = self.sequence()
        if self.peek() == "}":
            self.at += 1
        else:
            self.unresolved.append("{")
        return inner

    def argument(self) -> str | None:
        """The next argument: a group, a command, or one character (``None`` at the end).
        It's read as math, as LaTeX reads a command's argument."""
        while self.peek() == " ":
            self.at += 1
        char = self.peek()
        if not char or char == "}":
            return None
        if char == "{":
            self.at += 1
            math, self.math = self.math, True
            try:
                return self.group_rest()
            finally:
                self.math = math
        if char == "\\":
            math, self.math = self.math, True
            try:
                return self.command()
            finally:
                self.math = math
        self.at += 1
        return char

    def math_argument(self) -> str | None:
        """The next argument read as math, whatever is around it: a fraction's, a root's or a
        script's, which LaTeX reads as math even in prose."""
        kept_marks, self.kept_marks = self.kept_marks, _NO_MARKS
        try:
            return self.argument()
        finally:
            self.kept_marks = kept_marks

    def optional(self) -> str | None:
        """An optional argument in square brackets, if one comes next."""
        if self.peek() != "[":
            return None
        close = self.source.find("]", self.at)
        if close < 0:
            return None
        inner = _Markup(self.source[self.at + 1 : close], self.unresolved, math=True).text()
        self.at = close + 1
        return inner

    def before_text(self, before: str) -> str:
        """The text just before a mark: the formula's own so far, or if it starts the formula,
        the text the formula is stuck to ("" if a space comes between)."""
        return before if before.strip() else self.preceding

    def after_script(self) -> tuple[str, bool]:
        """The character after a script, and whether a space comes first."""
        at = self.at
        while at < len(self.source) and self.source[at].isspace():
            at += 1
        if at < len(self.source):
            return self.source[at], at > self.at
        return self.following.strip()[:1], self.following[:1].isspace() or at > self.at

    def tail(self) -> str:
        """The space that keeps words written for a raised part apart from what follows, but
        not from a sign or a punctuation mark ("x squared+1", "x squared.")."""
        after, spaced = self.after_script()
        return "" if not spaced and (after in _OPERATORS or after in ",.;:!?)]}") else " "

    def script(self, mark: str, before: str, *, after_prose: bool = False) -> str:
        """A subscript ("a_1") or a superscript. A raised part is said for what it is: a prime
        or a degree ("f prime", "90°"); the top of an integral or a sum, its upper limit ("∫_0
        to 1"); an ordinal's ending ("4th", "nth"); a mark or a label in brackets, kept as
        written ("z ∗", "f(n)"); and otherwise a power of what the formula has before it, in
        words ("x squared", "x to the power of n"), as eSpeak says nothing for "^". One with
        nothing in its formula to raise is :meth:`unraised`: a formula of nothing but it
        ("asserted\\(^{1}\\)", "\\({}^{1}\\)"), one that starts a formula
        ("\\(^{3}\\mathrm{He}\\)"), one after punctuation or a sign in the formula ("\\(a =
        1.^{1}\\)"), and one after a prose command's word (``after_prose``,
        "\\text{Smith}^{2}")."""
        mark_at = self.at - 1
        reach = max(0, mark_at - _LIMIT_REACH)
        limits = mark == "^" and _LIMITS_BEFORE.search(self.source, reach, mark_at) is not None
        bracket = mark == "^" and _BRACKET_BEFORE.search(self.source, reach, mark_at) is not None
        raised, self.raised = self.raised, mark == "^"
        try:
            content = self.math_argument()
        finally:
            self.raised = raised
        if content is None:
            self.unresolved.append(mark)
            return mark
        content = " ".join(content.split())
        if not content:
            return ""
        if mark == "_":
            return mark + _grouped(content)
        primes = len(content) if not content.strip("′'") else 0  # "f^{'}" too
        if primes:
            return self.prime(primes, before)
        if content in ("°", "∘"):
            return "°"
        if after_prose:
            return self.unraised(content, before[before.rfind("\n") + 1 :])
        if not before.strip():
            return self.unraised(content, self.line_before)
        if limits or (bracket and self.source[self.at :].lstrip().startswith("_")):
            # An integral's or a sum's top, or an evaluation bracket's with its bottom limit
            # after it ("\right|^{b}_{a}", as "\right|_{a}^{b}" is).
            return self.upper_limit(content, before)
        if not _raisable(before):
            return self.unraised(content, before)
        if content in _ORDINAL_ENDINGS and (
            before[-1:].isdigit() or (content != "d" and _LETTER_ORDINAL.search(before))
        ):
            return content  # "4^{th}" is "4th", "n^{th}" "nth"
        if not any(char.isalnum() for char in content) or _BRACKETED.fullmatch(content):
            # "x^{*}", "f^{(n)}": a mark or a label, not a power. A star is "∗", which eSpeak
            # says; text prep takes a "*" after a letter for a note's mark and drops it.
            return content.replace("*", "∗")
        words = _POWER_WORDS.get(content) or "to the power of " + _grouped(content)
        return f" {words}{self.tail()}"

    def upper_limit(self, content: str, before: str) -> str:
        """The top of an integral, a sum or an evaluation bracket: its upper limit, " to 1"
        ("∫_0 to 1"), not a power. A bottom limit written after it is read first:
        "\\int^{1}_{0}" is "∫_0 to 1", not "∫ to 1 _0"."""
        lower = ""
        rest = self.source[self.at :]
        if rest.lstrip().startswith("_"):
            self.at += len(rest) - len(rest.lstrip()) + 1
            lower = self.script("_", before)
        return f"{lower} to {_grouped(content)}{self.tail()}"

    def unraised(self, content: str, before: str) -> str:
        """A raised part with nothing in its formula to raise, after ``before``, the text
        before it on its line: what the model raised, in the brackets that make it plain text
        (see _LONE), never a power and never taken out. An ordinal's ending raised right after
        its number or a letter stays with it ("4\\(^{th}\\)" is "4th")."""
        content = content.translate(_BRACKETS)  # "^{^{1}}": one raised part
        # The plain text the model raised: a "-" between two numbers is a range's hyphen
        # ("^{1-3}", notes one to three), as text prep reads it, never the minus sign math
        # reading made it ("one minus three"). A sign before a number stays one ("x −1").
        content = _RANGE_MINUS.sub(r"\1-\2", content)
        if (
            before[-1:].strip()
            and content in _ORDINAL_ENDINGS
            and (before[-1:].isdigit() or (content != "d" and _LETTER_ORDINAL.search(before)))
        ):
            return content
        return f"{_LONE_START}{content}{_LONE_END}"

    def prime(self, count: int, before: str) -> str:
        """``count`` primes: kept after a number ("5′", feet or minutes, as text prep reads
        it), otherwise words ("f prime", "c_1 prime"), as eSpeak says nothing for "′"."""
        if _BARE_NUMBER_END.search(self.before_text(before).rstrip()):
            return "′" * count
        return f" {_PRIMES.get(count, ' '.join(['prime'] * count))} "

    def command(self) -> str:
        """The command at the backslash, as text."""
        start = self.at
        self.at += 1
        name_end = self.at
        while (
            name_end < len(self.source)
            and self.source[name_end].isascii()
            and (self.source[name_end].isalpha())
        ):
            name_end += 1
        name = self.source[self.at : name_end] if name_end > self.at else self.peek()
        if not name:  # a backslash at the very end
            # A read cut off at "\( 1 + 1 = 2; \", or a backslash alone after a space at the
            # end: markup, never said "backslash". "C:\" stays as written.
            if self.math or self.stray_opener or not self.source[start - 1 : start].strip():
                self.unresolved.append("\\")
                return ""
            return "\\"
        self.at += len(name)
        if name in "()[]":  # a delimiter without its partner
            if name in "([":
                # A formula that never closes: a read cut off, or a model that forgot to close
                # it. Nothing tells whether what follows is math or prose, so it's read as
                # written (prose keeps its apostrophes and hyphens), and the read is kept as it
                # is and its page flagged (PlainText.problem), never read again.
                self.unresolved.append("\\" + name)
                self.stray_opener = True
            return _GONE
        if self.math and name in ("cdot", "circ", "prime"):
            return self.in_formula(name, start)
        result = self.known(name)
        if result == "∗" and start and _STUCK_TO.fullmatch(self.source[start - 1]):
            return " ∗"  # "word\star": not a note's marker run in (_STUCK_STAR)
        if result is not None:
            return result
        if name.isalpha() and self.peek() == "{":  # \foo{bar}: its arguments' text
            math, self.math = self.math, True
            arguments = []
            while self.peek() == "{":
                self.at += 1
                arguments.append(self.group_rest())
            self.math = math
            return " ".join(arguments)
        if not self.math:
            if name in _ESCAPED_MARKS:  # "it\'s", "\"Hello\"": an escaped mark
                return _ESCAPED_MARKS[name]
            if not self.stray_opener:  # plain text: "C:\Users" stays as written
                return self.source[start : self.at]
        self.unresolved.append("\\" + name)
        return name

    def in_formula(self, name: str, start: int) -> str:
        """``\\cdot``, ``\\circ`` and ``\\prime`` in a formula, which read by what's around them."""
        before = self.source[start - 1 : start] if start else self.preceding[-1:]
        if name == "prime":
            return "′" if self.raised else self.prime(1, self.source[:start])
        if name == "circ":  # raised or after a number, degrees; else composition
            return "°" if self.raised or before.isdigit() else " composed with "
        # A dot between two digits with no space ("2\\cdot5") stays the raised dot as printed:
        # an old book's decimal point or a product, and nothing tells which.
        return "·" if before.isdigit() and self.peek().isdigit() else _SYMBOLS["cdot"]

    def table_layout(self, environment: str) -> None:
        """Skip what comes after ``\begin{array}`` or ``\begin{tabular}`` before the table's
        first cell: a placement ("[t]"), a width ("tabular*", "{5cm}") and the column layout
        ("{cc}", "{|p{2cm}|r|}"). Each only if it's there and is what it says: a table written
        without a layout keeps its first cell, even one in brackets or braces ("\begin{array}
        12 & 13" is "12 13", "\begin{array} [0, 1] & 2" "[0, 1] 2", and "\begin{array} {12} &
        13" "12 13")."""
        while self.peek().isspace():
            self.at += 1
        if (placement := _TABLE_PLACEMENT.match(self.source, self.at)) is not None:
            self.at = placement.end()
        wanted = (_is_length, _is_column_layout)
        for check in wanted if environment == "tabular*" else wanted[1:]:
            at = self.at
            while at < len(self.source) and self.source[at].isspace():
                at += 1
            close = _closing_brace(self.source, at)
            if close is None or not check(self.source[at + 1 : close]):
                return
            self.at = close + 1

    def known(self, name: str) -> str | None:
        """A command it knows, as text, or ``None``. In plain text, a command that takes an
        argument counts only with its argument in braces right after it ("\\c{c}"), an accent
        written with a symbol only on a vowel ("\\'e"), and a command with no argument only if
        it stands for a symbol (``\\gamma``, not ``\\in`` or ``\\left``, which could be words)."""
        text_mode = not self.math
        braces = name.isalpha() and (name in _ACCENTS or name in _TAKES_BRACES)
        if text_mode and braces and self.peek() != "{":
            return None
        if name in _ACCENTS:
            if text_mode and not name.isalpha():
                following = self.peek()
                if not (following == "{" or following in _ACCENTED_IN_TEXT):
                    return None
            base = self.argument()
            if base is None:
                if self.math:
                    self.unresolved.append("\\" + name)
                return "" if self.math else None
            return _accented(base, _ACCENTS[name])
        if name in _SYMBOLS:
            value = _SYMBOLS[name]
            if text_mode:
                if name in _SPACES:  # "A = B, \quad B = C" with no delimiters
                    return " "
                return None if value.isascii() else value
            if len(value) > 1 and value.replace(" ", "").isalpha():
                return f" {value} "  # a word: kept apart from what's around it
            return value
        if not name.isalpha():
            if name in _CONTROL_SYMBOLS:
                if name == "\\" and self.math:  # a line break: "a \\[4pt] b" is "a b"
                    space = _LINE_BREAK_SPACE.match(self.source, self.at)
                    self.at = space.end() if space else self.at
                return _CONTROL_SYMBOLS[name] if self.math or name not in ",;:> !\\/" else None
            return None
        sized = name in _SIZED and _SIZED_BRACKET.match(self.source, self.at) is not None
        if text_mode and name not in _TAKES_BRACES and not sized:
            return None  # "\left", "\it": could be a word after a backslash
        if name in _KEEP_ARGUMENT:
            if name == "operatorname" and self.peek() == "*":  # "\operatorname*{max}": the name
                self.at += 1
            kept_marks = self.kept_marks
            if name in _TEXT_ARGUMENT:
                self.kept_marks = _PROSE_MARKS
            elif name == "operatorname":
                self.kept_marks = _NAME_MARKS
            elif name not in _SAME_AS_AROUND:  # a math font or a line over a formula
                self.kept_marks = _NO_MARKS
            try:
                kept = self.argument() or ""
            finally:
                self.kept_marks = kept_marks
            self.prose = name in _TEXT_ARGUMENT
            if self.math and kept[-1:].isalnum() and self.peek().isalnum():
                kept += " "  # "\operatorname{am}u" is "am u", not "amu"
            return kept
        if name in _DROPPED:
            if name in _SIZED:
                while self.peek() == " ":
                    self.at += 1
                if self.peek() == ".":  # \left. : no bracket
                    self.at += 1
                elif self.peek() in _ANGLE_BRACKETS:  # \left< : an angle bracket
                    self.at += 1
                    return _ANGLE_BRACKETS[self.source[self.at - 1]]
            return ""
        if name in _LAYOUT:
            if self.peek() == "*":  # \hspace*{1cm}
                self.at += 1
            self.optional()
            for _ in range(_LAYOUT[name]):
                self.argument()
            return (self.argument() or "") if name in _LAYOUT_KEEPS_NEXT else " "
        if name in _FRACTIONS:
            top, bottom = self.math_argument(), self.math_argument()
            if top is None or bottom is None:
                self.unresolved.append("\\" + name)
                return " ".join(part for part in (top, bottom) if part)
            return _fraction(top, bottom)
        if name == "sqrt":
            index = self.optional()
            radicand = self.math_argument()
            if not radicand:
                self.unresolved.append("\\sqrt")
                return "√"
            radicand = radicand if _WHOLE_WORD.fullmatch(radicand) else f"({radicand})"
            # eSpeak says "√" and "∛" ("square root", "cube root") but nothing for "∜". A
            # bracket after them is kept a space apart (_spaced): "√ (x+1)".
            roots = {None: "√", "2": "√", "3": "∛"}
            if index in roots:
                return roots[index] + radicand
            return f" root {index} of {radicand}"
        if name == "binom":
            top, bottom = self.math_argument() or "", self.math_argument() or ""
            return f"({top} choose {bottom})"
        if name in ("begin", "end"):
            environment = self.argument() or ""
            if name == "begin" and environment.rstrip("*") in ("array", "tabular"):
                self.table_layout(environment)
            return " "
        if name == "label":
            self.argument()
            return ""
        if name == "tag":
            return f"({self.argument() or ''})"
        if name == "not":
            following = self.argument() or ""
            negated = {"=": "≠", "in": "not in", "∈": "not in"}
            return negated.get(following.strip(), "not " + following)
        return None


def _closing_brace(source: str, at: int) -> int | None:
    """Where the "}" that closes the "{" at ``at`` is, or ``None`` if there's no "{" there or
    it never closes. An escaped brace ("\\{") doesn't count."""
    if source[at : at + 1] != "{":
        return None
    depth = 0
    index = at
    while index < len(source):
        char = source[index]
        if char == "\\":
            index += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _is_length(text: str) -> bool:
    """Whether ``text`` is a length, as a "tabular*" table's width is ("5cm", "\\textwidth",
    "0.8\\linewidth")."""
    return _LENGTH.fullmatch(text) is not None


def _is_column_layout(text: str) -> bool:
    """Whether ``text`` is a table's column layout and nothing else ("cc", "|l|r|",
    "p{2cm}@{}l", "*{3}{c}"): never a cell's text, so a first cell written in braces ("{12}")
    isn't taken for one and lost."""
    at = 0
    columns = 0
    while at < len(text):
        char = text[at]
        if char.isspace() or char in "|:":
            at += 1
            continue
        if char in _COLUMN_LETTERS:
            at += 1
            columns += 1
            continue
        close = _closing_brace(text, at + 1)
        if char in "pmb" and close is not None and _is_length(text[at + 2 : close]):
            at = close + 1  # a paragraph column and its width
            columns += 1
        elif char in "@!<>" and close is not None:
            at = close + 1  # what goes between columns, or before or after one
        elif char == "*" and close is not None and text[at + 2 : close].strip().isdigit():
            repeated = _closing_brace(text, close + 1)
            if repeated is None or not _is_column_layout(text[close + 2 : repeated]):
                return False
            at = repeated + 1
            columns += 1
        else:
            return False
    return columns > 0


def _accented(base: str, mark: str) -> str:
    """``base`` with the accent ``mark`` on it, if it's one letter that takes it ("â");
    otherwise just ``base`` (a hat over "xy" in a formula), so no letter is lost."""
    base = base.strip()
    letter = {"ı": "i", "ȷ": "j"}.get(base, base)
    if len(letter) == 1 and letter.isalpha():
        composed = unicodedata.normalize("NFC", letter + mark)
        if len(composed) == 1:
            return composed
    return base


def _fraction(top: str, bottom: str) -> str:
    """``top`` over ``bottom``: "½" where there's such a character, "3⁄32" for other
    numbers, "a/b" or "(a + 1)/b" otherwise."""
    top, bottom = " ".join(top.split()), " ".join(bottom.split())
    if (top, bottom) in _VULGAR:
        return _VULGAR[(top, bottom)]
    if top.isdigit() and bottom.isdigit():
        return f"{top}{FRACTION_SLASH}{bottom}"
    top = top if _WHOLE_WORD.fullmatch(top) else f"({top})"
    bottom = bottom if _WHOLE_WORD.fullmatch(bottom) else f"({bottom})"
    return f"{top}/{bottom}"
