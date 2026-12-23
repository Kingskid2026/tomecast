"""The name finder: list the unusual capitalised words of a book before converting it.

Voice models guess how unfamiliar words sound. Names and places (Hermione, Lothlórien) are the
usual trouble, so before converting, :func:`find_names` lists the capitalised words that
appear often and aren't ordinary English, with how many times. The user can then check how
they sound (``tomecast preview``) and add fixes to a pronunciation list.

Words are found the way the voice and the pronunciation lists see them, with apostrophe-like
marks as apostrophes (:func:`tomecast.marks.speakable`), so a book that writes the
possessive "Siobhan's" with U+02BC lists Siobhan once, not twice. Each name is shown as the
book spells it (its commonest spelling).

"Ordinary English" is a list of about 22,000 words made from public-domain books
(``src/tomecast/data/common_words.txt``, built by ``scripts/make_wordlist.py``). A word is
also skipped when the book itself uses it in lowercase ("table"), since then it's not a name.
An abbreviation isn't counted where text prep says it in full: "Mr." is read as "Mister", so
it's no name to fix. Text prep itself says where: "Col. Zorp" is "Colonel Zorp", but in "We
met Col." the "Col." is left as written, so that one counts. The words it can say in full
are text prep's own list (:data:`tomecast.textprep_en.EXPANDED_ABBREVIATIONS`).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cache
from importlib import resources

from tomecast.book import Book
from tomecast.chunking import ABBREVIATIONS
from tomecast.cleanup import CleanupResult, clean
from tomecast.marks import speakable
from tomecast.textprep import TextPrep
from tomecast.textprep_en import EXPANDED_ABBREVIATIONS

_WORD = re.compile(r"[^\W\d_]+(?:['\u2019][^\W\d_]+)*")
_SENTENCE_END = ".!?…:"
_OPENERS = "\"'([\u201c\u2018«"
# "Zorp's" is Zorp; "I'm" and "Don't" are an ordinary word plus a contraction.
_SUFFIX = re.compile(r"['\u2019](?:s|m|ll|ve|d|re|t)$", re.IGNORECASE)

DEFAULT_MIN_COUNT = 3

# The name finder's word lists are English, so it asks the English rules.
_TEXT_PREP = TextPrep.for_language("en")


@dataclass(frozen=True, slots=True)
class Name:
    """A capitalised word that may need a pronunciation fix, and how often the book uses it."""

    word: str
    count: int


@cache
def common_words() -> frozenset[str]:
    """The list of ordinary English words that are not worth listing as names."""
    text = (resources.files("tomecast") / "data" / "common_words.txt").read_text(encoding="utf-8")
    return frozenset(line for line in text.splitlines() if line and not line.startswith("#"))


def find_names(
    paragraphs: Iterable[str],
    *,
    min_count: int = DEFAULT_MIN_COUNT,
    skip: Iterable[str] = (),
    common: frozenset[str] | None = None,
) -> list[Name]:
    """Find frequent capitalised words that aren't ordinary English.

    A word qualifies when it is capitalised, isn't in the common-word list (``common``,
    by default :func:`common_words`), is never written in lowercase in the text, and
    appears at least ``min_count`` times. An abbreviation isn't counted where text prep
    says it in full ("Mr.", "Col. Zorp"), only where it leaves it as written ("We met
    Col."). ``skip`` holds words to leave out, such as ones that already have a
    pronunciation fix. The most frequent come first.
    """
    ordinary = common if common is not None else common_words()
    skipped = {_straight(speakable(word).lower()) for word in skip}
    capitalised: Counter[str] = Counter()
    mid_sentence: Counter[str] = Counter()
    lowercase: set[str] = set()
    spellings: dict[str, Counter[str]] = {}  # each word as the book writes it

    for paragraph in paragraphs:
        spoken = speakable(paragraph)  # as long as the paragraph, so the offsets carry over
        said_in_full = _abbreviations_said_in_full(spoken)
        for match in _WORD.finditer(spoken):
            word = _SUFFIX.sub("", match.group())
            if not word:
                continue
            if word[0].islower():
                lowercase.add(word.lower())
                continue
            if len(word) < 2 or word.isupper():
                continue  # "I", "A", and ALL-CAPS headings or acronyms
            if match.start() in said_in_full:
                continue  # "Mr.", "Gen. Zorp", "Sept. 3": text prep says them in full
            capitalised[word] += 1
            spellings.setdefault(word, Counter())[
                paragraph[match.start() : match.start() + len(word)]
            ] += 1
            if not _starts_sentence(spoken, match.start()):
                mid_sentence[word] += 1

    names = [
        Name(spellings[word].most_common(1)[0][0], count)
        for word, count in capitalised.items()
        if count >= min_count
        and mid_sentence[word] > 0  # a word only ever seen after a full stop is just a word
        and word.lower() not in ordinary
        and word.lower() not in lowercase
        and _straight(word.lower()) not in skipped
    ]
    return sorted(names, key=lambda name: (-name.count, name.word))


def _straight(word: str) -> str:
    """``word`` with straight apostrophes: a fix for "O'Brien" covers "O\u2019Brien"."""
    return word.replace("\u2019", "'")


def _abbreviations_said_in_full(paragraph: str) -> set[int]:
    """Where text prep says an abbreviation in ``paragraph`` in full: the offset of each one.

    Only "Mr.", "Mrs.", "Ms." and "Dr." are always said in full. The others depend on the
    words around them: "Col." is "Colonel" only before a capital, and "Sept." is "September"
    only next to a number. So text prep is asked, and what it gives back is lined up with
    the paragraph word by word: an abbreviation that isn't there any more was said in full.
    """
    words = list(_WORD.finditer(paragraph))
    abbreviations = [  # only the ones that could be counted: capitalised, not ALL-CAPS
        index
        for index, match in enumerate(words)
        if paragraph[match.end() : match.end() + 1] == "."
        and match.group()[0].isupper()
        and not match.group().isupper()
        and match.group().lower() in EXPANDED_ABBREVIATIONS
    ]
    if not abbreviations:
        return set()
    prepared = [match.group() for match in _WORD.finditer(_TEXT_PREP.body(paragraph))]
    matcher = SequenceMatcher(None, [match.group() for match in words], prepared, autojunk=False)
    kept = {
        index
        for block in matcher.get_matching_blocks()
        for index in range(block.a, block.a + block.size)
    }
    return {words[index].start() for index in abbreviations if index not in kept}


def _starts_sentence(paragraph: str, index: int) -> bool:
    before = paragraph[:index].rstrip(_OPENERS + " \t\u00a0")
    if not before:
        return True
    if before[-1] not in _SENTENCE_END:
        return False
    if before[-1] == ".":
        # "Mr. Smith" and "J. R. R. Tolkien": the full stop belongs to an abbreviation.
        word = before.rsplit(None, 1)[-1].rstrip(".").lstrip(_OPENERS)
        return not (word.lower() in ABBREVIATIONS or (len(word) == 1 and word.isupper()))
    return True


def find_book_names(
    book: Book,
    *,
    min_count: int = DEFAULT_MIN_COUNT,
    skip: Iterable[str] = (),
    cleaned: CleanupResult | None = None,
) -> list[Name]:
    """:func:`find_names` for a whole book, as the window and ``tomecast names`` list them.

    Only the words a conversion will say count: the book is cleaned with the default
    switches first, so running headers, page numbers, the contents, the index and other
    front and back matter that cleanup leaves out are never listed.

    ``cleaned`` is ``book`` cleaned already (the window cleans it with its own switches as it
    reads it), so it isn't cleaned twice. The sections it flags as front or back matter are
    left out, whichever of them its switches skip.
    """
    result = cleaned if cleaned is not None else clean(book)
    spoken = (
        paragraph
        for chapter, matter in zip(result.book.chapters, result.matter, strict=True)
        if matter is None
        for paragraph in chapter.spoken_paragraphs()
    )
    return find_names(spoken, min_count=min_count, skip=skip)
