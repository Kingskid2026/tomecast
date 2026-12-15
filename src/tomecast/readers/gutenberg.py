"""Project Gutenberg's markers, shared by the readers that drop its boilerplate.

A Project Gutenberg book's own text lies between a ``*** START OF THE PROJECT GUTENBERG
EBOOK …`` line and a ``*** END OF THE PROJECT GUTENBERG EBOOK …`` line. The TXT and PDF
readers keep only what's between them (the HTML and EPUB readers skip Gutenberg's header and
footer by their markup instead).
"""

from __future__ import annotations

import re

START_MARKER = re.compile(
    r"^[ \t]*\*{3}[ \t]*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.M
)
END_MARKER = re.compile(
    r"^[ \t]*\*{3}[ \t]*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*$", re.IGNORECASE | re.M
)
