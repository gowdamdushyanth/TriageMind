"""Finding a keyword in a log without being fooled by "no malware detected"."""

from __future__ import annotations

import re

_DENIED = re.compile(r"(?:\b(?:no|without|zero)|(?<!port )\b0)\s+(?:(?:new|known|more|further|recent|active)\s+)?$", re.IGNORECASE)


def found(pattern: str, text: str) -> bool:
    """True if the pattern occurs at least once and that place is not directly preceded by a word such as "no"."""
    return any(not _DENIED.search(text[max(0, match.start() - 24):match.start()]) for match in re.finditer(pattern, text, re.IGNORECASE))


def mentioned(keyword: str, text: str) -> bool:
    return found(re.escape(keyword), text)
