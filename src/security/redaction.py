"""Masking of identifying values before logs leave the computer (added 22 Dec 2026).

Only Gemini AI Analysis of typed incidents sends logs to an outside service, and only after the user approves it. Before
that, IP addresses, MAC addresses, e-mail addresses and the values of user and host fields are replaced by placeholders.
The same value always gets the same placeholder ([IP-1], [IP-2], ...), so the model can still see that two lines concern the
same host. The original logs stay on this computer. Flow records of UNSW-NB15 carry no such values, so nothing changes there.
"""

from __future__ import annotations

import re

PATTERNS = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("MAC", re.compile(r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b")),
    ("IP", re.compile(r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\w|\.\d)")),  # not 1.2.3.4.5
    # full form, or a compressed form with "::"; times such as 12:30:45 have neither
    ("IP6", re.compile(r"(?<![\w:])(?:(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|"
                       r"(?:[0-9A-Fa-f]{1,4}:){1,6}:(?:[0-9A-Fa-f]{1,4}(?::[0-9A-Fa-f]{1,4}){0,5})?)(?![\w:])")),
)
FIELD_RE = re.compile(r"\b(user(?:name)?|account|host(?:name)?|computer|src_user|dst_user)(\s*[=:]\s*)(\"[^\"]*\"|'[^']*'|[^\s,;]+)",
                      re.IGNORECASE)


def mask_identifiers(text: str) -> tuple[str, dict[str, int]]:
    """``text`` with identifying values replaced, and how many distinct values of each kind were masked."""
    seen: dict[tuple[str, str], str] = {}
    counts: dict[str, int] = {}

    def placeholder(kind: str, value: str) -> str:
        key = (kind, value.lower())
        if key not in seen:
            counts[kind] = counts.get(kind, 0) + 1
            seen[key] = f"[{kind}-{counts[kind]}]"
        return seen[key]

    def field(match: re.Match) -> str:
        kind = "HOST" if match.group(1).lower() in ("host", "hostname", "computer") else "USER"
        return f"{match.group(1)}{match.group(2)}{placeholder(kind, match.group(3).strip(chr(34) + chr(39)))}"

    masked = FIELD_RE.sub(field, str(text))
    for kind, pattern in PATTERNS:
        masked = pattern.sub(lambda m, kind=kind: placeholder(kind, m.group(0)), masked)
    return masked, counts
