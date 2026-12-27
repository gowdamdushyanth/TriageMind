"""An answer that names an ATT&CK technique number that does not exist is refused, wherever the number stands (pipeline v12, 27 Dec 2026; guide's points 38, 39).

The verifier (grounding_verifier_v2.py) refuses unknown numbers in the list of techniques. Until v11 a number inside a sentence only got a mark, and the texts
"uncertainty" and "limitations" were not looked at. A made-up number could therefore be shown. Here every text of the answer is searched, also for
numbers in another writing (t4711, T-4711, T4711 in full-width digits, with an invisible character, or with the letter O for a zero). A number that is not in the
current ATT&CK version, invented or withdrawn, refuses the whole answer. A number that exists stays a matter for the marks. A number that stands in the
evidence lines themselves (for example the user name t4711) may be quoted; as a technique in the list it is refused all the same.
Test: scripts/invented_numbers_v1.py.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Iterator

NUMBER = re.compile(r"(?<![A-Za-z0-9])T[ \-_:#]?([0-9OQ]{4})(?:[./]([0-9OQ]{3}))?(?![0-9A-Za-z])", re.IGNORECASE)


def plain(text: str) -> str:
    """The text in ordinary characters: full-width digits become digits, invisible characters disappear."""
    text = unicodedata.normalize("NFKC", str(text))
    return "".join(c if unicodedata.decimal(c, None) is None else str(unicodedata.decimal(c)) for c in text if unicodedata.category(c) != "Cf")


def technique_numbers(text: str) -> list[str]:
    """Every technique number in a text, in the usual writing."""
    digits = lambda part: re.sub("[OQ]", "0", part.upper())  # noqa: E731
    found = [f"T{digits(m.group(1))}" + (f".{digits(m.group(2))}" if m.group(2) else "") for m in NUMBER.finditer(plain(text)) if re.search(r"\d", m.group(1))]
    return list(dict.fromkeys(found))


def texts_of(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Every text of an answer with its place. References to evidence lines are left out: the verifier checks them."""
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, part in value.items():
            if key not in ("evidence_refs", "candidate_ref"):
                yield from texts_of(part, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        for index, part in enumerate(value):
            yield from texts_of(part, f"{path}[{index}]")


def unknown_numbers(answer: Any, known: Iterable[str], evidence: str = "") -> list[str]:
    """One issue for every technique number in the answer that ATT&CK does not have, with its place."""
    known, quoted = set(known), set(technique_numbers(evidence))
    return list(dict.fromkeys(f"technique_number_does_not_exist:{place}:{number}" for place, text in texts_of(answer) for number in technique_numbers(text)
                              if number not in known and (number not in quoted or place.startswith("mitre_mappings"))))
