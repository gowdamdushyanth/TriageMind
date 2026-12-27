"""A second reader for Gemini's statements about a network alert (adopted 27 Dec 2026, guide's point 39).

A separate request to Gemini sees only the cited evidence lines and one statement at a time, not who wrote them, and says whether the lines support it.
It gets the rule that the human reviewers had. Test (scripts/second_reader_v1.py): on 200 statements judged by people, the marks of the app together with
this reader find all 14 unsupported ones (before: 12) and mark 17 of the 186 good ones (before: 17). Of 200 errors that were planted on purpose they
find all 200 (before: 98), and they mark 3 of 200 unchanged statements.

The reader is the same model that wrote the statements, so it can share its blind spots. That is why the word check and the entailment model stay. It
gives a mark for the analyst and never accepts or rejects an answer. Recommended steps were not part of the test and are not read.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping

from src.ai.entailment_check import CLAIM_FIELDS
from src.ai.plain_evidence import plain_evidence

FLAG, BATCH, TRIES = "second_reader_says_no", 15, 2
# The prompt of the test, word for word (tests/test_second_reader.py compares it with the saved one).
PROMPT = """You check statements that were written about network connections. Each item has evidence lines and one statement.
Decide whether the evidence lines support the statement. One wrong or unsupported detail makes the answer "no".
General knowledge about what a protocol, a field or a classifier's prediction means may be used. A statement worded as a possibility is supported if the
lines make this possibility reasonable; it is not supported if it brings in a cause, a target or an event that no line points to.
Return only a JSON list with one entry per item: [{{"n": 1, "supported": "yes", "why": "at most ten words"}}]

{items}"""


def build_prompt(items: list[tuple[list[str], str]]) -> str:
    """The request for pairs of (cited lines, statement)."""
    return PROMPT.format(items="\n\n".join(f"{n}. Evidence: {plain_evidence(lines)}\n   Statement: {text}" for n, (lines, text) in enumerate(items, 1)))


def read_answer(answer: str, size: int) -> list[str] | None:
    """'yes' or 'no' for every item, or None if one is missing or the answer cannot be read."""
    found = re.search(r"\[.*\]", answer or "", re.S)
    try:
        rows = {int(r["n"]): str(r["supported"]).strip().lower() for r in json.loads(found.group(0))}  # type: ignore[union-attr]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    said = [rows.get(n) for n in range(1, size + 1)]
    return said if all(s in ("yes", "no") for s in said) else None  # type: ignore[return-value]


def second_reading(generator: Callable[[str], str], answer: Mapping[str, Any], evidence: Mapping[str, str]) -> tuple[str, list[str]]:
    """Reads every statement of one answer again. Returns the state of the check and one flag for each statement without support."""
    places, items = [], []
    for field in CLAIM_FIELDS:
        for index, item in enumerate(answer.get(field) or []):
            cited = [str(evidence[ref]) for ref in item.get("evidence_refs") or [] if ref in evidence]
            if cited and str(item.get("text", "")).strip():
                places.append(f"{field}[{index}]")
                items.append((cited, str(item["text"])))
    flags: list[str] = []
    for start in range(0, len(items), BATCH):
        part = items[start:start + BATCH]
        said = None
        for _ in range(TRIES):
            said = read_answer(generator(build_prompt(part)), len(part))
            if said:
                break
        if said is None:
            return "ANSWER_NOT_READABLE", []
        flags += [f"{FLAG}:{place}" for place, word in zip(places[start:start + BATCH], said) if word == "no"]
    return "DONE", flags
