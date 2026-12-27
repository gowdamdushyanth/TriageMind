"""Adds the evidence lines that a statement relies on but does not cite (written 26 Dec 2026).

In the grounding study most RAG statements judged unsupported were not false: they named the predicted category, the duration,
the protocol or the service without citing the line that gives it. This step adds that line. It is deliberately narrow:
  - it only adds references to evidence lines that were already in the prompt; it never changes the text of a statement,
    never removes a reference and never adds a statement;
  - a line is added only if the statement names what the line says (its field name, or its value), so a statement that
    contradicts the evidence stays without that line;
  - a number with fewer than three digits is too common to trace, so it counts only next to a word for its field.
A completed citation does not prove a statement: people still have to judge it. The rules were written after the statements of
the first grounding study had been read, so their effect there is optimistic; the run with the strict rules is the fair test.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Iterable, Mapping

from src.ai.support_check import CATEGORY_RE, FIELD_RE, _matches, _numbers

CATEGORY_LINE, PROBABILITY_LINE = "Predicted attack category", "Attack probability"
STATEMENT_FIELDS = ("summary_claims", "observed_facts", "hypotheses", "recommended_actions")
DURATION_RE = re.compile(r"\b(?:brief(?:ly)?|short(?:-lived)?|duration|lasted|lasting|long-lived)\b", re.IGNORECASE)
SECONDS_RE = re.compile(r"([\d.,]+(?:e-?\d+)?) seconds?\b", re.IGNORECASE)  # "completed in 0.88 seconds"
PROBABILITY_RE = re.compile(r"\bprobabilit(?:y|ies)\b", re.IGNORECASE)
_SENT, _BACK = r"(?:source|outbound|sent|forward|client)", r"(?:destination|return(?:ed)?|response|reply|inbound|received|server)"
# A count next to the words for its field, e.g. "10 source packets" or "0 return packets".
COUNT_RE = {
    "spkts": re.compile(rf"\b([\d,]+) {_SENT} packets?\b", re.IGNORECASE),
    "dpkts": re.compile(rf"\b([\d,]+) {_BACK} packets?\b", re.IGNORECASE),
    "sbytes": re.compile(rf"\b([\d,]+) {_SENT} bytes?\b", re.IGNORECASE),
    "dbytes": re.compile(rf"\b([\d,]+) {_BACK} bytes?\b", re.IGNORECASE),
}


# Field names that are also ordinary words count only when written as a field: "service: http", "'state'", "rate=12".
ORDINARY_WORDS = ("service", "rate", "state")
AS_FIELD_RE = re.compile(r"""\b(service|rate|state)\s*[:=]|['"`](service|rate|state)['"`]""")


def _split(text: str) -> tuple[str, str]:
    name, _, value = str(text).partition(":")
    return name.strip(), value.strip()


def _names_word(statement: str, word: str, *, exact_case: bool = False) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9_-]){re.escape(word)}(?![A-Za-z0-9_-])", statement, 0 if exact_case else re.IGNORECASE))


def missing_references(statement: str, cited: Iterable[str], evidence: Mapping[str, str]) -> list[str]:
    """References of the uncited ``evidence`` lines (ref -> "field: value") that ``statement`` names, in evidence order."""
    statement, cited = str(statement or ""), set(cited or ())
    lines = {ref: _split(text) for ref, text in evidence.items() if ref.startswith("LOG-")}
    fields_named = set(FIELD_RE.findall(statement)) - set(ORDINARY_WORDS)
    fields_named |= {name for pair in AS_FIELD_RE.findall(statement) for name in pair if name}
    long_numbers = [(v, d) for v, d in _numbers(statement) if len(re.sub(r"\D", "", f"{v:.{min(d, 12)}f}").lstrip("0")) >= 3]
    # A number is traced only if no cited line already gives it and exactly one line of the evidence does.
    values = {ref: [v for v, _ in _numbers(value)] for ref, (_, value) in lines.items()}
    traced: set[str] = set()
    seconds = [found for text in SECONDS_RE.findall(statement) for found in _numbers(text)]
    for value, decimals in seconds:
        holders = [ref for ref, found in values.items() if _matches(value, decimals, found)]
        if len(holders) == 1 and lines[holders[0]][0] == "dur":
            traced.add(holders[0])
    for value, decimals in long_numbers:
        holders = [ref for ref, found in values.items() if _matches(value, decimals, found)]
        if len(holders) == 1:
            traced.add(holders[0])
    found = []
    for ref, (name, value) in lines.items():
        if ref in cited:
            continue
        if name == CATEGORY_LINE:
            wanted = any(p.search(statement) for p in CATEGORY_RE.get(value, ()))
        elif name == PROBABILITY_LINE:
            wanted = ref in traced or (bool(PROBABILITY_RE.search(statement))
                                       and any(_matches(v, d, values[ref]) for v, d in _numbers(statement)))
        else:
            wanted = name in fields_named or ref in traced
            if name == "dur":
                wanted = wanted or bool(DURATION_RE.search(statement))
            elif name in ("proto", "service") and len(value) >= 2:
                wanted = wanted or _names_word(statement, value)
            elif name == "state" and len(value) >= 2:
                wanted = wanted or _names_word(statement, value, exact_case=True)
            elif name in COUNT_RE and values[ref]:
                wanted = wanted or any(float(n.replace(",", "") or "nan") == values[ref][0] for n in COUNT_RE[name].findall(statement))
        if wanted:
            found.append(ref)
    return found


def complete_citations(response: Mapping[str, Any], evidence: Mapping[str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(a copy of ``response`` with the missing references added, the list of additions). The input is not changed."""
    completed = copy.deepcopy(dict(response))
    additions = []
    for field in STATEMENT_FIELDS:
        items = completed.get(field)
        for index, item in enumerate(items if isinstance(items, list) else []):
            refs = item.get("evidence_refs") if isinstance(item, dict) else None
            if not isinstance(refs, list) or not isinstance(item.get("text"), str):
                continue
            added = missing_references(item["text"], [ref for ref in refs if isinstance(ref, str)], evidence)
            if added:
                item["evidence_refs"] = refs + added
                additions.append({"field": field, "index": index, "added": added})
    return completed, additions
