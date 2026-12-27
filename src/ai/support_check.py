"""Advisory check that a statement mentions only what its cited evidence lines contain (added 22 Dec 2026).

The grounding verifier checks that every statement cites existing lines. It cannot tell whether the statement says what those
lines say. This check looks for four kinds of mention that can be compared with the cited text mechanically:
  field      a flow field name (for example sbytes) that no cited line contains
  value      a number that matches no number in the cited lines (a cited number rounded to the statement's precision counts)
  category   an attack category (or a word for it, such as "fuzzing" or "scan") that no cited line names
  technique  an ATT&CK identifier that no cited line contains
A mention found is a reason for a person to look, not proof of an error; a statement without such a mention is not thereby
proven. The check only adds flags; it never accepts or rejects an answer. Its rules were written after the 1,133 human-judged
statements of the grounding study had been read, so its score on them (scripts/evaluate_support_check_v1.py) is optimistic.
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping

FLOW_FIELDS = (
    "dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl", "sload", "dload", "sloss",
    "dloss", "sinpkt", "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean", "dmean",
    "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports",
)
FIELD_RE = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(FLOW_FIELDS, key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
# Words that name an attack category; "analysis" and "generic" count only next to "attack", as they are common words.
CATEGORY_WORDS = {
    "Analysis": (r"\banalysis (?:attack|categor)",),
    "Backdoor": (r"\bback[- ]?doors?\b",),
    "DoS": (r"\bdos\b", r"\bdenial[- ]of[- ]service\b"),
    "Exploits": (r"\bexploit(?:s|ation|ing|ed)?\b",),
    "Fuzzers": (r"\bfuzz(?:er|ers|ing|ed)?\b",),
    "Generic": (r"\bgeneric (?:attack|categor|traffic|behaviou?r)",),
    "Reconnaissance": (r"\breconnaissance\b", r"\brecon\b", r"\bscan(?:s|ning|ned)?\b", r"\bprob(?:e|es|ing)\b"),
    "Shellcode": (r"\bshell[- ]?code\b",),
    "Worms": (r"\bworms?\b",),
}
CATEGORY_RE = {name: [re.compile(p, re.IGNORECASE) for p in patterns] for name, patterns in CATEGORY_WORDS.items()}
TECHNIQUE_RE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")
NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?:[eE](-?\d+))?(%?)(?![A-Za-z0-9_])")


def _numbers(text: str) -> list[tuple[float, int]]:
    """(value, decimals written) of every number in ``text``; technique identifiers are skipped."""
    text = TECHNIQUE_RE.sub(" ", text)
    found = []
    for whole, fraction, exponent, percent in NUMBER_RE.findall(text):
        digits = whole.replace(",", "") + (fraction or "")
        if len(exponent) > 5:  # no real measurement; int() and 10.0 ** x would fail on it
            continue
        value = float(f"{digits}e{exponent or 0}")
        if not math.isfinite(value):
            continue
        decimals = len(fraction) - 1 if fraction else 0
        if exponent:
            decimals = max(decimals - int(exponent), 0)
        found.append((value / 100.0 if percent else value, decimals + (2 if percent else 0)))
    return found


def _matches(value: float, decimals: int, cited: list[float]) -> bool:
    for c in cited:
        if abs(c - value) <= 1e-12 * max(1.0, abs(c)) or round(c, decimals) == round(value, decimals):
            return True
    return False


def unsupported_mentions(statement: str, cited_text: str) -> list[str]:
    """Kinds of mention in ``statement`` that the ``cited_text`` does not contain, e.g. ["value:564", "category:Backdoor"]."""
    statement, cited_text = str(statement or ""), str(cited_text or "")
    found: list[str] = []
    cited_fields = set(FIELD_RE.findall(cited_text))
    for name in dict.fromkeys(FIELD_RE.findall(statement)):
        if name not in cited_fields:
            found.append(f"field:{name}")
    cited_values = [v for v, _ in _numbers(cited_text)]
    for value, decimals in _numbers(statement):
        if not _matches(value, decimals, cited_values):
            found.append(f"value:{value:g}")
    for name, patterns in CATEGORY_RE.items():
        if any(p.search(statement) for p in patterns) and not (
                re.search(rf"\b{re.escape(name)}\b", cited_text, re.IGNORECASE) or any(p.search(cited_text) for p in patterns)):
            found.append(f"category:{name}")
    cited_ids = set(TECHNIQUE_RE.findall(cited_text))
    for technique in dict.fromkeys(TECHNIQUE_RE.findall(statement)):
        if technique not in cited_ids:
            found.append(f"technique:{technique}")
    return list(dict.fromkeys(found))


PREDICTED_RE = re.compile(r"Predicted attack category: ([A-Za-z]+)")


def names_cited_category(statement: str, cited_text: str) -> bool:
    """True if a guess names the attack category that one of its cited lines predicts (27 Dec 2026).

    "The flow may represent a fuzzing attempt" with the cited line "Predicted attack category: Fuzzers" says what the classifier says, so the line
    supports it. The word check and the entailment model often mark such guesses because of a second word ("probing") or a general one ("service").
    """
    statement = str(statement or "")
    return any(re.search(rf"\b{re.escape(name)}\b", statement, re.IGNORECASE) or any(p.search(statement) for p in CATEGORY_RE.get(name, []))
               for name in PREDICTED_RE.findall(str(cited_text or "")))


WORD_MARKS = ("field_not_in_cited_evidence", "value_not_in_cited_evidence", "category_not_in_cited_evidence", "technique_not_in_cited_evidence")
CLEARED_FOR_GUESSES = (*WORD_MARKS, "weak_support_by_entailment")


def without_false_marks_on_guesses(answer: Mapping[str, Any], evidence: Mapping[str, str], flags: list[str]) -> list[str]:
    """The marks after a second reading: a guess that names the category its lines predict, and that the reader accepts, loses the marks of the word
    check and the entailment model (tested in scripts/guess_rule_v1.py). Every other mark stays, and so does every mark on another kind of statement."""
    kept = list(flags)
    for index, item in enumerate(answer.get("hypotheses") or []):
        place = f":hypotheses[{index}]"
        cited = " ".join(str(evidence[ref]) for ref in item.get("evidence_refs") or [] if ref in evidence)
        if f"second_reader_says_no{place}" not in kept and names_cited_category(str(item.get("text", "")), cited):
            kept = [flag for flag in kept if not (flag.endswith(place) and flag.split(":", 1)[0] in CLEARED_FOR_GUESSES)]
    return kept


REASON_RE = re.compile(r"Predicted attack category|Attack probability|\bT\d{4}(?:\.\d{3})?\b")


def step_without_reason(cited_text: str, evidence_text: str) -> bool:
    """True if a recommended step cites none of the lines that give a reason to act on a flow (27 Dec 2026).

    These are the predicted category, the attack probability and an ATT&CK technique. All 15 steps that people rejected in the second
    grounding study cited only neutral lines such as the protocol; the same held for all 5 of the first study, which was not used to
    find the rule (scripts/evaluate_step_reason_v1.py). Many accepted steps lack such a line too, so it is a mark for a person.
    Evidence without a predicted category (typed incidents) is not checked.
    """
    return "Predicted attack category" in evidence_text and not REASON_RE.search(cited_text)
