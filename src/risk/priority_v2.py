"""Priority for the organisation, second version (pipeline v11, 27 Dec 2026; guide's point 18).

Two things are new compared with src/risk/priority.py:

  the table       is learned from people. Two reviewers judged 48 cases (scripts/priority_validation_v1.py). On cases left out of the learning, the
                  learned table gave exactly their answer in 38 and 40 of 48 cases, the table set by hand in 26 and 24
                  (scripts/learn_priority_table_v1.py). It is close to the average of the two levels, rounded down.
  the importance  can be worked out from three questions instead of a guess: what would happen if the machine's data became known, if its data were
                  changed, and if it stopped? Each question gets an impact as in FIPS 199 (NIST), and the highest one counts, as in FIPS 200.
                  FIPS 199 has three impacts, limited, serious, and "severe or catastrophic". The last is split here, because the app has four levels.

Since pipeline v12 an organisation can use another table: the one of NIST SP 800-30 (Table I-2, risk from likelihood and impact), or its own 16 answers. The
learned table is never more than one level away from that of NIST and from that of OWASP (scripts/priority_outside_check_v1.py).

Without an importance the priority equals the flow severity, as before.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.risk.priority import IMPORTANCE, LEVELS

TABLE_FILE = Path(__file__).resolve().parents[2] / "configs/priority_table_v2.json"
HARM = {"none or limited": "Low", "serious": "Medium", "severe": "High", "catastrophic": "Critical"}
QUESTIONS = {"confidentiality": "What if the machine's data became known to outsiders?", "integrity": "What if its data were changed without notice?",
             "availability": "What if the machine stopped working?"}


# NIST SP 800-30 Rev. 1, Table I-2. Rows: likelihood (here the flow severity); columns: impact (here the importance). Moderate = Medium, Very High = Critical.
NIST_TABLE = {row: dict(zip(IMPORTANCE, levels)) for row, levels in {
    "Low": ("Low", "Low", "Low", "Medium"), "Medium": ("Low", "Medium", "Medium", "High"), "High": ("Low", "Medium", "High", "Critical"), "Critical": ("Low", "Medium", "High", "Critical")}.items()}


def load_table(path: Path = TABLE_FILE) -> dict[str, dict[str, str]]:
    return checked(json.loads(Path(path).read_text(encoding="utf-8"))["table"])


def checked(table: dict[str, dict[str, str]]) -> dict[str, dict[str, str]]:
    """The table, if it gives one of the four levels for every severity and importance."""
    if list(table) != list(LEVELS) or any(list(row) != list(IMPORTANCE) or not set(row.values()) <= set(LEVELS) for row in table.values()):
        raise ValueError("The priority table must give one of the four levels for every severity and importance.")
    return table


def importance_from_harm(confidentiality: str, integrity: str, availability: str) -> dict:
    """The importance of a machine from the harm its loss would do: the highest of the three impacts counts (FIPS 200)."""
    answers = {"confidentiality": confidentiality, "integrity": integrity, "availability": availability}
    unknown = [a for a in answers.values() if a not in HARM]
    if unknown:
        raise ValueError(f"Unknown harm: {unknown[0]!r}")
    order = list(HARM)
    worst = max(answers, key=lambda q: order.index(answers[q]))
    return {"importance": HARM[answers[worst]], "because_of": worst, "answers": answers}


def organisational_priority(flow_severity: str, importance: str | None, table: dict[str, dict[str, str]] | None = None) -> dict:
    if flow_severity not in LEVELS:
        raise ValueError(f"Unknown flow severity: {flow_severity!r}")
    if importance is None:
        return {"priority": flow_severity, "flow_severity": flow_severity, "importance": None,
                "explanation": "No importance of the target was given, so the priority equals the flow severity."}
    if importance not in IMPORTANCE:
        raise ValueError(f"Unknown importance: {importance!r}")
    priority = (table or load_table())[flow_severity][importance]
    step = LEVELS.index(priority) - LEVELS.index(flow_severity)
    change = "the same level" if step == 0 else f"{'one level' if abs(step) == 1 else f'{abs(step)} levels'} {'higher' if step > 0 else 'lower'}"
    return {"priority": priority, "flow_severity": flow_severity, "importance": importance,
            "explanation": f"Flow severity {flow_severity}; the target's importance is {importance}, which gives {change}."}
