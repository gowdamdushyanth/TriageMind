"""How does the priority table learned from two reviewers compare with published risk tables? (27 Dec 2026; guide's point 18)

Weak spot  The table (configs/priority_table_v2.json) was learned from 48 cases of an imagined company, because no public data set names the harmed machine and what it is worth.
Check      two tables that experts published for every organisation:
             NIST SP 800-30 Rev. 1, Table I-2 (page I-1): level of risk from likelihood (rows) and impact (columns), five levels each
             OWASP Risk Rating Methodology, "Overall Risk Severity": impact and likelihood, three levels each
           The flow severity takes the place of the likelihood that an attack does harm, the importance of the machine the place of the impact.
           Levels by name: NIST Low, Moderate, High, Very High = our Low, Medium, High, Critical ("Very Low" is not used). OWASP Low, Medium, High = ours; its lowest
           result "Note" = Low, and Critical = Critical.
Measure    in how many cells the tables agree exactly and within one level: for the learned table, the earlier table set by hand, and "priority = flow severity"
Known      I had worked out the comparison with NIST by hand before writing this script. Nothing is chosen from it: it is a description.
Use        The app now offers the NIST table and an own table beside the learned one, so an organisation does not depend on the imagined company.

Usage: python scripts/priority_outside_check_v1.py   -> results/priority_outside_check_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from src.risk import priority, priority_v2  # noqa: E402

OUT, LEVELS = ROOT / "results/priority_outside_check_v1", priority.LEVELS
OWASP = {"Low": ("Low", "Low", "Medium"), "Medium": ("Low", "Medium", "High"), "High": ("Medium", "High", "Critical")}  # likelihood -> impact Low, Medium, High


def compare(table: dict, other: dict) -> dict:
    steps = [LEVELS.index(table[s][i]) - LEVELS.index(level) for s, row in other.items() for i, level in row.items()]
    return {"cells": len(steps), "equal": steps.count(0), "at_most_one_level_apart": sum(abs(s) <= 1 for s in steps), "higher": sum(s > 0 for s in steps), "lower": sum(s < 0 for s in steps)}


def result() -> dict:
    ours = {"learned from two reviewers": priority_v2.load_table(), "set by hand": {s: {i: priority.organisational_priority(s, i)["priority"] for i in LEVELS} for s in LEVELS},
            "priority = flow severity": {s: dict.fromkeys(LEVELS, s) for s in LEVELS}}
    published = {"NIST SP 800-30, Table I-2": priority_v2.NIST_TABLE, "OWASP Risk Rating": {s: dict(zip(LEVELS[:3], row)) for s, row in OWASP.items()}}
    both = {s: {i: published["NIST SP 800-30, Table I-2"][s][i] for i in LEVELS[:3]} for s in LEVELS[:3]}
    return {"agreement": {p: {n: compare(t, other) for n, t in ours.items()} for p, other in published.items()}, "the_two_published_tables_with_each_other": compare(published["OWASP Risk Rating"], both)}


if __name__ == "__main__":
    found = result()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "priority_outside_check_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), **found}, indent=2), encoding="utf-8")
    print(json.dumps(found, indent=1))
