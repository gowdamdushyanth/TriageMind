"""Priority for the organisation: the flow severity combined with how important the target is (since pipeline v6).

The flow severity says how serious the network activity looks. What it means for an organisation also depends on the machine
that was targeted and on what the business loses if that machine is harmed (CVSS environmental metrics; SSVC "mission and
well-being"). UNSW-NB15 has no asset inventory, so the importance of the target can only come from the analyst, who chooses it
in the app. The rule is a fixed, transparent table and has not been validated: no rated alerts with asset information exist.

  importance of the target   Low    Medium    High    Critical
  change of the level         -1      0        +1       +1, and at least High
"""

from __future__ import annotations

LEVELS = ("Low", "Medium", "High", "Critical")
IMPORTANCE = ("Low", "Medium", "High", "Critical")
SHIFT = {"Low": -1, "Medium": 0, "High": 1, "Critical": 1}
STATUS = "Not validated: no rated alerts with information about the target exist. The analyst sets the importance of the target."


def organisational_priority(flow_severity: str, importance: str | None) -> dict:
    """The priority for the organisation. Without an importance the priority equals the flow severity."""
    if flow_severity not in LEVELS:
        raise ValueError(f"Unknown flow severity: {flow_severity!r}")
    if importance is None:
        return {"priority": flow_severity, "flow_severity": flow_severity, "importance": None, "status": STATUS,
                "explanation": "No importance of the target was given, so the priority equals the flow severity."}
    if importance not in IMPORTANCE:
        raise ValueError(f"Unknown importance: {importance!r}")
    level = min(max(LEVELS.index(flow_severity) + SHIFT[importance], 0), len(LEVELS) - 1)
    if importance == "Critical":
        level = max(level, LEVELS.index("High"))
    change = {-1: "one level lower", 0: "the same level", 1: "one level higher"}[SHIFT[importance]]
    explanation = f"Flow severity {flow_severity}; the target's importance is {importance}, which gives {change}"
    if importance == "Critical":
        explanation += ", and never below High"
    return {"priority": LEVELS[level], "flow_severity": flow_severity, "importance": importance, "status": STATUS,
            "explanation": explanation + "."}
