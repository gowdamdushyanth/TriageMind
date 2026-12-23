"""Priority for the organisation: the flow severity combined with how important the target is (since pipeline v6), and the
signs in the flow record that an attack may have worked (23 Dec 2026, asked by the project guide, point 18).

The flow severity says how serious the network activity looks. What it means for an organisation also depends on the machine
that was targeted and on what the business loses if that machine is harmed (CVSS environmental metrics; SSVC "mission and
well-being"). UNSW-NB15 has no asset inventory, so the importance of the target can only come from the analyst, who chooses it
in the app. The rule is a fixed, transparent table and has not been validated: no rated alerts with asset information exist.

  importance of the target   Low    Medium    High    Critical
  change of the level         -1      0        +1       +1, and at least High

Signs of success: a flow record cannot show that an attack worked, but it can show signs of it: the session was completed,
on a service that carries data or a remote login, the server sent data back, or an FTP login took place. The Critical rule
(models/critical_rule_v6) already uses them; success_signs() lists them so that the analyst sees them. They are signs, not proof.
How they relate to the reviewers' levels: scripts/evaluate_success_signs_v1.py. A form to test the importance table with
reviewers: scripts/priority_validation_v1.py.
"""

from __future__ import annotations

from typing import Any, Mapping

LEVELS = ("Low", "Medium", "High", "Critical")
IMPORTANCE = ("Low", "Medium", "High", "Critical")
SHIFT = {"Low": -1, "Medium": 0, "High": 1, "Critical": 1}
STATUS = "Not validated: no rated alerts with information about the target exist. The analyst sets the importance of the target."
SERVICES = ("http", "ftp", "ftp-data", "smtp", "pop3", "ssh")  # as in the reviewers' guide and the Critical rule
DATA_RETURNED = 10_000  # bytes from the server; fixed by hand (the guide only says "data returned"), the lower bound of group N in scripts/severity_round4_v1.py


def success_signs(flow: Mapping[str, Any]) -> list[dict]:
    """Four signs in one flow record that an attack may have worked, each with whether it is met and a short sentence."""
    state, service = str(flow.get("state", "")).strip().upper(), str(flow.get("service", "")).strip().lower()
    returned, login = float(flow.get("dbytes", 0) or 0), float(flow.get("is_ftp_login", 0) or 0)
    return [
        {"sign": "completed_session", "met": state == "FIN",
         "text": f"The connection was completed (state {state or 'not given'})" if state == "FIN" else f"The connection was not completed (state {state or 'not given'})"},
        {"sign": "important_service", "met": service in SERVICES,
         "text": f"The service ({service}) can carry data or a remote login" if service in SERVICES else f"The service ({service or 'none'}) is not one that usually carries data or a login"},
        {"sign": "data_returned", "met": returned >= DATA_RETURNED, "text": f"The server sent back {returned:,.0f} bytes"},
        {"sign": "ftp_login", "met": login >= 1, "text": "An FTP login took place" if login >= 1 else "No FTP login"},
    ]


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
