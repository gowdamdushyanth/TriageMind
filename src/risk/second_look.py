"""A second look before an analyst closes an alert that TriageMind calls an attack (27 Dec 2026).

In the second timed study three people closed 40 of the 60 attacks that they saw with TriageMind's output. TriageMind had called 39
of these 40 an attack (results/second_look_v1). The app therefore asks for a written reason first. It never blocks the decision:
the analyst decides, and the reason is saved with the decision.
"""

from __future__ import annotations

ANALYST_WORDS = {"attack": "Attack", "normal": "Normal traffic", "cannot tell": "Cannot tell"}
ACTIONS = {"close": "Close it", "escalate": "Escalate for investigation"}
SHORTEST_REASON = 15  # characters; long enough for "backup job, known", too long for "ok"


def needs_reason(action: str | None, predicted: str, normal_class: str = "Normal") -> bool:
    """True when the analyst wants to close an alert that the classifier calls an attack."""
    return action == "close" and predicted != normal_class


def problem(attack: str | None, action: str | None, reason: str, predicted: str) -> str | None:
    """What is still missing before the decision can be saved, or None."""
    if attack not in ANALYST_WORDS or action not in ACTIONS:
        return "Answer both questions first."
    if needs_reason(action, predicted) and len(" ".join(reason.split())) < SHORTEST_REASON:
        return "Write in a few words why it is safe to close this alert."
    return None
