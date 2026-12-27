"""A limit for "sure enough" that an organisation sets with its own judged alerts (pipeline v12, 27 Dec 2026; guide's points 41, 42).

The app gives a recommendation only if its confidence reaches a limit; everything else goes to a person. A limit learned elsewhere does not carry over: on
real incidents of other organisations far more recommendations were wrong than expected (scripts/guide_deferral_v1.py). So the limit is set with the
first alerts that the organisation's own analysts judged: the lowest limit at which, among the judged alerts that reach it, the share of errors stays
within what is allowed. One more error than seen is counted, as in conformal risk control (Angelopoulos et al., arXiv 2208.02814), so a few lucky alerts are not enough: at 5%
at least 19 judged alerts must reach the limit without an error.

Test on 159 organisations that played no part before: 48% of the later incidents got a recommendation and 2.5% of these were wrong; without any limit 33% would
have been wrong, and one common limit gave a recommendation to 0.1%. In the app the limit is worked out from the saved decisions once there are 100. It can only
make the app more careful: the higher of the two limits counts.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

LEAST, ALLOWED = 100, 0.05  # as in the test: 100 judged alerts, 5% errors
NO_LIMIT = 2.0  # no confidence reaches it: every alert goes to a person


def own_limit(confidence, wrong, allowed: float = ALLOWED) -> float | None:
    """The lowest confidence from which a recommendation may be given, or None if no limit keeps the errors low enough."""
    confidence, wrong = np.asarray(confidence, float), np.asarray(wrong, bool)
    if confidence.shape != wrong.shape or confidence.ndim != 1:
        raise ValueError("Every judged alert needs its confidence and whether the answer was wrong.")
    order = np.argsort(-confidence, kind="stable")
    sure, errors = confidence[order], np.cumsum(wrong[order])
    share = (errors + 1) / (np.arange(1, len(sure) + 1) + 1)
    last = np.r_[sure[1:] != sure[:-1], True] if len(sure) else np.zeros(0, bool)  # a limit cannot split equal confidences
    fits = np.flatnonzero((share <= allowed) & last)
    return float(sure[fits[-1]]) if len(fits) else None


def from_decisions(decisions: Iterable[Mapping[str, Any]]) -> dict:
    """The own limit from the saved decisions, newest first: only the newest answer to an alert counts, and only clear answers ("attack" or "normal").
    ``limit`` is None until there are enough answers, and NO_LIMIT if no limit keeps the errors low enough."""
    newest = {d["input_sha256"]: d for d in reversed(list(decisions))}
    judged = [d for d in newest.values() if d["analyst_says"] in ("attack", "normal")]
    wrong = [(d["tm_category"] != "Normal") != (d["analyst_says"] == "attack") for d in judged]
    found = own_limit([float(d["tm_probability"]) for d in judged], wrong) if len(judged) >= LEAST else None
    return {"judged": len(judged), "wrong": sum(wrong), "needed": LEAST, "limit": found if len(judged) < LEAST or found is not None else NO_LIMIT}
