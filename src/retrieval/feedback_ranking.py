"""ATT&CK candidates ranked by the search AND by what analysts accepted before (relevance feedback, pipeline v10).

The search gives every technique a starting chance that depends on its place in the list. Ratings of earlier alerts with the same predicted
category then move this chance up or down:

    chance = (PRIOR_WEIGHT * chance of this place + accepted) / (PRIOR_WEIGHT + rated)

``rated`` and ``accepted`` count the earlier alerts of the category for which people rated the technique, and accepted it. A technique that
nobody has rated keeps the chance of its place, so a new kind of alert is ranked by the search alone. This is the mean of a beta
distribution. It is not a fixed list: each new rating changes it. Tested in scripts/evaluate_feedback_ranking_v1.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

PRIOR_WEIGHT = 2.0
PLACES = (("first", 1, 1), ("2 to 5", 2, 5), ("6 to 10", 6, 10))
NOT_LISTED = "not listed"


def place_of(rank: int | None) -> str:
    return next((name for name, low, high in PLACES if rank is not None and low <= rank <= high), NOT_LISTED)


def learn(alerts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``alerts``: {"category", "ranked": [technique IDs of the search], "rated": {technique ID: accepted or not}} for each rated alert."""
    places = {name: [0, 0] for name in [p[0] for p in PLACES] + [NOT_LISTED]}
    techniques: dict[str, dict[str, list[int]]] = {}
    for alert in alerts:
        ranks = {t: i for i, t in enumerate(alert["ranked"], start=1)}
        for technique, accepted in alert["rated"].items():
            for count in (places[place_of(ranks.get(technique))], techniques.setdefault(alert["category"], {}).setdefault(technique, [0, 0])):
                count[0] += bool(accepted)
                count[1] += 1
    return {"alerts": len(alerts), "places": {n: (a + 0.5) / (r + 1) for n, (a, r) in places.items()},
            "techniques": {c: {t: {"accepted": a, "rated": r} for t, (a, r) in sorted(rows.items())} for c, rows in sorted(techniques.items())}}


def rank(learned: Mapping[str, Any], category: str, ranked: Sequence[str]) -> list[dict[str, Any]]:
    """All techniques of the search, and those accepted before for the category, best chance first. Ties keep the order of the search."""
    known = learned["techniques"].get(category, {})
    order = {t: i for i, t in enumerate(ranked, start=1)}
    rows = []
    for technique in [*ranked, *(t for t, n in known.items() if n["accepted"] and t not in order)]:
        count = known.get(technique, {"accepted": 0, "rated": 0})
        start = learned["places"][place_of(order.get(technique))]
        rows.append({"technique_id": technique, "search_rank": order.get(technique), **count,
                     "chance": (PRIOR_WEIGHT * start + count["accepted"]) / (PRIOR_WEIGHT + count["rated"])})
    return sorted(rows, key=lambda r: (-r["chance"], r["search_rank"] or 10**6, r["technique_id"]))


def load(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def may_recommend(top: Mapping[str, Any], search_first: str | None, present_passes: bool, least: float, category_rated: bool = True) -> str | None:
    """Why the first technique may be recommended ("ratings" or "present"), or None if an analyst has to decide.

    A technique that nobody has rated for this category is never recommended because of ratings. (Its chance is that of its place, at most 0.32 with
    the present ratings, so the tested results are the same without this condition.) ``category_rated``: False if no alert of this category was ever
    rated. Then neither the ratings nor C(x), which was fitted on the same alerts, say anything about it, and an analyst decides.
    """
    if not category_rated:
        return None
    if top["chance"] >= least and top["rated"]:
        return "ratings"
    return "present" if present_passes and top["technique_id"] == search_first else None
