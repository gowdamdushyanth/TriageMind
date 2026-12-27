"""What does the app say about the alerts that people rated Critical? (27 Dec 2026)

Weak point  The Critical rule of the app (v9) calls only 5 of the 17 alerts Critical that people rated Critical before the guide had a clear border
            between High and Critical. The report gives this number, but not what the analyst sees for the other 12.
Count       every alert that people rated Critical in all rounds (the 610 earlier ratings, round 5 and round 6), by what the app shows:
              Critical             the rule applies
              High with a hint     "This High alert may be Critical", so the analyst is told
              High                 no hint
              below High           a missed serious alert
            The level comes from a model that had not seen the alert (held-out levels of results/severity_v7 and the levels saved before rounds 5
            and 6). Also counted: how many alerts carry the hint without being Critical, which is its price.
This is a description of ratings that exist. Nothing is chosen and no reviewer is asked again.

Usage: python scripts/critical_safety_net_v1.py   -> results/critical_safety_net_v1/summary.json, critical_alerts.csv
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
sys.argv = [sys.argv[0]]
import select_critical_rule_v8 as v8  # noqa: E402
from src.risk.severity_model import CriticalRule  # noqa: E402

OUT = ROOT / "results/critical_safety_net_v1"
SHOWN = ("Critical", "High with a hint", "High", "below High")


def all_ratings() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label, level before the Critical rule and the app's category, for the 610 earlier ratings and rounds 5 and 6; and the flows themselves."""
    app = pd.read_csv(v8.APP).set_index("official_test_id")
    test, train = (pd.read_csv(ROOT / f"data/datasets/unsw_nb15/UNSW_NB15_{n}-set.csv", low_memory=False).set_index("id") for n in ("testing", "training"))
    rows = [v8.v7.table()[["label", "round", "flow", "level"]].reset_index(drop=True)]
    fifth = pd.read_csv(ROOT / "results/critical_rule_v8/fifth_round_flows.csv").rename(columns={"official_test_id": "flow"})
    rows.append(fifth.assign(round="round 5", level=app.loc[fifth["flow"], "severity"].replace("Critical", "High").to_numpy()))
    rated = pd.concat([r[["label", "round", "flow", "level"]] for r in rows], ignore_index=True)
    rated, flows = rated.assign(category=app.loc[rated.flow, "predicted"].to_numpy()), test.loc[rated.flow]
    # Round 6 also used flows of the training file; the app's level and category were saved before the ratings.
    sixth, folder = pd.read_csv(ROOT / "results/human_study_v1/severity_round6/per_case.csv"), ROOT / "data/human_study_v1/severity_round6"
    key, said = (pd.read_csv(folder / f"PRIVATE_{n}.csv").set_index("case_id").loc[sixth.case_id] for n in ("key", "predictions"))
    more = pd.concat([(train if name.startswith("train:") else test).loc[[int(name.split(":")[1])]] for name in key.flow])
    if (more.dbytes.to_numpy() != sixth.dbytes.to_numpy()).any():
        raise SystemExit("The flows of round 6 differ")
    sixth = sixth.assign(round="round 6", flow=key.flow.to_numpy(), category=said.predicted_category.to_numpy())
    return pd.concat([rated, sixth[list(rated.columns)]], ignore_index=True), pd.concat([flows, more])


def main() -> None:
    rated, flows = all_ratings()
    rule = CriticalRule.load(ROOT / "models/critical_rule_v9")
    shown = []
    for row, flow in zip(rated.itertuples(), flows.to_dict("records")):
        high = row.level in ("High", "Critical")
        shown.append("below High" if not high else "Critical" if rule.reason(flow, row.category) else "High with a hint" if rule.possible(flow) else "High")
    rated["shown"], rated["returned_bytes"] = shown, flows.dbytes.to_numpy()
    critical = rated[rated.label == "Critical"]
    earlier = ~rated["round"].isin(["round 5", "round 6"])

    def count(part: pd.DataFrame) -> dict:
        return {s: int((part.shown == s).sum()) for s in SHOWN} | {"alerts": len(part)}

    summary = {"experiment": "critical_safety_net_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "rated_critical": {"earlier 610 ratings": count(critical[earlier[critical.index]]), "rounds 5 and 6": count(critical[~earlier[critical.index]]), "all": count(critical)},
               "by_round": {r: count(p) for r, p in critical.groupby("round")},
               "alerts_with_the_hint": rated[rated.shown == "High with a hint"].label.value_counts().to_dict(),
               "all_rated_alerts": len(rated), "levels_shown_for_other_labels": {l: count(p) for l, p in rated.groupby("label") if l != "Critical"}}
    OUT.mkdir(parents=True, exist_ok=True)
    critical.to_csv(OUT / "critical_alerts.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
