"""A stricter rule for Critical, decided by round 5 (plan of 27 Dec 2026).

Why     The rule of the app (v6: session completed, at least 100,000 returned bytes or an FTP login) called 38 of the 80 alerts of
        round 4 Critical, and people agreed on 1. Round 5 (scripts/severity_round5_v1.py) tests the limit of 800,000 bytes on
        every unused alert of the official test file that reaches it.
Known   Written after the forms of reviewers 1 and 2 for round 5 had arrived and before the third person's form. They gave the
before  same level to 33 of the 34 alerts, 31 times Critical. So the reading of round 5 could already be foreseen.
Rule    v8: level High, service http, ftp, ftp-data, smtp, pop3 or ssh, state FIN or CON, and at least 800,000 returned bytes.
        An FTP login alone is not enough any more: of the 12 rated alerts at level High with a login and few returned bytes, 1 was Critical.
Hint    A High alert that only the rule of v6 calls Critical stays High. The app says that it may be Critical and should be read
        first. Between 100,000 and 800,000 bytes the rounds contradict each other, so no level is claimed there.
Adopted if (1) the reading of round 5 for 800,000 bytes, fixed before anybody rated it, is "supported", and
           (2) on the 610 earlier ratings the precision of v8 is at least that of v6.
Reported    Critical precision and recall of both rules on the 610 earlier ratings, on round 5, and the number of Critical alerts on
            the whole official test file. Alerts rated High or Critical that the app calls High or Critical do not change,
            because the rule only divides the level High.
Limits      Round 5 holds only alerts that reach the limit. It shows how often such an alert is Critical, not how many Critical
            alerts the rule misses. The earlier ratings show that: v8 misses most Critical alerts below 800,000 bytes, and
            the hint is there for them.

Usage: python scripts/select_critical_rule_v8.py rehearse   both possible answers of the third person; prints, writes nothing
       python scripts/select_critical_rule_v8.py decide     once, after round 5 was evaluated -> results/critical_rule_v8/ and, if adopted,
                                                            models/critical_rule_v8/, configs/flow_risk_v8.json, configs/flow_pipeline_v8.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
ACTION = sys.argv[1] if len(sys.argv) > 1 else ""
sys.argv = [sys.argv[0], "--version", "v5"]  # the scripts of the earlier rules read this option
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import select_critical_rule_v6 as v6  # noqa: E402
import select_severity_v7 as v7  # noqa: E402
import severity_round5_v1 as r5  # noqa: E402
from src.risk.severity_model import CriticalRule  # noqa: E402

OUT, MODEL = ROOT / "results/critical_rule_v8", ROOT / "models/critical_rule_v8"
ROUND5 = ROOT / "results/human_study_v1/severity_round5"
APP = ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
RISK, PIPELINE = "configs/flow_risk_v8.json", "configs/flow_pipeline_v8.json"
INFORMATION = {"rule": "rubric", "setting": float(r5.CUT), "services": list(v6.SERVICES), "state": ["FIN", "CON"], "ftp_login": False,
               "hint": {"setting": 100_000.0, "services": list(v6.SERVICES), "state": "FIN", "ftp_login": True}}


def says(rule: CriticalRule, flows: pd.DataFrame) -> np.ndarray:
    return np.asarray([rule.reason(f) is not None for f in flows[["service", "state", "dbytes", "is_ftp_login"]].to_dict("records")])


def counts(called: np.ndarray, critical: np.ndarray) -> dict:
    right = int((called & critical).sum())
    return {"called": int(called.sum()), "right": right, "critical": int(critical.sum()),
            "precision": right / max(int(called.sum()), 1), "precision_wilson_95": r5.r4.wilson(right, int(called.sum())) if called.any() else None,
            "recall": right / max(int(critical.sum()), 1)}


def judge(round5: pd.DataFrame, reading: str) -> dict:
    """``round5``: one row per alert with ``official_test_id`` and ``label``."""
    test = pd.read_csv(cv.TEST, low_memory=False).set_index("id")
    rules = {"v6": CriticalRule(100_000, v6.SERVICES), "v8": CriticalRule(r5.CUT, v6.SERVICES, ("FIN", "CON"), login=False)}
    rated = v7.table()
    flows, high, critical = test.loc[rated["flow"]], (rated["level"] == "High").to_numpy(), (rated["label"] == "Critical").to_numpy()
    earlier = {}
    for name, rule in rules.items():
        called = says(rule, flows) & high
        earlier[name] = counts(called, critical) | {"by_round": {r: counts(called[m], critical[m]) for r in v7.ROUNDS for m in [(rated["round"] == r).to_numpy()]}}
    new, crit5 = test.loc[round5["official_test_id"]], (round5["label"] == "Critical").to_numpy()
    app = pd.read_csv(APP).set_index("official_test_id")
    serious = app["severity"].isin(["High", "Critical"]).to_numpy()
    whole = {name: int((says(rule, test.loc[app.index]) & serious).sum()) for name, rule in rules.items()}
    middle = says(rules["v6"], flows) & ~says(rules["v8"], flows) & high
    return {"earlier_610": earlier, "hint_alerts_in_the_earlier_610": {r: [int(critical[m & middle].sum()), int((m & middle).sum())]
                                                                      for r in v7.ROUNDS for m in [(rated["round"] == r).to_numpy()]},
            "round_5": {name: counts(says(rule, new), crit5) for name, rule in rules.items()},
            "official_test_file": {"flows": len(app), "called_critical": whole},
            "conditions": {"round_5_supported": reading == "supported", "precision_not_lower": earlier["v8"]["precision"] >= earlier["v6"]["precision"]},
            "adopted": reading == "supported" and earlier["v8"]["precision"] >= earlier["v6"]["precision"]}


def key() -> pd.DataFrame:
    return pd.read_csv(r5.r4.PACK / "PRIVATE_key.csv").set_index("case_id")


def rehearse() -> None:
    first, second, disputed = r5.r4.first_two()
    one, two = r5.r4.levels_of(first), r5.r4.levels_of(second)
    for answer in sorted({one[c] for c in disputed} | {two[c] for c in disputed}):
        table = key().assign(label=lambda t: [one[c] if one[c] == two[c] else answer for c in t.index])
        big = table[table["dbytes"] >= r5.CUT]
        result = judge(table, r5.reading(int((big["label"] == "Critical").sum()), len(big)))
        print("third person says", answer, "->", json.dumps(result, indent=None if answer == "High" else 1))


def decide() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already decided.")
    done = json.loads((ROUND5 / "summary.json").read_text(encoding="utf-8"))
    labels = pd.read_csv(ROUND5 / "per_case.csv").set_index("case_id")["label"].dropna()
    table = key().join(labels, how="inner")
    test = done["at_least_returned_bytes"][str(r5.CUT)]
    result = judge(table, test["reading"])
    summary = {"experiment": "critical_rule_v8", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"),
               "round_5_reading": test, "rule": INFORMATION, **result}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table.reset_index()[["official_test_id", "label"]].to_csv(OUT / "fifth_round_flows.csv", index=False)
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))
    if not result["adopted"]:
        raise SystemExit("Not adopted; no model or configuration was written.")
    write(result, test)


def write(result: dict, test: dict) -> None:
    old, new = result["earlier_610"]["v6"], result["earlier_610"]["v8"]
    checked = (f"Tested on 34 new alerts rated by people (round 5): {test['critical']} of {test['alerts']} alerts with at least {r5.CUT:,} returned bytes were rated "
               f"Critical (95% interval {test['wilson_95'][0]:.0%} to {test['wilson_95'][1]:.0%}). On the 610 earlier ratings {new['right']} of its {new['called']} Critical calls are "
               f"right (rule of v6: {old['right']} of {old['called']}), and it finds {new['right']} of the {new['critical']} Critical alerts (v6: {old['right']}). "
               "The others stay High with a hint")
    MODEL.mkdir(parents=True)
    (MODEL / "metadata.json").write_text(json.dumps({**INFORMATION, "tested_on": "34 new alerts of severity round 5 with independent human labels",
        "built_by": "scripts/select_critical_rule_v8.py", "results": "results/critical_rule_v8/summary.json"}, indent=2), encoding="utf-8")
    risk = json.loads((ROOT / "configs/flow_risk_v6.json").read_text(encoding="utf-8"))
    risk |= {"config_id": "flow_risk_v8", "supersedes": "configs/flow_risk_v6.json (kept for reproduction; same formula and level model, looser rule for Critical)",
             "status": risk["status"].replace("Since v6 a rule learned from 530 rated alerts decides", "Since v8 a stricter rule, tested on 34 new alerts, decides")}
    risk["severity_level"] |= {
        "critical_rule": f"High becomes Critical when the session was open or completed (state CON or FIN) on http, ftp, ftp-data, smtp, pop3 or ssh and the server returned at least {r5.CUT:,} bytes",
        "critical_rule_dir": "models/critical_rule_v8", "critical_rule_chosen_by": "scripts/select_critical_rule_v8.py, results/critical_rule_v8/summary.json",
        "critical_rule_validation": checked}
    (ROOT / RISK).write_text(json.dumps(risk, indent=2), encoding="utf-8")
    pipeline = json.loads((ROOT / "configs/flow_pipeline_v7.json").read_text(encoding="utf-8"))
    whole = result["official_test_file"]["called_critical"]
    changes = {"changes_from_v7": [f"Severity: a stricter rule decides which High alerts become Critical (models/critical_rule_v8, {RISK}). {checked}. On the official test file "
                                   f"it marks {whole['v8']} flows Critical instead of {whole['v6']}. Classifier, level model, retrieval, prompts and decision are unchanged."]}
    pipeline = {"pipeline_version": "flow_triage_v8", "generation_pipeline_version": pipeline["generation_pipeline_version"], **changes,
                **{k: v for k, v in pipeline.items() if k not in ("pipeline_version", "generation_pipeline_version")}}
    pipeline["artifacts"] |= {"risk_config": RISK, "critical_rule": "models/critical_rule_v8/metadata.json"}
    (ROOT / PIPELINE).write_text(json.dumps(pipeline, indent=1), encoding="utf-8")
    print("wrote", MODEL, RISK, PIPELINE)


if __name__ == "__main__":
    actions = {"rehearse": rehearse, "decide": decide}
    if ACTION not in actions:
        raise SystemExit(__doc__)
    actions[ACTION]()
