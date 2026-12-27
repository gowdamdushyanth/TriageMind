"""A lower limit for Critical where round 6 supports it (27 Dec 2026).

Why     The rule of v8 (at least 800,000 returned bytes) is right on new alerts, but it leaves most smaller Critical alerts at High.
        The rounds before contradicted each other below that limit, because the reviewers' guide had no clear border between High
        and Critical. Round 6 (scripts/severity_round6_v1.py) had one.
Decided The decision was fixed in the plan of round 6, before anybody rated it: if the group of 400,000 to 799,999 bytes is "supported",
before  the limit falls to 400,000 bytes for alerts that the app itself calls Exploits or Worms. Nothing is chosen here.
Rule    v9: level High, service http, ftp, ftp-data, smtp, pop3 or ssh, state FIN or CON, and at least 800,000 returned bytes, or at
        least 400,000 if the classifier's answer is Exploits or Worms. The hint for the other High alerts stays as in v8.
Reported    round 6 as the rule sees it (the app's own level and category), each reviewer alone, the earlier rounds (610 ratings and
            round 5) with the rules of v6, v8 and v9, and the number of Critical alerts on the whole official test file.
Limits      Written after round 6 was evaluated. The earlier rounds were rated with the guide without the border, so they answer
            another question about the same alerts; they are reported and do not decide. Round 6 holds only large replies: it shows how
            often such an alert is Critical, not how well people separate High from Critical in general.

Usage: python scripts/select_critical_rule_v9.py    once -> results/critical_rule_v9/ and, if supported, models/critical_rule_v9/,
                                                    configs/flow_risk_v9.json, configs/flow_pipeline_v9.json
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

OUT, MODEL = ROOT / "results/critical_rule_v9", ROOT / "models/critical_rule_v9"
ROUND6, FORMS = ROOT / "results/human_study_v1/severity_round6", ROOT / "data/human_study_v1/severity_round6"
ACTIONS = ROOT / "results/human_study_v1/grounding_actions_v1/summary.json"
RISK, PIPELINE = "configs/flow_risk_v9.json", "configs/flow_pipeline_v9.json"
LOWER = {"setting": 400_000.0, "categories": ["Exploits", "Worms"]}
INFORMATION = {**v8.INFORMATION, "lower": LOWER}
FIELDS = ["service", "state", "dbytes", "is_ftp_login"]


def rules() -> dict[str, CriticalRule]:
    services = v8.v6.SERVICES
    return {"v6": CriticalRule(100_000, services), "v8": CriticalRule(v8.r5.CUT, services, ("FIN", "CON"), login=False),
            "v9": CriticalRule(v8.r5.CUT, services, ("FIN", "CON"), login=False, lower=LOWER)}


def says(rule: CriticalRule, flows: pd.DataFrame, categories: list[str]):
    import numpy as np
    return np.asarray([rule.reason(f, c) is not None for f, c in zip(flows[FIELDS].to_dict("records"), categories)])


def round6(summary: dict) -> dict:
    """What the rule itself does on the medium group (levels and categories saved before the ratings), and each reviewer alone."""
    table = pd.read_csv(ROUND6 / "per_case.csv").set_index("case_id")
    predicted = pd.read_csv(FORMS / "PRIVATE_predictions.csv").set_index("case_id")["predicted_category"]
    medium = table[table["group"] == "medium"]
    called = medium[(medium["level"] == "High") & predicted[medium.index].isin(LOWER["categories"])]
    alone = {f"reviewer_{s}": {g: [int((r["severity"] == "Critical").sum()), len(r)] for g, ids in table.groupby("group").groups.items()
                               for r in [pd.read_csv(FORMS / f"returned/reviewer_{s}_round6.csv").set_index("case_id").reindex(ids).dropna(subset=["severity"])]}
             for s in (1, 2, 3)}
    right = int((called["label"] == "Critical").sum())
    return {"groups": summary["groups"], "medium_called_critical_by_v9": {"called": len(called), "right": right, "wilson_95": v8.r5.r4.wilson(right, len(called))},
            "medium_categories_of_the_app": predicted[medium.index].value_counts().to_dict(), "critical_of_rated_by_each_reviewer_alone": alone}


def earlier() -> dict:
    """The rules on the ratings made before the guide had the border."""
    test = pd.read_csv(v8.cv.TEST, low_memory=False).set_index("id")
    app = pd.read_csv(v8.APP).set_index("official_test_id")
    rated = v8.v7.table()[["label", "round", "flow", "level"]].reset_index(drop=True)
    fifth = pd.read_csv(ROOT / "results/critical_rule_v8/fifth_round_flows.csv").rename(columns={"official_test_id": "flow"})
    rated = pd.concat([rated, fifth.assign(round="round 5", level=app.loc[fifth["flow"], "severity"].replace("Critical", "High").to_numpy())], ignore_index=True)
    flows, high, critical = test.loc[rated["flow"]], (rated["level"] == "High").to_numpy(), (rated["label"] == "Critical").to_numpy()
    categories, out = app.loc[rated["flow"], "predicted"].tolist(), {}
    serious = app["severity"].isin(["High", "Critical"]).to_numpy()
    for name, rule in rules().items():
        called = says(rule, flows, categories) & high
        by_round = {r: v8.counts(called[m], critical[m]) for r in rated["round"].unique() for m in [(rated["round"] == r).to_numpy()]}
        first = (rated["round"] != "round 5").to_numpy()
        out[name] = {"earlier_610": v8.counts(called[first], critical[first]), "by_round": by_round,
                     "official_test_file": int((says(rule, test.loc[app.index], app["predicted"].tolist()) & serious).sum())}
    return out | {"official_test_flows": len(app)}


def main() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already decided.")
    done = json.loads((ROUND6 / "summary.json").read_text(encoding="utf-8"))
    adopted, sixth, before = done["groups"]["medium"]["reading"] == "supported", round6(done), earlier()
    tested = "81 new alerts of severity rounds 5 and 6 with independent human labels"
    summary = {"experiment": "critical_rule_v9", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "rule": INFORMATION,
               "tested_on": tested, "round_6": sixth, "earlier_rounds": before, "adopted": adopted}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))
    if not adopted:
        raise SystemExit("Not supported; no model or configuration was written.")
    write(summary)


def write(summary: dict) -> None:
    groups, before = summary["round_6"]["groups"], summary["earlier_rounds"]
    medium, strong, old, new = groups["medium"], groups["strong"], before["v8"]["earlier_610"], before["v9"]["earlier_610"]
    fifth = json.loads((ROOT / "results/critical_rule_v8/summary.json").read_text(encoding="utf-8"))["round_5_reading"]
    checked = (f"Tested on 81 new alerts rated by people. Round 5: {fifth['critical']} of {fifth['alerts']} alerts with at least 800,000 returned bytes were rated Critical. "
               f"Round 6, with a clear border between High and Critical in the guide: {strong['critical']} of {strong['alerts']} alerts with at least 1,000,000 bytes and "
               f"{medium['critical']} of {medium['alerts']} Exploits and Worms alerts with 400,000 to 799,999 bytes (95% interval {medium['wilson_95'][0]:.0%} to {medium['wilson_95'][1]:.0%}). "
               f"On the 610 ratings made before the guide had this border, {new['right']} of its {new['called']} Critical calls are right (rule of v8: {old['right']} of {old['called']}), "
               f"and it finds {new['right']} of the {new['critical']} Critical alerts (v8: {old['right']}). The others stay High with a hint")
    MODEL.mkdir(parents=True)
    (MODEL / "metadata.json").write_text(json.dumps({**INFORMATION, "tested_on": summary["tested_on"], "built_by": "scripts/select_critical_rule_v9.py",
                                                     "results": "results/critical_rule_v9/summary.json"}, indent=2), encoding="utf-8")
    risk = json.loads((ROOT / v8.RISK).read_text(encoding="utf-8"))
    risk |= {"config_id": "flow_risk_v9", "supersedes": f"{v8.RISK} (kept for reproduction; same formula and level model, one limit for Critical)",
             "status": risk["status"].replace("Since v8 a stricter rule, tested on 34 new alerts, decides", "Since v9 a rule tested on 81 new alerts decides")}
    # The status text of v8 is older than the rounds on new alerts. (Added after the run: only this sentence of the saved file was corrected.)
    old, new = ("This is not an independent test, because no unused ratings remain.", "This is not an independent test."), (
        "Not checked on another data set", "On two rounds of 80 new alerts, chosen to hold many serious ones, it found 48 of 51 and 55 of 56 serious alerts (macro-F1 0.58 and 0.64). "
        "This model was not tested on another network; a version that reads only shared fields reached macro-F1 0.72 on 80 rated ToN-IoT flows")
    for part in (risk, risk["severity_level"]):
        part["validation_status"] = part["validation_status"].replace(*old).replace(*new)
    risk["severity_level"] |= {
        "critical_rule": risk["severity_level"]["critical_rule"] + ", or at least 400,000 bytes if the classifier calls the alert Exploits or Worms",
        "critical_rule_dir": "models/critical_rule_v9", "critical_rule_chosen_by": "scripts/select_critical_rule_v9.py, results/critical_rule_v9/summary.json",
        "critical_rule_validation": checked}
    (ROOT / RISK).write_text(json.dumps(risk, indent=2), encoding="utf-8")
    pipeline, steps = json.loads((ROOT / v8.PIPELINE).read_text(encoding="utf-8")), json.loads(ACTIONS.read_text(encoding="utf-8"))
    if not steps["adoption"]["adopted"]:
        raise SystemExit("The prompt for recommended steps was not adopted.")
    rate = steps["rates"]
    changes = {"changes_from_v8": [
        f"Severity: a lower limit for Critical where new ratings support it (models/critical_rule_v9, {RISK}). {checked}. On the official test file it marks "
        f"{before['v9']['official_test_file']} flows Critical instead of {before['v8']['official_test_file']}. Classifier, level model, retrieval and decision are unchanged.",
        "Gemini (optional), network alerts only: the prompt has the strict evidence rules and the rules for recommended steps (src/ai/prompt_builder_v2.py). On the same 60 alerts, judged in the "
        f"same sitting, people rejected {rate['new']['unsupported']} of {rate['new']['steps']} steps with them and {rate['old']['unsupported']} of {rate['old']['steps']} with the strict evidence rules "
        "alone (results/human_study_v1/grounding_actions_v1). All conditions fixed beforehand were met. The prompt recommends fewer steps. Typed incidents keep the first prompt, because it was not tested there."]}
    pipeline = {"pipeline_version": "flow_triage_v9", "generation_pipeline_version": pipeline["generation_pipeline_version"], **changes,
                **{k: v for k, v in pipeline.items() if k not in ("pipeline_version", "generation_pipeline_version")}, "strict_evidence": True, "reasoned_actions": True}
    pipeline["artifacts"] |= {"risk_config": RISK, "critical_rule": "models/critical_rule_v9/metadata.json"}
    (ROOT / PIPELINE).write_text(json.dumps(pipeline, indent=1), encoding="utf-8")
    print("wrote", MODEL, RISK, PIPELINE)


if __name__ == "__main__":
    main()
