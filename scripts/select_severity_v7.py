"""Do the 160 newest ratings improve the severity levels and the rule for Critical? (26 Dec 2026)

Why: the level model of the app learned from 450 ratings and its rule for Critical from 530. Round 4 has added 80 more. On those
80 the rule called 38 alerts Critical and people agreed on 1, so its cut-off (100,000 returned bytes) is too loose.

Ratings  610 UNSW-NB15 alerts with a complete human label, used as given: 300 (main), 150 (later), 80 (round 3), 80 (round 4).
         Round 5 has not been rated. Nothing here uses the official test file's own categories.
Known    I had looked at round 4 and at how the Critical labels relate to the returned bytes before writing this plan (that is how
before   round 5 was chosen). The cut-off is therefore chosen again inside every training part, and round 5 is the real test.

Part 1   Level model (Low / Medium / High+). The kind of model stays (extremely randomised trees of select_severity_model_v4.py).
         Stratified 5-fold, 10 repeats over the 610, strata = level and round. In each fold: learn from the training alerts of the
         first two rounds only (what the app does), or from all training alerts. Both score the same held-out alerts.
Part 2   Rule for Critical among alerts at level High. Level of each alert: one its model did not learn from (as in v6; the app's
         saved level for rounds 3 and 4). Candidates, fitted on the training part:
           bytes    attack-type evidence as in v6 (state FIN or CON, service http, ftp, ftp-data, smtp, pop3, ssh) and at least d
                    returned bytes; d from 50,000 to 2,000,000 (13 log steps)
           bytes+   the same, or an FTP login with at least e returned bytes (e = 0 as in v6, or never)
           forest   extremely randomised trees learned from the alerts rated High or Critical, probability at least 0.5
         An inner 5-fold run picks the candidate by Critical F1. Same outer folds.
Against  the rule of the app (v6: FIN, 100,000 bytes or an FTP login), which has already seen 530 of these ratings.
Adoption each part on its own: the paired-bootstrap 95% interval of the gain (part 1: macro-F1 on three levels; part 2: Critical F1)
         lies above 0. 2,000 draws over alerts.
Final    fitted on all 610. The cross-validated score is not an independent test; round 5 is, for Critical.

Usage: python scripts/select_severity_v7.py   -> results/severity_v7/, and models/flow_severity_v7/, models/critical_rule_v7/ if adopted
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
sys.argv += [] if "--version" in sys.argv else ["--version", "v5"]
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import select_critical_rule_v6 as v6  # noqa: E402
import select_severity_model_v4 as v5  # noqa: E402

OUT, LEVEL_MODEL, RULE_MODEL = ROOT / "results/severity_v7", ROOT / "models/flow_severity_v7", ROOT / "models/critical_rule_v7"
FOURTH = ROOT / "results/human_study_v1/severity_round4/per_case.csv"
FOURTH_KEY, FOURTH_FLOWS = ROOT / "data/human_study_v1/severity_round4/PRIVATE_key.csv", OUT / "fourth_round_flows.csv"
GRID = np.round(np.logspace(np.log10(50_000), np.log10(2_000_000), 13), -3).astype(int)
RULES = ("bytes", "bytes+", "forest")
FOLDS, REPEATS, SEED, DRAWS = 5, 10, 20261226, 2000
ROUNDS = ("main 300", "later 150", "third 80", "fourth 80")


def table() -> pd.DataFrame:
    first = v6.table()
    fourth = pd.read_csv(FOURTH).set_index("case_id")
    saved = pd.read_csv(FOURTH_KEY) if FOURTH_KEY.is_file() else pd.read_csv(FOURTH_FLOWS)
    flow = saved.set_index("case_id").loc[fourth.index, "official_test_id"].astype(int)
    out = pd.concat([first, pd.DataFrame({"label": fourth["label"], "round": "fourth 80", "flow": flow,
                                          "level": fourth["pred_app_v6"].replace({"Critical": "High"})})])
    if len(out) != 610 or out["flow"].duplicated().any() or not out["label"].isin(v6.LEVELS4).all():
        raise RuntimeError("Expected 610 different alerts with a complete label")
    return out


def trees(seed: int = 0, jobs: int = 1) -> ExtraTreesClassifier:
    return ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=jobs)


def open_session(flows: pd.DataFrame) -> np.ndarray:
    return (flows["state"].isin(("FIN", "CON")) & flows["service"].isin(v6.SERVICES)).to_numpy()


def says(rule: str, fitted, flows: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    if rule == "v6":
        return v6.rubric(flows, 100_000)
    if rule == "forest":
        return fitted.predict_proba(rows)[:, list(fitted.classes_).index(True)] >= 0.5
    big = open_session(flows) & (flows["dbytes"].to_numpy(float) >= fitted)
    return big | (open_session(flows) & (flows["is_ftp_login"].to_numpy(float) >= 1)) if rule == "bytes+" else big


def learn(rule: str, d: dict, train: np.ndarray):
    if rule == "forest":
        serious = train[d["y4"][train] >= 2]
        return trees().fit(d["rows"][serious], d["y4"][serious] == 3)
    high = train[d["high"][train]]
    scores = [v6.f1(d["y4"][high] == 3, says(rule, g, d["flows"].iloc[high], d["rows"][high])) for g in GRID]
    return int(GRID[len(GRID) - 1 - int(np.argmax(scores[::-1]))])


def pick(d: dict, train: np.ndarray, seed: int) -> tuple[str, dict[str, float]]:
    said = {r: np.zeros(len(train), bool) for r in RULES}
    for a, b in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(train, d["y4"][train] == 3):
        for r in RULES:
            said[r][b] = says(r, learn(r, d, train[a]), d["flows"].iloc[train[b]], d["rows"][train[b]]) & d["high"][train[b]]
    scores = {r: v6.f1(d["y4"][train] == 3, said[r]) for r in RULES}
    return max(RULES, key=lambda r: (scores[r], -RULES.index(r))), scores


def fold(i: int, train: np.ndarray, test: np.ndarray, d: dict) -> dict:
    old = train[d["old"][train]]
    level = {"first_450": trees().fit(d["rows"][old], d["y3"][old]).predict(d["rows"][test]),
             "all_610": trees().fit(d["rows"][train], d["y3"][train]).predict(d["rows"][test])}
    best, _ = pick(d, train, SEED + i)
    critical = {r: says(r, None if r == "v6" else learn(r, d, train), d["flows"].iloc[test], d["rows"][test]) & d["high"][test]
                for r in ("v6", *RULES)}
    return {"repeat": i // FOLDS, "test": test, "level": level, "critical": {**critical, "chosen_inside": critical[best]}, "picked": best}


def span(v: np.ndarray) -> dict:
    return {"mean": float(np.mean(v)), "ci95": np.percentile(v, [2.5, 97.5]).tolist()}


def main() -> None:
    if OUT.joinpath("summary.json").exists():
        raise SystemExit("Already run.")
    rated = table()
    flows = pd.read_csv(cv.TEST, low_memory=False).set_index("id").loc[rated["flow"]]
    _, rows, names, _ = v5.inputs(flows, v5.NEW)
    y4 = rated["label"].map(v6.LEVELS4.index).to_numpy()
    d = {"flows": flows.reset_index(), "rows": rows, "y4": y4, "y3": np.minimum(y4, 2), "high": (rated["level"] == "High").to_numpy(),
         "old": rated["round"].isin(ROUNDS[:2]).to_numpy()}
    strata = d["y3"] * 4 + rated["round"].map(ROUNDS.index).to_numpy()
    counts = np.bincount(strata, minlength=12)
    strata = np.where(counts[strata] < FOLDS, d["y3"] * 4, strata)  # very small groups join the first round's stratum
    splits = [(r * FOLDS + k, a, b) for r in range(REPEATS)
              for k, (a, b) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED + r).split(rows, strata))]
    done = Parallel(n_jobs=6)(delayed(fold)(i, a, b, d) for i, a, b in splits)
    level = {k: np.zeros((REPEATS, 610), int) for k in ("first_450", "all_610")}
    critical = {k: np.zeros((REPEATS, 610), bool) for k in ("v6", *RULES, "chosen_inside")}
    for f in done:
        for k in level:
            level[k][f["repeat"], f["test"]] = f["level"][k]
        for k in critical:
            critical[k][f["repeat"], f["test"]] = f["critical"][k]

    sample = np.random.default_rng(SEED).integers(0, 610, (DRAWS, 610))
    boot = {k: np.mean([cv.macro_f1(d["y3"], z, sample) for z in v], axis=0) for k, v in level.items()}
    truth = y4 == 3
    boot_c = {k: np.mean([[v6.f1(truth[s], z[s]) for s in sample] for z in (v if k in ("forest", "chosen_inside") else v)], axis=0)
              for k, v in critical.items()}
    masks = {"all": np.ones(610, bool), **{n: (rated["round"] == n).to_numpy() for n in ROUNDS}}
    levels = {k: {n: {key: value for key, value in v5.measures(d["y3"][m], [z[m] for z in v]).items() if key != "confusion_rows_truth"}
                  for n, m in masks.items()} | {"macro_f1_ci95": span(boot[k])["ci95"]} for k, v in level.items()}
    rules = {k: {"critical_f1": float(np.mean([v6.f1(truth, z) for z in v])), "critical_f1_ci95": span(boot_c[k])["ci95"],
                 "recall": float(np.mean([(z & truth).sum() / truth.sum() for z in v])),
                 "precision": float(np.mean([(z & truth).sum() / max(z.sum(), 1) for z in v])),
                 "said": float(np.mean([z.sum() for z in v])),
                 "by_round_hits_said_true": {n: [float(np.mean([(z & truth & m).sum() for z in v])), float(np.mean([(z & m).sum() for z in v])),
                                                 int((truth & m).sum())] for n, m in masks.items()}} for k, v in critical.items()}
    gain_level, gain_rule = span(boot["all_610"] - boot["first_450"]), span(boot_c["chosen_inside"] - boot_c["v6"])
    final, inner = pick(d, np.arange(610), SEED)
    fitted = learn(final, d, np.arange(610))
    settings = {r: learn(r, d, np.arange(610)) for r in ("bytes", "bytes+")}
    app = pd.read_csv(ROOT / "results/analyst_workload_v1/per_flow.csv.gz").set_index("official_test_id")
    every = pd.read_csv(cv.TEST, low_memory=False).set_index("id").loc[app.index]
    at_high = app["severity"].isin(["High", "Critical"]).to_numpy()
    whole = {"flows": len(app), "critical_v6": int((at_high & v6.rubric(every, 100_000)).sum())}
    if final != "forest":
        whole["critical_v7"] = int((at_high & says(final, fitted, every, np.empty(0))).sum())
    summary = {"experiment": "severity_v7", "plan": __doc__, "alerts": 610,
               "labels": {n: rated[rated["round"] == n]["label"].value_counts().reindex(v6.LEVELS4, fill_value=0).astype(int).to_dict() for n in ROUNDS},
               "levels": levels, "gain_levels": gain_level, "adopt_levels": gain_level["ci95"][0] > 0,
               "critical": rules, "gain_critical_f1": gain_rule, "adopt_critical": gain_rule["ci95"][0] > 0,
               "picked_inside": pd.Series([f["picked"] for f in done]).value_counts().to_dict(), "final_rule": final,
               "final_setting": None if final == "forest" else fitted, "settings_on_all": settings, "final_choice_scores": inner,
               "official_test_file": whole}
    OUT.mkdir(parents=True, exist_ok=True)
    if FOURTH_KEY.is_file():
        rated[rated["round"] == "fourth 80"]["flow"].rename("official_test_id").rename_axis("case_id").to_csv(FOURTH_FLOWS)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.DataFrame({"case_id": rated.index, "round": rated["round"], "label": rated["label"],
                  "level_first_450": [v5.LEVELS[i] for i in level["first_450"][0]], "level_all_610": [v5.LEVELS[i] for i in level["all_610"][0]],
                  **{f"critical_{k}": v[0].astype(int) for k, v in critical.items()}}).to_csv(OUT / "held_out.csv", index=False)
    for k, v in levels.items():
        print(k, {n: (round(v[n]["macro_f1"]["mean"], 3), round(v[n]["accuracy"]["mean"], 3), round(v[n]["serious_caught"]["mean"], 3)) for n in masks})
    print(json.dumps({k: summary[k] for k in ("labels", "gain_levels", "adopt_levels", "critical", "gain_critical_f1", "adopt_critical", "picked_inside",
                                              "final_rule", "final_setting", "settings_on_all", "final_choice_scores", "official_test_file")}, default=float))
    if summary["adopt_levels"]:
        LEVEL_MODEL.mkdir(parents=True)
        joblib.dump([trees().fit(rows, d["y3"])], LEVEL_MODEL / "model.joblib", compress=3)
        (LEVEL_MODEL / "metadata.json").write_text(json.dumps({
            "artifact": "model.joblib", "artifact_sha256": cv.sha256(LEVEL_MODEL / "model.joblib"), "levels": list(v5.LEVELS), "fields": names,
            "candidate": "extra", "trained_on": "610 alerts with independent human severity labels (300, 150, 80 and 80), used as given",
            "classifier": v5.NEW.relative_to(ROOT).as_posix(), "classifier_sha256": cv.sha256(v5.NEW / "classifier.joblib"),
            "built_by": "scripts/select_severity_v7.py", "results": "results/severity_v7/summary.json"}, indent=2), encoding="utf-8")
    if summary["adopt_critical"]:
        RULE_MODEL.mkdir(parents=True)
        information = {"rule": "rubric" if final != "forest" else "forest", "setting": None if final == "forest" else float(fitted),
                       "services": list(v6.SERVICES), "states": ["FIN", "CON"], "ftp_login_is_enough": final == "bytes+",
                       "trained_on": "610 alerts with independent human severity labels (300, 150, 80 and 80), used as given",
                       "built_by": "scripts/select_severity_v7.py", "results": "results/severity_v7/summary.json"}
        if final == "forest":
            joblib.dump(fitted, RULE_MODEL / "model.joblib", compress=3)
            information |= {"artifact": "model.joblib", "artifact_sha256": cv.sha256(RULE_MODEL / "model.joblib"), "fields": names}
        (RULE_MODEL / "metadata.json").write_text(json.dumps(information, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
