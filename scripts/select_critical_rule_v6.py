"""When should a High alert become Critical? A rule learned from 530 human ratings (22 Dec 2026).

Why: the app turns High into Critical when R(x) is at least 0.75, a cut-off from the synopsis that was never validated. On the
80 alerts of the third severity round (results/human_study_v1/severity_critical80), which no model had seen, the reviewers
rated 11 alerts Critical and the app called none of them Critical (all 11 were High).

Ratings  All 530 alerts with a complete human label: 300 (main round), 150 (later round) and 80 (third round). Used as given.
         Critical: 3 + 1 + 11 = 15 alerts.
Levels   The model of pipeline v5 (models/flow_severity_v5) gives Low, Medium or High and is not changed here. This plan only
         decides which High alerts become Critical. Its level for each rated alert is one it did not learn from: for the 450
         alerts the majority of its 10 cross-validated repeats (results/severity_model_v5/held_out_levels.csv; a tie goes to
         the first repeat), for the 80 the
         level the app gave (the model never saw them).
Rules    old     R(x) >= 0.75 (the app until now)
(fixed   risk    R(x) >= t; t from 0.50 to 0.80 in steps of 0.01
before          the best Critical F1 among the training alerts at level High
the run) rubric  the reviewers' guide: "exploitation or payload with a completed session and data returned on an important
                 service". Connection state FIN, service http, ftp, ftp-data, smtp, pop3 or ssh, and the server returned at least
                 d bytes or there was an FTP login; d from 10 values between 1,000 and 1,000,000 (log steps), chosen as for risk
         forest  extremely randomised trees (500 trees, at least 2 alerts per leaf, balanced) on the inputs of the level model,
                 learned from the training alerts rated High or Critical; Critical if its probability is at least 0.5
Score    Stratified 5-fold, 10 repeats over the 530 alerts, seed 20261222, strata = the four levels. In each training part an
         inner 5-fold run picks risk, rubric or forest by Critical F1 ("chosen inside"). Measures: Critical recall, precision
         and F1 over all 530, four-level macro-F1. Paired bootstrap over alerts, 2,000 draws, for the F1 gain over old.
Adoption The chosen-inside rule replaces old if its Critical F1 gain has a 95% interval above 0.
Final    The rule picked by the inner run on all 530, fitted on all 530. This is a cross-validated score, not an independent
         test: no unused ratings remain.

Usage: python scripts/select_critical_rule_v6.py   -> results/critical_rule_v6/, models/critical_rule_v6/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
sys.argv += [] if "--version" in sys.argv else ["--version", "v5"]  # the inputs of the v5 level model
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import select_severity_model_v4 as v5  # noqa: E402

OUT, MODEL = ROOT / "results/critical_rule_v6", ROOT / "models/critical_rule_v6"
RATED450, HELD = ROOT / "results/severity_model_v5/rated_alerts.csv", ROOT / "results/severity_model_v5/held_out_levels.csv"
THIRD = ROOT / "results/human_study_v1/severity_critical80/per_case.csv"
THIRD_KEY = ROOT / "data/human_study_v1/severity_critical80/PRIVATE_key.csv"
THIRD_FLOWS = ROOT / "results/critical_rule_v6/third_round_flows.csv"  # saved on the first run, because the key is not in git
LEVELS4 = ("Low", "Medium", "High", "Critical")
SERVICES = ("http", "ftp", "ftp-data", "smtp", "pop3", "ssh")
RISK_GRID, BYTES_GRID = np.round(np.arange(0.50, 0.805, 0.01), 2), np.round(np.logspace(3, 6, 10)).astype(int)
OLD_CUT, FOLDS, REPEATS, SEED, DRAWS, JOBS = 0.75, 5, 10, 20261222, 2000, 4
RULES = ("risk", "rubric", "forest")


def table() -> pd.DataFrame:
    """530 rated alerts: case, round, final label, flow number in the official test file and the level model's held-out level."""
    first = pd.read_csv(RATED450).set_index("case_id")
    held = pd.read_csv(HELD).set_index("case_id").loc[first.index]
    votes = held[[c for c in held if c.startswith("held_out_repeat_")]]
    first["level"] = votes.apply(_majority, axis=1)
    third = pd.read_csv(THIRD).set_index("case_id")
    if THIRD_KEY.is_file():
        flows = pd.read_csv(THIRD_KEY).set_index("case_id").loc[third.index, "official_test_id"].astype(int)
    else:
        flows = pd.read_csv(THIRD_FLOWS).set_index("case_id").loc[third.index, "flow"]
    third = pd.DataFrame({"label": third["label"], "round": "third 80", "flow": flows,
                          "level": third["pred_app"].replace({"Critical": "High"})})
    out = pd.concat([first, third])
    if len(out) != 530 or out["flow"].duplicated().any() or not out["label"].isin(LEVELS4).all():
        raise RuntimeError("Expected 530 different alerts with a complete label")
    return out


def _majority(votes: pd.Series) -> str:
    """The most frequent level of the 10 repeats; on a tie, the level of the first repeat if it is among the most frequent."""
    count = votes.value_counts()
    best = list(count[count == count.max()].index)
    return votes.iloc[0] if votes.iloc[0] in best else sorted(best)[0]


def rubric(flows: pd.DataFrame, least: int) -> np.ndarray:
    returned = (flows["dbytes"].to_numpy(float) >= least) | (flows["is_ftp_login"].to_numpy(float) >= 1)
    return (flows["state"].eq("FIN") & flows["service"].isin(SERVICES)).to_numpy() & returned


def best_cut(grid, makes, y4: np.ndarray, high: np.ndarray):
    """The grid value with the best Critical F1 among the alerts at level High; ties go to the stricter value."""
    scores = [f1(y4[high] == 3, makes(g)[high]) for g in grid]
    return grid[len(scores) - 1 - int(np.argmax(scores[::-1]))]


def f1(truth: np.ndarray, said: np.ndarray) -> float:
    hit = int((truth & said).sum())
    return 0.0 if hit == 0 else 2 * hit / (int(truth.sum()) + int(said.sum()))


def forest() -> ExtraTreesClassifier:
    return ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", random_state=0, n_jobs=JOBS)


def fit(rule: str, d: dict, train: np.ndarray):
    """Fit ``rule`` on the ``train`` alerts; returns what is needed to apply it."""
    high = d["high"][train]
    if rule == "risk":
        return best_cut(RISK_GRID, lambda t: d["score"][train] >= t, d["y4"][train], high)
    if rule == "rubric":
        return best_cut(BYTES_GRID, lambda b: rubric(d["flows"].iloc[train], b), d["y4"][train], high)
    serious = train[d["y4"][train] >= 2]
    return forest().fit(d["rows"][serious], d["y4"][serious] == 3)


def apply(rule: str, fitted, d: dict, test: np.ndarray) -> np.ndarray:
    """True where a test alert becomes Critical (only alerts at level High can)."""
    if rule == "old":
        said = d["score"][test] >= OLD_CUT
    elif rule == "risk":
        said = d["score"][test] >= fitted
    elif rule == "rubric":
        said = rubric(d["flows"].iloc[test], fitted)
    else:
        said = fitted.predict_proba(d["rows"][test])[:, list(fitted.classes_).index(True)] >= 0.5
    return said & d["high"][test]


def pick(d: dict, train: np.ndarray, seed: int) -> tuple[str, dict[str, float]]:
    said = {r: np.zeros(len(train), bool) for r in RULES}
    for inner_train, inner_test in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(train, d["y4"][train]):
        for r in RULES:
            said[r][inner_test] = apply(r, fit(r, d, train[inner_train]), d, train[inner_test])
    scores = {r: f1(d["y4"][train] == 3, said[r]) for r in RULES}
    return max(RULES, key=lambda r: (scores[r], -RULES.index(r))), scores


def levels(d: dict, critical: np.ndarray) -> np.ndarray:
    return np.where(critical, 3, d["level3"])


def measures(y4: np.ndarray, runs: list[np.ndarray]) -> dict:
    full = cv.report(y4, runs, LEVELS4)
    crit = [(z == 3) for z in runs]
    hit = [int((c & (y4 == 3)).sum()) for c in crit]
    return {"critical_recall": float(np.mean(hit)) / int((y4 == 3).sum()),
            "critical_precision": float(np.mean([h / max(int(c.sum()), 1) for h, c in zip(hit, crit)])),
            "critical_f1": float(np.mean([f1(y4 == 3, c) for c in crit])),
            "said_critical": float(np.mean([int(c.sum()) for c in crit])),
            "macro_f1_four_levels": full["macro_f1"]["mean"], "accuracy_four_levels": full["accuracy"]["mean"]}


def main() -> None:
    if OUT.joinpath("summary.json").exists() or MODEL.exists():
        raise SystemExit("Already run.")
    rated = table()
    flows = pd.read_csv(cv.TEST, low_memory=False).set_index("id").loc[rated["flow"]]
    _, rows, names, score = v5.inputs(flows, v5.NEW)
    y4 = rated["label"].map(LEVELS4.index).to_numpy()
    level3 = rated["level"].map(LEVELS4.index).to_numpy()
    d = {"flows": flows.reset_index(), "rows": rows, "score": score, "y4": y4, "level3": level3, "high": level3 == 2}
    third = (rated["round"] == "third 80").to_numpy()
    app = pd.read_csv(ROOT / "results/analyst_workload_v1/per_flow.csv.gz").set_index("official_test_id")
    gap = np.abs(app.loc[rated["flow"][third], "risk_score"].to_numpy() - score[third]).max()
    if gap > 1e-6:
        raise RuntimeError(f"R(x) here differs from the app's saved R(x) by {gap}")

    runs = {r: [np.zeros(len(y4), int) for _ in range(REPEATS)] for r in ("old", *RULES, "chosen_inside")}
    picked = []
    for i, (train, test) in enumerate(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(rows, y4)):
        best, _ = pick(d, train, SEED + i)
        picked.append(best)
        for r in ("old", *RULES):
            z = levels(d, np.zeros(len(y4), bool))[test].copy()
            z[apply(r, None if r == "old" else fit(r, d, train), d, test)] = 3
            runs[r][i // FOLDS][test] = z
            if r == best:
                runs["chosen_inside"][i // FOLDS][test] = z
        print(i + 1, "of", FOLDS * REPEATS, "picked", best, flush=True)

    sample = np.random.default_rng(SEED).integers(0, len(y4), (DRAWS, len(y4)))
    boot = {k: np.mean([[f1(y4[s] == 3, z[s] == 3) for s in sample] for z in v], axis=0) for k, v in runs.items()}
    span = lambda v: {"mean": float(np.mean(v)), "ci95": np.percentile(v, [2.5, 97.5]).tolist()}  # noqa: E731
    gain = span(boot["chosen_inside"] - boot["old"])
    adopt = gain["ci95"][0] > 0
    results = {k: {**measures(y4, v), "critical_f1_ci95": span(boot[k])["ci95"],
                   "by_round": {n: measures(y4[m], [z[m] for z in v]) for n in ("main 300", "later 150", "third 80")
                                for m in [(rated["round"] == n).to_numpy()]}} for k, v in runs.items()}
    final, inner = pick(d, np.arange(len(y4)), SEED)
    fitted = fit(final, d, np.arange(len(y4)))

    # What the rule does on the whole official test file, with the app's saved levels and R(x).
    every = pd.read_csv(cv.TEST, low_memory=False).set_index("id").loc[app.index]
    high = (app["severity"].isin(["High", "Critical"])).to_numpy()
    if final == "risk":
        new_crit = high & (app["risk_score"].to_numpy() >= fitted)
    elif final == "rubric":
        new_crit = high & rubric(every.reset_index(), fitted)
    else:
        _, all_rows, _, _ = v5.inputs(every, v5.NEW)
        new_crit = high & (fitted.predict_proba(all_rows)[:, list(fitted.classes_).index(True)] >= 0.5)
    whole = {"flows": len(app), "critical_until_now": int((app["severity"] == "Critical").sum()), "critical_with_new_rule": int(new_crit.sum()),
             "by_dataset_category": pd.Series(new_crit, index=every.index).groupby(every["attack_cat"].to_numpy()).sum().astype(int).to_dict()}

    summary = {"experiment": "critical_rule_v6", "plan": __doc__, "alerts": len(y4),
               "labels": {n: rated[rated["round"] == n]["label"].value_counts().reindex(LEVELS4, fill_value=0).astype(int).to_dict()
                          for n in ("main 300", "later 150", "third 80")},
               "level_model_high": {"alerts_at_high": int(d["high"].sum()), "critical_among_them": int((d["high"] & (y4 == 3)).sum()),
                                    "critical_total": int((y4 == 3).sum())},
               "cross_validated": results, "picked_inside": {r: picked.count(r) for r in RULES}, "gain_over_old": gain,
               "adopted_by_the_rule": bool(adopt), "final_rule": final, "final_choice_scores": inner,
               "final_setting": None if final == "forest" else float(fitted), "whole_test_file": whole}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    if THIRD_KEY.is_file():
        rated[third][["flow"]].rename_axis("case_id").to_csv(THIRD_FLOWS)
    pd.DataFrame({"case_id": rated.index, "round": rated["round"], "label": rated["label"], "r_x": score.round(6),
                  "level_model": rated["level"], **{f"{r}_repeat_1": [LEVELS4[i] for i in runs[r][0]] for r in runs}}
                 ).to_csv(OUT / "held_out_levels.csv", index=False)
    for k, v in results.items():
        print(f"{k:14s} recall {v['critical_recall']:.3f} precision {v['critical_precision']:.3f} F1 {v['critical_f1']:.3f} "
              f"said {v['said_critical']:.1f} macro-F1(4) {v['macro_f1_four_levels']:.3f}")
    print(json.dumps({k: summary[k] for k in ("level_model_high", "picked_inside", "gain_over_old", "adopted_by_the_rule", "final_rule",
                                              "final_choice_scores", "final_setting", "whole_test_file")}, indent=1, default=float))
    if not adopt:
        raise SystemExit("No rule saved: the adoption rule was not met.")
    MODEL.mkdir(parents=True)
    information = {"rule": final, "setting": summary["final_setting"], "services": list(SERVICES), "state": "FIN",
                   "trained_on": "530 alerts with independent human severity labels (300, 150 and 80), used as given",
                   "built_by": "scripts/select_critical_rule_v6.py", "results": "results/critical_rule_v6/summary.json"}
    if final == "forest":
        joblib.dump(fitted.set_params(n_jobs=1), MODEL / "model.joblib", compress=3)
        information |= {"artifact": "model.joblib", "artifact_sha256": cv.sha256(MODEL / "model.joblib"), "fields": names}
    (MODEL / "metadata.json").write_text(json.dumps(information, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
