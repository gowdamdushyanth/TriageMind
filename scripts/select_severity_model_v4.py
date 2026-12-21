"""Better severity levels: should the level come from a model trained on people's ratings instead of the formula? (20 Dec 2026)

Why: on 150 new alerts the app's formula (v3) caught 13 of 23 serious ones. A formula with five weights and two cut-offs may be
too simple for what reviewers look at.

Ratings  All 450 complete human labels: 300 from the main round and 150 from the later round. They are used as given.
         The inputs use the new classifier (models/unsw_nb15_blend_v2). The models never see the data set's own category.
Known    Before this plan was written I had compared several model types on the same 450 ratings. So the choice itself is
before   repeated inside every training part (nested cross-validation), and the score includes the effect of choosing.
Levels   Low / Medium / High+ (High and Critical together: only 4 alerts are Critical).

Plan
  Candidates  refit     R(x) with weights and cut-offs searched again (grid of cv.JointSearch, macro-F1)
              logistic  class-weighted logistic regression, C 0.05, on all fields
              forest    random forest, 500 trees, at least 3 alerts per leaf, class-weighted
              extra     extremely randomised trees, 500 trees, at least 2 alerts per leaf, class-weighted
              mix       average of forest and extra
  Score       stratified 5-fold, 10 repeats, seed 20261220, strata = level and round. In each training part an inner 5-fold run
              picks the candidate with the highest macro-F1; that one is fitted and scores the held-out part.
  Against     v3 as the app had it (old classifier), and v3 with the new classifier. v3 was fitted on 237 of these alerts, so its
              score is, if anything, too good. Paired bootstrap over alerts, 2,000 draws.
  Adoption    macro-F1 higher than v3 with a 95% interval above 0, and more serious alerts caught.
  Round test  harder check, reported whatever it shows: learn from one round, score the other.
  Final       the candidate picked by the inner rule on all 450, fitted on all 450. No unseen ratings remain, so the
              cross-validated score is the one to quote, and it is not an independent test.

Usage: python scripts/select_severity_model_v4.py                 -> results/severity_model_v4/, models/flow_severity_v4/
       python scripts/select_severity_model_v4.py --version v5    -> the same plan with the classifier of pipeline v5 (21 Dec 2026):
                                                                     results/severity_model_v5/, models/flow_severity_v5/
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import severity_fresh150_v1 as fresh  # noqa: E402
from src.risk.flow_components import FlowRiskScorer, load_bounds, load_flow_risk_config  # noqa: E402
from src.risk.severity_model import LEVELS, build_row, field_names  # noqa: E402

VERSION = "v5" if "--version" in sys.argv and sys.argv[sys.argv.index("--version") + 1] == "v5" else "v4"
OUT, MODEL = ROOT / f"results/severity_model_{VERSION}", ROOT / f"models/flow_severity_{VERSION}"
RATED = ROOT / "results/severity_model_v5/rated_alerts.csv"  # the 450 ratings, the same for both versions
OLD, NEW = ROOT / "models/unsw_nb15_multiclass_calibrated_v1", ROOT / f"models/unsw_nb15_blend_{dict(v4='v2', v5='v3')[VERSION]}"
FOLDS, REPEATS, SEED, DRAWS, JOBS = 5, 10, 20261220, 2000, 4
CANDIDATES = ("refit", "logistic", "forest", "extra", "mix")


def labels() -> pd.DataFrame:
    """The 450 rated alerts: label, round and the number of the flow in the official test file. The returned forms are not in git,
    so on another computer the table saved with the results is used."""
    if not cv.KEY.is_file():
        return pd.read_csv(RATED).set_index("case_id")
    main, _ = cv.load()
    main_key = pd.read_csv(cv.KEY).set_index("case_id").loc[main.index]
    later = pd.read_csv(fresh.OUT / "per_case.csv").set_index("case_id")
    table = pd.concat([
        pd.DataFrame({"label": main["label"], "round": "main 300", "flow": main_key["official_test_id"].astype(int)}),
        pd.DataFrame({"label": later["label"], "round": "later 150", "flow": fresh.key().loc[later.index, "official_test_id"].astype(int)})])
    if len(table) != 450 or table["flow"].duplicated().any() or not table["label"].isin(cv.SEVERITY_ORDER).all():
        raise RuntimeError("Expected 450 different alerts with a complete label")
    return table


def inputs(flows: pd.DataFrame, artifact: Path) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Formula parts, model input, field names and R(x) of v3, with the classifier stored in ``artifact``."""
    information = json.loads((artifact / "metadata.json").read_text(encoding="utf-8"))
    columns, classes = information["feature_columns"], information["classes"]
    p = joblib.load(artifact / information["artifact"]).predict_proba(flows[columns])
    scorer = FlowRiskScorer(load_bounds(cv.BOUNDS), load_flow_risk_config(fresh.RISK["v3"]))
    names, parts, rows, score = field_names(columns, classes), [], [], []
    for flow, q in zip(flows[columns].to_dict("records"), p):
        chances = dict(zip(classes, map(float, q)))
        risk = scorer.assess(flow, chances)
        parts.append([risk.components[n] for n in cv.NAMES])
        rows.append(build_row(flow, chances, risk.components, names))
        score.append(risk.score)
    return np.asarray(parts), np.asarray(rows), names, np.asarray(score)


def forests(name: str) -> list:
    shared = {"n_estimators": 500, "random_state": 0, "n_jobs": JOBS}
    forest = RandomForestClassifier(min_samples_leaf=3, class_weight="balanced_subsample", **shared)
    extra = ExtraTreesClassifier(min_samples_leaf=2, class_weight="balanced", **shared)
    return {"forest": [forest], "extra": [extra], "mix": [forest, extra]}[name]


def answers(parts: np.ndarray, rows: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, wanted) -> dict[str, np.ndarray]:
    """Levels for the ``test`` alerts from every wanted candidate fitted on the ``train`` alerts."""
    out, chances = {}, {}
    if "refit" in wanted:
        w, t, _ = cv.JointSearch(parts[train], 3).fit(y[train], np.arange(len(train)), "macro_f1")
        out["refit"] = cv.bands(parts[test], w, t)
    if "logistic" in wanted:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, class_weight="balanced", max_iter=5000))
        out["logistic"] = model.fit(rows[train], y[train]).predict(rows[test])
    for name in ("forest", "extra"):
        if name in wanted or "mix" in wanted:
            chances[name] = forests(name)[0].fit(rows[train], y[train]).predict_proba(rows[test])
            out[name] = chances[name].argmax(axis=1)
    if "mix" in wanted:
        out["mix"] = (chances["forest"] + chances["extra"]).argmax(axis=1)
    return {k: out[k] for k in wanted}


def pick(parts: np.ndarray, rows: np.ndarray, y: np.ndarray, strata: np.ndarray, seed: int) -> tuple[str, dict[str, float]]:
    held_out = {c: np.zeros(len(y), int) for c in CANDIDATES}
    for train, test in StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(rows, strata):
        for c, z in answers(parts, rows, y, train, test, CANDIDATES).items():
            held_out[c][test] = z
    scores = {c: float(f1_score(y, z, average="macro")) for c, z in held_out.items()}
    return max(scores, key=scores.get), scores


def measures(y: np.ndarray, runs: list[np.ndarray]) -> dict:
    full = cv.report(y, runs, cv.SCHEMES["three_class"])
    return {"macro_f1": full["macro_f1"], "accuracy": full["accuracy"], "weighted_kappa": full["quadratic_weighted_kappa"],
            "serious_caught": full["recall_High+"], "serious_alarms_correct": full["precision_High+"],
            "serious_rated_low": float(np.mean([(z[y == 2] == 0).mean() for z in runs])), "confusion_rows_truth": full["confusion_mean_rows_truth"]}


def main() -> None:
    if OUT.exists() or MODEL.exists():
        raise SystemExit("Already run.")
    warnings.simplefilter("ignore", ConvergenceWarning)
    table = labels()
    flows = pd.read_csv(cv.TEST, low_memory=False).set_index("id").loc[table["flow"]]
    y = np.minimum(table["label"].map(cv.SEVERITY_ORDER.index).to_numpy(), 2)
    later = (table["round"] == "later 150").to_numpy()
    strata = y * 2 + later
    old_parts, _, _, _ = inputs(flows, OLD)
    parts, rows, names, score = inputs(flows, NEW)
    settings = load_flow_risk_config(fresh.RISK["v3"])
    w = [settings["weights"][n] for n in cv.NAMES]
    t = [settings["severity_thresholds"][k] for k in ("low_medium", "medium_high")]
    runs = {"v3_as_the_app_had_it": [cv.bands(old_parts, w, t)], "v3_with_new_classifier": [cv.bands(parts, w, t)]}
    runs |= {c: [np.zeros(len(y), int) for _ in range(REPEATS)] for c in ("chosen_inside", *CANDIDATES)}
    picked = []
    for i, (train, test) in enumerate(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(rows, strata)):
        best, _ = pick(parts[train], rows[train], y[train], strata[train], SEED + i)
        picked.append(best)
        for c, z in answers(parts, rows, y, train, test, CANDIDATES).items():
            runs[c][i // FOLDS][test] = z
            if c == best:
                runs["chosen_inside"][i // FOLDS][test] = z
        print(i + 1, "of", FOLDS * REPEATS, "picked", best, flush=True)

    sample = np.random.default_rng(SEED).integers(0, len(y), (DRAWS, len(y)))
    boot = {k: np.mean([cv.macro_f1(y, z, sample) for z in v], axis=0) for k, v in runs.items()}
    right = {k: np.mean([(z == y)[sample].mean(axis=1) for z in v], axis=0) for k, v in runs.items()}
    span = lambda v: {"mean": float(v.mean()), "ci95": np.percentile(v, [2.5, 97.5]).tolist()}  # noqa: E731
    table_of = {k: {**measures(y, v), "macro_f1_ci95": span(boot[k])["ci95"], "accuracy_ci95": span(right[k])["ci95"],
                    "by_round": {n: {key: measures(y[m], [z[m] for z in v])[key] for key in ("macro_f1", "accuracy", "serious_caught")}
                                 for n, m in (("main 300", ~later), ("later 150", later))}} for k, v in runs.items()}
    now, new = table_of["v3_as_the_app_had_it"], table_of["chosen_inside"]
    gap = {"macro_f1": span(boot["chosen_inside"] - boot["v3_as_the_app_had_it"]), "accuracy": span(right["chosen_inside"] - right["v3_as_the_app_had_it"])}
    adopt = gap["macro_f1"]["ci95"][0] > 0 and new["serious_caught"]["mean"] > now["serious_caught"]["mean"]

    final, inner = pick(parts, rows, y, strata, SEED)
    one, two = np.flatnonzero(~later), np.flatnonzero(later)
    rounds = {}
    for title, train, test in (("learn from the main 300, score the later 150", one, two), ("learn from the later 150, score the main 300", two, one)):
        z = answers(parts, rows, y, train, test, (final,))[final]
        rounds[title] = {"new": measures(y[test], [z]), "v3_as_the_app_had_it": measures(y[test], [runs["v3_as_the_app_had_it"][0][test]])}
    critical = score >= settings["severity_thresholds"]["high_critical"]
    held_out = np.mean([z == 2 for z in runs["chosen_inside"]], axis=0) > 0.5
    summary = {"experiment": f"severity_model_{VERSION}", "plan": __doc__, "alerts": 450,
               "labels": {r: table[table["round"] == r]["label"].value_counts().to_dict() for r in ("main 300", "later 150")},
               "cross_validated": table_of, "picked_inside": {c: picked.count(c) for c in CANDIDATES}, "difference_to_the_app_until_now": gap,
               "adopted_by_the_rule": bool(adopt), "final_candidate": final, "final_choice_scores": inner, "round_test": rounds,
               "critical_rule": {"rule": "High becomes Critical when R(x) is at least 0.75 (synopsis cut-off, not validated)",
                                 "rated_critical_by_people": int((table["label"] == "Critical").sum()),
                                 "held_out_critical": int((held_out & critical).sum()),
                                 "of_which_people_also_said_critical": int((held_out & critical & (table["label"] == "Critical").to_numpy()).sum())}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame({"case_id": table.index, "round": table["round"], "label": table["label"], "r_x": score.round(6),
                  "v3_as_the_app_had_it": [LEVELS[i] for i in runs["v3_as_the_app_had_it"][0]],
                  **{f"held_out_repeat_{r + 1}": [LEVELS[i] for i in z] for r, z in enumerate(runs["chosen_inside"])}}
                 ).to_csv(OUT / "held_out_levels.csv", index=False)
    table.rename_axis("case_id").reset_index().to_csv(OUT / "rated_alerts.csv", index=False)
    for k, v in table_of.items():
        print(f"{k:24s} macro-F1 {v['macro_f1']['mean']:.3f} accuracy {v['accuracy']['mean']:.3f} caught {v['serious_caught']['mean']:.3f} "
              f"alarms right {v['serious_alarms_correct']['mean']:.3f} serious rated Low {v['serious_rated_low']:.3f}")
    print(json.dumps({k: summary[k] for k in ("picked_inside", "difference_to_the_app_until_now", "adopted_by_the_rule", "final_candidate", "final_choice_scores", "critical_rule")}, indent=1))
    for k, v in rounds.items():
        print(k, {m: (round(v[m]["macro_f1"]["mean"], 3), round(v[m]["accuracy"]["mean"], 3), round(v[m]["serious_caught"]["mean"], 3)) for m in v})
    if not adopt or final not in ("forest", "extra", "mix"):
        raise SystemExit("No model saved: rule not met, or the app cannot explain this candidate.")
    MODEL.mkdir(parents=True)
    fitted = [f.fit(rows, y).set_params(n_jobs=1) for f in forests(final)]
    joblib.dump(fitted, MODEL / "model.joblib", compress=3)
    (MODEL / "metadata.json").write_text(json.dumps({
        "artifact": "model.joblib", "artifact_sha256": cv.sha256(MODEL / "model.joblib"), "levels": list(LEVELS), "fields": names, "candidate": final,
        "trained_on": "450 alerts with independent human severity labels (300 and 150), used as given",
        "classifier": NEW.relative_to(ROOT).as_posix(), "classifier_sha256": cv.sha256(NEW / "classifier.joblib"),
        "built_by": "scripts/select_severity_model_v4.py", "results": f"results/severity_model_{VERSION}/summary.json"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
