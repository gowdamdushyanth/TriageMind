"""Severity R(x) on the final 300 main-round labels (14 Dec 2026 reviews, R3 adjudication), repeated CV.

Labels: final_labels.csv. 198 cases carry the label reviewers 1 and 2 gave independently; 102 carry reviewer 3's
adjudication, made after seeing both ratings. Nothing here changes a configuration used by the app.

Design, written before any result was seen
  Classes    primary: Low / Medium / High+ (High and Critical merged, because only 3 cases are Critical, fewer than
             the 5 folds). Secondary: the four original classes.
  CV         stratified 5-fold, 10 repeats, seed 20261212. Every fit uses the training folds only. Same folds for
             every procedure and for both class schemes.
  Refitted   M  joint weight/threshold search, macro-F1
             B  the same search, balanced accuracy
             V  M with T_I measured in both directions
  Fixed      initial (configs/flow_risk_v1.json, hand-set), v2 (used by the app), v3 (frozen candidate), always Low.
             v2 and v3 were fitted on earlier labels of 237 of these same flows, so their scores on all 300 are
             optimistic; only the 63 other flows are unseen by them.
  Primary    macro-F1 (3 classes). Also reported: High+ recall and precision, accuracy, kappa, weighted kappa.
  Interval   case bootstrap (2000) of the repeat-averaged score, predictions held fixed. It covers the sampling of
             cases, not refitting.
  Check 1    only the 198 cases reviewers 1 and 2 agreed on (they are also the easier cases).
  Check 2    the v3 rule in configs/flow_risk_v3_candidate.json: on the cases outside its fit, macro-F1 >= v2 and
             High recall >= 0.80 (with fewer than 5 High cases, its earlier CV High recall of 0.86). Deviation: the
             rule was written for the 12 Dec adjudication; here the same 63 flows carry the 14 Dec final labels.

Limits: the 300 flows were used in earlier fitting rounds, V was proposed after reading earlier reviewers' reasons,
and few cases are High or Critical. This is internal validation, not an independent test.

Usage: python scripts/evaluate_severity_final_labels_cv_v1.py [--check]
Output: results/severity_final_labels_cv_v1/run_<timestamp>/{summary.json,per_case.csv}
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.agreement import SEVERITY_ORDER, severity_metrics  # noqa: E402
from src.evaluation.flow_studies import JOINT_OBJECTIVES, fit_weights_and_thresholds_joint  # noqa: E402
from src.risk.flow_components import T_I_FEATURES, normalise  # noqa: E402

LABELS = ROOT / "results/human_study_v1/severity_main/run_20261216_r3_adjudication_v1/final_labels.csv"
PER_CASE = ROOT / "results/severity_provisional_v1/run_20261212_212732/per_case.csv"
KEY = ROOT / "data/human_study_v1/severity_v2_main300/PRIVATE_key.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
BOUNDS = ROOT / "results/flow_component_bounds_v1/bounds.json"
CONFIGS = {"initial": ROOT / "configs/flow_risk_v1.json", "v2": ROOT / "configs/flow_risk_v2.json",
           "v3": ROOT / "configs/flow_risk_v3_candidate.json"}
OUT_BASE = ROOT / "results/severity_final_labels_cv_v1"
NAMES = ("P_A", "C_A", "E_X", "I_P", "T_I")
FOLDS, REPEATS, SEED, BOOTSTRAPS = 5, 10, 20261212, 2000
PROCEDURES = {"M": ("base", "macro_f1"), "B": ("base", "balanced_accuracy"), "V": ("both", "macro_f1")}
SCHEMES = {"three_class": ("Low", "Medium", "High+"), "four_class": tuple(SEVERITY_ORDER)}
WEIGHTS = np.asarray([(*c, 10 - sum(c)) for c in itertools.product(range(11), repeat=4) if sum(c) <= 10], float) / 10
GRID = np.round(np.arange(0.05, 1.0, 0.05), 10)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class JointSearch:
    """The grid of fit_weights_and_thresholds_joint, counted cumulatively so each fold takes well under a second."""

    def __init__(self, matrix: np.ndarray, classes: int):
        scores = np.stack([matrix @ w for w in WEIGHTS])
        self.reached = (scores[:, None, :] >= GRID[None, :, None]).astype(np.float32)
        self.cuts = np.asarray(list(itertools.combinations(range(len(GRID)), classes - 1)))
        self.classes = classes

    def fit(self, y: np.ndarray, train: np.ndarray, objective: str) -> tuple[np.ndarray, np.ndarray, float]:
        present = np.unique(y[train])
        one_hot = (y[train][:, None] == np.arange(self.classes)).astype(np.float32)
        totals = one_hot.sum(axis=0).astype(float)
        above = (self.reached[:, :, train] @ one_hot).astype(float)  # weight, cut-off, class
        at_least = [np.broadcast_to(totals, (len(WEIGHTS), len(self.cuts), self.classes))]
        at_least += [above[:, self.cuts[:, j]] for j in range(self.classes - 1)]
        at_least.append(np.zeros_like(at_least[0]))
        value = np.zeros(at_least[0].shape[:2])
        for k in present:
            in_band = at_least[k] - at_least[k + 1]
            tp = in_band[:, :, k]
            value += tp / totals[k] if objective == "balanced_accuracy" else 2 * tp / (in_band.sum(axis=2) + totals[k])
        value = np.round(value / len(present), 12)
        w, c = np.unravel_index(int(np.argmax(value)), value.shape)
        return WEIGHTS[w], GRID[self.cuts[c]], float(value[w, c])


def bands(matrix: np.ndarray, weights, thresholds) -> np.ndarray:
    return ((matrix @ np.asarray(weights, float))[:, None] >= np.asarray(thresholds, float)).sum(axis=1)


def macro_f1(y: np.ndarray, predicted: np.ndarray, sample: np.ndarray) -> np.ndarray:
    """Macro-F1 over the classes present in each bootstrap sample (rows of ``sample``)."""
    t, p = y[sample], predicted[sample]
    total, present = np.zeros(len(sample)), np.zeros(len(sample))
    for k in np.unique(y):
        size = (t == k).sum(axis=1)
        tp = ((t == k) & (p == k)).sum(axis=1)
        total += np.where(size > 0, 2 * tp / np.maximum(size + (p == k).sum(axis=1), 1), 0.0)
        present += size > 0
    return total / present


def report(y: np.ndarray, repeats: list[np.ndarray], names: tuple[str, ...]) -> dict:
    """Metrics averaged over the repeats (a fixed model has one)."""
    rows = []
    for predicted in repeats:
        m = severity_metrics([names[i] for i in y], [names[i] for i in predicted], names)
        c = np.asarray(m["confusion_rows_truth_cols_predicted"])
        row = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1_over_present_classes"], "cohen_kappa": m["cohen_kappa"],
               "quadratic_weighted_kappa": m["quadratic_weighted_kappa"]}
        for i, name in enumerate(names):
            row[f"recall_{name}"] = m["recall_by_class"][name]
            row[f"precision_{name}"] = c[i, i] / c[:, i].sum() if c[:, i].sum() else None
        rows.append((row, c))
    out = {}
    for k in rows[0][0]:
        values = [r[k] for r, _ in rows if r[k] is not None]
        out[k] = None if not values else {"mean": float(np.mean(values)), "min": float(min(values)), "max": float(max(values))}
    out["confusion_mean_rows_truth"] = np.mean([c for _, c in rows], axis=0).round(2).tolist()
    return out


def load() -> tuple[pd.DataFrame, dict]:
    final = pd.read_csv(LABELS).set_index("case_id")
    old = pd.read_csv(PER_CASE)
    old = old[old["part"] == "B_main_round"].set_index("case_id")
    cases = sorted(final.index)
    if len(cases) != 300 or set(cases) != set(old.index) or not final["final_severity"].isin(SEVERITY_ORDER).all():
        raise RuntimeError("Final labels and stored components do not cover the same 300 complete cases")
    key = pd.read_csv(KEY).set_index("case_id").loc[cases]
    raw = pd.read_csv(TEST, low_memory=False).set_index("id").loc[key["official_test_id"]]
    config = json.loads(CONFIGS["v3"].read_text(encoding="utf-8"))
    bounds = {**json.loads(BOUNDS.read_text(encoding="utf-8"))["bounds"], **config["extra_bounds_training_only"]}
    table = old.loc[cases, list(NAMES)].astype(float).copy()
    redo = [np.mean([normalise(raw[f].iloc[i], bounds[f]) for f in T_I_FEATURES]) for i in range(len(cases))]
    if np.abs(np.asarray(redo) - table["T_I"].to_numpy()).max() > 1e-6:
        raise RuntimeError("T_I recomputed from the raw flows differs from the stored components")
    table["T_I_both"] = [np.mean([normalise(raw[f].iloc[i], bounds[f]) for f in config["t_i_features"]])
                         for i in range(len(cases))]
    table["label"] = final.loc[cases, "final_severity"]
    table["source"] = final.loc[cases, "label_source"]
    table["outside_old_fit"] = old.loc[cases, "same_answer_label"].isna()
    if int(table["outside_old_fit"].sum()) != 63:
        raise RuntimeError("Expected 63 cases outside the earlier fit")
    return table, {k: json.loads(p.read_text(encoding="utf-8")) for k, p in CONFIGS.items()}


def matrices(table: pd.DataFrame) -> dict[str, np.ndarray]:
    return {"base": table[list(NAMES)].to_numpy(float), "both": table[[*NAMES[:4], "T_I_both"]].to_numpy(float)}


def targets(table: pd.DataFrame, scheme: str) -> np.ndarray:
    y = table["label"].map(SEVERITY_ORDER.index).to_numpy()
    return np.minimum(y, len(SCHEMES[scheme]) - 1)


def fixed_predictions(table: pd.DataFrame, configs: dict, scheme: str) -> dict[str, np.ndarray]:
    data, top = matrices(table), len(SCHEMES[scheme]) - 1
    out = {"always_low": np.zeros(len(table), int)}
    for name, config in configs.items():
        w = [config["weights"][n] for n in NAMES]
        t = [config["severity_thresholds"][k] for k in ("low_medium", "medium_high", "high_critical")]
        out[name] = np.minimum(bands(data["both" if name == "v3" else "base"], w, t), top)
    return out


def folds_of(table: pd.DataFrame) -> list:
    y = targets(table, "three_class")
    return list(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(np.zeros(len(y)), y))


def study(table: pd.DataFrame, configs: dict, scheme: str) -> tuple[dict, dict]:
    names, data, y, folds = SCHEMES[scheme], matrices(table), targets(table, scheme), folds_of(table)
    predictions = {k: [v] for k, v in fixed_predictions(table, configs, scheme).items()}
    final, chosen = {}, {}
    searches = {k: JointSearch(m, len(names)) for k, m in data.items()}
    for p, (variant, objective) in PROCEDURES.items():
        runs = [np.full(len(y), -1) for _ in range(REPEATS)]
        fits = []
        for i, (train, test) in enumerate(folds):
            w, t, _ = searches[variant].fit(y, train, objective)
            runs[i // FOLDS][test] = bands(data[variant][test], w, t)
            fits.append(w)
        if any((r < 0).any() for r in runs):
            raise RuntimeError("A case was never held out")
        predictions[p] = runs
        w, t, value = searches[variant].fit(y, np.arange(len(y)), objective)
        final[p] = {"weights": dict(zip(NAMES, w.tolist())), "thresholds": t.tolist(), "in_sample_objective": value}
        chosen[p] = dict(zip(NAMES, np.mean(fits, axis=0).round(3).tolist()))
    sample = np.random.default_rng(SEED).integers(0, len(y), (BOOTSTRAPS, len(y)))
    boot = {k: np.mean([macro_f1(y, r, sample) for r in v], axis=0) for k, v in predictions.items()}
    interval = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    result = {"cases": len(y), "class_counts": {n: int((y == i).sum()) for i, n in enumerate(names)},
              "models": {k: {**report(y, v, names), "macro_f1_case_bootstrap_95": interval(boot[k])}
                         for k, v in predictions.items()},
              "macro_f1_paired_difference_95": {f"{a} minus {b}": {"mean": float(np.mean(boot[a] - boot[b])),
                                                                   "interval": interval(boot[a] - boot[b])}
                                                for a in PROCEDURES for b in ("initial", "v2")},
              "fit_on_all_cases": final, "mean_weights_over_folds": chosen}
    return result, predictions


def v3_rule(table: pd.DataFrame, configs: dict) -> dict:
    part = table[table["outside_old_fit"]]
    y, predicted = targets(part, "four_class"), fixed_predictions(part, configs, "four_class")
    models = {k: report(y, [predicted[k]], SCHEMES["four_class"]) for k in ("initial", "v2", "v3")}
    high = int((y == 2).sum())
    observed = models["v3"]["recall_High"]["mean"] if high else None
    earlier = configs["v3"]["preregistration"]["cross_validated_high_recall_for_the_rule"]
    f1 = {k: models[k]["macro_f1"]["mean"] for k in ("v2", "v3")}
    judged = observed if high >= 5 else earlier
    return {"cases": len(part), "class_counts": {n: int((y == i).sum()) for i, n in enumerate(SEVERITY_ORDER)},
            "models": models, "high_recall_observed_v3": observed, "high_recall_used_by_rule": judged,
            "high_recall_source": "these cases" if high >= 5 else "earlier CV (fewer than 5 High cases)",
            "condition_1_macro_f1": f1["v3"] >= f1["v2"], "condition_2_high_recall": judged >= 0.80,
            "rule_met": f1["v3"] >= f1["v2"] and judged >= 0.80}


def check(table: pd.DataFrame) -> None:
    """The fast search against the project's own search (four classes) and a direct search (three classes)."""
    folds, cases = folds_of(table), list(table.index)
    truth = table["label"].to_dict()
    for p, (variant, objective) in PROCEDURES.items():
        data = matrices(table)[variant]
        train = folds[list(PROCEDURES).index(p) * 7][0]
        w, t, value = JointSearch(data, 4).fit(targets(table, "four_class"), train, objective)
        official = fit_weights_and_thresholds_joint(dict(zip(cases, data.tolist())), truth, [cases[i] for i in train],
                                                    objective=objective)
        same = np.allclose(w, list(official["weights"].values())) and np.allclose(t, official["thresholds"])
        y = targets(table, "three_class")
        w3, t3, value3 = JointSearch(data, 3).fit(y, train, objective)
        pairs = np.asarray(list(itertools.combinations(GRID, 2)))
        direct = max(JOINT_OBJECTIVES[objective](((data[train] @ x)[None, :, None] >= pairs[:, None, :]).sum(axis=2),
                                                 y[train]).max() for x in WEIGHTS)
        again = JOINT_OBJECTIVES[objective](bands(data[train], w3, t3)[None, :], y[train])[0]
        ok = same and abs(value - official["development_objective"]) < 1e-9 and abs(value3 - direct) < 1e-9 \
            and abs(again - value3) < 1e-9
        print(f"{p}: four-class fit identical {same}; three-class optimum {value3:.6f} direct {direct:.6f} -> "
              f"{'OK' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            raise SystemExit(1)


def show(title: str, result: dict) -> None:
    print(f"\n{title}: {result['cases']} cases {result['class_counts']}")
    top = "High+" if "High+" in result["class_counts"] else "High"
    for k, m in result["models"].items():
        precision = m[f"precision_{top}"]
        ci = m.get("macro_f1_case_bootstrap_95")
        print(f"  {k:10s} macro-F1 {m['macro_f1']['mean']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
              + f" | accuracy {m['accuracy']['mean']:.3f} | kappa {m['cohen_kappa']['mean']:.3f}"
              f" | QWK {m['quadratic_weighted_kappa']['mean']:.3f} | {top} recall {m[f'recall_{top}']['mean']:.3f}"
              f" precision {'n/a' if precision is None else format(precision['mean'], '.3f')}"
              f" | Medium recall {m['recall_Medium']['mean']:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare the fast search with the project's own; write nothing")
    args = parser.parse_args()
    started = time.perf_counter()
    table, configs = load()
    if args.check:
        check(table)
        return
    out = OUT_BASE / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    primary, predictions = study(table, configs, "three_class")
    show("PRIMARY three classes", primary)
    print("  paired differences", json.dumps(primary["macro_f1_paired_difference_95"]))
    secondary, _ = study(table, configs, "four_class")
    show("SECONDARY four classes", secondary)
    agreed, _ = study(table[table["source"] == "R1_R2_AGREEMENT"], configs, "three_class")
    show("CHECK 1 agreed cases only", agreed)
    rule = v3_rule(table, configs)
    show("CHECK 2 cases outside the v2/v3 fit", rule)
    print("  rule", {k: rule[k] for k in rule if k.startswith(("condition", "high_recall", "rule"))})
    print("\nfit on all cases, three classes:", json.dumps(primary["fit_on_all_cases"]))
    summary = {"experiment": "severity_final_labels_cv_v1", "created_local": datetime.now().isoformat(timespec="seconds"),
               "design": __doc__, "inputs": {str(p.relative_to(ROOT)).replace("\\", "/"): sha256(p) for p in
                                             (LABELS, PER_CASE, KEY, TEST, BOUNDS, *CONFIGS.values(), Path(__file__))},
               "label_sources": table["source"].value_counts().to_dict(),
               "primary_three_class": primary, "secondary_four_class": secondary,
               "check_1_agreed_cases_three_class": agreed, "check_2_v3_preregistered_rule": rule,
               "app_configuration_changed": False, "runtime_seconds": round(time.perf_counter() - started, 1)}
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    names = np.asarray(SCHEMES["three_class"])
    frame = table.copy()
    for k, runs in predictions.items():
        if len(runs) == 1:
            frame[f"pred_{k}"] = names[runs[0]]
        else:
            for i, n in enumerate(names):
                frame[f"share_{k}_{n}"] = np.mean([r == i for r in runs], axis=0)
    frame.to_csv(out / "per_case.csv", index_label="case_id")
    print(f"\nsaved {out.relative_to(ROOT)} ({time.perf_counter() - started:.0f} s)")


if __name__ == "__main__":
    main()
