"""UNSW-NB15 attack-category classifier: model selection on grouped folds of the training file, one test look.

Plan, fixed before the first run (13 Dec 2026):
- Selection data: the official training file only. Folds: StratifiedGroupKFold(5, shuffle, seed 42) over exact
  42-feature vectors, so identical flows never sit on both sides of a fold. The earlier choice
  (results/unsw_nb15_multiclass/validation_selection.csv) used a plain 80/20 split, where they can.
- Candidates (fixed list, see CANDIDATES):
    C1 rf_balanced           the current principal model (200 trees, min_samples_leaf 2, balanced weights)
    C2 rf_unweighted         the same forest without class weights
    C3 rf_balanced_subsample class weights recomputed per bootstrap sample
    C4 extra_trees_balanced  extremely randomised trees, balanced weights
    C5 hgb_unweighted        histogram gradient boosting (early stopping on 10% of the fit data)
    C6 hgb_balanced          the same with balanced weights
    C7 rf_balanced_ratios    C1 plus five derived features (bytes per packet each way, source share of bytes
                             and of packets, TTL gap)
    C8 hgb_balanced_ratios   C6 plus the same derived features
    C9 dt_default            the single decision tree that won the earlier 80/20 validation split
  Gradient boosting reads proto/service/state as native categories (unseen values become missing).
- Decision rule: every candidate is scored twice, with the plain arg-max and with per-class probability
  weights tuned for macro-F1. The weights for a held-out fold are tuned only on the other four folds'
  out-of-fold predictions, so the second score is not optimistic.
- Selection: the highest mean grouped-CV macro-F1 (the synopsis' primary classification metric) over the
  16 scored variants.
- The official test file is used once, after selection: for the selected variant and for C1 with the plain
  arg-max (the reference; it must reproduce results/unsw_nb15_multiclass). Paired bootstrap (2,000 resamples)
  of the macro-F1 and accuracy differences, and McNemar's test on per-flow correctness.
- Nothing here changes the app's model. Adopting a new model is a separate, recorded step.

Output: results/unsw_classifier_selection_v2/run_<timestamp>/ (summary.json, cv_scores.csv, test_per_class.csv,
test_confusion_selected.csv)
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from train_unsw_multiclass import CATEGORICAL_COLUMNS, NON_FEATURE_COLUMNS, build_model  # noqa: E402

TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
REFERENCE = ROOT / "results/unsw_nb15_multiclass/multiclass_metrics.json"
OUT_BASE = ROOT / "results/unsw_classifier_selection_v2"
SEED, FOLDS, BOOTSTRAP = 42, 5, 2000
RATIO_COLUMNS = ["sbytes_per_pkt", "dbytes_per_pkt", "src_byte_share", "src_pkt_share", "ttl_gap"]
WEIGHT_GRID = np.exp(np.linspace(np.log(0.2), np.log(5.0), 17))


def add_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["sbytes_per_pkt"] = out["sbytes"] / out["spkts"].clip(lower=1)
    out["dbytes_per_pkt"] = out["dbytes"] / out["dpkts"].clip(lower=1)
    out["src_byte_share"] = out["sbytes"] / (out["sbytes"] + out["dbytes"] + 1)
    out["src_pkt_share"] = out["spkts"] / (out["spkts"] + out["dpkts"] + 1)
    out["ttl_gap"] = out["sttl"] - out["dttl"]
    return out


def make(name: str, numeric: list[str]) -> Pipeline:
    if name == "rf_balanced":
        return build_model("random_forest", "balanced", SEED, numeric)
    if name == "rf_unweighted":
        return build_model("random_forest", "default", SEED, numeric)
    if name == "dt_default":
        return build_model("decision_tree", "default", SEED, numeric)
    ratios = name.endswith("_ratios")
    columns = numeric + (RATIO_COLUMNS if ratios else [])
    if name.startswith("hgb"):
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
    else:
        encoder = OneHotEncoder(handle_unknown="ignore")
    pre = ColumnTransformer([("categorical", encoder, CATEGORICAL_COLUMNS), ("numeric", "passthrough", columns)])
    if name in ("rf_balanced_subsample",):
        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced_subsample",
                                       random_state=SEED, n_jobs=-1)
    elif name == "rf_balanced_ratios":
        model = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                       random_state=SEED, n_jobs=-1)
    elif name == "extra_trees_balanced":
        model = ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                     random_state=SEED, n_jobs=-1)
    elif name.startswith("hgb"):
        model = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1, early_stopping=True,
                                               validation_fraction=0.1, n_iter_no_change=20, random_state=SEED,
                                               categorical_features=list(range(len(CATEGORICAL_COLUMNS))),
                                               class_weight=None if name == "hgb_unweighted" else "balanced")
    else:
        raise ValueError(name)
    steps = ([("ratios", FunctionTransformer(add_ratios))] if ratios else []) + [("preprocessor", pre),
                                                                                  ("classifier", model)]
    return Pipeline(steps)


CANDIDATES = ["rf_balanced", "rf_unweighted", "rf_balanced_subsample", "extra_trees_balanced", "hgb_unweighted",
              "hgb_balanced", "rf_balanced_ratios", "hgb_balanced_ratios", "dt_default"]


def macro_f1_fast(y: np.ndarray, pred: np.ndarray, k: int) -> float:
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    return float(np.mean(np.divide(2 * tp, denom, out=np.zeros(k), where=denom > 0)))


def tune_weights(proba: np.ndarray, y: np.ndarray, passes: int = 2) -> np.ndarray:
    """Coordinate ascent on per-class multipliers of the probabilities, maximising macro-F1."""
    k = proba.shape[1]
    w = np.ones(k)
    best = macro_f1_fast(y, np.argmax(proba * w, axis=1), k)
    for _ in range(passes):
        for c in range(k):
            for g in WEIGHT_GRID:
                trial = w.copy()
                trial[c] = g
                score = macro_f1_fast(y, np.argmax(proba * trial, axis=1), k)
                if score > best + 1e-12:
                    best, w = score, trial
    return w


def scores(y: np.ndarray, pred: np.ndarray, k: int) -> dict:
    labels = list(range(k))
    return {"macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "accuracy": float(accuracy_score(y, pred)),
            "weighted_f1": float(f1_score(y, pred, labels=labels, average="weighted", zero_division=0))}


def main() -> None:
    out = OUT_BASE / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    if out.exists():
        raise FileExistsError(out)
    started = time.perf_counter()
    train = pd.read_csv(TRAIN, low_memory=False)
    features = [c for c in train.columns if c not in NON_FEATURE_COLUMNS]
    numeric = [c for c in features if c not in CATEGORICAL_COLUMNS]
    X = train[features]
    classes = sorted(train["attack_cat"].astype(str).str.strip().unique())
    k = len(classes)
    y = train["attack_cat"].astype(str).str.strip().map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups, _ = make_exact_groups(X)
    folds = list(StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED).split(X, y, groups=groups))

    oof = {name: np.zeros((len(y), k)) for name in CANDIDATES}
    fold_of = np.zeros(len(y), dtype=int)
    for f, (_, te) in enumerate(folds):
        fold_of[te] = f
    fit_seconds = {}
    for name in CANDIDATES:
        t = time.perf_counter()
        for fit_idx, val_idx in folds:
            model = make(name, numeric)
            model.fit(X.iloc[fit_idx], y[fit_idx])
            model_classes = list(model.named_steps["classifier"].classes_)
            proba = model.predict_proba(X.iloc[val_idx])
            oof[name][np.ix_(val_idx, model_classes)] = proba
        fit_seconds[name] = round(time.perf_counter() - t, 1)
        print(f"{name}: 5 folds in {fit_seconds[name]} s", flush=True)

    rows = []
    for name in CANDIDATES:
        for rule in ("argmax", "tuned_weights"):
            per_fold = []
            for f in range(FOLDS):
                held = fold_of == f
                if rule == "argmax":
                    pred = np.argmax(oof[name][held], axis=1)
                else:
                    w = tune_weights(oof[name][~held], y[~held])
                    pred = np.argmax(oof[name][held] * w, axis=1)
                per_fold.append(scores(y[held], pred, k))
            frame = pd.DataFrame(per_fold)
            rows.append({"candidate": name, "decision_rule": rule,
                         **{f"{m}_mean": frame[m].mean() for m in frame},
                         **{f"{m}_sd": frame[m].std(ddof=1) for m in frame}})
        print(f"{name}: scored", flush=True)
    cv = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    selected = cv.iloc[0]
    sel_name, sel_rule = selected["candidate"], selected["decision_rule"]
    print(cv[["candidate", "decision_rule", "macro_f1_mean", "macro_f1_sd", "balanced_accuracy_mean",
              "accuracy_mean"]].round(4).to_string(), flush=True)

    # ---- one look at the official test file
    test = pd.read_csv(TEST, low_memory=False)
    X_test = test[features]
    y_test = test["attack_cat"].astype(str).str.strip().map({c: i for i, c in enumerate(classes)}).to_numpy()
    final_weights = tune_weights(oof[sel_name], y) if sel_rule == "tuned_weights" else np.ones(k)

    def fit_predict(name: str, weights: np.ndarray) -> np.ndarray:
        model = make(name, numeric)
        model.fit(X, y)
        proba = np.zeros((len(y_test), k))
        proba[:, list(model.named_steps["classifier"].classes_)] = model.predict_proba(X_test)
        return np.argmax(proba * weights, axis=1)

    pred_ref = fit_predict("rf_balanced", np.ones(k))
    pred_sel = pred_ref if (sel_name, sel_rule) == ("rf_balanced", "argmax") else fit_predict(sel_name, final_weights)
    ref_scores, sel_scores = scores(y_test, pred_ref, k), scores(y_test, pred_sel, k)
    stored = json.loads(REFERENCE.read_text(encoding="utf-8"))["final_results_official_test_split"]
    stored_rf = next(r for r in stored if r["model"] == "random_forest" and r["config"] == "balanced" and r["seed"] == SEED)
    rng = np.random.default_rng(SEED)
    diffs = {"macro_f1": [], "accuracy": []}
    for _ in range(BOOTSTRAP):
        idx = rng.integers(0, len(y_test), len(y_test))
        diffs["macro_f1"].append(macro_f1_fast(y_test[idx], pred_sel[idx], k) - macro_f1_fast(y_test[idx], pred_ref[idx], k))
        diffs["accuracy"].append(float(np.mean(pred_sel[idx] == y_test[idx]) - np.mean(pred_ref[idx] == y_test[idx])))
    right_sel, right_ref = pred_sel == y_test, pred_ref == y_test
    b, c = int(np.sum(right_sel & ~right_ref)), int(np.sum(~right_sel & right_ref))
    mcnemar_p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0

    out.mkdir(parents=True)
    cv.to_csv(out / "cv_scores.csv", index=False)
    report = classification_report(y_test, pred_sel, labels=list(range(k)), target_names=classes, output_dict=True,
                                   zero_division=0)
    pd.DataFrame({c: report[c] for c in classes}).T.to_csv(out / "test_per_class.csv")
    cm = pd.crosstab(pd.Series([classes[i] for i in y_test], name="true"),
                     pd.Series([classes[i] for i in pred_sel], name="predicted"))
    cm.to_csv(out / "test_confusion_selected.csv")
    summary = {
        "experiment": "unsw_classifier_selection_v2",
        "plan": "see the script docstring (fixed before the first run)",
        "inputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (TRAIN, TEST)},
        "classes": classes,
        "folds": f"StratifiedGroupKFold({FOLDS}, shuffle, seed {SEED}) over exact 42-feature vectors of the training file",
        "fit_seconds_5_folds": fit_seconds,
        "selected": {"candidate": sel_name, "decision_rule": sel_rule, "cv": selected.to_dict(),
                     "class_weights": dict(zip(classes, np.round(final_weights, 4).tolist()))},
        "reference_cv": cv[(cv.candidate == "rf_balanced") & (cv.decision_rule == "argmax")].iloc[0].to_dict(),
        "test_once": {
            "reference_rf_balanced": ref_scores,
            "reference_reproduces_stored_result": bool(abs(ref_scores["macro_f1"] - stored_rf["f1_macro"]) < 1e-9
                                                       and abs(ref_scores["accuracy"] - stored_rf["accuracy"]) < 1e-9),
            "selected": sel_scores,
            "difference_selected_minus_reference": {
                m: {"estimate": sel_scores[m] - ref_scores[m], "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
                for m, v in diffs.items()},
            "mcnemar": {"selected_right_reference_wrong": b, "reference_right_selected_wrong": c, "p_value": mcnemar_p},
        },
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary["test_once"], indent=1, default=str))
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
