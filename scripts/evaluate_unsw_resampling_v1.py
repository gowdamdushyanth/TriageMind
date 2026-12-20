"""Class weighting versus controlled resampling for the principal Random Forest (synopsis section 11, item 29).

Plan, fixed before the first run (13 Dec 2026)
-----------------------------------------------
- Data: the official UNSW-NB15 training file only. The official test file is NOT read: this is a comparison
  of ways to handle class imbalance, not a model choice for the app.
- Folds: StratifiedGroupKFold(5, shuffle, seed 42) over exact 42-feature vectors (identical flows never sit on
  both sides of a fold), the same folds as results/unsw_classifier_selection_v2.
- Model: the principal Random Forest (200 trees, min_samples_leaf 2, seed 42, one-hot categorical fields).
- Treatments, all applied to the fit part of each fold only (the held-out fold is never resampled):
    none          no class weights, no resampling
    weighted      balanced class weights (the principal model's setting)
    under         random undersampling, without replacement, of every class larger than the median class
                  size of the fit part, down to that median; no class weights
    over          random oversampling, with replacement, of every class smaller than the median, up to the
                  median but never beyond ten times its own size (controlled duplication); no class weights
    under_over    both of the above; no class weights
  Resampling seeds: 42 + fold number. Synthetic flows (SMOTE and similar) are not generated: they would invent
  traffic records, and the package is not installed.
- Scores on each held-out fold: macro-F1 (the synopsis' primary metric), balanced accuracy, accuracy and
  weighted-F1. Each treatment is compared with 'weighted' fold by fold: mean difference, exact Wilcoxon
  signed-rank test (with 5 folds the smallest two-sided p is 0.0625) and the Nadeau-Bengio corrected t-test.
- Nothing here changes the app's model.

Output: results/unsw_resampling_v1/run_<timestamp>/ (summary.json, fold_scores.csv)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from compare_grouped_three_model_folds_v1 import corrected_t  # noqa: E402
from evaluate_unsw_group_disjoint import make_exact_groups  # noqa: E402
from select_unsw_classifier_v2 import scores  # noqa: E402
from train_unsw_multiclass import CATEGORICAL_COLUMNS, NON_FEATURE_COLUMNS, build_model  # noqa: E402

TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
OUT_BASE = ROOT / "results/unsw_resampling_v1"
SEED, FOLDS, MAX_DUPLICATION = 42, 5, 10
TREATMENTS = ("none", "weighted", "under", "over", "under_over")
REFERENCE = "weighted"


def resample(y: np.ndarray, treatment: str, rng: np.random.Generator) -> np.ndarray:
    """Row positions (into the fit part) after resampling; class sizes are moved towards the median size."""
    positions = np.arange(len(y))
    if treatment in ("none", "weighted"):
        return positions
    counts = np.bincount(y)
    present = np.flatnonzero(counts)
    median = int(np.median(counts[present]))
    keep = []
    for c in present:
        rows = positions[y == c]
        n = len(rows)
        if n > median and treatment in ("under", "under_over"):
            rows = rng.choice(rows, size=median, replace=False)
        elif n < median and treatment in ("over", "under_over"):
            target = min(median, MAX_DUPLICATION * n)
            rows = np.concatenate([rows, rng.choice(rows, size=target - n, replace=True)])
        keep.append(rows)
    return np.sort(np.concatenate(keep))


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

    rows, fit_sizes = [], {}
    for treatment in TREATMENTS:
        t = time.perf_counter()
        for f, (fit_idx, val_idx) in enumerate(folds):
            chosen = fit_idx[resample(y[fit_idx], treatment, np.random.default_rng(SEED + f))]
            fit_sizes.setdefault(treatment, []).append(int(len(chosen)))
            model = build_model("random_forest", "balanced" if treatment == "weighted" else "default", SEED, numeric)
            model.fit(X.iloc[chosen], y[chosen])
            proba = np.zeros((len(val_idx), k))
            proba[:, list(model.named_steps["classifier"].classes_)] = model.predict_proba(X.iloc[val_idx])
            rows.append({"treatment": treatment, "fold": f, **scores(y[val_idx], proba.argmax(axis=1), k)})
        print(f"{treatment}: 5 folds in {time.perf_counter() - t:.0f} s", flush=True)

    folds_frame = pd.DataFrame(rows)
    metrics = ["macro_f1", "balanced_accuracy", "accuracy", "weighted_f1"]
    summary_rows = folds_frame.groupby("treatment")[metrics].agg(["mean", "std"])
    test_fraction = float(np.mean([len(v) / len(y) for _, v in folds]))
    comparisons = {}
    reference = folds_frame[folds_frame.treatment == REFERENCE].set_index("fold")
    for treatment in TREATMENTS:
        if treatment == REFERENCE:
            continue
        other = folds_frame[folds_frame.treatment == treatment].set_index("fold")
        block = {}
        for m in ("macro_f1", "balanced_accuracy", "accuracy"):
            diffs = (other[m] - reference[m]).sort_index()
            wilcoxon = stats.wilcoxon(diffs, method="exact") if (diffs != 0).any() else None
            block[m] = {"mean_difference": float(diffs.mean()), "fold_differences": diffs.round(6).tolist(),
                        "wilcoxon_exact_p": None if wilcoxon is None else float(wilcoxon.pvalue),
                        "corrected_t": corrected_t(diffs, test_fraction)}
        comparisons[f"{treatment}_minus_{REFERENCE}"] = block
    best = summary_rows[("macro_f1", "mean")].idxmax()
    out.mkdir(parents=True)
    folds_frame.to_csv(out / "fold_scores.csv", index=False)
    summary = {
        "experiment": "unsw_resampling_v1",
        "question": "Does controlled resampling of the training data beat class weighting for the principal "
                    "Random Forest on grouped folds of the training file? (synopsis section 11, item 29)",
        "plan": "see the script docstring (fixed before the first run)",
        "official_test_file_used": False,
        "folds": "StratifiedGroupKFold(5, shuffle, seed 42) over exact 42-feature vectors of the training file",
        "treatments": {
            "none": "no class weights, no resampling",
            "weighted": "balanced class weights (principal model)",
            "under": "undersample classes above the median class size to the median; no weights",
            "over": f"oversample classes below the median up to the median, at most {MAX_DUPLICATION}x their size; no weights",
            "under_over": "both; no weights",
        },
        "fit_rows_per_fold": fit_sizes,
        "classes": classes,
        "mean_and_sd": {t: {m: {"mean": float(summary_rows.loc[t, (m, "mean")]), "sd": float(summary_rows.loc[t, (m, "std")])}
                            for m in metrics} for t in TREATMENTS},
        "paired_with_weighted": comparisons,
        "highest_mean_macro_f1": best,
        "reading": ("Five dependent folds give low power; a treatment counts as better than class weighting only if "
                    "its mean macro-F1 is higher and the corrected t-test gives p < 0.05. The app's model is unchanged."),
        "runtime_seconds": round(time.perf_counter() - started, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"mean_and_sd": summary["mean_and_sd"], "best": best,
                      "macro_f1_vs_weighted": {k2: {"diff": round(v["macro_f1"]["mean_difference"], 4),
                                                    "p_corrected": v["macro_f1"]["corrected_t"].get("p")}
                                               for k2, v in comparisons.items()}}, indent=1))
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
