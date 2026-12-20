"""Cross-dataset consistency of the UNSW->BoT-IoT transfer model (synopsis §23 and §25).

§23 asks whether model decisions are consistent across datasets; §25 asks for the failure
patterns behind performance change. This script:
  1. refits the *identical* 7-field transfer model with the code of
     scripts/evaluate_unsw_to_bot_iot_transfer_v1.py (same seed and sample) and checks that it
     reproduces the stored confusion matrices exactly (ROC-AUC to 1e-6) (no new model is saved; models/ is untouched),
  2. measures permutation importance (balanced accuracy, 5 repeats) on the UNSW-NB15 official
     test file and on the BoT-IoT sample, so the two datasets' reliance on each field can be compared,
  3. describes per-field distribution shift (medians, quartiles, two-sample KS statistics) and the
     categorical vocabularies for Normal and Attack traffic in each dataset.

Output: results/cross_dataset_feature_consistency_v1/ (refuses to overwrite). No tuning.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp, spearmanr
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score, make_scorer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_unsw_to_bot_iot_transfer_v1 as transfer  # noqa: E402

STORED = ROOT / "results/cross_dataset_bot_iot_transfer_v1/metrics.json"
OUT = ROOT / "results/cross_dataset_feature_consistency_v1"
NUMERIC = ["dur", "spkts", "dpkts", "sbytes", "dbytes"]
REPEATS, SEED = 5, 42


def describe(series: pd.Series) -> dict:
    q = series.quantile([0.25, 0.5, 0.75])
    return {"q25": float(q[0.25]), "median": float(q[0.5]), "q75": float(q[0.75])}


def main() -> int:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    started = time.perf_counter()
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    shared = transfer.SHARED
    train = pd.read_csv(transfer.UNSW_TRAIN, usecols=[*shared, "label"], low_memory=False)
    test = pd.read_csv(transfer.UNSW_TEST, usecols=[*shared, "label"], low_memory=False)
    model = transfer.build_model().fit(train[shared], train["label"].astype(int))
    y_unsw = test["label"].astype(int).to_numpy()
    within = transfer.binary_metrics(y_unsw, model.predict_proba(test[shared])[:, 1])
    print("Refitted model; loading BoT-IoT sample (scans 73M rows, a few minutes)", flush=True)
    bot, _ = transfer.load_bot_iot_sample()
    for column in NUMERIC:
        bot[column] = pd.to_numeric(bot[column], errors="coerce")
    bot = bot.dropna(subset=shared).reset_index(drop=True)
    y_bot = bot["attack"].astype(int).to_numpy()
    across = transfer.binary_metrics(y_bot, model.predict_proba(bot[shared])[:, 1])
    # Confusion counts must match exactly. ROC-AUC may differ in the ~10th decimal because
    # parallel tree probability averaging is not summed in a fixed order (observed: 3e-10).
    for name, new, old in (("within", within, stored["within_dataset_unsw_official_test"]), ("transfer", across, stored["transfer_bot_iot"])):
        if new["confusion_rows_true_0_1"] != old["confusion_rows_true_0_1"]:
            raise RuntimeError(f"Refit does not reproduce stored {name} confusion matrix")
        if abs(new["roc_auc"] - old["roc_auc"]) > 1e-6:
            raise RuntimeError(f"Refit does not reproduce stored {name} roc_auc: {new['roc_auc']} vs {old['roc_auc']}")
    print("Refit reproduces the stored confusion matrices; computing permutation importance", flush=True)

    scorer = make_scorer(balanced_accuracy_score)
    importance = {}
    for name, x, y in (("unsw_official_test", test[shared], y_unsw), ("bot_iot_sample", bot[shared], y_bot)):
        result = permutation_importance(model, x, y, scoring=scorer, n_repeats=REPEATS, random_state=SEED, n_jobs=1)
        importance[name] = pd.DataFrame({"feature": shared, "balanced_accuracy_decrease_mean": result.importances_mean,
                                         "balanced_accuracy_decrease_std": result.importances_std})
    table = importance["unsw_official_test"].merge(importance["bot_iot_sample"], on="feature", suffixes=("_unsw", "_bot_iot"))
    table["rank_unsw"] = table["balanced_accuracy_decrease_mean_unsw"].rank(ascending=False, method="min").astype(int)
    table["rank_bot_iot"] = table["balanced_accuracy_decrease_mean_bot_iot"].rank(ascending=False, method="min").astype(int)
    table = table.sort_values("rank_unsw")
    rho = float(spearmanr(table["balanced_accuracy_decrease_mean_unsw"], table["balanced_accuracy_decrease_mean_bot_iot"]).statistic)

    shift_rows = []
    groups = {("UNSW-NB15", "Normal"): test[y_unsw == 0], ("UNSW-NB15", "Attack"): test[y_unsw == 1],
              ("BoT-IoT", "Normal"): bot[y_bot == 0], ("BoT-IoT", "Attack"): bot[y_bot == 1]}
    for column in NUMERIC:
        row = {"feature": column}
        for (dataset, label), frame in groups.items():
            for stat, value in describe(frame[column]).items():
                row[f"{dataset}_{label}_{stat}"] = value
        for label in ("Normal", "Attack"):
            row[f"ks_{label.lower()}_unsw_vs_bot"] = float(ks_2samp(groups[("UNSW-NB15", label)][column], groups[("BoT-IoT", label)][column]).statistic)
        shift_rows.append(row)
    shift = pd.DataFrame(shift_rows)
    vocabulary = {}
    for column in transfer.CATEGORICAL:
        vocabulary[column] = {f"{d} {l}": frame[column].astype(str).value_counts(normalize=True).head(5).round(4).to_dict() for (d, l), frame in groups.items()}

    OUT.mkdir(parents=True, exist_ok=False)
    table.to_csv(OUT / "permutation_importance_by_dataset.csv", index=False)
    shift.to_csv(OUT / "distribution_shift.csv", index=False)
    summary = {
        "experiment": "cross_dataset_feature_consistency_v1",
        "model": "identical refit of the 7-field transfer RF (not saved); reproduces the stored confusion matrices exactly and ROC-AUC to 1e-6",
        "reproduced_metrics": {"unsw_balanced_accuracy": within["balanced_accuracy"], "bot_iot_balanced_accuracy": across["balanced_accuracy"]},
        "permutation": {"scoring": "balanced accuracy", "n_repeats": REPEATS, "random_state": SEED,
                        "spearman_unsw_vs_bot_iot": rho, "rows": {"unsw_official_test": int(len(test)), "bot_iot_sample": int(len(bot))}},
        "categorical_top5_share": vocabulary,
        "elapsed_seconds": time.perf_counter() - started,
        "limitations": [
            "Seven shared fields only; the principal 42-feature model cannot be applied to BoT-IoT.",
            "BoT-IoT attack rows are a deterministic ~1/256 sample; Normal has 9,543 rows.",
            "Permutation importance measures this model's reliance on each field, not causal structure.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fmt = lambda v: f"{v:.4g}"  # noqa: E731
    lines = ["# Cross-Dataset Feature Consistency: UNSW-NB15 -> BoT-IoT (v1)", "",
             "Generated by `scripts/analyze_cross_dataset_feature_consistency_v1.py`. The 7-field transfer model was refitted with the original code and reproduces the stored confusion matrices exactly "
             f"(balanced accuracy {within['balanced_accuracy']:.3f} on UNSW-NB15, {across['balanced_accuracy']:.3f} on BoT-IoT).", "",
             "## Does the model rely on the same fields in both datasets?", "",
             "| Feature | Decrease in balanced accuracy, UNSW (rank) | Decrease, BoT-IoT (rank) |", "|---|---:|---:|"]
    for _, r in table.iterrows():
        lines.append(f"| {r.feature} | {r.balanced_accuracy_decrease_mean_unsw:.4f} ({r.rank_unsw}) | {r.balanced_accuracy_decrease_mean_bot_iot:.4f} ({r.rank_bot_iot}) |")
    lines += ["", f"Spearman rank correlation of the two importance profiles: {rho:.3f}.", "",
              "## How the shared fields shift between datasets (medians; KS statistic)", "",
              "| Feature | UNSW Normal | BoT-IoT Normal | KS Normal | UNSW Attack | BoT-IoT Attack | KS Attack |", "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in shift.iterrows():
        lines.append(f"| {r.feature} | {fmt(r['UNSW-NB15_Normal_median'])} | {fmt(r['BoT-IoT_Normal_median'])} | {r.ks_normal_unsw_vs_bot:.3f} | "
                     f"{fmt(r['UNSW-NB15_Attack_median'])} | {fmt(r['BoT-IoT_Attack_median'])} | {r.ks_attack_unsw_vs_bot:.3f} |")
    lines += ["", "## Categorical vocabularies (top-5 share)", ""]
    for column, groups_ in vocabulary.items():
        lines.append(f"- **{column}**: " + "; ".join(f"{k}: {v}" for k, v in groups_.items()))
    lines += ["", "## Limits", ""] + [f"- {item}" for item in summary["limitations"]] + [""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
