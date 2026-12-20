"""Paired fold-level comparison of the matched-weight RF / DT / HGB runs (no retraining).

Reads results/unsw_grouped_three_model_v1/run_{balanced,unweighted}/fold_metrics.csv and writes
results/unsw_grouped_three_model_v1/paired_fold_comparison_v1.json (refuses to overwrite).

For each pair of models within a weighting condition, on the five exact-vector-grouped folds:
  * mean macro-F1 difference and its range over folds,
  * exact two-sided Wilcoxon signed-rank test (with 5 folds the smallest possible p is 0.0625),
  * Nadeau-Bengio corrected resampled t-test (variance x (1/k + n_test/n_train)).
Five dependent folds give low power: these are sensitivity analyses, not proof of a general winner.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/unsw_grouped_three_model_v1"
OUT = BASE / "paired_fold_comparison_v1.json"
# v2 adds the nested-tuning run; v1 (balanced, unweighted) is kept unchanged.
RUNS = {"balanced": "run_balanced", "unweighted": "run_unweighted", "tuned": "run_model_specific_tuned"}


def corrected_t(diffs: pd.Series, test_fraction: float) -> dict:
    k = len(diffs)
    mean, var = float(diffs.mean()), float(diffs.var(ddof=1))
    corrected = var * (1.0 / k + test_fraction / (1.0 - test_fraction))
    if corrected == 0:
        return {"t": None, "p": None, "ci95": [mean, mean]}
    t = mean / math.sqrt(corrected)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    half = stats.t.ppf(0.975, df=k - 1) * math.sqrt(corrected)
    return {"t": t, "df": k - 1, "p": p, "ci95": [mean - half, mean + half]}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=["balanced", "unweighted"], choices=sorted(RUNS))
    parser.add_argument("--output", default=OUT.name, help="file name inside results/unsw_grouped_three_model_v1")
    args = parser.parse_args()
    out = BASE / args.output
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}")
    result = {"metric": "f1_macro", "unit": "exact-vector-grouped outer fold (k=5)", "conditions": {}}
    for condition in args.conditions:
        folds = pd.read_csv(BASE / RUNS[condition] / "fold_metrics.csv")
        table = folds.pivot(index="fold", columns="model", values="f1_macro")
        n_total = folds.groupby("fold")["n"].first().sum()
        test_fraction = float(folds.groupby("fold")["n"].first().mean() / n_total)
        block = {"fold_macro_f1": table.round(6).to_dict(), "mean_macro_f1": table.mean().round(6).to_dict(), "pairs": {}}
        for a, b in itertools.combinations(sorted(table.columns), 2):
            diffs = table[a] - table[b]
            wilcoxon = stats.wilcoxon(table[a], table[b], alternative="two-sided", method="exact")
            block["pairs"][f"{a} - {b}"] = {
                "mean_difference": float(diffs.mean()),
                "min_fold_difference": float(diffs.min()),
                "max_fold_difference": float(diffs.max()),
                "folds_where_first_is_better": int((diffs > 0).sum()),
                "wilcoxon_exact": {"statistic": float(wilcoxon.statistic), "p": float(wilcoxon.pvalue)},
                "nadeau_bengio_corrected_t": corrected_t(diffs, test_fraction),
            }
        result["conditions"][condition] = block
    result["interpretation_limits"] = [
        "Five dependent folds give low power; with k=5 the exact Wilcoxon p cannot go below 0.0625.",
        ("The tuned condition selected hyperparameters by inner grouped CV within each outer training fold." if "tuned" in args.conditions
         else "Fixed simple hyperparameters (no tuning); the nested-tuning configuration was not run."),
        "Grouping by exact feature vector does not establish host, session or temporal independence.",
    ]
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({c: {"mean_macro_f1": v["mean_macro_f1"],
                          "pairs": {p: {"mean_diff": round(x["mean_difference"], 4),
                                        "first_better_in_folds": x["folds_where_first_is_better"],
                                        "wilcoxon_p": round(x["wilcoxon_exact"]["p"], 4),
                                        "corrected_t_p": None if x["nadeau_bengio_corrected_t"]["p"] is None
                                        else round(x["nadeau_bengio_corrected_t"]["p"], 4)}
                                    for p, x in v["pairs"].items()}}
                      for c, v in result["conditions"].items()}, indent=1))


if __name__ == "__main__":
    main()
