"""Is the learned severity level better than simpler ways of rating alerts, and what does each part of R(x) add? (22 Dec 2026)

Asked by the project guide: compare the severity with established prioritisation approaches, and justify the weights of R(x)
(T_I 0.6, C_A 0). Nothing is chosen or changed here.

Data   the 450 alerts with independent human labels (results/severity_model_v5/rated_alerts.csv, used as given), the
       classifier of pipeline v5, and the exact folds of select_severity_model_v4.py --version v5 (stratified 5-fold,
       10 repeats, seed 20261220, strata level and round). Levels Low / Medium / High+ (High and Critical together).
       Anything fitted is fitted on the training part of each fold only and scored on its held-out part.
Ways of rating
  always_low           every alert Low, the most frequent level
  category_table       one fixed level per predicted attack category, the way signature-based IDS and SIEM rules give each
                       alert type a fixed priority: the most frequent human level of that category in the training part
  one_part_<name>      one part of R(x) alone, with two cut-offs searched on the training part (macro-F1)
  r_x_synopsis_start   R(x) with the synopsis's starting weights and cut-offs (configs/flow_risk_v1.json); nothing fitted
  r_x_app              R(x) as the app computes it (configs/flow_risk_v5.json: weights fitted on 237 of these alerts on
                       12-13 Dec, so its score here is, if anything, too good)
  r_x_refit            R(x) with weights and cut-offs searched again on the training part
  r_x_without_<name>   the same search with one part left out: how much that part adds
                       (the settings found are shown as the equivalent R(x) whose weights sum to 1)
  learned              the app's level (the model chosen inside each training part: results/severity_model_v5/held_out_levels.csv)
Also   Spearman correlation of each part and of R(x) with the human level, with 95% bootstrap intervals (2,000 draws).

Usage: python scripts/evaluate_severity_baselines_v1.py   -> results/severity_baselines_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import select_severity_model_v4 as sm  # noqa: E402
from src.risk.flow_components import load_flow_risk_config  # noqa: E402
from src.risk.severity_model import LEVELS  # noqa: E402

RATED = ROOT / "results/severity_model_v5/rated_alerts.csv"
HELD_OUT = ROOT / "results/severity_model_v5/held_out_levels.csv"
CLASSIFIER = ROOT / "models/unsw_nb15_blend_v3"
OUT = ROOT / "results/severity_baselines_v1"
FOLDS, REPEATS, SEED, DRAWS = sm.FOLDS, sm.REPEATS, sm.SEED, 2000


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    table = pd.read_csv(RATED).set_index("case_id")
    held = pd.read_csv(HELD_OUT).set_index("case_id")
    if list(held.index) != list(table.index):
        raise SystemExit("The saved held-out levels are not in the order of the rated alerts.")
    flows = pd.read_csv(cv.TEST, low_memory=False).set_index("id").loc[table["flow"]]
    y = np.minimum(table["label"].map(cv.SEVERITY_ORDER.index).to_numpy(), 2)
    later = (table["round"] == "later 150").to_numpy()
    strata = y * 2 + later
    parts, rows, _, score = sm.inputs(flows, CLASSIFIER)
    if np.abs(score.round(6) - held["r_x"].to_numpy()).max() > 2e-6:
        raise SystemExit("R(x) differs from the value saved with the severity model.")
    information = json.loads((CLASSIFIER / "metadata.json").read_text(encoding="utf-8"))
    predicted = np.asarray(information["classes"])[joblib.load(CLASSIFIER / information["artifact"]).predict_proba(
        flows[information["feature_columns"]]).argmax(axis=1)]

    def fixed(config: str) -> np.ndarray:
        settings = load_flow_risk_config(ROOT / config)
        return cv.bands(parts, [settings["weights"][n] for n in cv.NAMES],
                        [settings["severity_thresholds"][k] for k in ("low_medium", "medium_high")])

    runs = {"always_low": [np.zeros(len(y), int)], "r_x_synopsis_start": [fixed("configs/flow_risk_v1.json")],
            "r_x_app": [fixed("configs/flow_risk_v5.json")],
            "learned": [held[f"held_out_repeat_{r + 1}"].map(LEVELS.index).to_numpy() for r in range(REPEATS)]}
    searched = {"category_table": None, "r_x_refit": parts, **{f"one_part_{n}": parts * (np.arange(5) == i) for i, n in enumerate(cv.NAMES)},
                **{f"r_x_without_{n}": parts * (np.arange(5) != i) for i, n in enumerate(cv.NAMES)}}
    runs |= {k: [np.zeros(len(y), int) for _ in range(REPEATS)] for k in searched}
    weights_found = {k: [] for k in searched if k != "category_table"}
    for i, (train, test) in enumerate(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(rows, strata)):
        for name, matrix in searched.items():
            if name == "category_table":
                levels = pd.Series(y[train]).groupby(predicted[train]).agg(lambda s: s.value_counts().sort_index().idxmax())
                fallback = int(pd.Series(y[train]).value_counts().sort_index().idxmax())
                runs[name][i // FOLDS][test] = [int(levels.get(c, fallback)) for c in predicted[test]]
                continue
            w, t, _ = cv.JointSearch(matrix[train], 3).fit(y[train], np.arange(len(train)), "macro_f1")
            runs[name][i // FOLDS][test] = cv.bands(matrix[test], w, t)
            used = np.asarray(w, float) * matrix.any(axis=0)  # a part left out has no effect, whatever its weight in the grid
            weights_found[name].append({"weights": dict(zip(cv.NAMES, np.round(used / used.sum(), 3).tolist())),
                                        "cut_offs": np.round(np.asarray(t) / used.sum(), 3).tolist()})
        print(i + 1, "of", FOLDS * REPEATS, flush=True)

    sample = np.random.default_rng(SEED).integers(0, len(y), (DRAWS, len(y)))
    boot = {k: np.mean([cv.macro_f1(y, z, sample) for z in v], axis=0) for k, v in runs.items()}
    results = {k: {**sm.measures(y, v), "macro_f1_ci95": np.percentile(boot[k], [2.5, 97.5]).tolist(),
                   "learned_minus_this": {"macro_f1": float((boot["learned"] - boot[k]).mean()),
                                          "ci95": np.percentile(boot["learned"] - boot[k], [2.5, 97.5]).tolist()}}
               for k, v in runs.items()}
    order = {"P_A": 0, "C_A": 1, "E_X": 2, "I_P": 3, "T_I": 4}
    correlation = {}
    for name, values in [*((n, parts[:, j]) for n, j in order.items()), ("R(x)", score)]:
        rho = spearmanr(values, y).statistic
        draws = [spearmanr(values[s], y[s]).statistic for s in sample[:DRAWS]]
        correlation[name] = {"spearman": float(rho), "ci95": np.nanpercentile(draws, [2.5, 97.5]).tolist()}
    common = {k: pd.Series([str(w) for w in v]).value_counts().head(3).to_dict() for k, v in weights_found.items()}
    category_levels = pd.crosstab(predicted, np.asarray(["Low", "Medium", "High+"])[y]).to_dict(orient="index")
    summary = {"experiment": "severity_baselines_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "alerts": int(len(y)), "levels": {lvl: int((y == i).sum()) for i, lvl in enumerate(("Low", "Medium", "High+"))},
               "cross_validated": results, "spearman_with_human_level": correlation,
               "most_frequent_settings_found": common, "human_levels_by_predicted_category": category_levels,
               "part_correlations": pd.DataFrame(parts, columns=cv.NAMES).corr(method="spearman").round(3).to_dict()}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, v in results.items():
        print(f"{k:22s} macro-F1 {v['macro_f1']['mean']:.3f} {np.round(v['macro_f1_ci95'], 3)} accuracy {v['accuracy']['mean']:.3f} "
              f"kappa {v['weighted_kappa']['mean']:.3f} serious caught {v['serious_caught']['mean']:.3f}  learned-this "
              f"{v['learned_minus_this']['macro_f1']:+.3f} {np.round(v['learned_minus_this']['ci95'], 3)}")
    print(json.dumps(correlation, indent=1))
    print(json.dumps(common, indent=1))


if __name__ == "__main__":
    main()
