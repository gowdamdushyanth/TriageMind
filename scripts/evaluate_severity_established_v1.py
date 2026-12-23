"""The learned severity level against two established ways of prioritising alerts (23 Dec 2026).

Asked by the project guide (point 34): compare the severity model with established incident-prioritisation approaches. The first
comparison (results/severity_baselines_v1) used a fixed level per category learned from the ratings, and parts of R(x). Here two
schemes that others defined are added. Nothing in the app is chosen or changed.

Data   exactly as results/severity_baselines_v1: the 450 alerts with independent human labels, the app's classifier, the same
       folds (stratified 5-fold, 10 repeats, seed 20261220) and the same levels Low / Medium / High+.
Ways of rating (fixed here, before the run)
  suricata_priority  the default priority of the Suricata IDS (etc/classification.config of OISF/suricata, unchanged since
                     February 2021): every rule has a class type, and every class type a priority from 1 (most urgent) to 4.
                     Each predicted UNSW-NB15 category is given the class type that matches its definition in the data set's
                     paper (Moustafa and Slay 2015). Priority 1 is High+, 2 is Medium, 3 and 4 are Low. Nothing is fitted.
                       Normal          not-suspicious       3      Reconnaissance  attempted-recon       2
                       Analysis        network-scan         3      DoS             attempted-dos         2
                       Fuzzers         misc-attack          2      Generic         misc-attack           2
                       Backdoor        trojan-activity      1      Exploits        attempted-admin       1
                       Shellcode       shellcode-detect     1      Worms           trojan-activity       1
  impact_x_confidence  the score of risk-based alerting (Splunk Enterprise Security: risk = impact x confidence): impact from
                     the Suricata priority above (1 -> 1, 2 -> 2/3, 3 or 4 -> 1/3), confidence = the classifier's probability
                     of its category. Two cut-offs are searched on the training part of each fold (macro-F1), as a SOC would
                     tune its risk thresholds (among 101 quantiles of the training scores), and scored on the held-out part.
  learned            the app's level, as in results/severity_baselines_v1 (held-out levels of results/severity_model_v5)
Measures as results/severity_baselines_v1 (macro-F1 with a 95% bootstrap interval, accuracy, weighted kappa, serious alerts
       caught), and the paired bootstrap of learned minus each scheme (2,000 draws).

Usage: python scripts/evaluate_severity_established_v1.py   -> results/severity_established_v1/summary.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import select_severity_model_v4 as sm  # noqa: E402
from src.risk.severity_model import LEVELS  # noqa: E402

RATED = ROOT / "results/severity_model_v5/rated_alerts.csv"
HELD_OUT = ROOT / "results/severity_model_v5/held_out_levels.csv"
CLASSIFIER = ROOT / "models/unsw_nb15_blend_v3"
OUT = ROOT / "results/severity_established_v1"
FOLDS, REPEATS, SEED, DRAWS = sm.FOLDS, sm.REPEATS, sm.SEED, 2000
CLASSTYPE = {"Normal": ("not-suspicious", 3), "Analysis": ("network-scan", 3), "Reconnaissance": ("attempted-recon", 2),
             "DoS": ("attempted-dos", 2), "Fuzzers": ("misc-attack", 2), "Generic": ("misc-attack", 2),
             "Backdoor": ("trojan-activity", 1), "Exploits": ("attempted-admin", 1), "Shellcode": ("shellcode-detect", 1),
             "Worms": ("trojan-activity", 1)}


def cut(score: np.ndarray, low_medium: float, medium_high: float) -> np.ndarray:
    return (score >= low_medium).astype(int) + (score >= medium_high).astype(int)


def macro_f1(y: np.ndarray, z: np.ndarray) -> float:
    scores = []
    for level in range(3):
        hit, said, real = np.sum((z == level) & (y == level)), np.sum(z == level), np.sum(y == level)
        scores.append(0.0 if hit == 0 else 2 * hit / (said + real))
    return float(np.mean(scores))


def search(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The two cut-offs, among 101 quantiles of the training scores, with the best macro-F1; ties go to the lower cut-offs."""
    values = np.unique(np.quantile(score, np.linspace(0, 1, 101)))
    best, found = -1.0, (values[0], values[-1])
    for i, a in enumerate(values):
        for b in values[i:]:
            f1 = macro_f1(y, cut(score, a, b))
            if f1 > best + 1e-12:
                best, found = f1, (a, b)
    return found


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
    information = json.loads((CLASSIFIER / "metadata.json").read_text(encoding="utf-8"))
    probabilities = joblib.load(CLASSIFIER / information["artifact"]).predict_proba(flows[information["feature_columns"]])
    predicted = np.asarray(information["classes"])[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    priority = np.asarray([CLASSTYPE[c][1] for c in predicted])
    impact = np.select([priority == 1, priority == 2], [1.0, 2 / 3], 1 / 3)
    risk = impact * confidence

    runs = {"suricata_priority": [np.select([priority == 1, priority == 2], [2, 1], 0)],
            "learned": [held[f"held_out_repeat_{r + 1}"].map(LEVELS.index).to_numpy() for r in range(REPEATS)],
            "impact_x_confidence": [np.zeros(len(y), int) for _ in range(REPEATS)]}
    cut_offs = []
    for i, (train, test) in enumerate(RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=SEED).split(flows, strata)):
        a, b = search(risk[train], y[train])
        runs["impact_x_confidence"][i // FOLDS][test] = cut(risk[test], a, b)
        cut_offs.append([round(float(a), 4), round(float(b), 4)])
    sample = np.random.default_rng(SEED).integers(0, len(y), (DRAWS, len(y)))
    boot = {k: np.mean([cv.macro_f1(y, z, sample) for z in v], axis=0) for k, v in runs.items()}
    results = {k: {**sm.measures(y, v), "macro_f1_ci95": np.percentile(boot[k], [2.5, 97.5]).tolist(),
                   "learned_minus_this": {"macro_f1": float((boot["learned"] - boot[k]).mean()),
                                          "ci95": np.percentile(boot["learned"] - boot[k], [2.5, 97.5]).tolist()}}
               for k, v in runs.items()}
    earlier = json.loads((ROOT / "results/severity_baselines_v1/summary.json").read_text(encoding="utf-8"))["cross_validated"]
    if abs(earlier["learned"]["macro_f1"]["mean"] - results["learned"]["macro_f1"]["mean"]) > 1e-9:
        raise SystemExit("The learned level does not score as in results/severity_baselines_v1")
    summary = {"experiment": "severity_established_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "alerts": int(len(y)), "levels": {lvl: int((y == i).sum()) for i, lvl in enumerate(("Low", "Medium", "High+"))},
               "classtype_by_category": {c: {"classtype": t, "priority": p} for c, (t, p) in CLASSTYPE.items()},
               "cross_validated": results, "impact_x_confidence_cut_offs_found": pd.Series([str(c) for c in cut_offs]).value_counts().head(5).to_dict(),
               "for_reference_from_severity_baselines_v1": {k: {"macro_f1": earlier[k]["macro_f1"]["mean"], "ci95": earlier[k]["macro_f1_ci95"]}
                                                           for k in ("always_low", "category_table", "r_x_app", "r_x_refit")}}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k, v in results.items():
        print(f"{k:20s} macro-F1 {v['macro_f1']['mean']:.3f} {np.round(v['macro_f1_ci95'], 3)} accuracy {v['accuracy']['mean']:.3f} "
              f"kappa {v['weighted_kappa']['mean']:.3f} serious caught {v['serious_caught']['mean']:.3f}  learned-this "
              f"{v['learned_minus_this']['macro_f1']:+.3f} {np.round(v['learned_minus_this']['ci95'], 3)}")
    print(summary["impact_x_confidence_cut_offs_found"])


if __name__ == "__main__":
    main()
