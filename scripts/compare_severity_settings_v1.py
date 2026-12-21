"""All severity settings of the project on the same 450 rated alerts (20 Dec 2026). Nothing is fitted here.

  starting settings  the synopsis's weights and cut-offs (configs/flow_risk_v1.json), classifier of pipeline v3
  v2, v3             the two sets of weights learned from ratings, classifier of pipeline v3. Both were fitted on 237 of these
                     alerts, so their scores are, if anything, too good
  v4                 the model of pipeline v4: the held-out levels saved by select_severity_model_v4.py (ten repeats), so no
                     alert was rated by a model that had seen it
  always Low         the simplest possible answer

Three levels (High and Critical together) and all four. 95% intervals: 2,000 bootstrap samples of alerts.

Usage: python scripts/compare_severity_settings_v1.py                 -> results/severity_settings_v1/summary.json
       python scripts/compare_severity_settings_v1.py --version v5    -> results/severity_settings_v2/summary.json, with "v5" in place of "v4"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_severity_final_labels_cv_v1 as cv  # noqa: E402
import select_severity_model_v4 as v4  # noqa: E402
import severity_fresh150_v1 as fresh  # noqa: E402
from src.risk.flow_components import FlowRiskScorer, load_bounds, load_flow_risk_config  # noqa: E402

OUT = ROOT / {"v4": "results/severity_settings_v1", "v5": "results/severity_settings_v2"}[v4.VERSION]


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    table = v4.labels()
    flows = pd.read_csv(cv.TEST, low_memory=False).set_index("id").loc[table["flow"]]
    truth = table["label"].map(cv.SEVERITY_ORDER.index).to_numpy()
    information = json.loads((v4.OLD / "metadata.json").read_text(encoding="utf-8"))
    columns, classes = information["feature_columns"], information["classes"]
    p = joblib.load(v4.OLD / information["artifact"]).predict_proba(flows[columns])
    levels = {"always_low": [np.zeros(len(table), int)]}
    for name, path in (("initial", fresh.RISK["initial"]), ("v2", fresh.RISK["v2"]), ("v3", fresh.RISK["v3"])):
        scorer = FlowRiskScorer(load_bounds(cv.BOUNDS), load_flow_risk_config(path))
        levels[name] = [np.array([cv.SEVERITY_ORDER.index(scorer.assess(f, dict(zip(classes, map(float, q)))).severity) for f, q in zip(flows[columns].to_dict("records"), p)])]
    held_out = pd.read_csv(v4.OUT / "held_out_levels.csv").set_index("case_id").loc[table.index]
    critical = (held_out["r_x"] >= load_flow_risk_config(fresh.RISK["v3"])["severity_thresholds"]["high_critical"]).to_numpy()
    levels[v4.VERSION] = []
    for repeat in range(v4.REPEATS):
        z = held_out[f"held_out_repeat_{repeat + 1}"].map(cv.SEVERITY_ORDER.index).to_numpy()
        levels[v4.VERSION].append(np.where((z == 2) & critical, 3, z))
    if not np.array_equal(np.minimum(levels["v3"][0], 2), held_out["v3_as_the_app_had_it"].map(cv.SEVERITY_ORDER.index).to_numpy()):
        raise RuntimeError("v3 is not reproduced")
    sample = np.random.default_rng(v4.SEED).integers(0, len(truth), (v4.DRAWS, len(truth)))
    three = np.minimum(truth, 2)
    boot = {k: np.mean([cv.macro_f1(three, np.minimum(z, 2), sample) for z in v], axis=0) for k, v in levels.items()}
    result = {}
    for name, runs in levels.items():
        merged = [np.minimum(z, 2) for z in runs]
        result[name] = {"three_levels": {**v4.measures(three, merged), "macro_f1_ci95": np.percentile(boot[name], [2.5, 97.5]).tolist(),
                                         "false_high_alerts": float(np.mean([((z == 2) & (three != 2)).sum() for z in merged])),
                                         "right": float(np.mean([(z == three).sum() for z in merged])),
                                         "serious_medium_or_higher": float(np.mean([((z >= 1) & (three == 2)).sum() for z in merged]))},
                        "four_levels": cv.report(truth, runs, cv.SCHEMES["four_class"])}
    now = boot[v4.VERSION]
    gap = {f"{v4.VERSION} minus {k}": {"mean": float((now - boot[k]).mean()), "ci95": np.percentile(now - boot[k], [2.5, 97.5]).tolist()} for k in ("initial", "v2", "v3")}
    summary = {"experiment": OUT.name, "note": __doc__, "alerts": len(table), "serious_alerts": int((three == 2).sum()),
               "labels": table["label"].value_counts().to_dict(), "settings": result, "macro_f1_differences": gap}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, r in result.items():
        t = r["three_levels"]
        print(f"{name:11s} macro-F1 {t['macro_f1']['mean']:.3f} {np.round(t['macro_f1_ci95'], 2)} accuracy {t['accuracy']['mean']:.3f} right {t['right']:.0f} caught {t['serious_caught']['mean']:.3f} "
              f"false High {t['false_high_alerts']:.1f} | four levels {r['four_levels']['macro_f1']['mean']:.3f}")
    print(gap, summary["serious_alerts"])


if __name__ == "__main__":
    main()
