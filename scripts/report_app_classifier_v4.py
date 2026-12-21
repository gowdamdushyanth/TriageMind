"""Full report of the classifier in pipeline v4 on the official test file (20 Dec 2026).

Nothing is chosen here. The model and its settings were fixed by select_unsw_classifier_v3.py and set_normal_share_v1.py; this
script checks that the saved model gives their scores and writes what the app shows: every measure, the confusion matrix, the
scores per category, and how the error falls when unsure flows go to an analyst (AURC and AUGRC, Traub et al.,
arXiv 2407.01032, with 95% bootstrap intervals). The earlier classifier is measured the same way next to it.

Usage: python scripts/report_app_classifier_v4.py                 -> results/app_classifier_v4/
       python scripts/report_app_classifier_v4.py --version v5    -> results/app_classifier_v5/, for the classifier with balanced categories
                                                                     (balance_categories_v1.py, 21 Dec 2026)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402
from analyze_unsw_limits_v1 import areas, curve  # noqa: E402
from src.pipeline.flow_triage import load_pipeline_config  # noqa: E402

VERSION = "v5" if "--version" in sys.argv and sys.argv[sys.argv.index("--version") + 1] == "v5" else "v4"
OUT = ROOT / f"results/app_classifier_{VERSION}"
PIPELINES = {"app": f"configs/flow_pipeline_{VERSION}.json", "earlier_app": "configs/flow_pipeline_v3.json"}
BOOTSTRAPS = 500


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    test = pd.read_csv(v3.TEST, low_memory=False)
    truth = test["attack_cat"].astype(str).str.strip()
    classes = sorted(truth.unique())
    y, normal = truth.map({c: i for i, c in enumerate(classes)}).to_numpy(), classes.index("Normal")
    rng = np.random.default_rng(42)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS)]
    summary = {"experiment": f"app_classifier_{VERSION}", "note": __doc__, "flows": len(y), "models": {}}
    tables, curves, answers = [], [], {}
    for name, path in PIPELINES.items():
        artifacts = load_pipeline_config(ROOT / path)["artifacts"]
        information = json.loads((ROOT / artifacts["classifier_metadata"]).read_text(encoding="utf-8"))
        model = joblib.load(ROOT / artifacts["calibrated_classifier"])
        p = model.predict_proba(test[information["feature_columns"]])[:, [information["classes"].index(c) for c in classes]]
        chosen, confidence = p.argmax(axis=1), p.max(axis=1)
        answers[name] = chosen
        wrong, tau = chosen != y, float(information["abstention_threshold"])
        kept = confidence >= tau
        boot = pd.DataFrame([areas(confidence[i], wrong[i]) for i in draws])
        summary["models"][name] = {
            "model": artifacts["calibrated_classifier"], "artifact_sha256": v3.sha256(ROOT / artifacts["calibrated_classifier"]),
            "all_flows": v3.measures(y, p, normal), "threshold": tau, "coverage_at_threshold": float(kept.mean()), "error_at_threshold": float(wrong[kept].mean()),
            "curve": {k: {"value": v, "ci95": np.percentile(boot[k], [2.5, 97.5]).tolist()} for k, v in areas(confidence, wrong).items()},
            "deferred_by_category": pd.Series(~kept).groupby(truth).mean().round(4).to_dict()}
        scores = precision_recall_fscore_support(y, chosen, labels=range(len(classes)), zero_division=0)
        tables.append(pd.DataFrame({"model": name, "class": classes, "precision": scores[0], "recall": scores[1], "f1": scores[2], "support": scores[3]}))
        errors, n = curve(confidence, wrong)
        step = np.unique(np.linspace(0, len(n) - 1, 1001).astype(int))
        curves.append(pd.DataFrame({"model": name, "coverage": n[step] / len(n), "error_rate": errors[step] / n[step]}))
        if name == "app":
            matrix = pd.DataFrame(np.bincount(y * len(classes) + chosen, minlength=len(classes) ** 2).reshape(len(classes), -1), pd.Index(classes, name="true"), classes)
    summary["app_against_earlier_app"] = v3.compare(y, answers["app"], answers["earlier_app"], len(classes))
    source, key = {"v4": ("unsw_normal_share_v1", "new"), "v5": ("category_balance_v1", "with_factors")}[VERSION]
    recorded = json.loads((ROOT / "results" / source / "summary.json").read_text(encoding="utf-8"))["official_test"][key]
    if any(abs(summary["models"]["app"]["all_flows"][m] - recorded[m]) > 1e-9 for m in recorded):
        raise SystemExit("The saved model does not give the scores recorded when it was chosen.")
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    matrix.to_csv(OUT / "confusion_app.csv")
    pd.concat(tables).to_csv(OUT / "per_class.csv", index=False)
    pd.concat(curves).to_csv(OUT / "risk_coverage.csv", index=False)
    for name, m in summary["models"].items():
        print(name, {k: round(v, 4) for k, v in m["all_flows"].items()}, "coverage", round(m["coverage_at_threshold"], 4), "error", round(m["error_at_threshold"], 4))
        print("  ", {k: round(v["value"], 4) for k, v in m["curve"].items()})


if __name__ == "__main__":
    main()
