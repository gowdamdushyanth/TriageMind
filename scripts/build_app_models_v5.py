"""Build the app's own models again, for example on a new computer (models/ is not in git).

The choices are not made again. They are read from the saved results: which members, the calibration power, the expected share
of normal traffic, the category factors, the threshold and the kind of severity model. After each step the script checks the model against the
saved scores and stops if they differ. It never replaces an existing model.

  1. classifier          models/unsw_nb15_blend_v3          needs the UNSW-NB15 files (fetch_and_verify_data_v1.py)
  2. severity model      models/flow_severity_v5            needs step 1; the ratings come from results/severity_model_v5/rated_alerts.csv
  3. mapping confidence  models/flow_mapping_confidence_v3  from the saved ratings in results/flow_mapping_confidence_v3
  3b. Critical rule      models/critical_rule_v6             the setting chosen in results/critical_rule_v6/summary.json (pipeline v6)
  4. search data         data/cache/attack_embeddings       the sentence vectors of the attack examples, so that the app's first search is quick

Usage: python scripts/build_app_models_v5.py [--folder models]    (about 8 minutes)
       With another folder only steps 1 and 2 run, to check that they give the same models.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "10"  # XGBoost's trees depend on the number of threads; the app's model was trained with ten

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402

sys.argv[1:1] = ["--version", "v5"]  # the severity script reads its version from the command line
import select_severity_model_v4 as severity  # noqa: E402

del sys.argv[1:3]
from src.risk.severity_model import LEVELS, CriticalRule, LearnedSeverity  # noqa: E402
from src.triage.flow_classifier import BlendedFlowClassifier, FlowFeatures, share_factors  # noqa: E402
from src.triage.mitre_retrieval import MitreRetriever  # noqa: E402

TOLERANCE = 0.002  # another processor or library build may round differently


def saved(relative: str) -> dict:
    return json.loads((ROOT / "results" / relative / "summary.json").read_text(encoding="utf-8"))


def write(folder: Path, name: str, model, information: dict) -> None:
    folder.mkdir(parents=True)
    joblib.dump(model, folder / name, compress=3)
    (folder / "metadata.json").write_text(json.dumps({"artifact": name, "artifact_sha256": v3.sha256(folder / name), **information}, indent=2), encoding="utf-8")


def classifier(folder: Path) -> None:
    choice, share, balance = saved("unsw_classifier_selection_v3"), saved("unsw_normal_share_v1"), saved("category_balance_v1")
    classes = choice["classes"]
    train, test = pd.read_csv(v3.TRAIN, low_memory=False), pd.read_csv(v3.TEST, low_memory=False)
    fields = [c for c in train.columns if c not in v3.NON_FEATURE_COLUMNS]
    y, truth = (f["attack_cat"].astype(str).str.strip().map({c: i for i, c in enumerate(classes)}).to_numpy() for f in (train, test))
    features = FlowFeatures().fit(train[fields])
    matrix, normal = features.transform(train[fields]), classes.index("Normal")
    chosen = share["choice_on_held_out_training_flows"]
    power = choice["held_out_training_folds"]["power"]
    model = BlendedFlowClassifier(features, {n: m.fit(matrix, y) for n, m in v3.members().items() if n in choice["members"]}, classes, power,
                                  share_factors(np.bincount(y, minlength=len(classes)) / len(y), normal, chosen["share"]) * np.array([balance["factors"][c] for c in classes]))
    now, before = v3.measures(truth, model.predict_proba(test[fields]), normal), balance["official_test"]["with_factors"]
    gap = max(abs(now[m] - before[m]) for m in ("macro_f1", "accuracy", "attacks_found"))
    print(f"classifier: macro-F1 {now['macro_f1']:.4f}, accuracy {now['accuracy']:.4f}; largest difference from the saved scores {gap:.6f}", flush=True)
    if gap > TOLERANCE:
        raise SystemExit("The classifier differs from the saved results. Check that the packages are those in requirements-lock-py313.txt.")
    write(folder, "classifier.joblib", model, {
        "classes": classes, "normal_class": "Normal", "feature_columns": fields, "categorical_columns": ["proto", "service", "state"],
        "abstention_threshold": balance["operating_point"]["threshold"], "members": choice["members"],
        "calibration_method": f"one power ({power:.4f}) fitted on held-out folds", "trained_on": "whole official training file",
        "training_sha256": v3.sha256(v3.TRAIN), "expected_share_of_normal_traffic": chosen["share"], "category_factors": balance["factors"],
        "built_by": "scripts/build_app_models_v5.py", "results": "results/category_balance_v1/summary.json"})


def severity_model(folder: Path, artifact: Path) -> None:
    name = saved("severity_model_v5")["final_candidate"]
    table = severity.labels()
    flows = pd.read_csv(v3.TEST, low_memory=False).set_index("id").loc[table["flow"]]
    y = np.minimum(table["label"].map(severity.cv.SEVERITY_ORDER.index).to_numpy(), 2)
    _, rows, names, score = severity.inputs(flows, artifact)
    recorded = pd.read_csv(severity.OUT / "held_out_levels.csv").set_index("case_id").loc[table.index, "r_x"].to_numpy()
    gap = float(np.abs(score - recorded).max())
    print(f"severity: {name} on {len(y)} rated alerts; largest difference in R(x) {gap:.6f}", flush=True)
    if gap > TOLERANCE:
        raise SystemExit("The inputs of the severity model differ from the saved results.")
    write(folder, "model.joblib", [f.fit(rows, y).set_params(n_jobs=1) for f in severity.forests(name)], {
        "levels": list(LEVELS), "fields": names, "candidate": name, "trained_on": f"{len(y)} alerts with independent human severity labels, used as given",
        "classifier_sha256": v3.sha256(artifact / "classifier.joblib"), "built_by": "scripts/build_app_models_v5.py", "results": "results/severity_model_v5/summary.json"})
    LearnedSeverity.load(folder)


def critical_rule(folder: Path) -> None:
    """The rule of pipeline v6 that turns High into Critical: only a setting, read from the saved result."""
    saved = json.loads((ROOT / "results/critical_rule_v6/summary.json").read_text(encoding="utf-8"))
    if saved["final_rule"] != "rubric" or not saved["adopted_by_the_rule"]:
        raise SystemExit("The saved Critical rule is not one this script can rebuild.")
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({
        "rule": "rubric", "setting": saved["final_setting"], "services": ["http", "ftp", "ftp-data", "smtp", "pop3", "ssh"], "state": "FIN",
        "trained_on": "530 alerts with independent human severity labels (300, 150 and 80), used as given",
        "built_by": "scripts/build_app_models_v5.py", "results": "results/critical_rule_v6/summary.json"}, indent=2), encoding="utf-8")
    CriticalRule.load(folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=ROOT / "models")
    folder = parser.parse_args().folder.resolve()
    for name, build in (("unsw_nb15_blend_v3", classifier), ("flow_severity_v5", lambda f: severity_model(f, folder / "unsw_nb15_blend_v3"))):
        if (folder / name).exists():
            print(f"{name}: already there, not replaced")
        else:
            build(folder / name)
    if (folder / "critical_rule_v6").exists():
        print("critical_rule_v6: already there, not replaced")
    else:
        critical_rule(folder / "critical_rule_v6")
    mapping = folder / "flow_mapping_confidence_v3"
    if folder == ROOT / "models" and not mapping.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/fit_flow_mapping_confidence_v2.py"), "--version", "v5", "--rebuild"], check=True)
    if folder == ROOT / "models":
        print("search data: turning the attack examples into sentence vectors (quick if they are already saved)", flush=True)
        MitreRetriever().prepare_examples()
    print("Done.")


if __name__ == "__main__":
    main()
