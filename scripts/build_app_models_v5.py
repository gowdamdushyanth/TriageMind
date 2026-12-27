"""Build the app's own models again, for example on a new computer (models/ is not in git).

The choices are not made again. They are read from the saved results: which members, the calibration power, the expected share
of normal traffic, the category factors, the threshold and the kind of severity model. After each step the script checks the model against the
saved scores and stops if they differ. It never replaces an existing model.

  1. classifier          models/unsw_nb15_blend_v3          needs the UNSW-NB15 files (fetch_and_verify_data_v1.py)
  2. severity model      models/flow_severity_v5            needs step 1; the ratings come from results/severity_model_v5/rated_alerts.csv
  3. mapping confidence  models/flow_mapping_confidence_v3  from the saved ratings in results/flow_mapping_confidence_v3
  3b. Critical rule      models/critical_rule_v6             the setting chosen in results/critical_rule_v6/summary.json (pipelines v6 and v7)
                         models/critical_rule_v8             the stricter rule of results/critical_rule_v8/summary.json (pipeline v8)
                         models/critical_rule_v9             the same with the lower limit of round 6, results/critical_rule_v9/summary.json (the app, pipeline v9)
  3c. network check      models/network_check_v1             the method and cut-off of configs/network_check_v1.json, fitted on the training file
  3d. ordinary traffic   models/ordinary_traffic_v1          5,000 attack flows of the training file (six fields), used when the app learns the ordinary
                         traffic of another network (src/pipeline/ordinary_traffic.py)
  3e. all names          models/unsw_nb15_all_names_v1       the names that fit an attack flow, learned from results/all_names_v1/training_names.npz
                         models/unsw_nb15_all_names_v2       the same with one way for each name, and once more with the destination port (the app, pipeline v12)
  4. search data         data/cache/attack_embeddings       the sentence vectors of the attack examples, so that the app's first search is quick

Usage: python scripts/build_app_models_v5.py [--folder models]    (6 to 11 minutes)
       With another folder only steps 1, 2 and 3b to 3e run, to check that they give the same models.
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
from src.model_file import record_model  # noqa: E402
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


def critical_rule_v8(folder: Path) -> None:
    """The stricter rule of pipeline v8, as saved by scripts/select_critical_rule_v8.py."""
    saved = json.loads((ROOT / "results/critical_rule_v8/summary.json").read_text(encoding="utf-8"))
    if not saved["adopted"]:
        raise SystemExit("The saved Critical rule of v8 was not adopted.")
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({**saved["rule"], "tested_on": "34 new alerts of severity round 5 with independent human labels",
        "built_by": "scripts/build_app_models_v5.py", "results": "results/critical_rule_v8/summary.json"}, indent=2), encoding="utf-8")
    CriticalRule.load(folder)


def critical_rule_v9(folder: Path) -> None:
    """The rule of pipeline v9 with the lower limit that round 6 supported, as saved by scripts/select_critical_rule_v9.py."""
    saved = json.loads((ROOT / "results/critical_rule_v9/summary.json").read_text(encoding="utf-8"))
    if not saved["adopted"]:
        raise SystemExit("The saved Critical rule of v9 was not adopted.")
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({**saved["rule"], "tested_on": saved["tested_on"], "built_by": "scripts/build_app_models_v5.py",
                                                      "results": "results/critical_rule_v9/summary.json"}, indent=2), encoding="utf-8")
    CriticalRule.load(folder)


def network_check(folder: Path) -> None:
    """The check for files from another network, with the method and the cut-off chosen by scripts/evaluate_network_check_v1.py."""
    import evaluate_network_check_v1 as check

    settings = json.loads(check.CONFIG.read_text(encoding="utf-8"))
    fitted = check.NetworkCheck(settings["method"]).fit(check.tidy(check.unsw(check.TRAIN), ["attack_cat"]))
    fitted.cutoff = settings["cutoff"]
    flags = fitted.unfamiliar(check.tidy(check.unsw(check.TEST), ["label"]))
    before = json.loads((check.OUT / "summary.json").read_text(encoding="utf-8"))["sets"]["official test file"]
    counts = before["distinct_flows"]
    expected = sum(before["unfamiliar_flows"][k] * counts[k] for k in counts) / sum(counts.values())
    print(f"network check: {flags.mean():.4f} of the official test flows are unfamiliar (saved: {expected:.4f})", flush=True)
    if abs(flags.mean() - expected) > TOLERANCE:
        raise SystemExit("The network check differs from the saved results.")
    folder.mkdir(parents=True)
    joblib.dump(fitted, folder / "check.joblib", compress=3)
    record_model(folder / "check.joblib", built_by="scripts/build_app_models_v5.py", settings="configs/network_check_v1.json")


def ordinary_traffic(folder: Path) -> None:
    """The known attacks that one of the five methods of src/pipeline/ordinary_traffic.py compares ordinary traffic with."""
    import normal_only_v1 as check
    from src.pipeline.ordinary_traffic import FIELDS, KNOWN_ATTACKS

    flows = check.attacks_of_unsw().sample(5_000, random_state=0)
    folder.mkdir(parents=True)
    flows[list(FIELDS)].to_csv(folder / KNOWN_ATTACKS.name, index=False)
    print(f"ordinary traffic: {len(flows):,} known attack flows saved", flush=True)


def every_name(folder: Path) -> None:
    """The adopted model of scripts/all_names_v1.py, from the saved names of the training flows."""
    import all_names_v1 as study

    choice = json.loads((study.OUT / "choice.json").read_text(encoding="utf-8"))
    packed = np.load(study.OUT / "training_names.npz")
    classes = [str(c) for c in packed["classes"]]
    truth, train = np.unpackbits(packed["names"], axis=1)[:, :len(classes)].astype(int), study.official("train")
    features = FlowFeatures().fit(train[study.fields()])
    model = study.models()["boosted"].fit(features.transform(train[study.fields()]), truth)
    limits = np.array([choice["limits"].get(c, 2.0) for c in classes])
    bundle = {"kind": "boosted", "add_own": True, "classes": classes, "limits": limits, "features": features, "models": {"boosted": model}, "table": None}
    rows = packed["rows"]
    own = train["attack_cat"].iloc[rows].map({c: i for i, c in enumerate(classes)}).to_numpy()
    answer = study.names_for(bundle, train[study.fields()].iloc[rows], own)
    same = float((answer == np.unpackbits(packed["answer"], axis=1)[:, :len(classes)].astype(bool)).all(axis=1).mean())
    print(f"all names: {same:.2%} of {len(rows):,} checked flows get the same names as before", flush=True)
    if same < 0.98:
        raise SystemExit("The model for all names differs from the saved results.")
    folder.mkdir(parents=True)
    joblib.dump(bundle, folder / "all_names.joblib", compress=3)
    record_model(folder / "all_names.joblib", built_by="scripts/build_app_models_v5.py", choice="results/all_names_v1/choice.json")


def every_name_v2(folder: Path) -> None:
    """The adopted models of scripts/all_names_v2.py: each name has its own way, with and without the destination port."""
    import all_names_v1 as first
    import all_names_v2 as study
    from src.pipeline.all_names import OWN, AllNames, matrix_of

    choice, packed, train = json.loads((study.OUT / "choice.json").read_text(encoding="utf-8")), np.load(first.OUT / "training_names.npz"), first.official("train")
    classes, X = [str(c) for c in packed["classes"]], train[first.fields()]
    truth, ports = np.unpackbits(packed["names"], axis=1)[:, :len(classes)].astype(int), np.load(study.OUT / "training_ports.npz")["ports"]
    features, versions = FlowFeatures().fit(X), {}
    for version, port in study.VERSIONS.items():
        if choice["adopted"][version]:
            picked = choice["chosen"][version]
            versions[version] = {"model": first.models()["boosted"].fit(matrix_of(features, X, ports if port else None), truth), "ways": [picked.get(c, {"way": OWN})["way"] for c in classes],
                                 "limits": np.array([np.inf if picked.get(c, {"limit": None})["limit"] is None else picked[c]["limit"] for c in classes])}
    bundle, check = {"kind": "per name", "classes": classes, "features": features, "versions": versions}, np.load(study.OUT / "check_answers.npz")
    names, rows = AllNames(bundle, threads=10), check["rows"]
    for version in versions:
        answer = names.answers(X.iloc[rows], check["probabilities"], ports[rows] if study.VERSIONS[version] else None)
        same = float((answer == np.unpackbits(check[version.replace(" ", "_")], axis=1)[:, :len(classes)].astype(bool)).all(axis=1).mean())
        print(f"all names v2, {version}: {same:.2%} of {len(rows):,} checked flows get the same names as before", flush=True)
        if same < 0.98:
            raise SystemExit("The model for all names differs from the saved results.")
    folder.mkdir(parents=True)
    joblib.dump(bundle, folder / "all_names.joblib", compress=3)
    record_model(folder / "all_names.joblib", built_by="scripts/build_app_models_v5.py", choice="results/all_names_v2/choice.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--folder", type=Path, default=ROOT / "models")
    folder = parser.parse_args().folder.resolve()
    for name, build in (("unsw_nb15_blend_v3", classifier), ("flow_severity_v5", lambda f: severity_model(f, folder / "unsw_nb15_blend_v3"))):
        if (folder / name).exists():
            print(f"{name}: already there, not replaced")
        else:
            build(folder / name)
    for name, build in (("critical_rule_v6", critical_rule), ("critical_rule_v8", critical_rule_v8), ("critical_rule_v9", critical_rule_v9),
                        ("network_check_v1", network_check), ("ordinary_traffic_v1", ordinary_traffic), ("unsw_nb15_all_names_v1", every_name), ("unsw_nb15_all_names_v2", every_name_v2)):
        if (folder / name).exists():
            print(f"{name}: already there, not replaced")
        else:
            build(folder / name)
    mapping = folder / "flow_mapping_confidence_v3"
    if folder == ROOT / "models" and not mapping.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts/fit_flow_mapping_confidence_v2.py"), "--version", "v5", "--rebuild"], check=True)
    if folder == ROOT / "models":
        print("search data: turning the attack examples into sentence vectors (quick if they are already saved)", flush=True)
        MitreRetriever().prepare_examples()
    print("Done.")


if __name__ == "__main__":
    main()
