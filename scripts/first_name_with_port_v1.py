"""Does the FIRST attack name get better if the destination port is known? (plan of 28 Dec 2026, before any score)

Asked by    the project guide (point 31). Since pipeline v12 the app shows every name that fits, and uses the port for that list if it is known. The first name, which counts in the
            usual macro-F1, still comes from the classifier of the 42 official fields. Those fields leave the port out, although every firewall records it.
Known       On separate capture days a Random Forest gained 0.030 and 0.045 macro-F1 from the port (results/minority_ports_v1). The port does not separate the twins of Analysis
            and Backdoor (78% and 82% stay), so these two are not expected to gain. The scores below were not known.
Ways        app       the classifier of the app (held-out probabilities of the training file, as used for pipeline v12)
            helper    the app and one more boosted model of the 42 fields, averaged
            port      the app and the same boosted model with the destination port as one more input, averaged
            The two averages get one factor per attack category, fitted as in balance_categories_v1.py on the other four folds.
Folds       the five groups of all_names_v2: flows with the same values or the same connection stay together. Training file only.
Measure     macro-F1 of the ten categories, one name for each flow. 95% intervals from 1,000 bootstrap samples of whole groups.
Adoption    all of: port better than app and better than helper, both intervals above 0 (so the port does it, not the extra model); gain over app at least 0.01;
            no category more than 0.01 below the app.
Test file   if adopted, opened once afterwards, only to report. Nothing is chosen from it.
Use         if adopted, the app shows the first name "with the port" beside the present one. Severity, techniques and decision do not change: they were tested with the present one.
Limits      One test network. Its attack tools may prefer ports that other attackers do not use.

Usage: python scripts/first_name_with_port_v1.py choose   -> results/first_name_with_port_v1/choice.json
       python scripts/first_name_with_port_v1.py report   -> results/first_name_with_port_v1/test_report.json (one time, only if adopted)
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "10")

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import all_names_v1 as first  # noqa: E402
import all_names_v2 as second  # noqa: E402
from balance_categories_v1 import apply, fit_factors  # noqa: E402
from src.pipeline.all_names import matrix_of  # noqa: E402

OUT, NEW = ROOT / "results/first_name_with_port_v1", ROOT / "models/unsw_nb15_first_name_port_v1"
DRAWS, LEAST_GAIN, MOST_LOSS = 1000, 0.01, 0.01


def boosted() -> XGBClassifier:
    return XGBClassifier(n_estimators=200, learning_rate=0.12, max_depth=8, min_child_weight=3, subsample=0.8, colsample_bytree=0.6, reg_lambda=2, tree_method="hist", max_bin=128,
                         objective="multi:softprob", random_state=first.SEED, n_jobs=10)


def per_class(said: np.ndarray, y: np.ndarray, k: int, weight: np.ndarray | None = None) -> np.ndarray:
    table = np.bincount(y * k + said, weights=weight, minlength=k * k).reshape(k, k)
    return 2 * np.diag(table) / np.maximum(table.sum(axis=0) + table.sum(axis=1), 1e-9)


def gap(new: np.ndarray, old: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int) -> dict:
    """Difference of the macro-F1, with an interval from samples of whole groups."""
    number = np.unique(groups, return_inverse=True)[1]
    size, rng, draws = number.max() + 1, np.random.default_rng(first.SEED), []
    for _ in range(DRAWS):
        weight = np.bincount(rng.integers(0, size, size), minlength=size)[number].astype(float)
        draws.append(per_class(new, y, k, weight).mean() - per_class(old, y, k, weight).mean())
    return {"value": float(per_class(new, y, k).mean() - per_class(old, y, k).mean()), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def scores(said: np.ndarray, y: np.ndarray, classes: list[str]) -> dict:
    return {"macro_f1": float(f1_score(y, said, average="macro")), "accuracy": float(accuracy_score(y, said)), "f1": dict(zip(classes, per_class(said, y, len(classes)).round(4).tolist()))}


def choose() -> None:
    if (OUT / "choice.json").exists():
        raise SystemExit("Already chosen.")
    started, d = time.perf_counter(), second.training()
    X, y, p, groups, classes, normal, k = d["X"], d["y"], d["p"], d["groups"], d["classes"], d["normal"], len(d["classes"])
    folds = [r for _, r in StratifiedGroupKFold(first.FOLDS, shuffle=True, random_state=first.SEED).split(X, y, groups=groups)]
    extra = {v: np.zeros(p.shape) for v in ("helper", "port")}
    for f, rest in enumerate(folds):
        fit = np.setdiff1d(np.arange(len(y)), rest)
        features = first.FlowFeatures().fit(X.iloc[fit])
        for way in extra:
            a, b = (matrix_of(features, X.iloc[rows], d["ports"][rows] if way == "port" else None) for rows in (fit, rest))
            extra[way][rest] = boosted().fit(a, y[fit]).predict_proba(b)
        print(f"fold {f + 1}: {time.perf_counter() - started:.0f} s", flush=True)
    said = {"app": p.argmax(axis=1)}
    for way, q in extra.items():
        mixed, said[way] = (p + q) / 2, np.zeros(len(y), int)
        for rest in folds:
            fit = np.setdiff1d(np.arange(len(y)), rest)
            said[way][rest] = apply(mixed[rest], fit_factors(mixed[fit], y[fit], normal)).argmax(axis=1)
    result = {n: scores(s, y, classes) for n, s in said.items()}
    gaps = {"port minus app": gap(said["port"], said["app"], y, groups, k), "port minus helper": gap(said["port"], said["helper"], y, groups, k), "helper minus app": gap(said["helper"], said["app"], y, groups, k)}
    worst = min(result["port"]["f1"][c] - result["app"]["f1"][c] for c in classes)
    adopted = bool(gaps["port minus app"]["ci95"][0] > 0 and gaps["port minus helper"]["ci95"][0] > 0 and gaps["port minus app"]["value"] >= LEAST_GAIN and worst >= -MOST_LOSS)
    factors = fit_factors((p + extra["port"]) / 2, y, normal)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "choice.json").write_text(json.dumps({"experiment": "first_name_with_port_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "test_file_opened": False,
                                                 "training_flows": len(y), "training_folds": result, "differences": gaps, "largest_loss_of_a_category": float(worst), "adopted": adopted,
                                                 "factors": dict(zip(classes, factors.tolist())), "seconds": round(time.perf_counter() - started)}, indent=2), encoding="utf-8")
    if adopted:
        features = first.FlowFeatures().fit(X)
        model = boosted().fit(matrix_of(features, X, d["ports"]), y)
        NEW.mkdir(parents=True)
        joblib.dump({"classes": classes, "features": features, "model": model, "factors": factors}, NEW / "first_name.joblib", compress=3)
    print(json.dumps({"scores": result, "differences": gaps, "worst": worst, "adopted": adopted}, indent=1), f"\n{time.perf_counter() - started:.0f} s")


def report() -> None:
    path = OUT / "test_report.json"
    if path.exists():
        raise SystemExit("Already reported: the test file is opened once.")
    if not json.loads((OUT / "choice.json").read_text(encoding="utf-8"))["adopted"]:
        raise SystemExit("Not adopted, so there is nothing to report.")
    from src.model_file import load_beside

    app, new = load_beside(first.MODEL / "classifier.joblib"), joblib.load(NEW / "first_name.joblib")
    app.set_threads(first.THREADS)
    test, classes = first.official("test"), new["classes"]
    records = first.attack_records()
    _, vector, connection = first.all_names(test, records, classes)
    y = test["attack_cat"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    X, ports = test[first.fields()], second.ports_of(test)
    p = np.asarray(app.predict_proba(X))
    q = new["model"].predict_proba(matrix_of(new["features"], X, ports))
    said = {"app": p.argmax(axis=1), "port": apply((p + q) / 2, new["factors"]).argmax(axis=1)}
    found = {"experiment": "first_name_with_port_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "purpose": "report only; nothing was chosen or changed after this", "flows": len(y),
             "port_known": float((ports >= 0).mean()), "result": {n: scores(s, y, classes) for n, s in said.items()},
             "difference": gap(said["port"], said["app"], y, np.where(connection == 0, vector, connection), len(classes))}
    path.write_text(json.dumps(found, indent=2), encoding="utf-8")
    print(json.dumps(found, indent=1))


if __name__ == "__main__":
    {"choose": choose, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "choose"]()
