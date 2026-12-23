"""Independent final test of the app's classifier on UNSW-NB15 records that no choice used (22 Dec 2026). Runs ONCE.

The protocol was written before this script ran: results/unsw_full_independent_v1/protocol.txt (its SHA-256 is stored in
the summary). Data: scripts/prepare_unsw_full_v1.py. Nothing is fitted, tuned or chosen here.

Bootstrap: every measure depends only on counts of (category, prediction, decided) - jointly for two models when they are
compared - so resampling flows within a category equals a multinomial draw of these counts (1,000 draws, seed 20261222).

Usage: python -I scripts/evaluate_unsw_full_independent_v1.py   -> results/unsw_full_independent_v1/summary.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from prepare_unsw_full_v1 import recomputed_rate  # noqa: E402

OUT = ROOT / "results/unsw_full_independent_v1"
PREPARED = ROOT / "data/datasets/unsw_nb15/full_prepared_v1.parquet"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
MODELS = {"earlier_app": ("models/unsw_nb15_multiclass_calibrated_v1", "calibrated_random_forest.joblib"),
          "look_1": ("models/unsw_nb15_blend_v1", "classifier.joblib"),
          "look_2": ("models/unsw_nb15_blend_v2", "classifier.joblib"),
          "app": ("models/unsw_nb15_blend_v3", "classifier.joblib")}
TEST_FILE_VALUES = {"normal_kept": 0.755, "generic_recognised": 0.974}
SEED, DRAWS, CHUNK = 20261222, 1000, 200_000
CATEGORIES = ("Normal", "Generic")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(name: str) -> tuple:
    folder, artifact = MODELS[name]
    information = json.loads((ROOT / folder / "metadata.json").read_text(encoding="utf-8"))
    path = ROOT / folder / artifact
    if information.get("artifact_sha256") and sha256(path) != information["artifact_sha256"]:
        sys.exit(f"{path} does not match its recorded hash")
    return joblib.load(path), information


def predict(model, information: dict, frame: pd.DataFrame, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    order = [information["classes"].index(c) for c in classes]
    preds, confs = [], []
    for start in range(0, len(frame), CHUNK):
        p = np.asarray(model.predict_proba(frame.iloc[start:start + CHUNK][information["feature_columns"]]))[:, order]
        preds.append(p.argmax(axis=1).astype(np.int8))
        confs.append(p.max(axis=1).astype(np.float32))
    return np.concatenate(preds), np.concatenate(confs)


def state(pred: np.ndarray, decided: np.ndarray, k: int) -> np.ndarray:
    return pred.astype(np.int64) + k * decided.astype(np.int64)  # 0 .. 2k-1


def measures(tables: dict[str, np.ndarray], k: int, normal: int, generic: int) -> dict:
    """tables[c]: counts over the 2k states (prediction, decided) of the flows of category c."""
    out = {}
    pred = {c: t[:k] + t[k:] for c, t in tables.items()}
    n = {c: t.sum() for c, t in tables.items()}
    out["normal_kept"] = pred["Normal"][normal] / n["Normal"]
    out["generic_recognised"] = pred["Generic"][generic] / n["Generic"]
    out["generic_called_attack"] = 1 - pred["Generic"][normal] / n["Generic"]
    for c, idx in (("Normal", normal), ("Generic", generic)):
        decided = tables[c][k:]
        out[f"{c.lower()}_decided"] = decided.sum() / n[c]
        out[f"{c.lower()}_right_when_decided"] = decided[idx] / decided.sum() if decided.sum() else float("nan")
    out["normal_confident_false_alert"] = (tables["Normal"][k:].sum() - tables["Normal"][k + normal]) / n["Normal"]
    right = pred["Normal"][normal] + pred["Generic"][generic]
    out["accuracy"] = right / (n["Normal"] + n["Generic"])
    f1 = []
    for idx, c in ((normal, "Normal"), (generic, "Generic")):
        tp = pred[c][idx]
        predicted = pred["Normal"][idx] + pred["Generic"][idx]
        precision = tp / predicted if predicted else 0.0
        recall = tp / n[c]
        f1.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    out["macro_f1_two_categories"] = float(np.mean(f1))
    return {key: float(v) for key, v in out.items()}


def joint_tables(states: dict[str, np.ndarray], cats: np.ndarray, k: int, a: str, b: str) -> dict[str, np.ndarray]:
    size = 2 * k
    return {c: np.bincount(states[a][cats == c] * size + states[b][cats == c], minlength=size * size) for c in CATEGORIES}


def bootstrap(joint: dict[str, np.ndarray], k: int, normal: int, generic: int, rng: np.random.Generator) -> dict:
    size = 2 * k
    point_a = measures({c: t.reshape(size, size).sum(axis=1) for c, t in joint.items()}, k, normal, generic)
    point_b = measures({c: t.reshape(size, size).sum(axis=0) for c, t in joint.items()}, k, normal, generic)
    draws_a, draws_b = [], []
    for _ in range(DRAWS):
        drawn = {c: rng.multinomial(t.sum(), t / t.sum()).reshape(size, size) for c, t in joint.items()}
        draws_a.append(measures({c: t.sum(axis=1) for c, t in drawn.items()}, k, normal, generic))
        draws_b.append(measures({c: t.sum(axis=0) for c, t in drawn.items()}, k, normal, generic))
    result = {"a": {}, "b": {}, "a_minus_b": {}}
    for key in point_a:
        va = np.array([d[key] for d in draws_a])
        vb = np.array([d[key] for d in draws_b])
        result["a"][key] = {"value": round(point_a[key], 5), "ci95": [round(float(np.nanpercentile(va, q)), 5) for q in (2.5, 97.5)]}
        result["b"][key] = {"value": round(point_b[key], 5), "ci95": [round(float(np.nanpercentile(vb, q)), 5) for q in (2.5, 97.5)]}
        diff = va - vb
        result["a_minus_b"][key] = {"value": round(point_a[key] - point_b[key], 5),
                                    "ci95": [round(float(np.nanpercentile(diff, q)), 5) for q in (2.5, 97.5)]}
    return result


def main() -> None:
    protocol = OUT / "protocol.txt"
    if not protocol.exists():
        sys.exit("write the protocol first")
    if (OUT / "summary.json").exists():
        sys.exit(f"{OUT / 'summary.json'} exists: this test runs once")
    started = time.perf_counter()
    data = pd.read_parquet(PREPARED)
    preparation = json.loads((ROOT / "results/unsw_full_preparation_v1/summary.json").read_text(encoding="utf-8"))
    if sha256(PREPARED) != preparation["prepared_file"]["sha256"]:
        sys.exit("prepared file differs from the one recorded by the preparation")
    fresh = data[data["independent"]].reset_index(drop=True)
    assert set(fresh["attack_cat"].unique()) <= set(CATEGORIES)
    _, info = load("app")
    classes = info["classes"]
    k, normal, generic = len(classes), classes.index("Normal"), classes.index("Generic")
    cats = fresh["attack_cat"].to_numpy()
    rng = np.random.default_rng(SEED)

    states, raw = {}, {}
    for name in MODELS:
        model, information = load(name)
        if hasattr(model, "set_threads"):
            model.set_threads(-1)
        pred, conf = predict(model, information, fresh, classes)
        tau = float(information["abstention_threshold"])
        raw[name] = (pred, conf, tau)
        states[name] = state(pred, conf >= tau, k)
        print(name, "predicted", len(pred), round(time.perf_counter() - started), "s", flush=True)

    comparisons = {other: bootstrap(joint_tables(states, cats, k, "app", other), k, normal, generic, rng)
                   for other in ("earlier_app", "look_1", "look_2")}
    app = comparisons["earlier_app"]["a"]
    per_model = {"app": app} | {other: comparisons[other]["b"] for other in comparisons}

    def reading(key: str) -> str:
        diff = app[key]["value"] - TEST_FILE_VALUES[key]
        return "consistent with the test file" if abs(diff) <= 0.05 else ("better" if diff > 0 else "worse")

    adoption = {}
    for other in ("earlier_app", "look_2"):
        d = comparisons[other]["a_minus_b"]
        adoption[f"app_vs_{other}"] = {"accuracy": d["accuracy"], "macro_f1_two_categories": d["macro_f1_two_categories"],
                                       "holds": bool(d["accuracy"]["ci95"][0] > 0 and d["macro_f1_two_categories"]["ci95"][0] > 0)}

    pred, conf, tau = raw["app"]
    decided = conf >= tau
    distinct = ~fresh.duplicated(["vector_hash", "attack_cat"]).to_numpy()
    tables_distinct = {c: np.bincount(state(pred, decided, k)[distinct & (cats == c)], minlength=2 * k) for c in CATEGORIES}
    per_file = {}
    for f in sorted(fresh["source_file"].unique()):
        m = fresh["source_file"].to_numpy() == f
        t = {c: np.bincount(state(pred, decided, k)[m & (cats == c)], minlength=2 * k) for c in CATEGORIES}
        per_file[int(f)] = {key: round(v, 4) for key, v in measures(t, k, normal, generic).items()
                            if key in ("normal_kept", "generic_recognised")} | {c: int((m & (cats == c)).sum()) for c in CATEGORIES}
    called = pd.Series(np.array(classes)[pred[cats == "Normal"]]).value_counts()
    both_labels = fresh.groupby("vector_hash")["attack_cat"].nunique()
    conflicting = both_labels[both_labels > 1].index
    in_conflict = fresh["vector_hash"].isin(conflicting)

    test = pd.read_csv(TEST, low_memory=False)
    model, information = load("app")
    model.set_threads(-1)
    y = test["attack_cat"].str.strip().replace({"": "Normal"}).map({c: i for i, c in enumerate(classes)}).to_numpy()
    p_original, _ = predict(model, information, test, classes)
    changed = test.copy()
    changed["rate"] = recomputed_rate(test)
    p_recomputed, _ = predict(model, information, changed, classes)

    def test_scores(p: np.ndarray) -> dict:
        from sklearn.metrics import f1_score
        return {"macro_f1": round(float(f1_score(y, p, average="macro")), 4), "accuracy": round(float((p == y).mean()), 4)}

    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "protocol_sha256": sha256(protocol),
        "prepared_file_sha256": preparation["prepared_file"]["sha256"],
        "models": {n: {"folder": MODELS[n][0], "tau": round(raw[n][2], 4)} for n in MODELS},
        "flows": {c: int((cats == c).sum()) for c in CATEGORIES},
        "primary_app": app,
        "reading_against_test_file": {key: {"test_file": TEST_FILE_VALUES[key], "fresh": app[key]["value"], "reading": reading(key)}
                                      for key in TEST_FILE_VALUES},
        "secondary": {
            "S1_per_model": per_model,
            "S1_differences_app_minus": {o: comparisons[o]["a_minus_b"] for o in comparisons},
            "S1_adoption_holds_on_fresh_data": adoption,
            "S2_one_copy_per_distinct_flow": {"flows": {c: int((distinct & (cats == c)).sum()) for c in CATEGORIES}} | {
                key: round(v, 5) for key, v in measures(tables_distinct, k, normal, generic).items()},
            "S3_per_source_file": per_file,
            "S4_categories_given_to_normal_flows": {c: int(v) for c, v in called.head(5).items()},
            "S5_vectors_with_both_labels": {"vectors": int(len(conflicting)), "flows": int(in_conflict.sum()),
                                            "flows_per_category": fresh.loc[in_conflict, "attack_cat"].value_counts().to_dict()},
            "S6_rate_check_on_official_test_file": {"share_of_predictions_changed": round(float((p_original != p_recomputed).mean()), 5),
                                                    "with_official_rate": test_scores(p_original),
                                                    "with_recomputed_rate": test_scores(p_recomputed)},
        },
        "seconds": round(time.perf_counter() - started),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    print(json.dumps({k2: summary[k2] for k2 in ("flows", "reading_against_test_file")}, indent=1))
    print(json.dumps(summary["secondary"]["S1_adoption_holds_on_fresh_data"], indent=1))


if __name__ == "__main__":
    main()
