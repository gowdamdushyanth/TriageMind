"""How much of the UNSW-NB15 category error comes from the data, and what abstention buys.

Questions, fixed before the first run (19 Dec 2026). Nothing here changes the app's model.
  1 CEILING    Flows with identical values in all 42 features but different categories cannot all be classified
               correctly. On the official test file: the highest accuracy any classifier of these features could reach
               (each distinct vector given its most frequent test category; this uses test labels, so it is a bound,
               not a model), and the macro-F1 of that same rule.
  2 TTL        The principal Random Forest with and without sttl, dttl and ct_state_ttl, which Sarhan et al.
               (arXiv 2108.12732) describe as a hidden label of the testbed. Seeds 42, 43, 44.
  3 DUPLICATES The same forest trained on one copy of each (vector, category), scored on all test flows and on the test
               flows whose vector does not occur in training.
  4 FAMILIES   Categories merged when the TRAINING file shows they are not separable: a and b are linked if at least
               half of the distinct vectors of the smaller one also occur under the other; linked categories form one
               family. The 10-class predictions are mapped to families; nothing is refitted.
  5 ABSTENTION The app's calibrated classifier on the official test file: risk at fixed coverage, AURC and AUGRC
               (Traub et al., arXiv 2407.01032) with 95% bootstrap intervals, and the share of each category deferred
               at the app's threshold.

Output: results/unsw_limits_v1/summary.json, risk_coverage.csv, risk_coverage.png
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_unsw_multiclass import CATEGORICAL_COLUMNS, build_model  # noqa: E402

TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
PIPELINE = ROOT / "configs/flow_pipeline_v3.json"
OUT = ROOT / "results/unsw_limits_v1"
TTL = ["sttl", "dttl", "ct_state_ttl"]
SEEDS, BOOTSTRAPS, COVERAGE = (42, 43, 44), 500, (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)


def scores(y, p) -> dict:
    labels = sorted(set(y))
    return {"accuracy": float(accuracy_score(y, p)), "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
            "mcc": float(matthews_corrcoef(y, p)), "flows": len(y)}


def majority(vector: pd.Series, label: pd.Series) -> pd.Series:
    """Most frequent label of each vector (ties: alphabetical), aligned to the rows."""
    counts = pd.DataFrame({"v": vector.to_numpy(), "y": label.to_numpy()}).value_counts().reset_index()
    counts = counts.sort_values(["v", "count", "y"], ascending=[True, False, True]).drop_duplicates("v").set_index("v")["y"]
    return vector.map(counts)


def families(vector: pd.Series, label: pd.Series) -> tuple[dict[str, str], dict[str, float]]:
    sets = {c: set(vector[label == c]) for c in sorted(label.unique())}
    parent, shares = {c: c for c in sets}, {}

    def root(c):
        while parent[c] != c:
            c = parent[c]
        return c

    for a in sets:
        for b in sets:
            if a < b:
                share = len(sets[a] & sets[b]) / min(len(sets[a]), len(sets[b]))
                shares[f"{a} / {b}"] = round(share, 4)
                if share >= 0.5:
                    parent[root(b)] = root(a)
    groups = {}
    for c in sets:
        groups.setdefault(root(c), []).append(c)
    return {c: "+".join(g) for g in groups.values() for c in g}, dict(sorted(shares.items(), key=lambda i: -i[1])[:12])


def curve(confidence: np.ndarray, wrong: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative errors when flows are accepted in order of confidence; tied flows share their errors evenly."""
    order = np.argsort(-confidence, kind="stable")
    c, e = confidence[order], wrong[order].astype(float)
    _, start, size = np.unique(-c, return_index=True, return_counts=True)
    e = np.repeat(np.add.reduceat(e, start) / size, size)
    return np.cumsum(e), np.arange(1, len(e) + 1)


def areas(confidence, wrong) -> dict:
    errors, n = curve(confidence, wrong)
    return {"aurc": float(np.mean(errors / n)), "augrc": float(np.mean(errors / len(n))),
            **{f"risk_at_{int(c * 100)}": float(errors[int(round(c * len(n))) - 1] / int(round(c * len(n)))) for c in COVERAGE}}


def draw(frame: pd.DataFrame, coverage: float, error: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(frame["coverage"] * 100, frame["error_rate"] * 100, color="#2a5d9f", lw=2)
    ax.plot(coverage * 100, error * 100, "o", color="#c4511d")
    ax.annotate(f"App threshold: {coverage:.0%} answered,\n{error:.0%} of those wrong", (coverage * 100, error * 100), ha="right",
                textcoords="offset points", xytext=(-12, 2))
    ax.set(xlabel="Alerts the classifier answers (%)", ylabel="Wrong among answered (%)", xlim=(0, 100), ylim=(0, None),
           title="Error falls as the classifier defers more alerts")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png", dpi=200)


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    started = time.perf_counter()
    train, test = pd.read_csv(TRAIN, low_memory=False), pd.read_csv(TEST, low_memory=False)
    features = [c for c in train.columns if c not in ("id", "label", "attack_cat")]
    numeric = [c for c in features if c not in CATEGORICAL_COLUMNS]
    y_train, y_test = train["attack_cat"], test["attack_cat"]
    v_train, v_test = (pd.util.hash_pandas_object(f[features], index=False) for f in (train, test))
    seen = v_test.isin(set(v_train)).to_numpy()

    best = majority(v_test, y_test)
    conflict = v_test.map(y_test.groupby(v_test).nunique()) > 1
    in_training = majority(v_train, y_train).groupby(v_train).first()
    differs = (v_test.map(in_training) != y_test) & seen
    summary = {"experiment": "unsw_limits_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "design": __doc__,
               "ceiling": {"test_flows": len(test), "distinct_test_vectors": int(v_test.nunique()),
                           "test_flows_with_conflicting_twin": float(conflict.mean()),
                           "conflicting_by_category": conflict.groupby(y_test).mean().round(4).to_dict(),
                           "upper_bound": scores(y_test, best), "per_class_f1_of_that_rule": dict(zip(sorted(y_test.unique()), f1_score(
                               y_test, best, average=None, labels=sorted(y_test.unique()), zero_division=0).round(4).tolist())),
                           "test_flows_seen_in_training": float(seen.mean()),
                           "seen_with_different_training_majority": float(differs.sum() / seen.sum())}}
    family, shares = families(v_train, y_train)
    summary["families"] = {"map": family, "largest_training_overlaps": shares}

    dedup = ~pd.DataFrame({"v": v_train, "y": y_train}).duplicated().to_numpy()
    summary["training_rows"] = {"all": len(train), "distinct": int(dedup.sum())}
    variants = {"principal": (numeric, np.ones(len(train), bool)), "without_ttl": ([c for c in numeric if c not in TTL], np.ones(len(train), bool)),
                "deduplicated_training": (numeric, dedup)}
    runs = {}
    for name, (columns, rows) in variants.items():
        for seed in SEEDS:
            use = CATEGORICAL_COLUMNS + columns
            p = build_model("random_forest", "balanced", seed, columns).fit(train.loc[rows, use], y_train[rows]).predict(test[use])
            p = pd.Series(p, index=test.index)
            runs.setdefault(name, []).append({"all": scores(y_test, p), "unseen": scores(y_test[~seen], p[~seen]),
                                              "families": scores(y_test.map(family), p.map(family)),
                                              "attack_vs_normal": scores(y_test != "Normal", p != "Normal")})
            print(name, seed, json.dumps(runs[name][-1]["all"]), round(time.perf_counter() - started), "s", flush=True)
    summary["forests"] = {n: {part: {m: {"mean": float(np.mean([r[part][m] for r in rs])), "min": min(r[part][m] for r in rs),
                                         "max": max(r[part][m] for r in rs)} for m in ("accuracy", "macro_f1", "mcc")}
                              for part in rs[0]} for n, rs in runs.items()}

    artifacts = json.loads(PIPELINE.read_text(encoding="utf-8"))["artifacts"]
    model = joblib.load(ROOT / artifacts["calibrated_classifier"])
    meta = json.loads((ROOT / artifacts["classifier_metadata"]).read_text(encoding="utf-8"))
    probability = model.predict_proba(test[meta["feature_columns"]])
    classes = np.asarray(meta.get("classes") or list(model.classes_))
    confidence, predicted = probability.max(axis=1), classes[probability.argmax(axis=1)]
    wrong, tau = predicted != y_test.to_numpy(), float(meta["abstention_threshold"])
    point, rng = areas(confidence, wrong), np.random.default_rng(42)
    boot = pd.DataFrame([areas(confidence[i], wrong[i]) for i in (rng.integers(0, len(test), len(test)) for _ in range(BOOTSTRAPS))])
    kept = confidence >= tau
    summary["abstention"] = {"model": artifacts["calibrated_classifier"], "all_flows": scores(y_test, predicted), "threshold": tau,
                             "curve": {k: {"value": v, "ci95": np.percentile(boot[k], [2.5, 97.5]).tolist()} for k, v in point.items()},
                             "coverage_at_threshold": float(kept.mean()), "error_at_threshold": float(wrong[kept].mean()),
                             "deferred_by_category": pd.Series(~kept).groupby(y_test).mean().round(4).to_dict(),
                             "error_among_kept_by_category": pd.Series(wrong[kept]).groupby(y_test[kept].to_numpy()).mean().round(4).to_dict()}
    summary["runtime_seconds"] = round(time.perf_counter() - started, 1)
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    errors, n = curve(confidence, wrong)
    step = np.unique(np.linspace(0, len(n) - 1, 1001).astype(int))
    frame = pd.DataFrame({"coverage": n[step] / len(n), "error_rate": errors[step] / n[step]})
    frame.to_csv(OUT / "risk_coverage.csv", index=False)
    draw(frame, float(kept.mean()), float(wrong[kept].mean()))
    print(json.dumps({k: summary[k] for k in ("ceiling", "families", "forests", "abstention", "runtime_seconds")}, indent=1))


if __name__ == "__main__":
    main()
