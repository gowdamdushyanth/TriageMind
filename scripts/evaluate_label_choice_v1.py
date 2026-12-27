"""Which few flows of a new network should a person label first?

PLAN, written on 26 Dec 2026 before the first run.
Why     A model trained on UNSW-NB15 fails on ToN-IoT and BoT-IoT, and 50 labelled flows of the new network repair most of it
        (results/cross_dataset_adaptation_v1). That test picked half normal and half attack flows, which needs the answers
        beforehand. Here the flows are picked without looking at any label, as a real user would have to do.
Data    ToN-IoT and BoT-IoT with the six shared fields (loader of evaluate_cross_dataset_adaptation_v1.py). In each repeat a
        random 20,000 flows are the pool to pick from and another 20,000 are the test flows (fewer if the dataset is smaller).
Ways    random     k flows at random
        groups     k-means puts the pool into k groups (log-scaled fields, protocol); the flow nearest each centre is picked
        unsure     rounds of 10: the first 10 by "groups", then flows on which the current model is least sure, spread out by
                   grouping the 200 least sure flows into 10
Model   the Random Forest of the earlier test, trained only on the k labelled flows of the new network
Budgets k = 10, 20, 50 and 100; 20 repeats with paired pools, test flows and seeds
Measure ROC-AUC on the test flows. If all k labels are the same class no detector can be trained, and the ROC-AUC counts as
        0.5. The main comparison is k = 50: the mean paired difference from random with a 95% t interval over the repeats. The
        repeats draw from the same dataset, so the interval describes the luck of the draw, not other networks.
Output  results/label_choice_v1/summary.json
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_cross_dataset_adaptation_v1 import NUMERIC, load  # noqa: E402

OUT = ROOT / "results/label_choice_v1"
BUDGETS, REPEATS, PART = (10, 20, 50, 100), 20, 20_000
WAYS = ("random", "groups", "unsure")


def matrix(frame: pd.DataFrame, protocols: list[str]) -> np.ndarray:
    """The six shared fields as numbers: log-scaled amounts and one column per common protocol (no label)."""
    return np.column_stack([np.log1p(frame[NUMERIC].clip(lower=0).to_numpy(float)),
                            *[(frame["proto"] == p).to_numpy(float) for p in protocols]])


def nearest_to_centres(x: np.ndarray, k: int, seed: int) -> list[int]:
    fitted = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=3, batch_size=2048).fit(x)
    distance = np.linalg.norm(x - fitted.cluster_centers_[fitted.labels_], axis=1)
    picked = [int(np.flatnonzero(fitted.labels_ == c)[np.argmin(distance[fitted.labels_ == c])]) for c in np.unique(fitted.labels_)]
    if len(picked) < k:  # an empty group: fill up at random so every way labels exactly k flows
        rest = np.setdiff1d(np.arange(len(x)), picked)
        picked += np.random.default_rng(seed).choice(rest, k - len(picked), replace=False).tolist()
    return picked


def forest(x: np.ndarray, y: np.ndarray, seed: int) -> RandomForestClassifier | None:
    if len(np.unique(y)) < 2:
        return None
    return RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1).fit(x, y)


def pick(way: str, x: np.ndarray, scaled: np.ndarray, y: np.ndarray, seed: int) -> dict[int, list[int]]:
    """Flows to label for every budget. ``y`` is read only for flows that were already picked."""
    if way == "random":
        order = np.random.default_rng(seed).permutation(len(x))
        return {k: order[:k].tolist() for k in BUDGETS}
    if way == "groups":
        return {k: nearest_to_centres(scaled, k, seed) for k in BUDGETS}
    chosen, out = nearest_to_centres(scaled, 10, seed), {}
    while True:
        if len(chosen) in BUDGETS:
            out[len(chosen)] = list(chosen)
        if len(chosen) >= max(BUDGETS):
            return out
        rest = np.setdiff1d(np.arange(len(x)), chosen)
        current = forest(x[chosen], y[chosen], seed)
        if current is None:  # only one class so far: look somewhere new
            rest = np.random.default_rng(seed + len(chosen)).choice(rest, 200, replace=False)
        else:
            rest = rest[np.argsort(np.abs(current.predict_proba(x[rest])[:, 1] - 0.5), kind="stable")[:200]]
        chosen += rest[nearest_to_centres(scaled[rest], 10, seed)].tolist()


def one_repeat(target: str, repeat: int, pool: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    warnings.filterwarnings("ignore", message=".*KMeans.*")
    protocols, rows = pool["proto"].value_counts().index[:5].tolist(), []
    x, x_test = matrix(pool, protocols), matrix(test, protocols)
    scaled = StandardScaler().fit_transform(x)
    y, y_test = pool["label"].to_numpy(), test["label"].to_numpy()
    for way in WAYS:
        for k, chosen in pick(way, x, scaled, y, repeat).items():
            if len(set(chosen)) != k:
                raise RuntimeError(f"{way} picked {len(set(chosen))} flows instead of {k}")
            fitted = forest(x[chosen], y[chosen], repeat)
            p = fitted.predict_proba(x_test)[:, 1] if fitted else np.full(len(y_test), 0.5)
            rows.append({"target": target, "repeat": repeat, "way": way, "k": k, "one_class": fitted is None,
                         "attacks_picked": int(y[chosen].sum()), "roc_auc": roc_auc_score(y_test, p),
                         "balanced_accuracy": balanced_accuracy_score(y_test, p >= 0.5)})
    return rows


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT.relative_to(ROOT)}")
    started, tasks = time.perf_counter(), []
    data = load()
    for target in ("ToN-IoT", "BoT-IoT"):
        part = min(PART, len(data[target]) // 2)
        for repeat in range(REPEATS):
            drawn = data[target].sample(n=2 * part, random_state=repeat)
            tasks.append((target, repeat, drawn.iloc[:part], drawn.iloc[part:]))
    runs = pd.DataFrame([row for rows in Parallel(n_jobs=4)(delayed(one_repeat)(*task) for task in tasks) for row in rows])
    summary = {"experiment": "label_choice_v1", "plan": __doc__, "repeats": REPEATS, "part_size": PART,
               "attack_share": {t: float(data[t]["label"].mean()) for t in ("ToN-IoT", "BoT-IoT")}, "results": {}, "against_random": {}}
    for (target, way, k), part in runs.groupby(["target", "way", "k"]):
        summary["results"][f"{target} | {way} | {k}"] = {
            "roc_auc_mean": float(part.roc_auc.mean()), "roc_auc_lowest": float(part.roc_auc.min()),
            "balanced_accuracy_mean": float(part.balanced_accuracy.mean()), "one_class_repeats": int(part.one_class.sum()),
            "attacks_picked_mean": float(part.attacks_picked.mean())}
    wide = runs.pivot_table(index=["target", "k", "repeat"], columns="way", values="roc_auc")
    for (target, k), part in wide.groupby(level=["target", "k"]):
        for way in WAYS[1:]:
            d = (part[way] - part["random"]).to_numpy()
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            summary["against_random"][f"{target} | {way} | {k}"] = {
                "mean_difference": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "better_repeats": int((d > 0).sum())}
    summary["runtime_seconds"] = round(time.perf_counter() - started, 1)
    OUT.mkdir(parents=True)
    runs.to_csv(OUT / "runs.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    table = runs.groupby(["target", "k", "way"]).roc_auc.agg(["mean", "min"]).round(3).unstack("way")
    print(table.to_string(), "\n", json.dumps({k: v for k, v in summary["against_random"].items() if k.endswith("| 50")}, indent=1))


if __name__ == "__main__":
    main()
