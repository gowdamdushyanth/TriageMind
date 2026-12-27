"""Fewer labels for a new network: let one answer count for the whole group (plan of 27 Dec 2026).

Weak point  On another network the detector fails until people label some flows there, and the report speaks of about 50 labels.
Idea        results/label_choice_v1 picked the typical flow of each k-means group, but trained only on these k flows. The other flows of the group
            look alike, so the person's answer can count for them too (cluster-based label propagation). This costs the person nothing.
Setup       as scripts/evaluate_label_choice_v1.py: the same pools, test flows, groups, forest and 20 paired repeats. Budgets 10, 20 and 50.
Ways        groups  the k typical flows only (as before; recomputed for the pairing)
            whole   every flow of the pool with the answer of its group; each group has the same total weight
            near    the same, but only the half of each group that is nearest to its centre
Measure     ROC-AUC on the test flows. Main comparison, fixed here: "whole" against "groups" at k = 20 on both networks, mean paired difference with a
            95% t interval. The way is called better only if the interval lies above 0 on BOTH networks.
Limit       two public datasets with six shared fields. The repeats draw from the same dataset, so the interval describes the luck of the draw.

Usage: python -I scripts/evaluate_label_choice_v2.py ToN-IoT   and   python -I scripts/evaluate_label_choice_v2.py BoT-IoT   (side by side)
       python -I scripts/evaluate_label_choice_v2.py sum       -> results/label_choice_v2/summary.json
"""

from __future__ import annotations

import json
import sys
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
from evaluate_cross_dataset_adaptation_v1 import load  # noqa: E402
from evaluate_label_choice_v1 import PART, REPEATS, forest, matrix  # noqa: E402

OUT, BUDGETS, WAYS = ROOT / "results/label_choice_v2", (10, 20, 50), ("groups", "whole", "near")


def one_repeat(target: str, repeat: int, pool: pd.DataFrame, test: pd.DataFrame) -> list[dict]:
    warnings.filterwarnings("ignore", message=".*KMeans.*")
    protocols, rows = pool["proto"].value_counts().index[:5].tolist(), []
    x, x_test = matrix(pool, protocols), matrix(test, protocols)
    scaled, y, y_test = StandardScaler().fit_transform(x), pool["label"].to_numpy(), test["label"].to_numpy()
    for k in BUDGETS:
        fitted = MiniBatchKMeans(n_clusters=k, random_state=repeat, n_init=3, batch_size=2048).fit(scaled)
        group, distance = fitted.labels_, np.linalg.norm(scaled - fitted.cluster_centers_[fitted.labels_], axis=1)
        chosen = {int(c): int(np.flatnonzero(group == c)[np.argmin(distance[group == c])]) for c in np.unique(group)}
        answer = np.array([y[chosen[int(c)]] for c in group])  # only the chosen flows are looked at
        middle = {c: np.median(distance[group == c]) for c in chosen}
        for way in WAYS:
            if way == "groups":
                keep, labels, weight = np.array(list(chosen.values())), y[list(chosen.values())], None
            else:
                keep = np.arange(len(x)) if way == "whole" else np.flatnonzero(distance <= np.array([middle[int(c)] for c in group]))
                size = np.bincount(group[keep], minlength=k)
                labels, weight = answer[keep], 1.0 / size[group[keep]] * len(keep) / len(chosen)
            if len(np.unique(labels)) < 2:
                p = np.full(len(y_test), 0.5)
            elif way == "groups":
                p = forest(x[keep], labels, repeat).predict_proba(x_test)[:, 1]
            else:
                p = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=repeat, n_jobs=1).fit(
                    x[keep], labels, sample_weight=weight).predict_proba(x_test)[:, 1]
            rows.append({"target": target, "repeat": repeat, "way": way, "k": k, "labels_used": len(chosen), "answers_right_for_the_group": float((answer == y).mean()),
                         "one_class": len(np.unique(labels)) < 2, "roc_auc": roc_auc_score(y_test, p), "balanced_accuracy": balanced_accuracy_score(y_test, p >= 0.5)})
    return rows


def run(target: str) -> None:
    path = OUT / f"runs_{target}.csv"
    if path.exists():
        raise SystemExit(f"Already run: {path}")
    data = load()[target]
    part, tasks = min(PART, len(data) // 2), []
    for repeat in range(REPEATS):
        drawn = data.sample(n=2 * part, random_state=repeat)
        tasks.append((target, repeat, drawn.iloc[:part], drawn.iloc[part:]))
    rows = [row for rows in Parallel(n_jobs=5)(delayed(one_repeat)(*task) for task in tasks) for row in rows]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(target, "done")


def total() -> None:
    runs = pd.concat([pd.read_csv(OUT / f"runs_{t}.csv") for t in ("ToN-IoT", "BoT-IoT")])
    summary = {"experiment": "label_choice_v2", "plan": __doc__, "repeats": REPEATS, "results": {}, "against_groups": {}}
    for (target, way, k), part in runs.groupby(["target", "way", "k"]):
        summary["results"][f"{target} | {way} | {k}"] = {
            "roc_auc_mean": float(part.roc_auc.mean()), "roc_auc_lowest": float(part.roc_auc.min()), "balanced_accuracy_mean": float(part.balanced_accuracy.mean()),
            "one_class_repeats": int(part.one_class.sum()), "answers_right_for_the_group": float(part.answers_right_for_the_group.mean())}
    wide = runs.pivot_table(index=["target", "k", "repeat"], columns="way", values="roc_auc")
    for (target, k), part in wide.groupby(level=["target", "k"]):
        for way in WAYS[1:]:
            d = (part[way] - part["groups"]).to_numpy()
            half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            summary["against_groups"][f"{target} | {way} | {k}"] = {"mean_difference": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)], "better_repeats": int((d > 0).sum())}
    summary["whole_is_better_at_20"] = all(summary["against_groups"][f"{t} | whole | 20"]["ci95"][0] > 0 for t in ("ToN-IoT", "BoT-IoT"))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(runs.groupby(["target", "k", "way"])[["roc_auc", "balanced_accuracy", "answers_right_for_the_group"]].agg(["mean", "min"]).round(3).to_string())
    print(json.dumps(summary["against_groups"], indent=1), summary["whole_is_better_at_20"])


if __name__ == "__main__":
    total() if sys.argv[1] == "sum" else run(sys.argv[1])
