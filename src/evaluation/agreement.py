"""Inter-rater agreement and severity-classification metrics (synopsis sections 15 and 26).

kappa = (P_o - P_e) / (1 - P_e). Quadratic-weighted kappa is provided for the
ordinal Low < Medium < High < Critical scale. Bootstrap intervals resample cases.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence

import numpy as np

SEVERITY_ORDER = ("Low", "Medium", "High", "Critical")


def _check(a: Sequence[str], b: Sequence[str], labels: Sequence[str]) -> None:
    if len(a) != len(b):
        raise ValueError("Rating lists must have equal length.")
    if not a:
        raise ValueError("At least one rated case is required.")
    unknown = (set(a) | set(b)) - set(labels)
    if unknown:
        raise ValueError(f"Unknown labels: {sorted(unknown)}")


def cohen_kappa(a: Sequence[str], b: Sequence[str], labels: Sequence[str] = SEVERITY_ORDER, weights: str | None = None) -> float | None:
    """Cohen's kappa; ``weights`` in {None, 'linear', 'quadratic'}. Returns None when undefined."""
    _check(a, b, labels)
    k = len(labels)
    index = {label: i for i, label in enumerate(labels)}
    observed = np.zeros((k, k))
    for x, y in zip(a, b):
        observed[index[x], index[y]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    if weights is None:
        w = 1.0 - np.eye(k)
    else:
        grid = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / max(k - 1, 1)
        w = grid if weights == "linear" else grid ** 2 if weights == "quadratic" else None
        if w is None:
            raise ValueError("weights must be None, 'linear' or 'quadratic'.")
    denominator = float((w * expected).sum())
    if denominator == 0:
        return None
    return float(1.0 - (w * observed).sum() / denominator)


def percent_agreement(a: Sequence[str], b: Sequence[str]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("Rating lists must be non-empty and equal length.")
    return float(np.mean([x == y for x, y in zip(a, b)]))


def confusion(a: Sequence[str], b: Sequence[str], labels: Sequence[str] = SEVERITY_ORDER) -> list[list[int]]:
    _check(a, b, labels)
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for x, y in zip(a, b):
        matrix[index[x]][index[y]] += 1
    return matrix


def bootstrap_kappa_ci(a: Sequence[str], b: Sequence[str], labels: Sequence[str] = SEVERITY_ORDER, weights: str | None = None,
                       replicates: int = 2000, seed: int = 20261211) -> tuple[float | None, float | None]:
    _check(a, b, labels)
    rng = np.random.default_rng(seed)
    a_arr, b_arr = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    values = []
    for _ in range(replicates):
        idx = rng.integers(0, len(a_arr), len(a_arr))
        value = cohen_kappa(list(a_arr[idx]), list(b_arr[idx]), labels, weights)
        if value is not None:
            values.append(value)
    if not values:
        return None, None
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def severity_metrics(truth: Sequence[str], predicted: Sequence[str], labels: Sequence[str] = SEVERITY_ORDER) -> dict:
    """Accuracy, macro-F1, per-class recall (incl. High/Critical recall), confusion and kappa vs reference labels."""
    _check(truth, predicted, labels)
    f1s, recalls = [], {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, predicted))
        fp = sum(t != label and p == label for t, p in zip(truth, predicted))
        fn = sum(t == label and p != label for t, p in zip(truth, predicted))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else None
        recalls[label] = recall
        if tp + fn:
            f1s.append(0.0 if precision + (recall or 0) == 0 else 2 * precision * recall / (precision + recall))
    return {
        "n": len(truth),
        "accuracy": float(np.mean([t == p for t, p in zip(truth, predicted)])),
        "macro_f1_over_present_classes": float(np.mean(f1s)) if f1s else None,
        "recall_by_class": recalls,
        "high_recall": recalls.get("High"),
        "critical_recall": recalls.get("Critical"),
        "confusion_rows_truth_cols_predicted": confusion(truth, predicted, labels),
        "labels": list(labels),
        "cohen_kappa": cohen_kappa(truth, predicted, labels),
        "quadratic_weighted_kappa": cohen_kappa(truth, predicted, labels, "quadratic"),
        "reference_class_counts": dict(Counter(truth)),
    }
