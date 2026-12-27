"""A small attack detector for another network, trained on the few flows that an analyst labels there (27 Dec 2026).

On another network the app's classifier can be worse than guessing. What helped in our tests was a handful of labels from that network. Which
flows are labelled matters: k-means puts the flows into groups, and the typical flow of each group is shown to the analyst. With 20 such labels
a Random Forest on six shared fields reached a mean ROC-AUC of 0.92 on both ToN-IoT and BoT-IoT; 20 flows picked by chance gave 0.91 and 0.64
(scripts/evaluate_label_choice_v1.py). The code is the same as in that test.

It answers only "attack or not". Attack type, severity and technique still come from the classifier for the training network, or not at all.
"""

from __future__ import annotations

import warnings
from typing import Mapping

import numpy as np
import pandas as pd

NUMERIC = ("dur", "spkts", "dpkts", "sbytes", "dbytes")
FIELDS = ("proto", *NUMERIC)
LABELS, LARGEST, SEED = 20, 20_000, 0


def usable(frame: pd.DataFrame) -> pd.DataFrame:
    """The six fields of the rows that hold them all, with the protocol in small letters. The index stays."""
    part = frame[list(FIELDS)].copy()
    part["proto"] = part["proto"].astype(str).str.strip().str.lower()
    for name in NUMERIC:
        part[name] = pd.to_numeric(part[name], errors="coerce")
    return part[np.isfinite(part[list(NUMERIC)]).all(axis=1) & (part[list(NUMERIC)] >= 0).all(axis=1)]


def matrix(frame: pd.DataFrame, protocols: list[str]) -> np.ndarray:
    """Log-scaled amounts and one column for each common protocol."""
    return np.column_stack([np.log1p(frame[list(NUMERIC)].to_numpy(float)), *[(frame["proto"] == p).to_numpy(float) for p in protocols]])


def common_protocols(frame: pd.DataFrame) -> list[str]:
    return frame["proto"].value_counts().index[:5].tolist()


def flows_to_label(frame: pd.DataFrame, count: int = LABELS, seed: int = SEED) -> list[int]:
    """Row positions in ``frame`` (from ``usable``) of the typical flow of each group. No label is needed."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.preprocessing import StandardScaler

    x = StandardScaler().fit_transform(matrix(frame, common_protocols(frame)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # fewer different flows than groups, or the memory note on Windows
        fitted = MiniBatchKMeans(n_clusters=count, random_state=seed, n_init=3, batch_size=2048).fit(x)
    distance = np.linalg.norm(x - fitted.cluster_centers_[fitted.labels_], axis=1)
    picked = [int(np.flatnonzero(fitted.labels_ == c)[np.argmin(distance[fitted.labels_ == c])]) for c in np.unique(fitted.labels_)]
    if len(picked) < count:  # an empty group: fill up at random
        rest = np.setdiff1d(np.arange(len(x)), picked)
        picked += np.random.default_rng(seed).choice(rest, count - len(picked), replace=False).tolist()
    return picked


def attack_chances(frame: pd.DataFrame, answers: Mapping[int, bool], seed: int = SEED) -> np.ndarray | None:
    """The chance of an attack for every row, learned from the answers (row position -> attack or not). None if all answers are the same."""
    from sklearn.ensemble import RandomForestClassifier

    rows, x = list(answers), matrix(frame, common_protocols(frame))
    y = np.array([int(answers[r]) for r in rows])
    if len(np.unique(y)) < 2:
        return None
    forest = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=seed, n_jobs=1).fit(x[rows], y)
    return forest.predict_proba(x)[:, 1]
