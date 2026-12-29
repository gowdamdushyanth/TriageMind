"""Attacks on an unknown network: its ordinary traffic and 20 answers of the analyst, learned together (27 Dec 2026, guide's point 47).

Each of the two alone has a weak spot. Ordinary traffic alone cannot find attacks that look like ordinary connections one by one, such as a flood of name
lookups, and it suffers when attacks are hidden in the recording. Twenty answers alone are few. Here two forests are averaged:
  answers   learned from the 20 answered flows
  both      learned from the 20 answered flows and the whole recording, which counts as ordinary with the weight of ten answers
If the recording and the file hold the seven counts over the last 100 connections (ct_src_ltm and the others, part of the UNSW-NB15 fields), these are
used too: they show what the same computer did just before. Without them the six fields that every tool records are enough to run.

Test on 14 recordings of two collections that were never used before (scripts/joined_detector_v1.py): mean ROC-AUC 0.98, 0.90 on the hardest one, and 0.97 with
5% of attacks hidden in the "ordinary" recording; ordinary traffic alone 0.91, 0.77 and 0.74. With the six fields only: 0.95, 0.75 and 0.94. The result puts
flows in order; on an unknown network every alert still goes to a person.

``attack_limit`` says from which value on a flow is marked as an attack. A fixed 0.5 was too strict for attacks that look like ordinary connections, so the
limit is learned: the recording is scored in three parts, each by forests that did not see it, and the limit is the value that 1 in 100 of its flows passes, never above
0.5. Tested once (scripts/better_new_network_v1.py): on a home network 91% of the scan flows marked instead of 64%, with 0.8% of the ordinary flows; on
GeNIS 98.2% instead of 97.6%, with 0.3%. A fresh recording of the home network (scripts/live_network_v2.py): 96% instead of 90%, but 4.4% of the ordinary flows (0.5: 3.3%),
more than the 3% allowed beforehand.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.pipeline.local_detector import FIELDS
from src.pipeline.ordinary_traffic import COUNTS, Fields, has_counts, log_counts, recording, with_counts

__all__ = ["COUNTS", "attack_chances", "attack_limit", "flows_to_ask", "has_counts", "marks", "recording", "with_counts"]
ANSWERS, TREES, WEIGHT = 20, 300, 10.0
PARTS, HIGHEST = 3, 0.5  # for the limit


class Scale:
    """The scaled numbers of the recording and the file together."""

    def __init__(self, ordinary: pd.DataFrame, flows: pd.DataFrame, counts: bool):
        self.counts, both = counts, pd.concat([ordinary[list(FIELDS)], flows[list(FIELDS)]], ignore_index=True)
        self.fields = Fields("B").fit(both)
        if counts:
            values = log_counts(pd.concat([ordinary[list(COUNTS)], flows[list(COUNTS)]], ignore_index=True))
            self.middle, self.width = values.mean(axis=0), np.maximum(values.std(axis=0), 0.1)

    def __call__(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.fields.transform(frame)
        return np.column_stack([x, (log_counts(frame) - self.middle) / self.width]) if self.counts else x


def flows_to_ask(ordinary: pd.DataFrame, flows: pd.DataFrame, count: int = ANSWERS, seed: int = 0, counts: bool | None = None) -> list[int]:
    """Row positions in ``flows`` of the most typical flow of each of ``count`` groups. No label is needed."""
    from sklearn.cluster import MiniBatchKMeans

    x = Scale(ordinary, flows, has_counts(ordinary, flows) if counts is None else counts)(flows)
    fitted = MiniBatchKMeans(count, random_state=seed, n_init=3, batch_size=2048).fit(x)
    far = np.linalg.norm(x - fitted.cluster_centers_[fitted.labels_], axis=1)
    picked = [int(np.flatnonzero(fitted.labels_ == c)[np.argmin(far[fitted.labels_ == c])]) for c in np.unique(fitted.labels_)]
    if len(picked) < count:
        rest = np.setdiff1d(np.arange(len(x)), picked)
        picked += np.random.default_rng(seed).choice(rest, min(count - len(picked), len(rest)), replace=False).tolist()
    return picked


def attack_chances(ordinary: pd.DataFrame, flows: pd.DataFrame, answers: Mapping[int, bool], seed: int = 0, counts: bool | None = None) -> np.ndarray | None:
    """For every flow a value from 0 to 1, larger = more like an attack. None if no answer is an attack."""
    rows = np.array(list(answers), int)
    y = np.array([bool(answers[r]) for r in rows], float)
    if not y.any():
        return None
    scale = Scale(ordinary, flows, has_counts(ordinary, flows) if counts is None else counts)
    x = scale(flows)
    return _learned(scale(ordinary), x[rows], y, x, seed)


def _learned(known: np.ndarray, asked: np.ndarray, y: np.ndarray, x: np.ndarray, seed: int) -> np.ndarray:
    """The mean of the two forests for ``x``; only the second one if every answer is an attack."""
    from sklearn.ensemble import RandomForestClassifier

    learned = lambda a, b, w, share: RandomForestClassifier(TREES, max_features=share, random_state=seed, n_jobs=1).fit(a, b, sample_weight=w).predict_proba(x)[:, 1]  # noqa: E731
    both = learned(np.vstack([known, asked]), np.r_[np.zeros(len(known)), y], np.r_[np.full(len(known), WEIGHT / len(known)), np.ones(len(y))], 0.5)
    return both if y.all() else (learned(asked, y, None, "sqrt") + both) / 2


def attack_limit(ordinary: pd.DataFrame, flows: pd.DataFrame, answers: Mapping[int, bool], seed: int = 0, counts: bool | None = None) -> float:
    """The value of ``attack_chances`` from which a flow is marked. The answers must hold at least one attack."""
    rows = np.array(list(answers), int)
    y = np.array([bool(answers[r]) for r in rows], float)
    scale = Scale(ordinary, flows, has_counts(ordinary, flows) if counts is None else counts)
    known, asked = scale(ordinary), scale(flows)[rows]
    part, held = np.random.default_rng(seed).permutation(len(known)) % PARTS, np.empty(len(known))
    for p in range(PARTS):
        held[part == p] = _learned(known[part != p], asked, y, known[part == p], seed)
    return min(HIGHEST, float(np.quantile(held, 0.99)))


def marks(chance: np.ndarray, limit: float) -> np.ndarray:
    return chance >= limit if limit == HIGHEST else chance > limit
