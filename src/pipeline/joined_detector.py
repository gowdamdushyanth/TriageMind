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
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

from src.pipeline.local_detector import FIELDS, usable
from src.pipeline.ordinary_traffic import LEAST, MOST, Fields

COUNTS = ("ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm")
ANSWERS, TREES, WEIGHT = 20, 300, 10.0


class Scale:
    """The scaled numbers of the recording and the file together."""

    def __init__(self, ordinary: pd.DataFrame, flows: pd.DataFrame, counts: bool):
        self.counts, both = counts, pd.concat([ordinary[list(FIELDS)], flows[list(FIELDS)]], ignore_index=True)
        self.fields = Fields("B").fit(both)
        if counts:
            values = self._log(pd.concat([ordinary[list(COUNTS)], flows[list(COUNTS)]], ignore_index=True))
            self.middle, self.width = values.mean(axis=0), np.maximum(values.std(axis=0), 0.1)

    @staticmethod
    def _log(frame: pd.DataFrame) -> np.ndarray:
        return np.log1p(frame[list(COUNTS)].to_numpy(float).clip(min=0))

    def __call__(self, frame: pd.DataFrame) -> np.ndarray:
        x = self.fields.transform(frame)
        return np.column_stack([x, (self._log(frame) - self.middle) / self.width]) if self.counts else x


def has_counts(*frames: pd.DataFrame) -> bool:
    return all(set(COUNTS) <= set(f.columns) and np.isfinite(f[list(COUNTS)].to_numpy(float)).all() for f in frames)


def with_counts(frame: pd.DataFrame) -> pd.DataFrame:
    """The usable flows with the six fields, and with the seven counts if every usable flow has them. The index stays."""
    flows = usable(frame)
    if not set(COUNTS) <= set(frame.columns):
        return flows
    counts = frame.loc[flows.index, list(COUNTS)].apply(pd.to_numeric, errors="coerce")
    return flows.join(counts) if np.isfinite(counts.to_numpy(float)).all() else flows


def recording(frame: pd.DataFrame) -> pd.DataFrame:
    """The different usable flows of a recording of ordinary traffic, at most as many as were tested."""
    flows = with_counts(frame).drop_duplicates().reset_index(drop=True)
    if len(flows) < LEAST:
        raise ValueError(f"The recording holds {len(flows):,} different usable flows. At least {LEAST} are needed.")
    return flows if len(flows) <= MOST else flows.sample(MOST, random_state=0).reset_index(drop=True)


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
    from sklearn.ensemble import RandomForestClassifier

    rows = np.array(list(answers), int)
    y = np.array([bool(answers[r]) for r in rows], float)
    if not y.any():
        return None
    scale = Scale(ordinary, flows, has_counts(ordinary, flows) if counts is None else counts)
    known, x = scale(ordinary), scale(flows)
    learned = lambda a, b, w, share: RandomForestClassifier(TREES, max_features=share, random_state=seed, n_jobs=1).fit(a, b, sample_weight=w).predict_proba(x)[:, 1]  # noqa: E731
    both = learned(np.vstack([known, x[rows]]), np.r_[np.zeros(len(known)), y], np.r_[np.full(len(known), WEIGHT / len(known)), np.ones(len(rows))], 0.5)
    return both if y.all() else (learned(x[rows], y, None, "sqrt") + both) / 2
