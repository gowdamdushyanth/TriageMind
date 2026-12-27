"""Puts alerts that look the same into one group, so that an analyst does not have to open each of them (pipeline v10).

Two alerts are in the same group if the classifier gives them the same category, their protocol, service and connection state are equal, and
the bytes sent and the bytes returned have the same size class (each class is twice as large as the one before). Nothing is learned and no
label is used.

For each group the analyst opens at most ``OPEN`` alerts, spread evenly from the one that looks least like an attack to the classifier to the
one that looks most like one. If all of them are attacks, the answer counts for the whole group. If the answers differ, the group is split in
the middle of that order, and each half is checked in the same way. If none is an attack, the analyst opens the rest of the group: an alert is
closed only after somebody has looked at it. The first version closed such a group by its sample and missed 0.84% of the attacks
(scripts/evaluate_alert_groups_v1.py); this one is tested in scripts/evaluate_alert_groups_v2.py.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

KEY, SIZES = ("proto", "service", "state"), ("sbytes", "dbytes")
OPEN = 10  # chosen on held-out training flows: the fewest opened alerts without one attack closed by mistake


def size_class(values: pd.Series) -> np.ndarray:
    """0 for no bytes, then one class for each doubling: 1-2, 3-6, 7-14, ..."""
    return np.floor(np.log2(pd.to_numeric(values, errors="coerce").fillna(0).clip(lower=0).to_numpy(float) + 1)).astype(int)


def group_numbers(flows: pd.DataFrame, predicted) -> np.ndarray:
    """The number of each alert's group, counted from 0 in the order in which the groups first appear."""
    key = pd.DataFrame({"category": np.asarray(predicted, dtype=object).astype(str)}, index=flows.index)
    for name in KEY:
        key[name] = flows[name].astype(str).str.strip().str.lower()
    for name in SIZES:
        key[name] = size_class(flows[name])
    return key.groupby(list(key.columns), sort=False, dropna=False).ngroup().to_numpy()


def in_order(alerts: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """The alerts of a group, from the least to the most attack-like. ``chance`` holds the classifier's chance of an attack for every alert."""
    alerts = np.asarray(alerts, dtype=int)
    return alerts[np.argsort(np.asarray(chance, float)[alerts], kind="stable")]


def to_open(alerts: np.ndarray, chance: np.ndarray, most: int = OPEN) -> np.ndarray:
    """Which alerts of a group the analyst opens: all of a small group, otherwise ``most`` of them, spread evenly over the order."""
    ordered = in_order(alerts, chance)
    return ordered[np.unique(np.linspace(0, len(ordered) - 1, min(most, len(ordered))).round().astype(int))]


def next_step(alerts: np.ndarray, chance: np.ndarray, answers: Mapping[int, bool], most: int = OPEN,
              close_unopened: bool = False) -> tuple[str, list[np.ndarray]]:
    """What happens with a group after the answers so far (True = attack).

    ("open", [alerts to open]), ("done", [alerts that get their own answer or the common one]) or ("split", [first half, second half]).
    ``close_unopened`` is the first version, which let a sample close a group. It is kept only to repeat its test.
    """
    missing = np.array([a for a in to_open(alerts, chance, most) if int(a) not in answers], dtype=int)
    if len(missing):
        return "open", [missing]
    known = [answers[int(a)] for a in alerts if int(a) in answers]
    if len(known) == len(alerts) or all(known) or (close_unopened and not any(known)):
        return "done", [np.asarray(alerts, dtype=int)]
    if not any(known):  # nothing is closed without a look
        return "open", [np.array([a for a in in_order(alerts, chance) if int(a) not in answers], dtype=int)]
    ordered = in_order(alerts, chance)
    return "split", [ordered[: len(ordered) // 2], ordered[len(ordered) // 2:]]


def decide(alerts: np.ndarray, answers: Mapping[int, bool]) -> dict[int, bool]:
    """The answer of every alert of a finished group: its own if it was opened, otherwise the common one."""
    common = next(iter({answers[int(a)] for a in alerts if int(a) in answers}))
    return {int(a): answers.get(int(a), common) for a in alerts}


class ReviewQueue:
    """The grouped queue for one analyst: ask ``next()`` which alerts to open, give the answers to ``answer()``, until nothing is left.

    Positions are row numbers of ``flows``. ``urgency`` (for example the severity) puts groups with an urgent alert first; larger groups first
    among equals.
    """

    def __init__(self, flows: pd.DataFrame, predicted, chance, urgency=None, most: int = OPEN):
        self.chance, self.most = np.asarray(chance, float), most
        numbers = group_numbers(flows, predicted)
        urgency = np.zeros(len(flows)) if urgency is None else np.asarray(urgency, float)
        groups = [np.flatnonzero(numbers == g) for g in range(numbers.max() + 1)] if len(flows) else []
        self.waiting = sorted(groups, key=lambda g: (-urgency[g].max(), -len(g)))
        self.groups_at_start, self.answers, self.decided = len(groups), {}, {}

    def next(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The group in work and its alerts to open now, or None if every alert has an answer."""
        while self.waiting:
            step, parts = next_step(self.waiting[0], self.chance, self.answers, self.most)
            if step == "open":
                return self.waiting[0], parts[0]
            group = self.waiting.pop(0)
            if step == "done":
                self.decided |= decide(group, self.answers)
            else:
                self.waiting[:0] = parts
        return None

    def answer(self, answers: Mapping[int, bool]) -> None:
        self.answers |= {int(a): bool(v) for a, v in answers.items()}

    def left(self) -> int:
        return sum(len(g) for g in self.waiting)
