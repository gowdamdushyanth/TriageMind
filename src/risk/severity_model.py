"""Severity level learned from people's ratings (since pipeline v4). Chosen by scripts/select_severity_model_v4.py.

The synopsis formula R(x) is still calculated and shown next to it. The level comes from tree models that learned from 450
alerts rated by independent people. They see the five parts of R(x), the classifier's ten probabilities and the numeric flow
fields. Ratings are only read, never changed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.model_file import load_recorded_model

PARTS = ("P_A", "C_A", "E_X", "I_P", "T_I")
LEVELS = ("Low", "Medium", "High")
LEFT_OUT = ("proto", "service", "state", "stcpb", "dtcpb")  # text fields, and TCP start numbers, which are random


def field_names(flow_columns: Sequence[str], classes: Sequence[str]) -> list[str]:
    return [*PARTS, *(f"P({c})" for c in classes), *(c for c in flow_columns if c not in LEFT_OUT)]


def build_row(flow: Mapping[str, Any], probabilities: Mapping[str, float], parts: Mapping[str, float], names: Sequence[str]) -> np.ndarray:
    """One alert as numbers, in the order of ``names``. Flow fields are on a log scale because they span many sizes."""
    values = {**{f"P({c})": p for c, p in probabilities.items()}, **{p: parts[p] for p in PARTS}}
    return np.asarray([values[n] if n in values else np.log1p(max(float(flow[n]), 0.0)) for n in names], float)


class LearnedSeverity:
    """Average of one or more fitted scikit-learn forests, with the reasons behind each answer."""

    def __init__(self, forests: list, names: Sequence[str], information: dict[str, Any] | None = None):
        self.names, self.information = list(names), information or {}
        trees = [(tree.tree_, 1.0 / (len(forests) * len(forest.estimators_))) for forest in forests for tree in forest.estimators_]
        offsets = np.cumsum([0] + [tree.node_count for tree, _ in trees])
        self.roots = offsets[:-1]
        self.asks = np.concatenate([tree.feature for tree, _ in trees])  # the field a node asks about; negative at the end of a path
        self.cut = np.concatenate([tree.threshold for tree, _ in trees])
        self.left, self.right = (np.concatenate([getattr(tree, side) + o for (tree, _), o in zip(trees, offsets)]) for side in ("children_left", "children_right"))
        self.value = np.concatenate([tree.value[:, 0, :] / tree.value[:, 0, :].sum(axis=1, keepdims=True) * share for tree, share in trees])
        self.start = self.value[self.roots].sum(axis=0)

    @classmethod
    def load(cls, directory: Path) -> "LearnedSeverity":
        information = json.loads((Path(directory) / "metadata.json").read_text(encoding="utf-8"))
        return cls(load_recorded_model(Path(directory) / "model.joblib", information), information["fields"], information)

    def explain(self, row: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]:
        """Level probabilities, and how much each field moved each level up or down. Start plus all moves equals the answer."""
        row = np.asarray(row, dtype=np.float32)  # as scikit-learn does
        nodes, moves = self.roots, np.zeros((len(self.names), len(LEVELS)))
        while True:
            nodes = nodes[self.asks[nodes] >= 0]
            if not len(nodes):
                break
            field = self.asks[nodes]
            after = np.where(row[field] <= self.cut[nodes], self.left[nodes], self.right[nodes])
            np.add.at(moves, field, self.value[after] - self.value[nodes])
            nodes = after
        answer = np.clip(self.start + moves.sum(axis=0), 0.0, 1.0)
        return dict(zip(LEVELS, (answer / answer.sum()).tolist())), dict(zip(self.names, moves))

    def assess(self, flow: Mapping[str, Any], probabilities: Mapping[str, float], parts: Mapping[str, float], score: float,
               critical_from: float, top: int = 5) -> dict[str, Any]:
        chances, moves = self.explain(build_row(flow, probabilities, parts, self.names))
        level = max(LEVELS, key=lambda name: chances[name])
        at = LEVELS.index(level)
        ranked = sorted(moves, key=lambda n: -moves[n][at])[:top]
        return {"severity": "Critical" if level == "High" and score >= critical_from else level,
                "level_probabilities": {k: round(v, 6) for k, v in chances.items()},
                "level_reasons": [{"field": n, "value": _shown(n, flow, probabilities, parts), "moved": round(float(moves[n][at]), 4)}
                                  for n in ranked if moves[n][at] > 0]}


def _shown(name: str, flow: Mapping[str, Any], probabilities: Mapping[str, float], parts: Mapping[str, float]) -> float:
    if name in PARTS:
        return round(float(parts[name]), 4)
    if name.startswith("P("):
        return round(float(probabilities[name[2:-1]]), 4)
    return round(float(flow[name]), 6)
