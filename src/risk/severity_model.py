"""Severity level learned from people's ratings (since pipeline v4). Chosen by scripts/select_severity_model_v4.py.

The synopsis formula R(x) is still calculated and shown next to it. The level comes from tree models that learned from 450
alerts rated by independent people. They see the five parts of R(x), the classifier's ten probabilities and the numeric flow
fields. Since pipeline v6 a rule learned from 530 ratings (scripts/select_critical_rule_v6.py) decides which High alerts
become Critical. Ratings are only read, never changed.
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
               critical_from: float, top: int = 5, critical_rule: "CriticalRule | None" = None) -> dict[str, Any]:
        """``critical_rule`` decides which High alerts become Critical; without it, R(x) >= ``critical_from`` does (pipeline v5)."""
        chances, moves = self.explain(build_row(flow, probabilities, parts, self.names))
        level = max(LEVELS, key=lambda name: chances[name])
        at = LEVELS.index(level)
        ranked = sorted(moves, key=lambda n: -moves[n][at])[:top]
        if critical_rule is not None:
            category = max(probabilities, key=lambda name: probabilities[name]) if probabilities else None
            reason = critical_rule.reason(flow, category) if level == "High" else None
        else:
            reason = f"R(x) = {score:.2f} is at least {critical_from:.2f}" if level == "High" and score >= critical_from else None
        tested = critical_rule.information.get("tested_on") if critical_rule is not None and reason else None
        hint = critical_rule.possible(flow) if critical_rule is not None and level == "High" and not reason else None
        return {"severity": "Critical" if reason else level,
                "critical_reason": reason,
                **({"possible_critical": hint} if hint else {}),
                **({"critical_rule_tested_on": tested} if tested else {}),
                "level_probabilities": {k: round(v, 6) for k, v in chances.items()},
                "level_reasons": [{"field": n, "value": _shown(n, flow, probabilities, parts), "moved": round(float(moves[n][at]), 4)}
                                  for n in ranked if moves[n][at] > 0]}


class CriticalRule:
    """Which High alerts become Critical. v6 was learned from 530 human ratings (scripts/select_critical_rule_v6.py).

    v6 follows the reviewers' guide for Critical: a completed session (connection state FIN) on an important service, in which
    the server returned at least ``least_bytes`` bytes or an FTP login took place. Since v8 (scripts/select_critical_rule_v8.py)
    the limit is higher, a login alone is not enough, and the ``hint`` rule marks High alerts that people called Critical in one
    round and High in another. A hint never changes the level. Since v9 (scripts/select_critical_rule_v9.py) a lower limit,
    ``lower``, applies to alerts that the classifier itself gives one of the categories for which round 6 tested it.
    """

    def __init__(self, least_bytes: float, services: Sequence[str], state: str | Sequence[str] = "FIN", information: dict[str, Any] | None = None,
                 login: bool = True, hint: "CriticalRule | None" = None, lower: Mapping[str, Any] | None = None):
        self.least_bytes, self.services, self.state = float(least_bytes), tuple(services), state
        self.states = (state,) if isinstance(state, str) else tuple(state)
        self.information, self.login, self.hint = information or {}, login, hint
        self.lower_for, self.lower_bytes = (tuple(lower["categories"]), float(lower["setting"])) if lower else ((), self.least_bytes)

    @classmethod
    def load(cls, directory: Path) -> "CriticalRule":
        information = json.loads((Path(directory) / "metadata.json").read_text(encoding="utf-8"))
        if information.get("rule") != "rubric":
            raise ValueError(f"Unsupported Critical rule: {information.get('rule')!r}")
        hint = information.get("hint")
        return cls(information["setting"], information["services"], information.get("state", "FIN"), information, information.get("ftp_login", True),
                   cls(hint["setting"], hint["services"], hint["state"], login=hint["ftp_login"]) if hint else None, information.get("lower"))

    def reason(self, flow: Mapping[str, Any], category: str | None = None) -> str | None:
        """A sentence that says why the alert is Critical, or None if the rule does not apply. ``category``: the classifier's answer."""
        service, state = str(flow.get("service", "")).strip().lower(), str(flow.get("state", "")).strip().upper()
        returned, login = float(flow.get("dbytes", 0) or 0), float(flow.get("is_ftp_login", 0) or 0)
        if state not in self.states or service not in self.services:
            return None
        session = "completed session" if state == "FIN" else "open session"
        if returned >= self.least_bytes:
            return f"{session} ({state}) on {service}; the server returned {returned:,.0f} bytes (at least {self.least_bytes:,.0f})"
        if category in self.lower_for and returned >= self.lower_bytes:
            return (f"{session} ({state}) on {service}; the server returned {returned:,.0f} bytes (at least {self.lower_bytes:,.0f}, "
                    f"the limit for {' and '.join(self.lower_for)})")
        if self.login and login >= 1:
            return f"{session} ({state}) on {service} with an FTP login"
        return None

    def possible(self, flow: Mapping[str, Any]) -> str | None:
        """Why a High alert may still be Critical (the hint rule), or None. The level stays High."""
        return self.hint.reason(flow) if self.hint else None


def _shown(name: str, flow: Mapping[str, Any], probabilities: Mapping[str, float], parts: Mapping[str, float]) -> float:
    if name in PARTS:
        return round(float(parts[name]), 4)
    if name.startswith("P("):
        return round(float(probabilities[name[2:-1]]), 4)
    return round(float(flow[name]), 6)
