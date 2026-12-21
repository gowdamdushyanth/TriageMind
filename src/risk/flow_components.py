"""Deterministic risk components for UNSW-NB15-compatible network flows.

Implements the five synopsis components for flow input:

* ``P_A`` = 1 - P_cal(Normal | x)                     (calibrated classifier)
* ``C_A`` = sum_c P_cal(c | x) * criticality(c)       (category table, PROVISIONAL)
* ``E_X`` = max of normalised application-layer indicators
* ``I_P`` = max of normalised recurrence / loss indicators
* ``T_I`` = mean of normalised intensity indicators (the configuration's ``t_i_features`` if it lists any)

Every definition, weight and threshold comes from a risk configuration, which the
pipeline configuration names. flow_triage_v5 uses ``configs/flow_risk_v5.json``: the
weights and cut-offs of ``flow_risk_v3.json``, learned from human severity labels. In v4
the level itself comes from ``severity_model.py`` and this formula is shown next to it.
``flow_risk_v2.json`` and ``flow_risk_v1.json`` (hand-set, the default of this module) are
kept for reproduction. Every normalisation bound comes from a file computed on
training data only (``scripts/fit_flow_component_bounds_v1.py``). Each output
names the parts of its configuration that are still provisional and carries the
configuration's validation status.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.risk.risk_model import RiskComponents, RiskResult, calculate_risk

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "flow_risk_v1.json"

E_X_FEATURES = ("ct_ftp_cmd", "is_ftp_login", "ct_flw_http_mthd", "trans_depth", "response_body_len")
I_P_FEATURES = ("ct_dst_src_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "sloss", "dloss")
T_I_FEATURES = ("rate", "sload", "spkts", "sbytes", "ct_srv_src")
ALL_COMPONENT_FEATURES = E_X_FEATURES + I_P_FEATURES + T_I_FEATURES
COMPONENT_ORDER = ("P_A", "C_A", "E_X", "I_P", "T_I")
NOT_VALIDATED = "NOT VALIDATED against independent severity labels"


@dataclass(frozen=True)
class FlowRiskAssessment:
    score: float
    severity: str
    components: dict[str, float]
    weights: dict[str, float]
    thresholds: tuple[float, float, float]
    contributions: dict[str, float]
    feature_evidence: dict[str, list[dict[str, Any]]]
    provisional: bool
    provisional_reasons: list[str] = field(default_factory=list)
    validation_status: str = NOT_VALIDATED

    def as_dict(self) -> dict[str, Any]:
        return {
            "risk_score": round(self.score, 6),
            "severity": self.severity,
            "components": {k: round(v, 6) for k, v in self.components.items()},
            "weights": self.weights,
            "weighted_contributions": {k: round(v, 6) for k, v in self.contributions.items()},
            "severity_thresholds": list(self.thresholds),
            "feature_evidence": self.feature_evidence,
            "provisional": self.provisional,
            "provisional_reasons": self.provisional_reasons,
            "validation_status": self.validation_status,
        }


def load_flow_risk_config(path: Path | None = None) -> dict[str, Any]:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weights = config["weights"]
    values = [weights[name] for name in COMPONENT_ORDER]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Flow risk weights must be finite and non-negative.")
    if not math.isclose(sum(values), 1.0, abs_tol=1e-9):
        raise ValueError("Flow risk weights must sum to 1.")
    table = config["category_criticality"]["values"]
    for category, value in table.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
            raise ValueError(f"Criticality for {category!r} must be in [0, 1].")
    if table.get("Normal", None) != 0.0:
        raise ValueError("Normal traffic must have criticality 0.")
    return config


def load_bounds(path: Path) -> dict[str, float]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    bounds = payload["bounds"]
    missing = [name for name in ALL_COMPONENT_FEATURES if name not in bounds]
    if missing:
        raise ValueError(f"Normalisation bounds missing for: {missing}")
    for name, value in bounds.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Bound for {name} must be a positive finite number.")
    return {name: float(value) for name, value in bounds.items()}


def fit_bounds(training_features: pd.DataFrame, quantile: float = 0.99) -> dict[str, float]:
    """99th percentile of strictly positive training values, per component feature."""
    bounds = {}
    for name in ALL_COMPONENT_FEATURES:
        if name not in training_features.columns:
            raise ValueError(f"Training data lacks component feature {name}")
        values = pd.to_numeric(training_features[name], errors="coerce").to_numpy(dtype=float)
        positive = values[np.isfinite(values) & (values > 0)]
        if positive.size == 0:
            raise ValueError(f"Feature {name} has no positive training values")
        bound = float(np.quantile(positive, quantile))
        bounds[name] = bound if bound > 0 else float(positive.max())
    return bounds


def normalise(value: Any, bound: float) -> float:
    """``clip(log1p(max(x,0)) / log1p(bound), 0, 1)``; invalid input raises."""
    if isinstance(value, bool):
        value = float(value)
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Non-numeric component feature value: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError("Component feature values must be finite.")
    return float(min(1.0, max(0.0, math.log1p(max(number, 0.0)) / math.log1p(bound))))


class FlowRiskScorer:
    """Compute R(x) for one flow from calibrated class probabilities and flow features."""

    def __init__(self, bounds: Mapping[str, float], config: dict[str, Any] | None = None):
        self.config = config if config is not None else load_flow_risk_config()
        self.t_i_features = tuple(self.config.get("t_i_features") or T_I_FEATURES)
        extra = {name: float(value) for name, value in self.config.get("extra_bounds_training_only", {}).items()}
        self.bounds = {**bounds, **extra}
        unusable = [name for name in self.t_i_features
                    if not math.isfinite(self.bounds.get(name, math.nan)) or self.bounds[name] <= 0]
        if unusable:
            raise ValueError(f"No usable normalisation bound for T_I features: {unusable}")
        self.weights = {name: float(self.config["weights"][name]) for name in COMPONENT_ORDER}
        t = self.config["severity_thresholds"]
        self.thresholds = (float(t["low_medium"]), float(t["medium_high"]), float(t["high_critical"]))
        self.criticality = {k: float(v) for k, v in self.config["category_criticality"]["values"].items()}
        self.validation_status = str(self.config.get("validation_status", NOT_VALIDATED))
        self.provisional_reasons = [
            label for label, section in (
                ("weights", self.config["weights"]),
                ("severity_thresholds", self.config["severity_thresholds"]),
                ("category_criticality", self.config["category_criticality"]),
            ) if "PROVISIONAL" in str(section.get("status", "")).upper()
        ]
        if self.config.get("strict_mode", {}).get("enabled") and self.provisional_reasons:
            raise ValueError("Strict mode: risk configuration still contains provisional elements: "
                             + ", ".join(self.provisional_reasons))

    def _indicator(self, row: Mapping[str, Any], names: tuple[str, ...]) -> list[dict[str, Any]]:
        evidence = []
        for name in names:
            if name not in row:
                raise ValueError(f"Flow is missing component feature {name}")
            evidence.append({"feature": name, "value": _plain(row[name]),
                             "normalised": round(normalise(row[name], self.bounds[name]), 6),
                             "bound_p99_training": self.bounds[name]})
        return evidence

    def assess(self, row: Mapping[str, Any], class_probabilities: Mapping[str, float]) -> FlowRiskAssessment:
        probabilities = {str(k): float(v) for k, v in class_probabilities.items()}
        if not probabilities or any(not math.isfinite(v) or v < -1e-9 or v > 1 + 1e-9 for v in probabilities.values()):
            raise ValueError("Class probabilities must be finite values in [0, 1].")
        if not math.isclose(sum(probabilities.values()), 1.0, abs_tol=1e-6):
            raise ValueError("Class probabilities must sum to 1.")
        if "Normal" not in probabilities:
            raise ValueError("Class probabilities must include the Normal class.")
        unknown = set(probabilities) - set(self.criticality)
        if unknown:
            raise ValueError(f"No criticality value for categories: {sorted(unknown)}")

        p_a = min(1.0, max(0.0, 1.0 - probabilities["Normal"]))
        c_a = min(1.0, max(0.0, sum(p * self.criticality[c] for c, p in probabilities.items())))
        ex = self._indicator(row, E_X_FEATURES)
        ip = self._indicator(row, I_P_FEATURES)
        ti = self._indicator(row, self.t_i_features)
        components = {
            "P_A": p_a,
            "C_A": c_a,
            "E_X": max(item["normalised"] for item in ex),
            "I_P": max(item["normalised"] for item in ip),
            "T_I": float(np.mean([item["normalised"] for item in ti])),
        }
        result: RiskResult = calculate_risk(
            RiskComponents(components["P_A"], components["C_A"], components["E_X"], components["I_P"], components["T_I"]),
            tuple(self.weights[name] for name in COMPONENT_ORDER),
            self.thresholds,
        )
        return FlowRiskAssessment(
            score=result.score,
            severity=result.severity,
            components=components,
            weights=self.weights,
            thresholds=self.thresholds,
            contributions={name: self.weights[name] * components[name] for name in COMPONENT_ORDER},
            feature_evidence={"E_X": ex, "I_P": ip, "T_I": ti},
            provisional=bool(self.provisional_reasons),
            provisional_reasons=list(self.provisional_reasons),
            validation_status=self.validation_status,
        )


def _plain(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value
