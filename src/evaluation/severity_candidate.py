"""Historical 12 Dec pre-registration for candidate R(x) confirmation on adjudicated cases.

All 237/63 references below describe the earlier review-file version, not the independent
human forms received 14 Dec 2026.

Variant V of results/severity_objectives_cv_v1 (T_I measured in both directions) beat the adopted
configuration B in cross-validation on the 237 agreed cases, but it was proposed after reading the
reviewers' reasons, so it is post hoc. ``scripts/freeze_severity_candidate_v1.py`` fits V on the 237 agreed
cases and freezes it, with the decision rule below, BEFORE the 63 disagreement cases are adjudicated. The
human-study evaluation then scores the frozen candidate and the adopted configuration on the adjudicated
cases, which neither fit has seen, and applies the rule. Nothing here changes the app's configuration.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

T_I_BOTH_FEATURES = ("rate", "sload", "dload", "spkts", "dpkts", "sbytes", "dbytes", "ct_srv_src")
COMPONENT_NAMES = ("P_A", "C_A", "E_X", "I_P", "T_I")
HIGH_RECALL_FLOOR = 0.80
MIN_HIGH_CASES = 5
DECISION_RULE = (
    "The candidate replaces the adopted configuration if, on the adjudicated cases, (1) its macro-F1 is at least "
    f"the adopted configuration's and (2) its High recall is at least {HIGH_RECALL_FLOOR:.2f}. Condition 2 is judged "
    f"on the adjudicated High cases when there are at least {MIN_HIGH_CASES}; with fewer, on the candidate's "
    "cross-validated High recall. Declared before adjudication; the adjudicated cases are used only for this check."
)


def normalise(value: Any, bound: float) -> float:
    """The R(x) feature normalisation: clip(log1p(max(x, 0)) / log1p(bound), 0, 1)."""
    from src.risk.flow_components import normalise as flow_normalise

    return flow_normalise(value, bound)


def t_i_both(row: Mapping[str, Any], bounds: Mapping[str, float]) -> float:
    """T_I in both directions: mean of the normalised T_I_BOTH_FEATURES (bounds from the training file only)."""
    missing = [name for name in T_I_BOTH_FEATURES if name not in row or name not in bounds]
    if missing:
        raise ValueError(f"T_I (both directions) needs values and bounds for: {missing}")
    return float(np.mean([normalise(row[name], bounds[name]) for name in T_I_BOTH_FEATURES]))


def predict(components: Mapping[str, Sequence[float]], cases: Sequence[str], weights: Mapping[str, float],
            thresholds: Sequence[float]) -> list[str]:
    from src.risk.risk_model import severity_band

    w = np.asarray([float(weights[name]) for name in COMPONENT_NAMES])
    return [severity_band(float(np.dot(components[case], w)), tuple(float(t) for t in thresholds)) for case in cases]


def paired_bootstrap_difference(truth: Sequence[str], first: Sequence[str], second: Sequence[str],
                                replicates: int = 2000, seed: int = 20261213) -> dict[str, Any]:
    """95% case-bootstrap interval of macro-F1(first) - macro-F1(second) on the same cases."""
    from src.evaluation.agreement import severity_metrics

    def macro(t, p):
        return severity_metrics(t, p)["macro_f1_over_present_classes"] or 0.0

    truth, first, second = list(truth), list(first), list(second)
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(replicates):
        idx = rng.integers(0, len(truth), len(truth))
        t = [truth[i] for i in idx]
        differences.append(macro(t, [first[i] for i in idx]) - macro(t, [second[i] for i in idx]))
    return {"difference": macro(truth, first) - macro(truth, second),
            "ci95": [float(np.percentile(differences, 2.5)), float(np.percentile(differences, 97.5))],
            "replicates": replicates, "seed": seed}


def candidate_decision(adopted: Mapping[str, Any], candidate: Mapping[str, Any], high_cases: int,
                       cross_validated_high_recall: float) -> dict[str, Any]:
    """Apply DECISION_RULE to two severity_metrics results computed on the same adjudicated cases."""
    f1_adopted = adopted.get("macro_f1_over_present_classes")
    f1_candidate = candidate.get("macro_f1_over_present_classes")
    if f1_adopted is None or f1_candidate is None:
        return {"decision": "NOT_DECIDED", "reason": "macro-F1 undefined on these cases", "rule": DECISION_RULE}
    condition_1 = f1_candidate >= f1_adopted
    if high_cases >= MIN_HIGH_CASES:
        high_recall, source = candidate.get("high_recall"), f"{high_cases} adjudicated High cases"
    else:
        high_recall, source = cross_validated_high_recall, f"cross-validation (only {high_cases} adjudicated High cases)"
    condition_2 = high_recall is not None and math.isfinite(high_recall) and high_recall >= HIGH_RECALL_FLOOR
    return {
        "decision": "ADOPT_CANDIDATE" if condition_1 and condition_2 else "KEEP_ADOPTED",
        "macro_f1_candidate_minus_adopted": f1_candidate - f1_adopted,
        "condition_1_macro_f1_not_lower": condition_1,
        "condition_2_high_recall": {"value": high_recall, "floor": HIGH_RECALL_FLOOR, "judged_on": source,
                                    "passed": condition_2},
        "rule": DECISION_RULE,
    }
