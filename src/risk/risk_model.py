"""Mathematical operational risk model for TriageMind."""

from dataclasses import dataclass
import math
from numbers import Real


@dataclass(frozen=True)
class RiskComponents:
    """Normalized risk components, each in the range [0, 1]."""

    attack_probability: float
    category_criticality: float
    exploitability: float
    impact: float
    threat_intensity: float


@dataclass(frozen=True)
class RiskResult:
    score: float
    severity: str
    components: RiskComponents
    weights: tuple[float, float, float, float, float]


DEFAULT_WEIGHTS = (0.30, 0.20, 0.15, 0.20, 0.15)
# Synopsis section 14 initial bands: Low < 0.25 <= Medium < 0.50 <= High < 0.75 <= Critical.
DEFAULT_THRESHOLDS = (0.25, 0.50, 0.75)
SEVERITY_LABELS = ("Low", "Medium", "High", "Critical")


def severity_band(score: float, thresholds: tuple[float, float, float] = DEFAULT_THRESHOLDS) -> str:
    """Map a risk score in [0, 1] to Low/Medium/High/Critical."""
    if not isinstance(thresholds, (tuple, list)) or len(thresholds) != 3:
        raise ValueError("Exactly three severity thresholds are required.")
    values = [float(t) for t in thresholds]
    if any(not math.isfinite(t) or not 0.0 < t < 1.0 for t in values) or not values[0] < values[1] < values[2]:
        raise ValueError("Severity thresholds must be strictly increasing values in (0, 1).")
    for label, threshold in zip(SEVERITY_LABELS, values):
        if score < threshold:
            return label
    return SEVERITY_LABELS[-1]


def calculate_risk(
    components: RiskComponents,
    weights: tuple[float, float, float, float, float] = DEFAULT_WEIGHTS,
    thresholds: tuple[float, float, float] = DEFAULT_THRESHOLDS,
) -> RiskResult:
    """Calculate weighted risk and map it to a severity band.

    Risk score:
        R(x) = w1*P_A + w2*C_A + w3*E_X + w4*I_P + w5*T_I

    The default weights are initial research parameters, not empirically
    validated weights. All component values must be normalized to [0, 1].
    """

    values = (
        components.attack_probability,
        components.category_criticality,
        components.exploitability,
        components.impact,
        components.threat_intensity,
    )

    if any(
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= 1.0
        for value in values
    ):
        raise ValueError("Every risk component must be finite and between 0 and 1.")

    if not isinstance(weights, (tuple, list)) or len(weights) != 5:
        raise ValueError("Exactly five weights are required.")

    if any(
        isinstance(weight, bool)
        or not isinstance(weight, Real)
        or not math.isfinite(float(weight))
        or weight < 0.0
        for weight in weights
    ):
        raise ValueError("Weights must be finite and non-negative.")

    if not math.isclose(sum(float(weight) for weight in weights), 1.0, abs_tol=1e-9):
        raise ValueError("Risk weights must sum to 1.")

    score = sum(
        float(value) * float(weight)
        for value, weight in zip(values, weights)
    )
    score = min(1.0, max(0.0, score))

    severity = severity_band(score, thresholds)

    return RiskResult(
        score=score,
        severity=severity,
        components=components,
        weights=weights,
    )
