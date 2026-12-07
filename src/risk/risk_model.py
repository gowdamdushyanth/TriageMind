"""Mathematical operational risk model for TriageMind."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class RiskComponents:
    """Normalized risk components, each in the range [0, 1]."""

    attack_probability: float
    consequence: float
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


def calculate_risk(
    components: RiskComponents,
    weights: tuple[float, float, float, float, float] = DEFAULT_WEIGHTS,
) -> RiskResult:
    """Calculate weighted risk and map it to a severity band.

    Risk score:
        R(x) = w1*P_A + w2*C_A + w3*E_X + w4*I_P + w5*T_I

    The default weights are initial research parameters, not empirically
    validated weights. All component values must be normalized to [0, 1].
    """

    values = (
        components.attack_probability,
        components.consequence,
        components.exploitability,
        components.impact,
        components.threat_intensity,
    )

    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0
           for value in values):
        raise ValueError("Every risk component must be finite and between 0 and 1.")

    if len(weights) != 5:
        raise ValueError("Exactly five weights are required.")

    if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
        raise ValueError("Weights must be finite and non-negative.")

    if not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
        raise ValueError("Risk weights must sum to 1.")

    score = sum(value * weight for value, weight in zip(values, weights))
    score = min(1.0, max(0.0, score))

    if score < 0.25:
        severity = "Low"
    elif score < 0.50:
        severity = "Medium"
    elif score < 0.75:
        severity = "High"
    else:
        severity = "Critical"

    return RiskResult(
        score=score,
        severity=severity,
        components=components,
        weights=weights,
    )
