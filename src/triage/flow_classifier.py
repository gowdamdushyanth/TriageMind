"""Attack-category classifier since pipeline v4: the average of a class-weighted forest, an unweighted forest and XGBoost.

Built and tested by scripts/select_unsw_classifier_v3.py and scripts/set_normal_share_v1.py. Pipeline v5 also multiplies one
factor per attack category into the probabilities (scripts/balance_categories_v1.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

CATEGORICAL = ("proto", "service", "state")
LEFT_OUT = ("stcpb", "dtcpb")  # TCP start numbers are random, so they can only mislead


def add_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """Five derived fields, the same as in scripts/select_unsw_classifier_v2.py."""
    out = frame.copy()
    out["sbytes_per_pkt"] = out["sbytes"] / out["spkts"].clip(lower=1)
    out["dbytes_per_pkt"] = out["dbytes"] / out["dpkts"].clip(lower=1)
    out["src_byte_share"] = out["sbytes"] / (out["sbytes"] + out["dbytes"] + 1)
    out["src_pkt_share"] = out["spkts"] / (out["spkts"] + out["dpkts"] + 1)
    out["ttl_gap"] = out["sttl"] - out["dttl"]
    return out


class FlowFeatures:
    """Turns flow records into numbers. Learns only which protocol, service and state values exist."""

    def fit(self, frame: pd.DataFrame) -> "FlowFeatures":
        self.columns = [str(c) for c in frame.columns]
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32, min_frequency=20)
        self.encoder.fit(frame[list(CATEGORICAL)].astype(str))
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        rows = add_ratios(frame[self.columns])
        numeric = [c for c in rows.columns if c not in CATEGORICAL and c not in LEFT_OUT]
        return np.hstack([self.encoder.transform(frame[list(CATEGORICAL)].astype(str)), rows[numeric].to_numpy(np.float32)])


def sharpen(probabilities: np.ndarray, power: float) -> np.ndarray:
    """Calibration with one number. It never changes which category is the most likely."""
    raised = np.clip(probabilities, 1e-9, 1.0) ** power
    return raised / raised.sum(axis=1, keepdims=True)


def share_factors(trained: np.ndarray, normal: int, share: float) -> np.ndarray:
    """What each category's probability is multiplied by when ``share`` of the traffic is expected to be normal.

    The mix among the attack categories stays as it was in training.
    """
    factors = np.full(len(trained), (1 - share) / (1 - trained[normal]))
    factors[normal] = share / trained[normal]
    return factors


class BlendedFlowClassifier:
    """Average of the members' probabilities, one calibration power, and the expected share of normal traffic."""

    def __init__(self, features: FlowFeatures, members: dict, classes: list[str], power: float = 1.0, factors: np.ndarray | None = None):
        self.features, self.members, self.power, self.factors = features, members, float(power), factors
        self.classes_ = np.asarray(classes)
        self.feature_names_in_ = np.asarray(features.columns)

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = self.features.transform(frame)
        result = sharpen(np.mean([np.asarray(m.predict_proba(matrix), float) for m in self.members.values()], axis=0), self.power)
        if getattr(self, "factors", None) is None:
            return result
        result = result * self.factors
        return result / result.sum(axis=1, keepdims=True)

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.classes_[self.predict_proba(frame).argmax(axis=1)]

    def set_threads(self, threads: int) -> int:
        """Speed only: the answers stay the same."""
        for member in self.members.values():
            member.set_params(n_jobs=threads)
        return len(self.members)
