"""Does a flow look like the data the classifier learned from? (27 Dec 2026)

On another network the classifier can be worse than guessing (results/cross_dataset_adaptation_v1), and its probability does not
show it. This check compares six fields that every flow tool records (protocol, duration, packets and bytes in each direction)
with the official training file. It says "unfamiliar"; it does not say that the classifier is wrong, and a familiar flow is no
proof that it is right. It changes no category, severity or decision.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.model_file import load_beside

FIELDS = ("proto", "dur", "spkts", "dpkts", "sbytes", "dbytes")
SHAPE = ("duration", "packets sent", "packets back", "bytes per packet sent", "bytes per packet back")
METHODS = ("range", "isolation", "neighbour")


def shape(frame: pd.DataFrame) -> np.ndarray:
    """Five numbers per flow, on a log scale: duration (ms), packets each way, bytes per packet each way."""
    n = {c: pd.to_numeric(frame[c]).to_numpy(float) for c in FIELDS[1:]}
    return np.log1p(np.column_stack([n["dur"] * 1000, n["spkts"], n["dpkts"], n["sbytes"] / np.maximum(n["spkts"], 1),
                                     n["dbytes"] / np.maximum(n["dpkts"], 1)]))


def protocols(frame: pd.DataFrame) -> np.ndarray:
    return frame["proto"].astype(str).str.strip().str.lower().to_numpy()


class NetworkCheck:
    """Scores flows (higher = less familiar). A protocol that the training file does not hold is always unfamiliar."""

    def __init__(self, method: str, neighbours: int = 5, seed: int = 20261227):
        if method not in METHODS:
            raise ValueError(f"Unknown method {method!r}")
        self.method, self.neighbours, self.seed = method, neighbours, seed
        self.cutoff: float | None = None

    def fit(self, reference: pd.DataFrame) -> "NetworkCheck":
        x, proto = shape(reference), protocols(reference)
        self.known = frozenset(proto)
        self.mean, self.scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1e-9)
        z = (x - self.mean) / self.scale
        if self.method == "isolation":
            from sklearn.ensemble import IsolationForest

            self.model = IsolationForest(n_estimators=200, random_state=self.seed, n_jobs=1).fit(np.column_stack([z, self._kind(proto)]))
        else:
            from scipy.spatial import cKDTree

            self.model = {p: (np.sort(z[proto == p], axis=0) if self.method == "range" else cKDTree(z[proto == p])) for p in self.known}
        return self

    @staticmethod
    def _kind(proto: np.ndarray) -> np.ndarray:
        return np.column_stack([proto == "tcp", proto == "udp"]).astype(float)

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        proto, z = protocols(frame), (shape(frame) - self.mean) / self.scale
        result = np.full(len(frame), np.inf)
        known = np.isin(proto, list(self.known))
        if self.method == "isolation":
            if known.any():
                result[known] = -self.model.score_samples(np.column_stack([z, self._kind(proto)])[known])
            return result
        for p in np.unique(proto[known]):
            rows, model = proto == p, self.model[p]
            if self.method == "neighbour":
                k = min(self.neighbours, model.n)
                result[rows] = model.query(z[rows], k=[k])[0][:, 0]
            else:  # how far out the most unusual of the five numbers is: 0.5 = middle, 1 = outside everything seen
                part = z[rows]
                low = np.column_stack([np.searchsorted(model[:, j], part[:, j], side="right") for j in range(part.shape[1])]) / len(model)
                high = np.column_stack([np.searchsorted(model[:, j], part[:, j], side="left") for j in range(part.shape[1])]) / len(model)
                result[rows] = np.maximum(1 - low, high).max(axis=1)
        return result

    def unfamiliar(self, frame: pd.DataFrame) -> np.ndarray:
        if self.cutoff is None:
            raise ValueError("The cut-off is not set")
        return self.score(frame) > self.cutoff


def file_warning(unfamiliar: np.ndarray, share: float, at_least: int) -> bool:
    """Warn about a whole file: enough of its flows are unfamiliar."""
    count = int(np.sum(unfamiliar))
    return count >= at_least and count / max(len(unfamiliar), 1) >= share


def load(settings: Mapping[str, Any], root: Path) -> NetworkCheck | None:
    """The check for the app, or None if its file is not on this computer. A changed file is refused with an error."""
    path = root / settings["model"]
    return load_beside(path) if path.is_file() else None
