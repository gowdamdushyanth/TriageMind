"""Every attack name that fits a flow, instead of one forced name (pipelines v11 and v12, 27 Dec 2026; guide's point 31).

UNSW-NB15 lists many connections under several attack names, among them about 90% of the Backdoor and the Analysis records. A model with one output per
name learned which names go together (scripts/all_names_v1.py). It was chosen and adopted on the training file only. In the one report on the official test
file, the mean F1 of the nine attack names is 0.77; with the earlier short list it is 0.66 and with one name 0.51. Shellcode and Worms did not gain.

The second version (scripts/all_names_v2.py) repairs that. Each name has its own way, chosen on the training file: only the classifier's answer, the
boosted model, or both together. If the destination port of the flow is known, a model that learned with the port is used.

The names are shown to the analyst. They change neither the category nor the severity nor the decision. If the classifier says Normal, no attack name is
given. The model file is optional: without it the app shows the earlier short list (src/pipeline/category_list.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

FILE, OWN, SMALLEST = "all_names.joblib", "own", 1e-6


def matrix_of(features, frame: pd.DataFrame, ports: np.ndarray | None) -> np.ndarray:
    """The inputs of the boosted model, with the destination port as the last column if there is one."""
    matrix = np.asarray(features.transform(frame), float)
    return matrix if ports is None else np.column_stack([matrix, np.asarray(ports, float)])


def chance_of(way: str, score: np.ndarray, p: np.ndarray) -> np.ndarray:
    """What is compared with the limit: the boosted model's score, or the sum of its log-odds and those of the classifier's probability."""
    if way != "both":
        return score
    odds = lambda x: np.log(np.clip(x, SMALLEST, 1 - SMALLEST) / (1 - np.clip(x, SMALLEST, 1 - SMALLEST)))  # noqa: E731
    return odds(np.asarray(score, float)) + odds(np.asarray(p, float))


def say(ways: list[str], limits: np.ndarray, score: np.ndarray, p: np.ndarray, own: np.ndarray, normal: int) -> np.ndarray:
    """Flows x names: which names are given. The classifier's own name always is, and a flow it calls normal gets no attack name."""
    said = np.column_stack([np.zeros(len(score), bool) if way == OWN else chance_of(way, score[:, j], p[:, j]) >= limits[j] for j, way in enumerate(ways)])
    said[:, normal] = False
    said[own == normal] = False
    return said | np.eye(len(ways), dtype=bool)[own]


class AllNames:
    def __init__(self, bundle: Mapping[str, Any], threads: int = 1):
        self.classes, self.features = [str(c) for c in bundle["classes"]], bundle["features"]
        if bundle["kind"] == "per name":
            self.versions = {name: (part["model"], list(part["ways"]), np.asarray(part["limits"], float)) for name, part in bundle["versions"].items()}
        elif bundle["kind"] == "boosted" and bundle["add_own"]:  # v11: one way for all names, no port
            self.versions = {"without port": (bundle["models"]["boosted"], ["boosted"] * len(self.classes), np.asarray(bundle["limits"], float))}
        else:
            raise ValueError("The app was tested with the boosted model plus the classifier's own name.")
        for model, _, _ in self.versions.values():
            model.set_params(n_jobs=threads)  # one flow at a time needs one thread

    @classmethod
    def load(cls, folder: Path) -> "AllNames | None":
        """The recorded model, or None if it is not on this computer. A changed file is refused."""
        from src.model_file import load_beside

        path = Path(folder) / FILE
        return cls(load_beside(path)) if path.is_file() else None

    @property
    def uses_port(self) -> bool:
        return "with port" in self.versions

    def _scores(self, frame: pd.DataFrame, ports: np.ndarray | None) -> tuple[np.ndarray, list[str], np.ndarray]:
        port = ports is not None and self.uses_port
        model, ways, limits = self.versions["with port" if port else "without port"]
        return np.asarray(model.predict_proba(matrix_of(self.features, frame, ports if port else None)), float), ways, limits

    def answers(self, frame: pd.DataFrame, p: np.ndarray, ports: np.ndarray | None = None) -> np.ndarray:
        """Flows x names for many flows; ``p`` holds the classifier's probabilities in the order of ``classes``."""
        score, ways, limits = self._scores(frame, ports)
        return say(ways, limits, score, np.asarray(p, float), np.asarray(p).argmax(axis=1), self.classes.index("Normal"))

    def table(self, frame: pd.DataFrame, own: list[str], p: np.ndarray | None = None, ports: np.ndarray | None = None) -> list[list[str]]:
        """For each flow the classifier's own name first, then the other names that reach their limit, most likely first."""
        score, ways, limits = self._scores(frame, ports)
        if p is None and "both" in ways:
            raise ValueError("This model also needs the classifier's probabilities.")
        said = say(ways, limits, score, np.asarray(p if p is not None else score, float), np.array([self.classes.index(name) for name in own]), self.classes.index("Normal"))
        return [[name, *(self.classes[j] for j in np.argsort(-row, kind="stable") if given[j] and self.classes[j] != name)] for row, given, name in zip(score, said, own)]

    def names(self, frame: pd.DataFrame, own: str, probabilities: Mapping[str, float] | None = None, port: int | None = None) -> list[str]:
        p = None if probabilities is None else np.array([[float(probabilities[c]) for c in self.classes]])
        return self.table(frame, [own], p, None if port is None else np.array([port]))[0]
