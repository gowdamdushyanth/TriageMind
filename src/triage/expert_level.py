"""How serious experts call events like a typed incident (pipeline v12, 27 Dec 2026; guide's points 26, 27).

Until now a typed incident got its level from a few keywords. Here a model learned from the detection rules of the Sigma project: each rule is written and
rated by security experts who have nothing to do with this project, with five levels from informational to critical (scripts/incident_level_v1.py). The
model reads the title and the log lines. Its level is a hint: experts rate the kind of event, not what happened in this company.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

LEVELS = ("Informational", "Low", "Medium", "High", "Critical")
FILE = "expert_level.joblib"
TECHNIQUE = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")


def form(title: str, logs: str) -> str:
    """Title and log lines as in the rules the model learned from."""
    return f"{TECHNIQUE.sub(' ', title).strip()}\n{TECHNIQUE.sub(' ', logs).strip()}"


class ExpertLevel:
    def __init__(self, bundle: Mapping[str, Any], encoder):
        self.kind, self.words, self.model, self.rounded, self.encoder = bundle["kind"], bundle["words"], bundle["model"], bundle["rounded"], encoder

    @classmethod
    def load(cls, folder: Path, encoder) -> "ExpertLevel | None":
        """The recorded model, or None if it is not on this computer. A changed file is refused."""
        from src.model_file import load_beside

        path = Path(folder) / FILE
        return cls(load_beside(path), encoder) if path.is_file() else None

    def assess(self, title: str, logs: str) -> dict:
        text = form(title, logs)
        vector = self.encoder.encode([text], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        p = self.model.predict_proba(inputs(self.kind, self.words, [text], vector))[0]
        chances = np.zeros(len(LEVELS))
        chances[np.asarray(self.model.classes_, int)] = p
        return {"level": LEVELS[int(level_of(chances[None], self.rounded)[0])], "chances": {name: float(c) for name, c in zip(LEVELS, chances)}}


def inputs(kind: str, words, texts: list[str], vectors: np.ndarray):
    """What the model reads: the words (TF-IDF), the meaning (sentence vectors), or both side by side."""
    from scipy.sparse import csr_matrix, hstack

    if kind == "meaning":
        return vectors
    table = words.transform(texts)
    return table if kind == "words" else hstack([table, csr_matrix(vectors)], format="csr")


def level_of(chances: np.ndarray, rounded: bool) -> np.ndarray:
    """The most likely level, or the average level, rounded."""
    return np.rint(chances @ np.arange(chances.shape[1])).astype(int) if rounded else chances.argmax(axis=1)
