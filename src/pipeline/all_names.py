"""Every attack name that fits a flow, instead of one forced name (pipeline v11, 27 Dec 2026; guide's point 31).

UNSW-NB15 lists many connections under several attack names, among them about 90% of the Backdoor and the Analysis records. A model with one output per
name learned which names go together (scripts/all_names_v1.py). It was chosen and adopted on the training file only. In the one report on the official test
file, the mean F1 of the nine attack names is 0.77; with the earlier short list it is 0.66 and with one name 0.51. For the five rare names: 0.77, 0.69 and
0.44. Shellcode and Worms are the exception there: one name scores a little higher for them.

The names are shown to the analyst. They change neither the category nor the severity nor the decision. If the classifier says Normal, no attack name is
given. The model file is optional: without it the app shows the earlier short list (src/pipeline/category_list.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

FILE = "all_names.joblib"


class AllNames:
    def __init__(self, bundle: Mapping[str, Any]):
        if bundle["kind"] != "boosted" or not bundle["add_own"]:
            raise ValueError("The app was tested with the boosted model plus the classifier's own name.")
        self.classes, self.limits = [str(c) for c in bundle["classes"]], np.asarray(bundle["limits"], float)
        self.features, self.model = bundle["features"], bundle["models"]["boosted"]
        self.model.set_params(n_jobs=1)  # one flow at a time

    @classmethod
    def load(cls, folder: Path) -> "AllNames | None":
        """The recorded model, or None if it is not on this computer. A changed file is refused."""
        from src.model_file import load_beside

        path = Path(folder) / FILE
        return cls(load_beside(path)) if path.is_file() else None

    def table(self, frame: pd.DataFrame, own: list[str]) -> list[list[str]]:
        """For each flow the classifier's own name first, then the other names that reach their limit, most likely first."""
        scores = np.asarray(self.model.predict_proba(self.features.transform(frame)), float)
        found = []
        for row, name in zip(scores, own):
            others = [] if name == "Normal" else [self.classes[j] for j in np.argsort(-row, kind="stable") if row[j] >= self.limits[j] and self.classes[j] not in ("Normal", name)]
            found.append([name, *others])
        return found

    def names(self, frame: pd.DataFrame, own: str) -> list[str]:
        return self.table(frame, [own])[0]
