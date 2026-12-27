"""A short list of possible attack categories next to the classifier's single answer (pipeline v7, 26 Dec 2026).

Several UNSW-NB15 categories overlap, so one forced name is often wrong. A category is listed when its probability reaches its
own limit; the limits were set on held-out training flows so that 90% of the flows of each category keep it
(scripts/category_sets_v1.py). On the official test file the list holds the right category for 87% of the attack flows, the
single answer for 77%. The list never changes the category, the severity or the decision.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Mapping


def load_limits(path: Path, classes: list[str]) -> dict[str, float]:
    limits = {str(c): float(v) for c, v in json.loads(Path(path).read_text(encoding="utf-8"))["limits"].items()}
    if set(limits) != set(classes) or not all(math.isfinite(v) and 0 <= v <= 1 for v in limits.values()):
        raise ValueError("The category limits do not match the classifier's categories.")
    return limits


def possible_categories(probabilities: Mapping[str, float], limits: Mapping[str, float]) -> list[str]:
    """Categories that reach their own limit, most likely first; the classifier's own answer is always the first."""
    ranked = sorted(probabilities, key=lambda c: -probabilities[c])
    return [c for i, c in enumerate(ranked) if i == 0 or probabilities[c] >= limits[c]]
