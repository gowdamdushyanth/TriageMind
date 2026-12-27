"""Descriptive details of the category lists of scripts/category_sets_v1.py on the official test file (26 Dec 2026).

Nothing is chosen here: the limits are the saved ones. It adds the length of the list for each true category, and how often the
list holds the right category by its length, so a reader can see what a short list is worth.
Output: results/category_sets_v1/details.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import category_sets_v1 as sets  # noqa: E402

model = joblib.load(sets.MODEL / "classifier.joblib")
classes, study = list(model.classes_), json.loads((sets.OUT / "summary.json").read_text(encoding="utf-8"))
test = pd.read_csv(sets.v3.TEST, low_memory=False)
truth = test["attack_cat"].astype(str).str.strip().map({c: i for i, c in enumerate(classes)}).to_numpy()
p = np.asarray(model.predict_proba(test[list(model.feature_names_in_)]))
held = sets.lists(study["chosen"], p, [study["limits"][c] for c in classes])
right, size, top = held[np.arange(len(truth)), truth], held.sum(axis=1), p.argmax(axis=1)
if abs(right.mean() - study["official_test"]["lists"]["holds_right"]) > 1e-12:
    raise SystemExit("The lists differ from the saved study.")
flagged = top != classes.index("Normal")
out = {"plan": __doc__, "length_by_true_category": {c: float(size[truth == i].mean()) for i, c in enumerate(classes)},
       "alerts": "flows the classifier calls an attack",
       "alerts_by_length": {int(n): {"flows": int(m.sum()), "list_right": float(right[m].mean()), "single_answer_right": float((top == truth)[m].mean())}
                            for n in range(1, size.max() + 1) for m in [flagged & (size == n)] if m.any()},
       "macro_average": {"list": float(np.mean([right[truth == i].mean() for i in range(len(classes))])),
                         "single_answer": float(np.mean([(top == truth)[truth == i].mean() for i in range(len(classes))]))}}
(sets.OUT / "details.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "plan"}, indent=0))
