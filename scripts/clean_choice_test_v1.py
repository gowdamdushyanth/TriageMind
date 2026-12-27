"""One score for the classifier that the training file alone chooses (plan of 27 Dec 2026, written before the score).

Why        results/clean_choice_v1 repeated the whole choice without the test file. It chose the same three models with one factor per category, like the
           app, but not the app's larger share of normal traffic (0.38): the training file alone keeps the share it has (0.32). That
           setting of the app therefore owes something to the first look at the test file.
Here       the classifier with the training file's own choice is scored on the official test file. Its members are those of the app (trained on
           the whole training file), its power, share and factors come from results/clean_choice_v1. NOTHING IS DECIDED FROM THIS SCORE:
           the app keeps its classifier, whichever is better, because every later study was made with it. The report gives both scores.
Reading    the difference between the two is what the reuse of the test file may have added to the project's main numbers
Interval   2,000 paired bootstrap draws of flows (compare() of select_unsw_classifier_v3.py)

Usage: python scripts/clean_choice_test_v1.py    -> results/clean_choice_v1/test_score.json (one time)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402
from src.model_file import load_beside  # noqa: E402
from src.triage.flow_classifier import share_factors  # noqa: E402

CHOICE, OUT, APP = ROOT / "results/clean_choice_v1/summary.json", ROOT / "results/clean_choice_v1/test_score.json", ROOT / "models/unsw_nb15_blend_v3/classifier.joblib"


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already scored.")
    chosen = json.loads(CHOICE.read_text(encoding="utf-8"))["unsw_training_file"]["training_file_alone_chooses"]
    if chosen["chosen"] != "factors":
        raise SystemExit("This script is for the average with factors.")
    app = load_beside(APP)
    app.set_threads(8)
    classes, fields = list(app.classes_), list(app.feature_names_in_)
    normal, number = classes.index("Normal"), {c: i for i, c in enumerate(classes)}
    train, test = (pd.read_csv(p, low_memory=False) for p in (v3.TRAIN, v3.TEST))
    trained = train["attack_cat"].astype(str).str.strip().map(number).value_counts(normalize=True).sort_index().to_numpy()
    truth = test["attack_cat"].astype(str).str.strip().map(number).to_numpy()
    of_app = np.asarray(app.predict_proba(test[fields]))
    app.power, app.factors = chosen["power"], share_factors(trained, normal, chosen["share"]) * np.array([chosen["factors"][c] for c in classes])
    clean = np.asarray(app.predict_proba(test[fields]))
    scores = {"training file alone": v3.measures(truth, clean, normal), "app": v3.measures(truth, of_app, normal)}
    gap = v3.compare(truth, of_app.argmax(axis=1), clean.argmax(axis=1), len(classes))
    OUT.write_text(json.dumps({"experiment": "clean_choice_test_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "test_flows": len(truth), "classifier": chosen,
                               "scores": scores, "app_minus_training_file_alone": gap, "same_answer": float((clean.argmax(axis=1) == of_app.argmax(axis=1)).mean())}, indent=2), encoding="utf-8")
    shown = ("macro_f1", "accuracy", "balanced_accuracy", "attacks_found", "normal_kept")
    print(json.dumps({n: {m: round(s[m], 4) for m in shown} for n, s in scores.items()}), json.dumps(gap))


if __name__ == "__main__":
    main()
