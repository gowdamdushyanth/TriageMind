"""Would the training file ALONE have chosen the app's classifier? (plan of 27 Dec 2026, written before the first run)

Why        The official test file was looked at three times while the classifier was built (select_unsw_classifier_v3.py,
           set_normal_share_v1.py, balance_categories_v1.py). That was a mistake: a test file should be scored once. It cannot be undone.
           What can be checked is whether the test file changed the choice. Here everything is chosen again without it.
           THE TEST FILE IS NOT OPENED IN THIS SCRIPT.

Part A, UNSW-NB15 training file only
  Candidates six steps, in the order in which the project took them:
               1 balanced     forest with class weights (the kind of model the app had first)
               2 unweighted   forest without class weights
               3 xgboost      gradient boosted trees
               4 average      the three together, with one calibration power
               5 share        4, with the expected share of normal traffic: the largest share (steps of 1%) with which the average still finds
                              at least as many attacks as candidate 1 on the same held-out flows
               6 factors      5, with one factor per attack category (fit_factors of balance_categories_v1.py). THE APP USES THIS ONE.
  Rule       the candidate with the highest (macro-F1 + accuracy) / 2 on held-out flows, mean of the folds, as in the first selection
  Nested     five outer folds. For each, the whole selection (power, share, factors, best candidate) is repeated on the other four with
             models that never saw the outer fold; then the chosen candidate is scored on it once. This score is free of selection.
             Flows with the same 42 values always stay in one fold.
  Choice     the same selection on all five folds gives the classifier that the training file alone would choose
  Reading    "same choice" if the rule picks candidate 6 with a share of normal traffic from 0.33 to 0.43 (the app: 0.38).
             Otherwise the difference is reported.
  Not solved the IDEAS of steps 5 and 6 came after the first look at the test file. Part B asks if they also help on data that had no
             part in them.

Part B, two other networks (their own labels, their own fields, their own folds; nothing from UNSW-NB15)
  Data       ToN-IoT (10 types) and GeNIS (9 types; its three kinds of normal traffic count as one), 60,000 flows each,
             drawn at random with seed 42
  Question   the same six steps, power, share and factors fitted on four folds and scored on the fifth. Is step 4 better than step 1, and is
             step 6 better than step 4? Paired difference of the choice score over the five folds with a 95% t interval.

Usage: python scripts/clean_choice_v1.py    -> results/clean_choice_v1/summary.json    (about 20 minutes)
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import t as student
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import select_unsw_classifier_v3 as v3  # noqa: E402
from balance_categories_v1 import apply, fit_factors  # noqa: E402
from src.triage.flow_classifier import FlowFeatures, share_factors, sharpen  # noqa: E402

OUT = ROOT / "results/clean_choice_v1"
STEPS = ("balanced", "unweighted", "xgboost", "average", "share", "factors")
SHARES = np.round(np.arange(0.20, 0.91, 0.01), 2)
OTHER_SIZE, THREADS = 60_000, 13
TON, GENIS = ROOT / "data/datasets/ton_iot/train_test_network.csv", ROOT / "data/derived/genis_60s_v1.parquet"
TON_LEFT_OUT = ["src_ip", "dst_ip", "src_port", "dst_port", "label", "type", "dns_query", "ssl_subject", "ssl_issuer", "http_uri",
                "http_user_agent", "weird_addl"]  # addresses, ports and free text would only name the machines of the testbed
GENIS_LEFT_OUT = ["start", "label", "kind", "stcpb", "dtcpb"]


class Table:
    """Text fields as one-hot columns, numbers as they are."""

    def fit(self, frame: pd.DataFrame) -> "Table":
        self.text = [c for c in frame.columns if not pd.api.types.is_numeric_dtype(frame[c])]
        self.numbers = [c for c in frame.columns if c not in self.text]
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32, min_frequency=20).fit(frame[self.text].astype(str))
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        return np.hstack([self.encoder.transform(frame[self.text].astype(str)), frame[self.numbers].fillna(0).to_numpy(np.float32)])


def value(y: np.ndarray, p: np.ndarray) -> dict:
    said = p.argmax(axis=1)
    f1, accuracy = v3.macro_f1_fast(y, said, p.shape[1]), float((said == y).mean())
    return {"macro_f1": float(f1), "accuracy": accuracy, "choice_score": float((f1 + accuracy) / 2)}


def fit_steps(p: dict, y: np.ndarray, normal: int) -> dict:
    """Power, share and factors from held-out probabilities of the three members."""
    k = p["balanced"].shape[1]
    found = lambda q: float((q.argmax(axis=1)[y != normal] != normal).mean())  # noqa: E731
    blend = np.mean([p[n] for n in STEPS[:3]], axis=0)
    power = float(minimize_scalar(lambda a: log_loss(y, sharpen(blend, a), labels=range(k)), bounds=(0.3, 4.0), method="bounded").x)
    average, trained, target = sharpen(blend, power), np.bincount(y, minlength=k) / len(y), found(p["balanced"])
    good = [s for s in SHARES if found(apply(average, share_factors(trained, normal, s))) >= target]
    share = float(max(good)) if good else float(trained[normal])
    shared = apply(average, share_factors(trained, normal, share))
    return {"power": power, "trained": trained, "share": share, "factors": fit_factors(shared, y, normal)}


def use_steps(p: dict, s: dict, normal: int) -> dict:
    average = sharpen(np.mean([p[n] for n in STEPS[:3]], axis=0), s["power"])
    shared = apply(average, share_factors(s["trained"], normal, s["share"]))
    return {**{n: p[n] for n in STEPS[:3]}, "average": average, "share": shared, "factors": apply(shared, s["factors"])}


def ladder(parts: dict[int, dict], y: dict[int, np.ndarray], normal: int) -> dict:
    """Mean score of the six candidates; the steps are fitted on all folds but one and scored on that one."""
    rows = {n: [] for n in STEPS}
    for f in parts:
        rest = [g for g in parts if g != f]
        steps = fit_steps({n: np.vstack([parts[g][n] for g in rest]) for n in STEPS[:3]}, np.concatenate([y[g] for g in rest]), normal)
        for n, q in use_steps(parts[f], steps, normal).items():
            rows[n].append(value(y[f], q))
    return {n: {**{m: float(np.mean([r[m] for r in v])) for m in v[0]}, "by_fold": [r["choice_score"] for r in v]} for n, v in rows.items()}


def best(scores: dict) -> str:
    return max(STEPS, key=lambda n: scores[n]["choice_score"])


def members_on(features, X: pd.DataFrame, y: np.ndarray, fit: np.ndarray, parts: list[np.ndarray]) -> list[dict]:
    features = features.fit(X.iloc[fit])
    a, b = features.transform(X.iloc[fit]), [features.transform(X.iloc[r]) for r in parts]
    out = [{} for _ in parts]
    for name, model in v3.members().items():
        model.set_params(n_jobs=THREADS).fit(a, y[fit])
        for i, matrix in enumerate(b):
            out[i][name] = np.asarray(model.predict_proba(matrix), float)
    return out


def folds_of(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> list[np.ndarray]:
    return [rest for _, rest in StratifiedGroupKFold(v3.FOLDS, shuffle=True, random_state=v3.SEED).split(X, y, groups=groups)]


def part_a() -> dict:
    started = time.perf_counter()
    train = pd.read_csv(v3.TRAIN, low_memory=False)
    X, labels = train[[c for c in train.columns if c not in v3.NON_FEATURE_COLUMNS]], train["attack_cat"].astype(str).str.strip()
    classes = sorted(labels.unique())
    normal, y = classes.index("Normal"), labels.map({c: i for i, c in enumerate(classes)}).to_numpy()
    folds = folds_of(X, y, v3.make_exact_groups(X)[0])
    truth, everything = {f: y[r] for f, r in enumerate(folds)}, np.arange(len(y))
    outer = {}
    for f, rest in enumerate(folds):
        outer[f] = members_on(FlowFeatures(), X, y, np.setdiff1d(everything, rest), [rest])[0]
    print(f"five outer models after {time.perf_counter() - started:.0f} s", flush=True)
    inner = {f: {} for f in range(v3.FOLDS)}  # inner[f][g]: fold g predicted without folds f and g
    for f, g in itertools.combinations(range(v3.FOLDS), 2):
        inner[g][f], inner[f][g] = members_on(FlowFeatures(), X, y, np.setdiff1d(everything, np.r_[folds[f], folds[g]]), [folds[f], folds[g]])
        print(f"without folds {f} and {g}: {time.perf_counter() - started:.0f} s", flush=True)

    rounds, answers = [], np.zeros((len(y), len(classes)))
    for f, rest in enumerate(folds):
        scores = ladder(inner[f], truth, normal)
        others = [g for g in range(v3.FOLDS) if g != f]
        steps = fit_steps({n: np.vstack([inner[f][g][n] for g in others]) for n in STEPS[:3]}, np.concatenate([truth[g] for g in others]), normal)
        chosen = best(scores)
        answers[rest] = use_steps(outer[f], steps, normal)[chosen]
        rounds.append({"chosen": chosen, "share": steps["share"], "power": steps["power"], "best_score_inside": scores[chosen]["choice_score"],
                       "score_on_the_outer_fold": value(y[rest], answers[rest])})
        print(f, json.dumps(rounds[-1]), flush=True)
    scores = ladder(outer, truth, normal)
    steps = fit_steps({n: np.vstack([outer[f][n] for f in outer]) for n in STEPS[:3]}, np.concatenate([truth[f] for f in outer]), normal)
    app = json.loads((ROOT / "models/unsw_nb15_blend_v3/metadata.json").read_text(encoding="utf-8"))["category_factors"]
    final = {"chosen": best(scores), "share": steps["share"], "power": steps["power"], "factors": dict(zip(classes, steps["factors"].tolist()))}
    free = {m: float(np.mean([r["score_on_the_outer_fold"][m] for r in rounds])) for m in ("macro_f1", "accuracy", "choice_score")}
    return {"flows": len(y), "candidates": scores, "nested_rounds": rounds, "selection_free_score": free, "measures_of_the_nested_answers": v3.measures(y, answers, normal),
            "score_of_the_winner_with_selection": scores[final["chosen"]]["choice_score"], "optimism": scores[final["chosen"]]["choice_score"] - free["choice_score"],
            "training_file_alone_chooses": final, "app": {"chosen": "factors", "share": 0.38, "factors": app},
            "same_choice": bool(final["chosen"] == "factors" and 0.33 <= final["share"] <= 0.43)}


def part_b() -> dict:
    ton, genis = pd.read_csv(TON, low_memory=False), pd.read_parquet(GENIS)
    sets = {"ToN-IoT": (ton.drop(columns=TON_LEFT_OUT), ton["type"], ("normal",)),
            "GeNIS": (genis.drop(columns=GENIS_LEFT_OUT), genis["kind"], ("benign-user", "benign-background", "benign-admin"))}
    out = {}
    for name, (X, labels, normal_names) in sets.items():
        labels = labels.astype(str).where(~labels.isin(normal_names), "normal")
        rows = X.sample(OTHER_SIZE, random_state=v3.SEED).index
        X, labels = X.loc[rows].reset_index(drop=True), labels.loc[rows].reset_index(drop=True)
        classes = sorted(labels.unique())
        normal, y = classes.index("normal"), labels.map({c: i for i, c in enumerate(classes)}).to_numpy()
        groups = pd.factorize(pd.util.hash_pandas_object(X.astype(str), index=False))[0]
        folds = folds_of(X, y, groups)
        parts = {f: members_on(Table(), X, y, np.setdiff1d(np.arange(len(y)), r), [r])[0] for f, r in enumerate(folds)}
        scores = ladder(parts, {f: y[r] for f, r in enumerate(folds)}, normal)
        gaps = {}
        for new, old in (("average", "balanced"), ("factors", "average"), ("factors", "balanced")):
            d = np.array(scores[new]["by_fold"]) - np.array(scores[old]["by_fold"])
            half = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            gaps[f"{new} minus {old}"] = {"mean": float(d.mean()), "ci95": [float(d.mean() - half), float(d.mean() + half)]}
        out[name] = {"flows": len(y), "types": len(classes), "distinct_flows": int(groups.max() + 1), "fields": X.shape[1], "candidates": scores, "best": best(scores), "differences": gaps}
        print(name, json.dumps({n: round(v["choice_score"], 4) for n, v in scores.items()}), json.dumps(gaps), flush=True)
    return out


def main() -> None:
    if OUT.exists():
        raise SystemExit("Already run.")
    result = {"experiment": "clean_choice_v1", "plan": __doc__, "test_file_opened": False, "other_networks": part_b(), "unsw_training_file": part_a(),
              "created_local": datetime.now().isoformat(timespec="seconds")}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    a = result["unsw_training_file"]
    print(json.dumps({"candidates": {n: round(v["choice_score"], 4) for n, v in a["candidates"].items()}, "selection_free": a["selection_free_score"],
                      "optimism": a["optimism"], "alone": a["training_file_alone_chooses"], "same_choice": a["same_choice"]}, indent=1))


if __name__ == "__main__":
    main()
