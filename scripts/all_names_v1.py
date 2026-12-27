"""Give every attack name that fits a connection, instead of one forced name (plan of 27 Dec 2026, written before any score).

Why        The guide asked for better results on the rare attack types (point 31). results/recording_truth_v1 showed the main cause: UNSW-NB15
           lists one and the same connection under several attack names, 90% of the Backdoor flows and 91% of the Analysis flows among them.
           A classifier that must give ONE name can then only guess. The usual answer to such data is multi-label learning: the truth is
           the set of all names of the connection, and the model may give several (Xie et al., arXiv 2310.10660, describe the same overlap).
Known before this plan   the overlap counts above, and that a training connection has either one name or, mostly, five to seven. No score.

Truth      Training flows: all names under which records OF THE TRAINING FILE list the flow's connection. Names that appear only in the test file
           are not used. A connection = same two addresses, two ports, protocol, first and last second, duration, bytes both ways.
           A flow that matches several connections takes the one with the fewest names (as in recording_truth_v1).
Folds      five; flows that share their values or their connection, directly or through others, stay together
System     The app's classifier decides first, as today. If it says Normal, nothing changes. If it says attack, the names are those
           whose score reaches a limit; if none does, the classifier's own name is given.
Candidates table    a fixed list per answer of the classifier: the share of each name among the flows with this answer (no new model)
           boosted  XGBoost with one output per name
           forest   Random Forest with one output per name
           both     the average of the two
           Each with and without always adding the classifier's own name. One limit per name, set for the highest F1 of that name on four folds
           and used on the fifth.
Compared with   "one name" (the classifier's answer) and "short list" (possible types, app since pipeline v7)
Measure    F1 of each of the nine attack names against the full truth; their mean is the main measure. Also the mean of the five rare
           names (Analysis, Backdoor, DoS, Shellcode, Worms), exact sets, overlap (Jaccard), length of the list.
Choice     on the training folds only: of the candidates within 0.005 of the best mean F1, the simplest (table, boosted, forest, both; without
           the own name first)
Adoption   on the training folds only: mean F1 higher than the better of "one name" and "short list" with a 95% interval above 0 (1,000
           bootstrap samples of whole groups), and no rare name with a lower F1 than there
Test file  opened once afterwards, only to report. Nothing is chosen, tuned or adopted from it. Truth there: all names in the whole
           recording. Also reported for flows whose values and connection do not occur in the training file.
What stays The usual score with one name per flow (accuracy 0.763, macro-F1 0.542) stays in the report as it is. This is a second question
           with a second truth, and the two must not be mixed.

Usage: python scripts/all_names_v1.py choose   -> results/all_names_v1/choice.json, models/unsw_nb15_all_names_v1/ if adopted
       python scripts/all_names_v1.py report   -> results/all_names_v1/test_report.json (one time)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_recording_truth_v1 import HELD_OUT, MODEL, OFFICIAL, PREPARED, connections  # noqa: E402
from prepare_unsw_full_v1 import TEXT, fields, vector_hash  # noqa: E402
from src.triage.flow_classifier import FlowFeatures  # noqa: E402

OUT, NEW = ROOT / "results/all_names_v1", ROOT / "models/unsw_nb15_all_names_v1"
RARE = ("Analysis", "Backdoor", "DoS", "Shellcode", "Worms")
KINDS, SEED, FOLDS, DRAWS, THREADS, CLOSE = ("table", "boosted", "forest", "both"), 42, 5, 1000, 12, 0.005
SHARED = [c for c in fields() if c != "rate"]


def official(name: str) -> pd.DataFrame:
    frame = pd.read_csv(OFFICIAL[name], low_memory=False)
    frame["attack_cat"] = frame["attack_cat"].astype(str).str.strip()
    for c in TEXT:
        frame[c] = frame[c].astype(str).str.strip()
    return frame


def attack_records() -> pd.DataFrame:
    records = connections()
    prepared = pd.read_parquet(PREPARED, columns=["vector_hash", "attack_cat"])
    if len(records) != len(prepared) or not (records["cat"].to_numpy() == prepared["attack_cat"].to_numpy()).all():
        raise SystemExit("The full records and the prepared file are not in the same order.")
    records["vector"] = prepared["vector_hash"].to_numpy()
    return records[records["cat"] != "Normal"]


def all_names(flows: pd.DataFrame, records: pd.DataFrame, classes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Truth (flows x names), the values' hash and the connection of each flow (0 = normal traffic)."""
    names = records.groupby("connection")["cat"].agg(frozenset)
    best = (records.assign(size=records["connection"].map(names.map(len))).sort_values("size", kind="stable")
            .drop_duplicates(["vector", "cat"]).set_index(["vector", "cat"])["connection"])
    vector, truth, own = vector_hash(flows, SHARED).to_numpy(), np.zeros((len(flows), len(classes)), bool), np.zeros(len(flows), np.uint64)
    for i, (v, c) in enumerate(zip(vector, flows["attack_cat"])):
        if c == "Normal":
            truth[i, classes.index(c)] = True
            continue
        own[i] = best[(v, c)]
        truth[i, [classes.index(n) for n in names[own[i]]]] = True
    return truth, vector, own


def grouped(vector: np.ndarray, records: pd.DataFrame) -> np.ndarray:
    """One number for all flows that share values or a connection, directly or through others."""
    _, v = np.unique(np.r_[records["vector"].to_numpy(), vector], return_inverse=True)
    _, c = np.unique(records["connection"].to_numpy(), return_inverse=True)
    n = v.max() + 1
    size = n + c.max() + 1
    links = coo_matrix((np.ones(len(records)), (v[:len(records)], n + c)), shape=(size, size))
    return connected_components(links, directed=False)[1][v[len(records):]]


def models() -> dict:
    return {"boosted": XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=8, min_child_weight=3, subsample=0.8, colsample_bytree=0.6, reg_lambda=2,
                                     tree_method="hist", objective="binary:logistic", random_state=SEED, n_jobs=THREADS),
            "forest": RandomForestClassifier(150, min_samples_leaf=3, max_features=0.3, random_state=SEED, n_jobs=THREADS)}


def scores_of(name: str, model, matrix: np.ndarray) -> np.ndarray:
    p = model.predict_proba(matrix)
    return np.column_stack([q[:, 1] for q in p]) if name == "forest" else np.asarray(p, float)


def table_of(own: np.ndarray, truth: np.ndarray) -> np.ndarray:
    k = truth.shape[1]
    return np.array([truth[own == c].mean(axis=0) if (own == c).any() else np.eye(k)[c] for c in range(k)])


def f1_counts(said: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.stack([(said & truth), (said & ~truth), (~said & truth)]).astype(float)


def f1(counts: np.ndarray) -> np.ndarray:
    tp, fp, fn = counts
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)


def limits_of(score: np.ndarray, truth: np.ndarray, called: np.ndarray, attacks: list[int]) -> np.ndarray:
    """For each attack name the limit with the highest F1; flows that the classifier calls normal get no attack name."""
    limits = np.full(score.shape[1], 2.0)
    for j in attacks:
        s = np.where(called, score[:, j], -1.0)
        order = np.argsort(-s, kind="stable")
        s, hit = s[order], truth[order, j]
        value = 2 * np.cumsum(hit) / (np.arange(1, len(s) + 1) + hit.sum())
        value[np.r_[s[1:] == s[:-1], False] | (s < 0)] = -1  # a limit cannot split equal scores
        limits[j] = s[int(value.argmax())]
    return limits


def give(score: np.ndarray, limits: np.ndarray, own: np.ndarray, normal: int, add_own: bool) -> np.ndarray:
    said = score >= limits
    said[:, normal] = False
    single = np.eye(score.shape[1], dtype=bool)[own]
    if add_own:
        said |= single
    return np.where((own == normal)[:, None] | ~said.any(axis=1)[:, None], single, said)


def measures(said: np.ndarray, truth: np.ndarray, classes: list[str], attacks: list[int]) -> dict:
    counts = f1_counts(said, truth).sum(axis=1)
    each, real = f1(counts), truth[:, attacks].any(axis=1)
    return {"mean_f1_of_the_nine_attack_names": float(each[attacks].mean()), "mean_f1_of_the_five_rare_names": float(np.mean([each[classes.index(c)] for c in RARE])),
            "per_name": {classes[j]: {"f1": float(each[j]), "precision": float(counts[0, j] / max(counts[0, j] + counts[1, j], 1)),
                                      "recall": float(counts[0, j] / max(counts[0, j] + counts[2, j], 1)), "flows": int(truth[:, j].sum())} for j in attacks},
            "attack_flows": {"flows": int(real.sum()), "exact_set": float((said == truth).all(axis=1)[real].mean()),
                             "overlap": float(((said & truth).sum(axis=1) / (said | truth).sum(axis=1))[real].mean()), "names_given": float(said[real].sum(axis=1).mean()),
                             "true_names": float(truth[real].sum(axis=1).mean())}}


def difference(new: np.ndarray, old: np.ndarray, truth: np.ndarray, groups: np.ndarray, attacks: list[int]) -> dict:
    number = pd.factorize(groups)[0]
    size = number.max() + 1
    table = {n: np.stack([np.stack([np.bincount(number, row[:, j], size) for j in attacks]) for row in f1_counts(s, truth)]) for n, s in (("new", new), ("old", old))}
    rng, gaps = np.random.default_rng(SEED), []
    for _ in range(DRAWS):
        weight = np.bincount(rng.integers(0, size, size), minlength=size).astype(float)
        gaps.append(f1(table["new"] @ weight).mean() - f1(table["old"] @ weight).mean())
    return {"value": float(f1(table["new"].sum(axis=2)).mean() - f1(table["old"].sum(axis=2)).mean()), "ci95": np.percentile(gaps, [2.5, 97.5]).tolist(), "groups": int(size)}


def app_answers(probabilities: np.ndarray, classes: list[str], normal: int) -> tuple[np.ndarray, dict]:
    config = json.loads((ROOT / "configs/category_limits_v1.json").read_text(encoding="utf-8"))["limits"]
    own = probabilities.argmax(axis=1)
    single = np.eye(len(classes), dtype=bool)[own]
    short = (probabilities >= np.array([config[c] for c in classes])) | single
    return own, {"one name": single, "short list": np.where((own == normal)[:, None], single, short)}


def choose() -> None:
    if OUT.exists() or NEW.exists():
        raise SystemExit("Already chosen.")
    from src.model_file import load_beside

    started, app = time.perf_counter(), load_beside(MODEL / "classifier.joblib")
    classes = [str(c) for c in app.classes_]
    normal = classes.index("Normal")
    attacks = [i for i in range(len(classes)) if i != normal]
    train, records = official("train"), attack_records()
    vector = vector_hash(train, SHARED).to_numpy()
    inside = pd.MultiIndex.from_arrays([records["vector"], records["cat"]]).isin(pd.MultiIndex.from_arrays([vector, train["attack_cat"]]).unique())
    records = records[inside]
    truth, vector, _ = all_names(train, records, classes)
    groups = grouped(vector, records)
    held_out = np.load(HELD_OUT)["probabilities"].astype(float) * app.factors
    own, baselines = app_answers(held_out / held_out.sum(axis=1, keepdims=True), classes, normal)
    X, y = train[fields()], train["attack_cat"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    folds = [r for _, r in StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED).split(X, y, groups=groups)]
    score = {n: np.zeros(truth.shape) for n in KINDS}
    for f, rest in enumerate(folds):
        fit = np.setdiff1d(np.arange(len(y)), rest)
        features = FlowFeatures().fit(X.iloc[fit])
        a, b = features.transform(X.iloc[fit]), features.transform(X.iloc[rest])
        for name, model in models().items():
            score[name][rest] = scores_of(name, model.fit(a, truth[fit].astype(int)), b)
        score["table"][rest] = table_of(own[fit], truth[fit])[own[rest]]
        print(f"fold {f + 1}: {time.perf_counter() - started:.0f} s", flush=True)
    score["both"] = (score["boosted"] + score["forest"]) / 2

    said, results = dict(baselines), {}
    for kind in KINDS:
        for add_own in (False, True):
            answer = np.zeros(truth.shape, bool)
            for rest in folds:
                fit = np.setdiff1d(np.arange(len(y)), rest)
                answer[rest] = give(score[kind][rest], limits_of(score[kind][fit], truth[fit], own[fit] != normal, attacks), own[rest], normal, add_own)
            said[kind + (" + own name" if add_own else "")] = answer
    results = {n: measures(s, truth, classes, attacks) for n, s in said.items()}
    main_measure = {n: r["mean_f1_of_the_nine_attack_names"] for n, r in results.items()}
    rival = max(baselines, key=main_measure.get)
    candidates = [n for n in said if n not in baselines]
    top = max(main_measure[n] for n in candidates)
    chosen = next(n for n in candidates if main_measure[n] >= top - CLOSE)
    gap = difference(said[chosen], said[rival], truth, groups, attacks)
    not_lower = {c: results[chosen]["per_name"][c]["f1"] >= results[rival]["per_name"][c]["f1"] for c in RARE}
    adopted = bool(gap["ci95"][0] > 0 and all(not_lower.values()))
    kind, add_own = chosen.split(" + ")[0], "own name" in chosen
    limits = limits_of(score[kind], truth, own != normal, attacks)
    summary = {"experiment": "all_names_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "test_file_opened": False, "classes": classes,
               "training_flows": len(y), "groups": int(len(np.unique(groups))), "flows_with_several_names": float((truth.sum(axis=1) > 1).mean()), "training_folds": results,
               "compared_with": rival, "chosen": chosen, "difference": gap, "rare_names_not_lower": not_lower, "adopted": adopted,
               "limits": {classes[j]: float(limits[j]) for j in attacks}}
    OUT.mkdir(parents=True)
    (OUT / "choice.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if adopted:
        features = FlowFeatures().fit(X)
        matrix = features.transform(X)
        parts = {n: m.fit(matrix, truth.astype(int)) for n, m in models().items() if kind in (n, "both")}
        NEW.mkdir(parents=True)
        joblib.dump({"kind": kind, "add_own": add_own, "classes": classes, "limits": limits, "features": features, "models": parts, "table": table_of(own, truth)},
                    NEW / "all_names.joblib", compress=3)
    print(json.dumps({"mean F1 of nine / of five rare": {n: [round(r[m], 4) for m in ("mean_f1_of_the_nine_attack_names", "mean_f1_of_the_five_rare_names")] for n, r in results.items()},
                      "chosen": chosen, "against": rival, "difference": gap, "rare": {c: [round(results[n]["per_name"][c]["f1"], 3) for n in (rival, chosen)] for c in RARE},
                      "attack_flows": {n: results[n]["attack_flows"] for n in (rival, chosen)}, "adopted": adopted}, indent=1))


def names_for(bundle: dict, frame: pd.DataFrame, own: np.ndarray) -> np.ndarray:
    if bundle["kind"] == "table":
        score = bundle["table"][own]
    else:
        matrix = bundle["features"].transform(frame)
        score = np.mean([scores_of(n, m, matrix) for n, m in bundle["models"].items()], axis=0)
    return give(score, bundle["limits"], own, bundle["classes"].index("Normal"), bundle["add_own"])


def report() -> None:
    path = OUT / "test_report.json"
    if path.exists():
        raise SystemExit("Already reported: the test file is opened once.")
    from src.model_file import load_beside

    choice = json.loads((OUT / "choice.json").read_text(encoding="utf-8"))
    if not choice["adopted"]:
        raise SystemExit("Not adopted on the training folds, so there is nothing to report.")
    app, bundle = load_beside(MODEL / "classifier.joblib"), joblib.load(NEW / "all_names.joblib")
    classes = bundle["classes"]
    normal = classes.index("Normal")
    attacks = [i for i in range(len(classes)) if i != normal]
    app.set_threads(THREADS)
    train, test, records = official("train"), official("test"), attack_records()
    truth, vector, connection = all_names(test, records, classes)
    own, said = app_answers(np.asarray(app.predict_proba(test[fields()])), classes, normal)
    said["all names"] = names_for(bundle, test[fields()], own)
    pairs = pd.MultiIndex.from_arrays([vector_hash(train, SHARED), train["attack_cat"]]).unique()
    known = set(records.loc[pd.MultiIndex.from_arrays([records["vector"], records["cat"]]).isin(pairs), "connection"])
    new = ~np.isin(vector, vector_hash(train, SHARED).to_numpy()) & np.array([c not in known for c in connection])
    label = test["attack_cat"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    groups = np.where(connection == 0, vector, connection)
    parts = {"all test flows": np.ones(len(test), bool), "flows and connections not in the training file": new}
    result = {}
    for name, rows in parts.items():
        result[name] = {"flows": int(rows.sum()), "attack_flows": int((label[rows] != normal).sum()), **{n: measures(s[rows], truth[rows], classes, attacks) for n, s in said.items()},
                        "holds_the_one_official_name": {n: {classes[j]: float(s[rows & (label == j), j].mean()) for j in attacks if (rows & (label == j)).any()} for n, s in said.items()},
                        "difference": {f"all names minus {n}": difference(said["all names"][rows], said[n][rows], truth[rows], groups[rows], attacks) for n in ("one name", "short list")}}
    path.write_text(json.dumps({"experiment": "all_names_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "purpose": "report only; nothing was chosen or changed after this",
                                "chosen_before": choice["chosen"], "result": result}, indent=2), encoding="utf-8")
    for name, r in result.items():
        print(name, r["flows"], r["attack_flows"], json.dumps({n: [round(r[n][m], 4) for m in ("mean_f1_of_the_nine_attack_names", "mean_f1_of_the_five_rare_names")] for n in said}),
              json.dumps(r["difference"]))
        print(json.dumps({c: [round(r[n]["per_name"][c]["f1"], 3) for n in said] for c in classes if c != "Normal"}), json.dumps({n: r[n]["attack_flows"] for n in said}))


if __name__ == "__main__":
    {"choose": choose, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "choose"]()
