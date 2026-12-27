"""Does "decide only when sure, otherwise ask a person" work on real incidents judged by real analysts? (plan of 27 Dec 2026, before the score; points 24, 26, 41, 42)

Weak spot  All people who judged for this project were found through one contact, and all alerts come from test networks. The central idea, a calibrated probability and a
           limit below which a person decides, was therefore never checked with outside judges on real incidents.
Data       Microsoft GUIDE (GUIDE_Train.csv, CDLA-Permissive-2.0, arXiv 2407.09017): evidence from incidents of thousands of real organisations. The security analysts of
           each organisation graded their incidents: true positive (a real attack), benign positive (real but allowed) or false positive. Nobody here chose them.
Unit       one incident with a grade. Organisations are split by a hash of their number: 60% learning, 10% for the common limit, 30% test. No organisation is in two parts.
Inputs     numbers of alerts, evidence, detectors, kinds of entities, verdicts of the automatic scanners, time span, and which categories, detectors, alert titles and
           ATT&CK techniques occur (the most frequent ones in the learning part). Not used: the actions taken afterwards, and the number of the organisation.
Model      boosted trees (XGBoost) for the three grades; at most 2,000 incidents per learning organisation, so that a few large ones do not decide everything
Two ways   common limit  one limit for the highest probability, set on the 10%: the lowest one with (errors + 1) / (recommendations + 1) of at most 5%
           own limit     the same rule (src/pipeline/own_limit.py), but each organisation uses its own first 100 incidents by time, as its analysts judged them
           Development on the learning organisations only: 5% of the recommendations of a common limit were not reached there; with the own limit 2.6% were wrong and 49% of
           the incidents got a recommendation (50, 100, 200 and 400 first incidents were looked at; 100 was taken).
Test       once, on the organisations of the test part with at least 200 incidents; both ways are scored on the same incidents, those after the first 100.
           Counted: share of incidents with a recommendation, share of wrong ones among them, wrong if every incident got one, real attacks among the incidents that are
           called harmless, the same as a mean over organisations. 95% intervals from 1,000 bootstrap samples of organisations. Also for 10% allowed errors.
Reading    a way "holds" if at most 5% of its recommendations are wrong on the test organisations and at least 30% of the incidents get one; "partly holds" if at most 6% are
           wrong or at least 15% get one, whichever fails only by that; otherwise it does not hold
Limits     GUIDE is about evidence of Microsoft products, not about network flows. So this tests the method, not the app's network model. Analysts also make mistakes.
           The first 100 incidents must be judged by people. Organisations with fewer than 200 incidents are not covered.

Usage: python scripts/guide_deferral_v1.py prepare   -> data/derived/guide_incidents_v1.parquet (not in git)
       python scripts/guide_deferral_v1.py           -> results/guide_deferral_v1/summary.json (one time)
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from src.pipeline.own_limit import own_limit  # noqa: E402

SOURCE, READY, OUT = ROOT / "data/datasets/guide/GUIDE_Train.csv", ROOT / "data/derived/guide_incidents_v1.parquet", ROOT / "results/guide_deferral_v1"
GRADES = ("TruePositive", "BenignPositive", "FalsePositive")
NUMBERS, WORDS = ("DetectorId", "AlertTitle"), ("Category", "MitreTechniques", "EntityType")
SEED, DRAWS, TARGETS, THREADS, FIRST, MOST = 20270101, 1000, (0.05, 0.10), 10, 100, 2000
KEYS = ["OrgId", "IncidentId"]


def prepare() -> None:
    import pyarrow.csv as pc

    if READY.exists():
        raise SystemExit("Already prepared.")
    started, parts = time.perf_counter(), []
    columns = [*KEYS, "AlertId", "Timestamp", *NUMBERS, *WORDS, "IncidentGrade", "EvidenceRole", "ThreatFamily", "SuspicionLevel", "LastVerdict"]
    reader = pc.open_csv(SOURCE, read_options=pc.ReadOptions(block_size=64 << 20), convert_options=pc.ConvertOptions(include_columns=columns))
    for batch in reader:
        part = batch.to_pandas()
        part = part[part["IncidentGrade"].isin(GRADES)]
        slim = part[[*KEYS, "AlertId", *NUMBERS]].astype(np.int32)
        slim["time"] = part["Timestamp"].astype("int64") // 10**9
        slim["grade"] = part["IncidentGrade"].map({g: i for i, g in enumerate(GRADES)}).astype(np.int8)
        for name in WORDS:
            slim[name] = part[name].fillna("").astype("category")
        for name, hit in {"impacted": part["EvidenceRole"] == "Impacted", "threat_family": part["ThreatFamily"].fillna("") != "", "suspicious": part["SuspicionLevel"].fillna("") != "",
                          "verdict_suspicious": part["LastVerdict"] == "Suspicious", "verdict_malicious": part["LastVerdict"] == "Malicious", "verdict_clean": part["LastVerdict"] == "NoThreatsFound"}.items():
            slim[name] = hit.to_numpy()
        parts.append(slim)
    for name in WORDS:
        kinds = pd.api.types.union_categoricals([p[name] for p in parts]).categories
        for p in parts:
            p[name] = p[name].cat.set_categories(kinds)
    table = pd.concat(parts, ignore_index=True)
    READY.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(READY, compression="zstd")
    print(f"{len(table):,} rows, {len(table[KEYS].drop_duplicates()):,} incidents, {table['OrgId'].nunique():,} organisations; {time.perf_counter() - started:.0f} s")


def part_of(org: np.ndarray) -> np.ndarray:
    """0 learning, 1 common limit, 2 test; from a hash of the organisation's number."""
    share = pd.util.hash_array(np.asarray(org, np.int64) + SEED) % 1000 / 1000
    return np.where(share < 0.6, 0, np.where(share < 0.7, 1, 2))


def incidents(table: pd.DataFrame, code: np.ndarray, learning: np.ndarray) -> tuple[np.ndarray, "object", list[str]]:
    """For each incident its grade and the inputs as a sparse table, with their names."""
    from scipy.sparse import csr_matrix, hstack

    n = len(learning)
    count = lambda mask=None: np.bincount(code if mask is None else code[mask], minlength=n).astype(np.float32)  # noqa: E731
    distinct = lambda name: np.bincount(pd.DataFrame({"i": code, "v": table[name].to_numpy()}).drop_duplicates()["i"], minlength=n).astype(np.float32)  # noqa: E731
    moments = pd.Series(table["time"].to_numpy()).groupby(code)
    first, last = moments.min(), moments.max()
    dense = {"evidence": count(), "alerts": distinct("AlertId"), "detectors": distinct("DetectorId"), "titles": distinct("AlertTitle"), "categories": distinct("Category"), "entities": distinct("EntityType"),
             "hours": ((last - first) / 3600).to_numpy(np.float32), "hour_of_day": (first // 3600 % 24).to_numpy(np.float32),
             **{k: count(table[k].to_numpy()) for k in ("impacted", "threat_family", "suspicious", "verdict_suspicious", "verdict_malicious", "verdict_clean")}}
    blocks, names = [csr_matrix(np.column_stack(list(dense.values())))], list(dense)
    inside = learning[code]
    for name, most in {"DetectorId": 300, "AlertTitle": 300, "Category": 30, "EntityType": 40, "MitreTechniques": 100}.items():
        value = table[name].astype(str).to_numpy() if name in WORDS else table[name].to_numpy()
        kinds = pd.Series(value[inside]).value_counts().index[:most]
        column = pd.Index(kinds).get_indexer(value)
        rows = column >= 0
        found = csr_matrix((np.ones(rows.sum(), np.float32), (code[rows], column[rows])), shape=(n, len(kinds)))  # equal places are added up
        blocks.append(found)
        names += [f"{name}={k}" for k in kinds]
    return pd.Series(table["grade"].to_numpy()).groupby(code).first().to_numpy(), hstack(blocks, format="csr"), names


def draws_of(org: np.ndarray, values: list[np.ndarray]) -> np.ndarray:
    """Sums of each value in 1,000 bootstrap samples of organisations: draws x values."""
    number = pd.factorize(org)[0]
    size, rng = number.max() + 1, np.random.default_rng(SEED)
    sums = np.column_stack([np.bincount(number, np.asarray(v, float), size) for v in values])
    return np.array([sums[rng.integers(0, size, size)].sum(axis=0) for _ in range(DRAWS)])


def score(rows: pd.DataFrame, limit: np.ndarray) -> dict:
    """What recommendations from this limit on would have meant for the later incidents."""
    given, wrong, real, harmless = rows["sure"].to_numpy() >= limit, rows["wrong"].to_numpy(), rows["real"].to_numpy(), rows["said"].to_numpy() != 0
    org = rows["org"].to_numpy()
    sums = draws_of(org, [given & wrong, given, np.ones(len(given)), given & harmless & real, given & harmless])
    ci = lambda a, b: np.percentile(sums[:, a] / np.maximum(sums[:, b], 1), [2.5, 97.5]).tolist()  # noqa: E731
    each = pd.DataFrame({"org": org, "given": given, "bad": given & wrong}).groupby("org").agg(n=("given", "size"), given=("given", "sum"), bad=("bad", "sum"))
    some = each[each["given"] > 0]
    return {"recommendations": int(given.sum()), "share_with_a_recommendation": float(given.mean()), "ci95_share": ci(1, 2), "wrong_among_them": float(wrong[given].mean()) if given.any() else None, "ci95_wrong": ci(0, 1),
            "called_harmless": int((given & harmless).sum()), "real_attacks_among_these": float(real[given & harmless].mean()) if (given & harmless).any() else None, "ci95_real_attacks": ci(3, 4),
            "mean_over_organisations": {"share": float((each["given"] / each["n"]).mean()), "wrong": float((some["bad"] / some["given"]).mean()), "organisations_with_any": int(len(some)),
                                        "organisations_with_more_than_10%_wrong": int((some["bad"] / some["given"] > 0.10).sum())}}


def reading(result: dict) -> str:
    wrong, share = result["wrong_among_them"], result["share_with_a_recommendation"]
    if wrong is None:
        return "does not hold"
    return "holds" if wrong <= 0.05 and share >= 0.30 else "partly holds" if wrong <= 0.06 and share >= 0.15 else "does not hold"


def main() -> None:
    if sys.argv[1:] == ["prepare"]:
        return prepare()
    if OUT.exists():
        raise SystemExit("Already run.")
    from sklearn.metrics import f1_score, roc_auc_score
    from xgboost import XGBClassifier

    started, table = time.perf_counter(), pd.read_parquet(READY)
    code, keys = pd.factorize(pd.MultiIndex.from_frame(table[KEYS]))
    org = keys.get_level_values(0).to_numpy()
    part = part_of(org)
    y, matrix, names = incidents(table, code, part == 0)
    start = pd.Series(table["time"].to_numpy()).groupby(code).min().to_numpy()
    learn = (part == 0) & (pd.Series(np.random.default_rng(SEED).random(len(org))).groupby(org).rank().to_numpy() <= MOST)
    model = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=9, min_child_weight=3, subsample=0.8, colsample_bytree=0.5, tree_method="hist", objective="multi:softprob", random_state=42,
                          n_jobs=THREADS).fit(matrix[learn], y[learn])
    rest = part != 0
    p = model.predict_proba(matrix[rest])
    print(f"{len(y):,} incidents, {len(names)} inputs, learned from {learn.sum():,}; {time.perf_counter() - started:.0f} s", flush=True)
    rows = pd.DataFrame({"org": org[rest], "part": part[rest], "start": start[rest], "y": y[rest], "sure": p.max(axis=1), "said": p.argmax(axis=1), "attack": p[:, 0]})
    rows["wrong"], rows["real"] = rows["said"] != rows["y"], rows["y"] == 0
    rows = rows.sort_values(["org", "start"], kind="stable")
    rows["place"], rows["of"] = rows.groupby("org").cumcount(), rows.groupby("org")["y"].transform("size")
    others, tested = rows[rows["part"] == 1], rows[(rows["part"] == 2) & (rows["of"] >= 2 * FIRST)]
    first, later = tested[tested["place"] < FIRST], tested[tested["place"] >= FIRST].reset_index(drop=True)
    result = {"incidents": len(y), "organisations": int(len(np.unique(org))), "learned_from": int(learn.sum()), "inputs": len(names),
              "test": {"organisations": int(later["org"].nunique()), "judged_first": len(first), "later_incidents": len(later), "grades": {g: int((later["y"] == i).sum()) for i, g in enumerate(GRADES)}},
              "if_every_incident_got_a_recommendation": {"wrong": float(later["wrong"].mean()), "macro_f1": float(f1_score(later["y"], later["said"], average="macro")), "auc_real_attack": float(roc_auc_score(later["real"], later["attack"]))}, "ways": {}}
    for target in TARGETS:
        common = own_limit(others["sure"], others["wrong"], target)
        own = {o: own_limit(g["sure"], g["wrong"], target) for o, g in first.groupby("org")}
        limits = {"common limit": np.full(len(later), np.inf if common is None else common), "own limit": later["org"].map(lambda o: np.inf if own[o] is None else own[o]).to_numpy(float)}
        result["ways"][f"{target:.0%} allowed"] = {"common_limit": common, "organisations_without_an_own_limit": sum(v is None for v in own.values()), **{n: score(later, v) for n, v in limits.items()}}
    result["reading"] = {n: reading(result["ways"]["5% allowed"][n]) for n in ("common limit", "own limit")}
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps({"experiment": "guide_deferral_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), **result}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=1), f"\n{time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
