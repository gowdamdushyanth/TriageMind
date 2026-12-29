"""Are attack types missed because they are rare, or because their flows look like those of another type? Three datasets (28 Dec 2026).

Asked by    the project guide (point 31): better classification for the small attack categories.
Known       On UNSW-NB15 the types Analysis and Backdoor are hardly found, and 72 to 77% of their flows have exactly the values of a flow with another name. On GeNIS three
            rare types with clear names were found almost always (scripts/evaluate_genis_v1.py). That is one comparison with five types. The scores below were not known.
Question    Every attack type of three datasets is made rare in turn, in the same way. Does the overlap with other types say how well a rare type is found?
Data        UNSW-NB15, official training file (9 attack types); ToN-IoT, train_test_network.csv (9); GeNIS, flows of 60 seconds (8). The official test file is not opened.
Fields      UNSW-NB15 and GeNIS: the fields of evaluate_genis_v1.py. ToN-IoT: protocol, service, connection state, duration, bytes, packets, missed bytes and three ratios.
            No address, port, name of a server, web address or certificate: they belong to the laboratory and would name the attacker.
Copies      Flows with the same values and the same type count once, so no flow of the test part is a copy of one in the training part (as advised by Li and Liu, 2026).
            Flows with the same values and different types stay, because a deployed system would meet them.
Rare        60% of the distinct flows of each type to learn, 40% to test. To learn: at most 9,000 normal flows and 3,000 of each other attack type; the type in question gets 1%
            of the training data, or all it has if that is less. Random Forest with 150 trees and class weights. Three repeats with other draws.
Measures    recall of the rare type on at most 2,000 of its test flows; ROC-AUC of its probability against the other test flows (at most 1,000 of each type).
            Overlap, from the training part only, before any type is made rare: of the ten nearest flows (scaled log values, words as columns, at most 1,000 flows of each
            type), the share with the same type ("purity"); and the share of distinct flows whose exact values also occur under another name ("twins").
Reading     ToN-IoT: rare types "are learned" if their mean recall is at least 0.80, "partly" at 0.50 or more, otherwise "are not learned" (the rule used for GeNIS).
            All 26 types: "unclear names decide" if Spearman's correlation between purity and recall is at least 0.5 and its 95% bootstrap interval (types redrawn within each
            dataset, 2,000 draws) lies above 0; otherwise "not shown".
Limits      Three laboratories. Purity is measured with the same fields that the model sees, so it also counts overlap that better fields could remove.

Usage: python scripts/rare_or_unclear_v1.py unsw | ton | genis   (each once, side by side), then: sum -> results/rare_or_unclear_v1/summary.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import evaluate_genis_v1 as genis  # noqa: E402

OUT, TON = ROOT / "results/rare_or_unclear_v1", ROOT / "data/datasets/ton_iot/train_test_network.csv"
SEED, REPEATS, SHARE, NORMAL, OTHERS, TESTED, REST, NEAR, DRAWS, TREES = 20261231, 3, 0.01, 9_000, 3_000, 2_000, 1_000, 10, 2_000, 150
TON_WORDS = ("proto", "service", "conn_state")
TON_NUMBERS = ("duration", "src_bytes", "dst_bytes", "missed_bytes", "src_pkts", "src_ip_bytes", "dst_pkts", "dst_ip_bytes")


def load(name: str) -> tuple[pd.DataFrame, list[str], tuple[str, ...]]:
    """Distinct flows with their type in ``kind`` ("normal" for normal traffic), the fields and which of them are words."""
    if name == "ton":
        flows = pd.read_csv(TON, usecols=[*TON_WORDS, *TON_NUMBERS, "type"], low_memory=False, encoding="utf-8-sig").rename(columns={"type": "kind"})
        flows[list(TON_NUMBERS)] = flows[list(TON_NUMBERS)].apply(pd.to_numeric, errors="coerce").fillna(0)
        flows["packets_per_second"] = (flows["src_pkts"] + flows["dst_pkts"]) / flows["duration"].clip(lower=1e-6)
        flows["sent_per_packet"], flows["back_per_packet"] = flows["src_bytes"] / flows["src_pkts"].clip(lower=1), flows["dst_bytes"] / flows["dst_pkts"].clip(lower=1)
        words, fields = TON_WORDS, [*TON_WORDS, *TON_NUMBERS, "packets_per_second", "sent_per_packet", "back_per_packet"]
    else:
        flows = pd.read_csv(genis.UNSW, low_memory=False).rename(columns={"attack_cat": "kind"}) if name == "unsw" else genis.load()
        words, fields = genis.WORDS, list(genis.COMMON)
        flows["kind"] = flows["kind"].astype(str).str.strip().where(flows["label"] == 1, "normal")
    return flows[[*fields, "kind"]].drop_duplicates().reset_index(drop=True), fields, tuple(words)


def at_most(flows: pd.DataFrame, size: int, normal: int, seed: int) -> pd.DataFrame:
    return pd.concat([g.sample(n=min(len(g), normal if k == "normal" else size), random_state=seed) for k, g in flows.groupby("kind")])


def overlap(learn: pd.DataFrame, fields: list[str], words: dict, everything: pd.DataFrame) -> dict[str, dict]:
    part = at_most(learn, REST, REST, SEED)
    x, kind = genis.table(part, words, fields), part["kind"].to_numpy()
    numbers = len([f for f in fields if f not in words])
    x[:, :numbers] = np.sign(x[:, :numbers]) * np.log1p(np.abs(x[:, :numbers]))
    x = (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-9)
    near = NearestNeighbors(n_neighbors=NEAR + 1).fit(x).kneighbors(x, return_distance=False)
    same = np.array([(kind[[j for j in row if j != i][:NEAR]] == kind[i]).mean() for i, row in enumerate(near)])
    twin = everything.groupby(pd.util.hash_pandas_object(everything[fields], index=False).to_numpy())["kind"].transform("nunique") > 1
    return {k: {"distinct_flows": int((everything["kind"] == k).sum()), "purity": float(same[kind == k].mean()), "twins": float(twin[(everything["kind"] == k).to_numpy()].mean())}
            for k in sorted(set(kind)) if k != "normal"}


def measure(name: str) -> dict:
    flows, fields, word_fields = load(name)
    result, runs = {}, []
    for repeat in range(REPEATS):
        flows = flows.sample(frac=1, random_state=SEED + repeat).reset_index(drop=True)
        first = flows.groupby("kind").cumcount() < 0.6 * flows.groupby("kind")["kind"].transform("size")
        learn, test = flows[first], flows[~first]
        words = {w: learn[w].astype(str).value_counts().index[:15].tolist() for w in word_fields}
        if repeat == 0:
            result = overlap(learn, fields, words, flows)
        common, rest = at_most(learn, OTHERS, NORMAL, SEED + repeat), at_most(test, REST, REST, SEED + repeat)
        for kind in result:
            others, own = common[common["kind"] != kind], learn[learn["kind"] == kind]
            size = min(len(own), round(SHARE * len(others) / (1 - SHARE)))
            fit = pd.concat([others, own.sample(n=size, random_state=SEED + repeat)])
            model = RandomForestClassifier(TREES, min_samples_leaf=2, class_weight="balanced", random_state=SEED + repeat, n_jobs=4).fit(genis.table(fit, words, fields), fit["kind"])
            mine, foreign = test[test["kind"] == kind].head(TESTED), rest[rest["kind"] != kind]
            p = [model.predict_proba(genis.table(t, words, fields)) for t in (mine, foreign)]
            column = list(model.classes_).index(kind)
            runs.append({"kind": kind, "repeat": repeat, "learned_from": size, "tested_on": len(mine), "recall": float((p[0].argmax(axis=1) == column).mean()),
                         "roc_auc": float(roc_auc_score(np.r_[np.ones(len(mine)), np.zeros(len(foreign))], np.r_[p[0][:, column], p[1][:, column]]))})
        print(name, "repeat", repeat + 1, "done", flush=True)
    table = pd.DataFrame(runs)
    for kind, part in table.groupby("kind"):
        result[kind] |= {"learned_from": int(part["learned_from"].iloc[0]), "tested_on": int(part["tested_on"].iloc[0]), "recall": float(part["recall"].mean()),
                         "recall_lowest": float(part["recall"].min()), "recall_highest": float(part["recall"].max()), "roc_auc": float(part["roc_auc"].mean())}
    return result


def rho(table: pd.DataFrame, by: str) -> float:
    return float(table[by].rank().corr(table["recall"].rank()))


def total() -> dict:
    parts = {n: json.loads((OUT / f"{n}.json").read_text(encoding="utf-8"))["types"] for n in ("unsw", "ton", "genis")}
    table = pd.DataFrame([{"dataset": n, "kind": k, **v} for n, types in parts.items() for k, v in types.items()])
    rng, draws = np.random.default_rng(SEED), {"purity": [], "twins": []}
    for _ in range(DRAWS):
        again = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for _, g in table.groupby("dataset")])
        for by in draws:
            draws[by].append(rho(again, by))
    found = {by: {"spearman": rho(table, by), "ci95": np.nanpercentile(draws[by], [2.5, 97.5]).tolist()} for by in draws}
    mean = {n: float(g["recall"].mean()) for n, g in table.groupby("dataset")}
    summary = {"experiment": "rare_or_unclear_v1", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "types": parts, "mean_recall_when_rare": mean,
               "reading_ton_iot": "are learned" if mean["ton"] >= 0.80 else "partly" if mean["ton"] >= 0.50 else "are not learned",
               "overlap_and_recall": found, "reading": "unclear names decide" if found["purity"]["spearman"] >= 0.5 and found["purity"]["ci95"][0] > 0 else "not shown"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(table[["dataset", "kind", "distinct_flows", "learned_from", "purity", "twins", "recall", "roc_auc"]].round(3).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("mean_recall_when_rare", "reading_ton_iot", "overlap_and_recall", "reading")}, indent=1))
    return summary


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else ""
    if action == "sum":
        total()
    elif action in ("unsw", "ton", "genis"):
        target, started = OUT / f"{action}.json", time.perf_counter()
        if target.exists():
            raise SystemExit("Already run.")
        types = measure(action)
        OUT.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps({"created_local": datetime.now().isoformat(timespec="seconds"), "seconds": round(time.perf_counter() - started), "types": types}, indent=2), encoding="utf-8")
    else:
        raise SystemExit(__doc__.rsplit("Usage: ", 1)[1])
