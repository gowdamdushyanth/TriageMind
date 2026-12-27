"""Shellcode and Worms: no attack name may get worse, and the destination port is used if it is there (plan of 27 Dec 2026, before the scores).

Weak spot  Pipeline v11 gives every attack name that fits (scripts/all_names_v1.py). The mean F1 of the nine names rose from 0.51 to 0.77, but the one report on the
           test file showed that Shellcode (0.50 with one name, 0.48 now) and Worms (0.74, 0.69) did not gain. That report is why this plan exists.
Tried      on the training folds only, before this plan (nothing kept): special detectors of eight kinds for the two names (none better than one name); the sum of the
           log-odds of both models (as good as one name); the destination port as a further input (Shellcode from 0.72 to 0.90, Worms the same). An earlier test
           on separate capture days had also found that the port helps Shellcode (results/minority_ports_v1).
Idea 1     each name has its own way, chosen on training folds: "own" (only the classifier's answer), "boosted" (as in v11) or "both" (the sum of the log-odds of
           the boosted model and of the classifier's probability), always together with the classifier's own name. One way for all names was the mistake.
Idea 2     every firewall and every flow recorder knows the destination port. Only the 42 official columns leave it out. A second version of the boosted model
           gets it as one more input. It is used when the port is given. The full recording of the dataset (UNSW-NB15_1 to _4.csv) has it for each official flow.
Folds      the five groups of all_names_v1: flows with the same values or the same connection stay together. For each fold, ways and limits are chosen on the other
           four. The way of a name: the highest F1 there; within 0.002 the simpler one (own, boosted, both).
Measure    F1 of each attack name against all true names of the flow; mean of the nine. 95% intervals from 1,000 bootstrap samples of whole groups.
Adoption   on the training folds only, for each version apart
           without port  mean F1 not more than 0.002 below v11, and the mean of Shellcode and Worms higher than in v11
           with port     mean F1 higher than without port (95% interval above 0), Shellcode higher than with one name (95% interval above 0), and no name more than
                         0.01 below the version without port
Test file  opened once afterwards, only to report. Nothing is chosen from it.
Limits     Worms has 130 training and 44 test flows. The ports belong to one test network; another network may use others, so the analyst sees the names as a hint.

Usage: python scripts/all_names_v2.py choose   -> results/all_names_v2/choice.json, training_ports.npz, models/unsw_nb15_all_names_v2/ (what was adopted)
       python scripts/all_names_v2.py report   -> results/all_names_v2/test_report.json (one time)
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
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import all_names_v1 as first  # noqa: E402
from evaluate_recording_truth_v1 import FULL, PREPARED  # noqa: E402
from src.pipeline.all_names import OWN, chance_of, matrix_of, say  # noqa: E402

OUT, NEW = ROOT / "results/all_names_v2", ROOT / "models/unsw_nb15_all_names_v2"
WAYS, CLOSE, SMALL = ("own", "boosted", "both"), 0.002, ("Shellcode", "Worms")
VERSIONS = {"without port": False, "with port": True}


def ports_of(flows: pd.DataFrame) -> np.ndarray:
    """The destination port of each official flow, from the full recording (-1: not known). The record with the same values and the same name counts;
    among several, the one of the connection with the fewest names, as for the true names."""
    ports = pd.concat([pd.read_csv(FULL / f"UNSW-NB15_{i}.csv", header=None, usecols=[3], names=range(49), dtype=str, keep_default_na=False, encoding="utf-8-sig")
                       for i in range(1, 5)], ignore_index=True)[3].str.strip()
    number = pd.to_numeric(ports, errors="coerce")
    hexa = ports.str.startswith("0x")
    number[hexa] = ports[hexa].map(lambda p: int(p, 16))
    records, prepared = first.connections(), pd.read_parquet(PREPARED, columns=["vector_hash", "attack_cat"])
    if len(records) != len(prepared) or not (records["cat"].to_numpy() == prepared["attack_cat"].to_numpy()).all():
        raise SystemExit("The full records and the prepared file are not in the same order.")
    table = pd.DataFrame({"vector": prepared["vector_hash"].to_numpy(), "cat": prepared["attack_cat"].to_numpy(), "port": number.fillna(-1).to_numpy(), "connection": records["connection"]})
    attack = table["cat"] != "Normal"
    names = table[attack].groupby("connection")["cat"].nunique()
    table["size"] = table["connection"].map(names).fillna(0)
    table = table.sort_values("size", kind="stable").drop_duplicates(["vector", "cat"]).set_index(["vector", "cat"])["port"]
    keys = pd.MultiIndex.from_arrays([first.vector_hash(flows, first.SHARED), flows["attack_cat"]])
    return table.reindex(keys).fillna(-1).to_numpy().astype(np.int32)


def choose_ways(chance: dict[str, np.ndarray], truth: np.ndarray, own: np.ndarray, normal: int, attacks: list[int]) -> tuple[list[str], np.ndarray]:
    """For each name the way with the highest F1 on these flows (nearly equal: the simpler one), and its limit."""
    called, single = own != normal, np.eye(truth.shape[1], dtype=bool)[own]
    limits = {way: first.limits_of(chance[way], truth, called, attacks) for way in WAYS[1:]}
    ways, limit = [OWN] * truth.shape[1], np.full(truth.shape[1], np.inf)
    for j in attacks:
        value = {OWN: first.f1(first.f1_counts(single[:, [j]], truth[:, [j]]).sum(axis=1))[0]}
        for way in WAYS[1:]:
            said = single[:, [j]] | (called & (chance[way][:, j] >= limits[way][j]))[:, None]
            value[way] = first.f1(first.f1_counts(said, truth[:, [j]]).sum(axis=1))[0]
        ways[j] = next(way for way in WAYS if value[way] >= max(value.values()) - CLOSE)
        limit[j] = np.inf if ways[j] == OWN else limits[ways[j]][j]
    return ways, limit


def name_gap(new: np.ndarray, old: np.ndarray, truth: np.ndarray, groups: np.ndarray, column: int) -> dict:
    return first.difference(new, old, truth, groups, [column])


def training() -> dict:
    from src.model_file import load_beside

    app = load_beside(first.MODEL / "classifier.joblib")
    classes = [str(c) for c in app.classes_]
    normal = classes.index("Normal")
    train, records = first.official("train"), first.attack_records()
    vector = first.vector_hash(train, first.SHARED).to_numpy()
    inside = pd.MultiIndex.from_arrays([records["vector"], records["cat"]]).isin(pd.MultiIndex.from_arrays([vector, train["attack_cat"]]).unique())
    records = records[inside]
    truth, vector, _ = first.all_names(train, records, classes)
    held_out = np.load(first.HELD_OUT)["probabilities"].astype(float) * app.factors
    held_out /= held_out.sum(axis=1, keepdims=True)
    return {"classes": classes, "normal": normal, "attacks": [i for i in range(len(classes)) if i != normal], "X": train[first.fields()], "truth": truth, "groups": first.grouped(vector, records),
            "y": train["attack_cat"].map({c: i for i, c in enumerate(classes)}).to_numpy(), "p": held_out, "own": held_out.argmax(axis=1), "ports": ports_of(train)}


def choose() -> None:
    if OUT.exists() or NEW.exists():
        raise SystemExit("Already chosen.")
    started, d = time.perf_counter(), training()
    X, y, truth, own, p, normal, attacks, classes = (d[k] for k in ("X", "y", "truth", "own", "p", "normal", "attacks", "classes"))
    print(f"port known for {(d['ports'] >= 0).mean():.2%} of the training flows; {time.perf_counter() - started:.0f} s", flush=True)
    folds = [r for _, r in StratifiedGroupKFold(first.FOLDS, shuffle=True, random_state=first.SEED).split(X, y, groups=d["groups"])]
    boosted = {v: np.zeros(truth.shape) for v in VERSIONS}
    for f, rest in enumerate(folds):
        fit = np.setdiff1d(np.arange(len(y)), rest)
        features = first.FlowFeatures().fit(X.iloc[fit])
        for version, port in VERSIONS.items():
            a, b = (matrix_of(features, X.iloc[rows], d["ports"][rows] if port else None) for rows in (fit, rest))
            boosted[version][rest] = first.models()["boosted"].fit(a, truth[fit].astype(int)).predict_proba(b)
        print(f"fold {f + 1}: {time.perf_counter() - started:.0f} s", flush=True)

    chance = {v: {"boosted": s, "both": chance_of("both", s, p)} for v, s in boosted.items()}
    said = {"one name": np.eye(len(classes), dtype=bool)[own], "v11": np.zeros(truth.shape, bool), **{v: np.zeros(truth.shape, bool) for v in VERSIONS}}
    picked: dict[str, list] = {v: [] for v in VERSIONS}
    for rest in folds:
        fit = np.setdiff1d(np.arange(len(y)), rest)
        limits = first.limits_of(boosted["without port"][fit], truth[fit], own[fit] != normal, attacks)
        said["v11"][rest] = first.give(boosted["without port"][rest], limits, own[rest], normal, True)
        for v in VERSIONS:
            ways, limit = choose_ways({w: c[fit] for w, c in chance[v].items()}, truth[fit], own[fit], normal, attacks)
            said[v][rest] = say(ways, limit, boosted[v][rest], p[rest], own[rest], normal)
            picked[v].append({classes[j]: ways[j] for j in attacks})
    result = {n: first.measures(s, truth, classes, attacks) for n, s in said.items()}
    mean = {n: r["mean_f1_of_the_nine_attack_names"] for n, r in result.items()}
    each = {n: {c: r["per_name"][c]["f1"] for c in r["per_name"]} for n, r in result.items()}
    small = {n: float(np.mean([each[n][c] for c in SMALL])) for n in said}
    gaps = {"with port minus without port": first.difference(said["with port"], said["without port"], truth, d["groups"], attacks),
            "without port minus v11": first.difference(said["without port"], said["v11"], truth, d["groups"], attacks),
            **{f"{c}: with port minus one name": name_gap(said["with port"], said["one name"], truth, d["groups"], classes.index(c)) for c in SMALL}}
    adopted = {"without port": bool(mean["without port"] >= mean["v11"] - 0.002 and small["without port"] > small["v11"]),
               "with port": bool(gaps["with port minus without port"]["ci95"][0] > 0 and gaps["Shellcode: with port minus one name"]["ci95"][0] > 0
                                 and all(each["with port"][c] >= each["without port"][c] - 0.01 for c in each["with port"]))}
    final = {v: choose_ways(chance[v], truth, own, normal, attacks) for v in VERSIONS}
    summary = {"experiment": "all_names_v2", "plan": __doc__, "created_local": datetime.now().isoformat(timespec="seconds"), "test_file_opened": False, "classes": classes, "training_flows": len(y),
               "port_known": float((d["ports"] >= 0).mean()), "training_folds": result, "mean_f1": mean, "f1_of_shellcode_and_worms": small, "differences": gaps, "ways_in_the_folds": picked, "adopted": adopted,
               "chosen": {v: {classes[j]: {"way": ways[j], "limit": None if ways[j] == OWN else float(limit[j])} for j in attacks} for v, (ways, limit) in final.items()}}
    OUT.mkdir(parents=True)
    (OUT / "choice.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(OUT / "training_ports.npz", ports=d["ports"])
    if any(adopted.values()):
        features = first.FlowFeatures().fit(X)
        parts = {}
        for v, port in VERSIONS.items():
            if adopted[v]:
                model = first.models()["boosted"].fit(matrix_of(features, X, d["ports"] if port else None), truth.astype(int))
                parts[v] = {"model": model, "ways": final[v][0], "limits": final[v][1]}
        NEW.mkdir(parents=True)
        joblib.dump({"kind": "per name", "classes": classes, "features": features, "versions": parts}, NEW / "all_names.joblib", compress=3)
    print(json.dumps({"mean F1": mean, "small": small, "each": {n: {c: round(v, 3) for c, v in e.items()} for n, e in each.items()}, "differences": gaps, "ways": summary["chosen"], "adopted": adopted}, indent=1),
          f"\n{time.perf_counter() - started:.0f} s")


def report() -> None:
    path = OUT / "test_report.json"
    if path.exists():
        raise SystemExit("Already reported: the test file is opened once.")
    from src.model_file import load_beside
    from src.pipeline.all_names import AllNames

    choice = json.loads((OUT / "choice.json").read_text(encoding="utf-8"))
    app = load_beside(first.MODEL / "classifier.joblib")
    app.set_threads(first.THREADS)
    test, records, old = first.official("test"), first.attack_records(), joblib.load(first.NEW / "all_names.joblib")
    new = AllNames(joblib.load(NEW / "all_names.joblib"), threads=first.THREADS)
    classes = new.classes
    normal = classes.index("Normal")
    attacks = [i for i in range(len(classes)) if i != normal]
    truth, vector, connection = first.all_names(test, records, classes)
    p = np.asarray(app.predict_proba(test[first.fields()]))
    own, ports = p.argmax(axis=1), ports_of(test)
    said = {"one name": np.eye(len(classes), dtype=bool)[own], "v11": first.names_for(old, test[first.fields()], own)}
    for v, port in VERSIONS.items():
        if choice["adopted"][v]:
            said[v] = new.answers(test[first.fields()], p, ports if port else None)
    groups = np.where(connection == 0, vector, connection)
    result = {n: first.measures(s, truth, classes, attacks) for n, s in said.items()}
    gaps = {f"{v} minus {n}": first.difference(said[v], said[n], truth, groups, attacks) for v in VERSIONS if v in said for n in ("one name", "v11")}
    gaps |= {f"{c}: {v} minus one name": name_gap(said[v], said["one name"], truth, groups, classes.index(c)) for v in VERSIONS if v in said for c in SMALL}
    path.write_text(json.dumps({"experiment": "all_names_v2", "created_local": datetime.now().isoformat(timespec="seconds"), "purpose": "report only; nothing was chosen or changed after this",
                                "flows": len(test), "port_known": float((ports >= 0).mean()), "result": result, "differences": gaps}, indent=2), encoding="utf-8")
    print(json.dumps({"mean F1": {n: round(r["mean_f1_of_the_nine_attack_names"], 4) for n, r in result.items()},
                      "each": {n: {c: round(x["f1"], 3) for c, x in r["per_name"].items()} for n, r in result.items()}, "differences": gaps}, indent=1))


if __name__ == "__main__":
    {"choose": choose, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "choose"]()
