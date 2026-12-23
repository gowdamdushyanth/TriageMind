"""Do port numbers help the small attack categories? (23 Dec 2026)

Asked by the project guide (point 31): improve classification for the minority attack categories. The report shows that many
flows of Analysis, Backdoor, DoS and Exploits are "twins": their 42 fields are identical to flows of another category, so no
model of these fields can tell them apart. The full records of UNSW-NB15 also hold the source and destination ports, which
the official files leave out. This tests whether the ports separate the twins and raise recall, on the capture-disjoint split
of results/disjoint_splits_v1. Addresses are not used: the attacking hosts of the test network have fixed addresses
(175.45.176.0-3), so a model would learn the addresses and nothing that carries over to another network.

Data   the full records (data/datasets/unsw_nb15/full_prepared_v1.parquet) with sport and dsport read again from the four CSV
       files in the same order (checked: category, sbytes and Stime agree on every record). Ports written in hexadecimal
       ("0x000b") are converted; "-" and empty become -1.
Twins  within all records, de-duplicated on (fields, category): the records whose 42-field vector occurs with more than one
       category, per category; and how many of them stay twins when dsport, or dsport and sport, are added to the vector.
Models as "other_full" of results/disjoint_splits_v1: train on one capture session (up to 10,000 distinct records per
       category, seed 20261223), test on the other session's distinct records whose 42-field vector the training session never
       has. Inputs: 42 fields (as the app); 42 fields + dsport; 42 fields + dsport + sport. Same Random Forest.
Measures macro-F1, recall and F1 per category, the mean recall of the six smallest categories (Worms, Shellcode, Analysis,
       Backdoor, Reconnaissance, DoS), and a paired bootstrap of macro-F1 (inputs with ports minus 42 fields; 1,000 draws).
Rule (fixed here) the ports "help the minority categories" if, in both directions, the macro-F1 gain of 42 + dsport has a 95%
       interval above 0 and the mean recall of the six smallest categories rises. The app is not changed either way: its input
       is the 42-field record of the official files, which has no ports.

Usage: python -I scripts/evaluate_minority_ports_v1.py   -> results/minority_ports_v1/summary.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from evaluate_disjoint_splits_v1 import CAP, FEBRUARY_STARTS, FIELDS42, FULL, SEED, TEXT, forest, vectors  # noqa: E402

CSV = ROOT / "data/datasets/unsw_nb15/full_csv"
OUT = ROOT / "results/minority_ports_v1"
SMALL = ["Worms", "Shellcode", "Analysis", "Backdoor", "Reconnaissance", "DoS"]
DRAWS = 1000
INPUTS = {"fields_42": FIELDS42, "fields_42_dsport": [*FIELDS42, "dsport"], "fields_42_dsport_sport": [*FIELDS42, "dsport", "sport"]}


def port(values: pd.Series) -> pd.Series:
    text = values.astype(str).str.strip()
    out = pd.to_numeric(text, errors="coerce")
    hexadecimal = text.str.lower().str.startswith("0x")
    out[hexadecimal] = text[hexadecimal].map(lambda v: int(v, 16))
    return out.fillna(-1).astype(np.int64)


def load() -> pd.DataFrame:
    data = pd.read_parquet(FULL, columns=[*FIELDS42, "attack_cat", "Stime"])
    parts = [pd.read_csv(CSV / f"UNSW-NB15_{i}.csv", header=None, usecols=[1, 3, 7, 28, 47], names=["sport", "dsport", "sbytes", "Stime", "attack_cat"],
                         dtype=str, keep_default_na=False, encoding="latin1") for i in range(1, 5)]
    extra = pd.concat(parts, ignore_index=True)
    category = extra["attack_cat"].str.strip().replace({"": "Normal", "Backdoors": "Backdoor"})
    if not (len(extra) == len(data) and (category.to_numpy() == data["attack_cat"].to_numpy()).all()
            and (pd.to_numeric(extra["sbytes"]).to_numpy() == data["sbytes"].to_numpy()).all()
            and (pd.to_numeric(extra["Stime"]).to_numpy() == data["Stime"].to_numpy()).all()):
        raise SystemExit("The ports cannot be matched to the prepared records")
    data["sport"], data["dsport"] = port(extra["sport"]).to_numpy(), port(extra["dsport"]).to_numpy()
    data["session"] = np.where(data["Stime"] < FEBRUARY_STARTS, "January", "February")
    return data


def twins(data: pd.DataFrame) -> dict:
    out = {}
    for name, fields in INPUTS.items():
        distinct = data.drop_duplicates(subset=[*fields, "attack_cat"]).copy()
        distinct["vector"] = vectors(distinct, fields)
        shared = distinct.groupby("vector")["attack_cat"].transform("nunique") > 1
        out[name] = {c: {"distinct": int((distinct.attack_cat == c).sum()), "twins": int((shared & (distinct.attack_cat == c)).sum()),
                         "twin_share": round(float(shared[distinct.attack_cat == c].mean()), 4)} for c in sorted(distinct.attack_cat.unique())}
    return out


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    data = load()
    summary = {"experiment": "minority_ports_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "records": int(len(data)), "dsport_missing": int((data.dsport < 0).sum()), "twins": twins(data)}
    print("twins done", round(time.perf_counter() - started), flush=True)
    data = data.drop_duplicates(subset=["session", *FIELDS42, "dsport", "sport", "attack_cat"]).reset_index(drop=True)
    data["vector"] = vectors(data, FIELDS42)
    classes = sorted(data["attack_cat"].unique())
    rng = np.random.default_rng(SEED)
    verdict = []
    for target, other in (("February", "January"), ("January", "February")):
        t, s = data[data.session == target], data[data.session == other]
        train = pd.concat([s[s.attack_cat == c].sample(n=min(CAP, int((s.attack_cat == c).sum())), random_state=SEED) for c in classes])
        test = t[~t["vector"].isin(set(s["vector"]))]
        truth = test["attack_cat"].to_numpy()
        block, predictions = {"test_session": target, "training_records": int(len(train)), "test_records": int(len(test)),
                              "test_by_category": pd.Series(truth).value_counts().to_dict(), "inputs": {}}, {}
        for name, fields in INPUTS.items():
            model = forest(TEXT, "balanced_subsample").fit(train[fields], train["attack_cat"])
            predicted = predictions[name] = model.predict(test[fields])
            recall = {c: round(float((predicted[truth == c] == c).mean()), 4) for c in classes}
            f1 = dict(zip(classes, np.round(f1_score(truth, predicted, labels=classes, average=None, zero_division=0), 4).tolist()))
            block["inputs"][name] = {"macro_f1": round(float(np.mean(list(f1.values()))), 4), "recall": recall, "f1": f1,
                                     "mean_recall_six_smallest": round(float(np.mean([recall[c] for c in SMALL])), 4)}
            print(target, name, block["inputs"][name]["macro_f1"], block["inputs"][name]["mean_recall_six_smallest"], flush=True)
        code = {c: i for i, c in enumerate(classes)}
        k = len(classes)
        y = np.vectorize(code.get)(truth)
        base = np.vectorize(code.get)(predictions["fields_42"])

        def macro(confusion: np.ndarray) -> float:
            hit, said, real = np.diag(confusion), confusion.sum(axis=0), confusion.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                return float(np.where(hit > 0, 2 * hit / (said + real), 0.0).mean())

        for name in ("fields_42_dsport", "fields_42_dsport_sport"):
            other_pred = np.vectorize(code.get)(predictions[name])
            joint = {c: np.bincount(other_pred[y == c] * k + base[y == c], minlength=k * k) for c in range(k) if (y == c).any()}
            gains = []
            for _ in range(DRAWS):
                with_ports, without = np.zeros((k, k)), np.zeros((k, k))
                for c, counts in joint.items():
                    drawn = rng.multinomial(counts.sum(), counts / counts.sum()).reshape(k, k)
                    with_ports[c], without[c] = drawn.sum(axis=1), drawn.sum(axis=0)
                gains.append(macro(with_ports) - macro(without))
            block[f"macro_f1_{name}_minus_fields_42"] = {"mean": round(float(np.mean(gains)), 4),
                                                         "ci95": np.round(np.percentile(gains, [2.5, 97.5]), 4).tolist()}
        gain = block["macro_f1_fields_42_dsport_minus_fields_42"]
        verdict.append(gain["ci95"][0] > 0 and block["inputs"]["fields_42_dsport"]["mean_recall_six_smallest"]
                       > block["inputs"]["fields_42"]["mean_recall_six_smallest"])
        summary[f"test_{target}"] = block
    summary["ports_help_the_minority_categories_by_the_rule"] = bool(all(verdict))
    summary["seconds"] = round(time.perf_counter() - started, 1)
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1))


if __name__ == "__main__":
    main()
