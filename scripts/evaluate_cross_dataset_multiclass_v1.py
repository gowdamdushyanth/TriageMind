"""Cross-dataset test beyond attack against normal: the categories that UNSW-NB15 and ToN-IoT share (22 Dec 2026).

Asked by the project guide (point 47). The earlier test (scripts/evaluate_cross_dataset_adaptation_v1.py) separated only
attack from normal traffic, because the category lists differ. Four categories have the same meaning in both datasets:
  Normal          UNSW-NB15 Normal          ToN-IoT normal
  DoS             UNSW-NB15 DoS             ToN-IoT dos and ddos
  Reconnaissance  UNSW-NB15 Reconnaissance  ToN-IoT scanning
  Backdoor        UNSW-NB15 Backdoor        ToN-IoT backdoor
The other categories (Exploits, Fuzzers, Generic, ... and injection, password, ransomware, xss, mitm) have no counterpart
and are left out. Fields: the six shared fields of the earlier test (protocol, duration, packets and bytes in each
direction), mapped in the same way; each dataset is de-duplicated on (fields, category).

Runs (Random Forest, 200 trees, at least 2 flows per leaf, balanced class weights, seed 42)
  unsw_reference    UNSW-NB15 official training file -> official test file (what the six fields allow on one network)
  zero_shot         all UNSW-NB15 flows -> all ToN-IoT flows, no ToN-IoT label used
  zero_shot_rank    the same after each numeric field is replaced by its percentile within its own dataset (no labels)
  few_shot          k labelled ToN-IoT flows per category (k = 25, 100, 500; seeds 1, 2, 3), with and without the UNSW-NB15
                    flows, tested on the remaining ToN-IoT flows
  ton_reference     a random half of ToN-IoT -> the other half (not grouped, so optimistic)
Measures: macro-F1 over the four categories, recall per category and the confusion matrix (rows = truth).
The severity model and the technique mapping cannot be tested here: the severity model needs 42 UNSW-NB15 fields that
ToN-IoT does not have and no ToN-IoT alert has a human severity rating; the mapping was tested on UWF-ZeekData (Section 5.3).

Usage: python scripts/evaluate_cross_dataset_multiclass_v1.py   -> results/cross_dataset_multiclass_v1/summary.json
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluate_cross_dataset_adaptation_v1 import FIELDS, NUMERIC, TON, TON_MAP, UNSW, model  # noqa: E402

OUT = ROOT / "results/cross_dataset_multiclass_v1"
CLASSES = ("Normal", "DoS", "Reconnaissance", "Backdoor")
UNSW_TO = {"Normal": "Normal", "DoS": "DoS", "Reconnaissance": "Reconnaissance", "Backdoor": "Backdoor"}
TON_TO = {"normal": "Normal", "dos": "DoS", "ddos": "DoS", "scanning": "Reconnaissance", "backdoor": "Backdoor"}
SHOTS, SEEDS = (25, 100, 500), (1, 2, 3)


def prepare(frame: pd.DataFrame, names: dict[str, str], column: str) -> pd.DataFrame:
    frame = frame[frame[column].isin(names)].copy()
    frame["category"] = frame[column].map(names)
    frame["proto"] = frame["proto"].astype(str).str.strip().str.lower()
    for c in NUMERIC:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame[[*FIELDS, "category"]].dropna().drop_duplicates().reset_index(drop=True)


def ranked(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for c in NUMERIC:
        frame[c] = frame[c].rank(pct=True)
    return frame


def score(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    said = model().fit(train[FIELDS], train["category"]).predict(test[FIELDS])
    truth = test["category"].to_numpy()
    return {"macro_f1": float(f1_score(truth, said, labels=list(CLASSES), average="macro", zero_division=0)),
            "recall": dict(zip(CLASSES, map(float, recall_score(truth, said, labels=list(CLASSES), average=None, zero_division=0)))),
            "confusion_rows_truth": confusion_matrix(truth, said, labels=list(CLASSES)).tolist(),
            "train_rows": int(len(train)), "test_rows": int(len(test))}


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    parts = [pd.read_csv(p, usecols=[*FIELDS, "attack_cat"], low_memory=False) for p in UNSW]
    for p in parts:
        p["attack_cat"] = p["attack_cat"].astype(str).str.strip()
    train, test = (prepare(p, UNSW_TO, "attack_cat") for p in parts)
    unsw = prepare(pd.concat(parts, ignore_index=True), UNSW_TO, "attack_cat")
    ton = pd.read_csv(TON, usecols=[*TON_MAP.values(), "type"], low_memory=False).rename(columns={v: k for k, v in TON_MAP.items()})
    ton = prepare(ton, TON_TO, "type")
    summary = {"experiment": "cross_dataset_multiclass_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "classes": CLASSES, "fields": FIELDS,
               "rows_after_dedup": {"UNSW-NB15": unsw["category"].value_counts().to_dict(), "ToN-IoT": ton["category"].value_counts().to_dict()}}
    print(json.dumps(summary["rows_after_dedup"]), flush=True)
    summary["unsw_reference"] = score(train, test)
    summary["zero_shot"] = score(unsw, ton)
    summary["zero_shot_rank"] = score(ranked(unsw), ranked(ton))
    few = {}
    for k in SHOTS:
        runs = {"ton_only": [], "with_unsw": []}
        for seed in SEEDS:
            picked = ton.groupby("category", group_keys=False).sample(n=k, random_state=seed)
            rest = ton.drop(index=picked.index)
            runs["ton_only"].append(score(picked, rest))
            runs["with_unsw"].append(score(pd.concat([unsw, picked], ignore_index=True), rest))
        few[str(k)] = {name: {"macro_f1_mean": float(np.mean([r["macro_f1"] for r in v])),
                              "macro_f1_sd": float(np.std([r["macro_f1"] for r in v])),
                              "recall_mean": {c: float(np.mean([r["recall"][c] for r in v])) for c in CLASSES}} for name, v in runs.items()}
        print(k, {n: round(v["macro_f1_mean"], 3) for n, v in few[str(k)].items()}, flush=True)
    summary["few_shot_per_category"] = few
    half = ton.sample(frac=0.5, random_state=42)
    summary["ton_reference"] = score(half, ton.drop(index=half.index))
    summary["seconds"] = round(time.perf_counter() - started, 1)
    OUT.mkdir(parents=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name in ("unsw_reference", "zero_shot", "zero_shot_rank", "ton_reference"):
        print(f"{name:16s} macro-F1 {summary[name]['macro_f1']:.3f} recall {({c: round(v, 2) for c, v in summary[name]['recall'].items()})}")


if __name__ == "__main__":
    main()
