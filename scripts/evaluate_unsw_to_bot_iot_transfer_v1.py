"""Cross-dataset transfer: UNSW-NB15 (train) -> BoT-IoT (test), binary attack vs normal, Argus-shared fields only.

Compatibility rationale (see docs/execution_2026_12_11/CROSS_DATASET_COMPATIBILITY_MATRIX.md):
both datasets were produced by UNSW Canberra with Argus-derived flow records, and the seven
fields below carry the same names and documented definitions in both feature descriptions.
All other UNSW-NB15 predictors are absent from BoT-IoT or differently defined and are NOT mapped.
The UNSW 10-class taxonomy is not forced onto BoT-IoT categories; only the binary label is used.

Protocol (fixed before any BoT-IoT row is scored):
* model: the principal RF configuration (200 trees, min_samples_leaf=2, class_weight=balanced, seed 42),
  fitted on the official UNSW-NB15 training file using only the shared fields; no tuning
* within-dataset reference: the same model on the official UNSW-NB15 test file
* target: every BoT-IoT Normal row plus a deterministic SHA-256(pkSeqID) sample of attack rows
* metrics: per-class recall, balanced accuracy, ROC-AUC (prevalence-independent), and sample-prevalence
  precision/F1 reported with the sampling ratio

Output: results/cross_dataset_bot_iot_transfer_v1/ (refuses to overwrite).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
UNSW_TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
UNSW_TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
BOT_RAW = ROOT / "data/datasets/bot_iot/raw.zip"
OUTPUT = ROOT / "results/cross_dataset_bot_iot_transfer_v1"
SHARED = ["dur", "proto", "state", "spkts", "dpkts", "sbytes", "dbytes"]
CATEGORICAL = ["proto", "state"]
ATTACK_SAMPLE_FRACTION = 1 / 256  # keep attack rows whose SHA-256(pkSeqID) first byte == 0
SEED = 42


def build_model() -> Pipeline:
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)], remainder="passthrough")
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    return Pipeline([("pre", pre), ("rf", rf)])


def binary_metrics(y_true: np.ndarray, score: np.ndarray) -> dict:
    pred = (score >= 0.5).astype(int)
    out = {
        "n": int(len(y_true)), "normal": int((y_true == 0).sum()), "attack": int((y_true == 1).sum()),
        "recall_normal": float(recall_score(y_true, pred, pos_label=0, zero_division=0)),
        "recall_attack": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision_attack_at_sample_prevalence": float(precision_score(y_true, pred, zero_division=0)),
        "macro_f1_at_sample_prevalence": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "confusion_rows_true_0_1": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }
    out["roc_auc"] = float(roc_auc_score(y_true, score)) if len(set(y_true)) == 2 else None
    return out


def load_bot_iot_sample() -> tuple[pd.DataFrame, dict]:
    stats = {"rows_scanned": 0, "normal_rows": 0, "attack_rows_total": 0, "attack_rows_kept": 0, "shards": 0}
    keep = []
    with zipfile.ZipFile(BOT_RAW) as archive:
        header_member = next(n for n in archive.namelist() if n.endswith("Feature_Names.csv"))
        with archive.open(header_member) as stream:
            columns = [c.strip() for c in next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8")))]
        members = sorted((n for n in archive.namelist() if "UNSW_2018_IoT_Botnet_Dataset_" in n and n.endswith(".csv")
                          and "Feature_Names" not in n), key=lambda n: int(Path(n).stem.rsplit("_", 1)[1]))
        usecols = ["pkSeqID", *SHARED, "attack"]
        for member in members:
            stats["shards"] += 1
            with archive.open(member) as stream:
                for chunk in pd.read_csv(stream, names=columns, usecols=usecols, chunksize=500_000, low_memory=False,
                                         dtype={"proto": str, "state": str}):
                    stats["rows_scanned"] += len(chunk)
                    attack = chunk["attack"].astype(int)
                    normal = chunk[attack == 0]
                    attacks = chunk[attack == 1]
                    stats["normal_rows"] += len(normal)
                    stats["attack_rows_total"] += len(attacks)
                    first_byte = attacks["pkSeqID"].astype(str).map(lambda v: hashlib.sha256(v.encode()).digest()[0])
                    sampled = attacks[first_byte == 0]
                    stats["attack_rows_kept"] += len(sampled)
                    keep += [normal, sampled]
    frame = pd.concat(keep, ignore_index=True)
    return frame, stats


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    start = time.perf_counter()
    train = pd.read_csv(UNSW_TRAIN, usecols=[*SHARED, "label"], low_memory=False)
    test = pd.read_csv(UNSW_TEST, usecols=[*SHARED, "label"], low_memory=False)
    model = build_model().fit(train[SHARED], train["label"].astype(int))
    unsw_score = model.predict_proba(test[SHARED])[:, 1]
    within = binary_metrics(test["label"].astype(int).to_numpy(), unsw_score)

    bot, stats = load_bot_iot_sample()
    for column in ("dur", "spkts", "dpkts", "sbytes", "dbytes"):
        bot[column] = pd.to_numeric(bot[column], errors="coerce")
    invalid = int(bot[SHARED].isna().any(axis=1).sum())
    bot = bot.dropna(subset=SHARED)
    bot_score = model.predict_proba(bot[SHARED])[:, 1]
    transfer = binary_metrics(bot["attack"].astype(int).to_numpy(), bot_score)

    vocab = {c: {"unsw_train": sorted(train[c].astype(str).unique().tolist())[:60],
                 "bot_iot_sample": sorted(bot[c].astype(str).unique().tolist())[:60],
                 "bot_iot_values_unseen_in_unsw_train": sorted(set(bot[c].astype(str)) - set(train[c].astype(str)))}
             for c in CATEGORICAL}
    OUTPUT.mkdir(parents=True)
    summary = {
        "experiment_id": "unsw_to_bot_iot_binary_transfer_v1",
        "status": "executed",
        "shared_fields": SHARED,
        "label_task": "binary attack vs normal (UNSW 'label'; BoT-IoT 'attack')",
        "model": "RF 200 trees, min_samples_leaf=2, class_weight=balanced, seed 42; no tuning",
        "within_dataset_unsw_official_test": within,
        "transfer_bot_iot": transfer,
        "bot_iot_sampling": {**stats, "attack_sample_rule": "SHA-256(pkSeqID) first byte == 0 (~1/256)",
                             "rows_dropped_non_numeric": invalid},
        "categorical_vocabulary": vocab,
        "interpretation_guardrails": [
            "Balanced accuracy, per-class recall and ROC-AUC do not depend on the attack sampling ratio; precision and F1 do.",
            "BoT-IoT Normal traffic is a few thousand rows; normal-class recall has wide uncertainty.",
            "Seven shared fields carry far less information than the 42 UNSW predictors; this is a lower bound on transferable signal, not the principal model.",
        ],
        "sources_sha256": {"unsw_train": hashlib.sha256(UNSW_TRAIN.read_bytes()).hexdigest(),
                           "unsw_test": hashlib.sha256(UNSW_TEST.read_bytes()).hexdigest()},
        "runtime_seconds": round(time.perf_counter() - start, 1),
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("within_dataset_unsw_official_test", "transfer_bot_iot", "bot_iot_sampling")}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
