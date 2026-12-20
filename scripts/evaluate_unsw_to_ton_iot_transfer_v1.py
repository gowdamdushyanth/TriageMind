"""Cross-dataset transfer: UNSW-NB15 (train) -> ToN-IoT network data (test), binary attack vs normal.

Synopsis section 25: train the principal classifier on UNSW-NB15, evaluate compatible tasks on
ToN-IoT, do not force incompatible label spaces together, report performance change and failure
patterns. Only the binary label is used (UNSW 'label', ToN-IoT 'label'); attack taxonomies differ.

Field mapping (UNSW-NB15 Argus -> ToN-IoT Zeek), checked on the data before any row was scored:
  dur    -> duration       seconds in both
  spkts  -> src_pkts       packets from the source
  dpkts  -> dst_pkts       packets from the destination
  sbytes -> src_ip_bytes   whole-packet bytes: in ToN-IoT, src_ip_bytes - src_bytes is 40-60 bytes per
                           TCP packet and 28 per UDP packet (IP + transport headers), so src_bytes is
                           payload only; UNSW sbytes is >= 43 bytes per TCP packet, i.e. includes headers
  dbytes -> dst_ip_bytes   as above, destination direction
  proto  -> proto          same protocol names (tcp, udp, icmp)
  service-> service        same Zeek-style names ('-', dns, http, ftp, ssl, ...); unseen values ignored
Not mapped: UNSW 'state' (Argus FIN/INT/CON...) vs ToN-IoT 'conn_state' (Zeek SF/S0/REJ...): different
vocabularies with no one-to-one correspondence.

Model: the same RF as the BoT-IoT transfer (200 trees, min_samples_leaf=2, class_weight=balanced,
seed 42), fitted on the official UNSW-NB15 training file; no tuning on ToN-IoT.
References: the same model on the official UNSW-NB15 test file, and the same 7 fields trained and
tested within ToN-IoT (5-fold StratifiedGroupKFold by source IP), to show whether the fields carry
signal inside ToN-IoT.

Output: results/cross_dataset_ton_iot_transfer_v1/metrics.json (refuses to overwrite).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
UNSW_TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
UNSW_TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
TON = ROOT / "data/datasets/ton_iot/train_test_network.csv"
OUTPUT = ROOT / "results/cross_dataset_ton_iot_transfer_v1"
MAPPING = {"dur": "duration", "spkts": "src_pkts", "dpkts": "dst_pkts", "sbytes": "src_ip_bytes",
           "dbytes": "dst_ip_bytes", "proto": "proto", "service": "service"}
FIELDS = list(MAPPING)
CATEGORICAL = ["proto", "service"]
NUMERIC = [f for f in FIELDS if f not in CATEGORICAL]
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_model() -> Pipeline:
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)], remainder="passthrough")
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    return Pipeline([("pre", pre), ("rf", rf)])


def binary_metrics(y: np.ndarray, score: np.ndarray) -> dict:
    pred = (score >= 0.5).astype(int)
    return {
        "n": int(len(y)), "normal": int((y == 0).sum()), "attack": int((y == 1).sum()),
        "recall_normal": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "recall_attack": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc_attack": float(average_precision_score(y, score)),
        "confusion_rows_true_0_1": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    start = time.perf_counter()
    train = pd.read_csv(UNSW_TRAIN, usecols=[*FIELDS, "label"], low_memory=False)
    test = pd.read_csv(UNSW_TEST, usecols=[*FIELDS, "label"], low_memory=False)
    ton_raw = pd.read_csv(TON, usecols=[*MAPPING.values(), "src_ip", "label", "type"], low_memory=False)
    ton = ton_raw.rename(columns={v: k for k, v in MAPPING.items()})
    for frame in (train, test, ton):
        for c in CATEGORICAL:
            frame[c] = frame[c].astype(str)
    for c in NUMERIC:
        ton[c] = pd.to_numeric(ton[c], errors="coerce")
    invalid = int(ton[FIELDS].isna().any(axis=1).sum())
    ton = ton.dropna(subset=FIELDS).reset_index(drop=True)
    y_ton = ton["label"].astype(int).to_numpy()

    model = build_model().fit(train[FIELDS], train["label"].astype(int))
    within_unsw = binary_metrics(test["label"].astype(int).to_numpy(), model.predict_proba(test[FIELDS])[:, 1])
    score = model.predict_proba(ton[FIELDS])[:, 1]
    transfer = binary_metrics(y_ton, score)
    dedup_mask = ~ton.duplicated(subset=[*FIELDS, "label"])
    transfer_dedup = binary_metrics(y_ton[dedup_mask.to_numpy()], score[dedup_mask.to_numpy()])

    # Within-ToN-IoT reference with the same 7 fields (grouped by source IP, as results/ton_iot_grouped).
    oof = np.zeros(len(ton))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train_idx, test_idx in splitter.split(ton[FIELDS], y_ton, groups=ton["src_ip"].astype(str)):
        fold_model = build_model().fit(ton.loc[train_idx, FIELDS], y_ton[train_idx])
        oof[test_idx] = fold_model.predict_proba(ton.loc[test_idx, FIELDS])[:, 1]
    within_ton = binary_metrics(y_ton, oof)

    # Failure patterns: per ToN-IoT attack type, and the direction of each numeric field in each dataset.
    per_type = {}
    for attack_type in sorted(ton.loc[y_ton == 1, "type"].unique()):
        sel = ((y_ton == 0) | (ton["type"] == attack_type)).to_numpy()
        per_type[attack_type] = {"n_attack": int((ton["type"] == attack_type).sum()),
                                 "roc_auc_vs_normal": float(roc_auc_score(y_ton[sel], score[sel])),
                                 "share_flagged_attack": float((score[(ton["type"] == attack_type).to_numpy()] >= 0.5).mean())}
    direction = {c: {"unsw_train_auc_larger_means_attack": float(roc_auc_score(train["label"], train[c])),
                     "ton_iot_auc_larger_means_attack": float(roc_auc_score(y_ton, ton[c]))} for c in NUMERIC}
    medians = {c: {"unsw_normal": float(train.loc[train.label == 0, c].median()), "unsw_attack": float(train.loc[train.label == 1, c].median()),
                   "ton_normal": float(ton.loc[y_ton == 0, c].median()), "ton_attack": float(ton.loc[y_ton == 1, c].median())}
               for c in NUMERIC}

    OUTPUT.mkdir(parents=True)
    summary = {
        "experiment_id": "unsw_to_ton_iot_binary_transfer_v1",
        "status": "executed",
        "field_mapping_unsw_to_ton_iot": MAPPING,
        "mapping_evidence": ("ToN-IoT src_ip_bytes - src_bytes = 40-60 bytes per TCP packet and 28 per UDP packet "
                             "(header sizes), so *_ip_bytes count whole packets; UNSW sbytes >= 43 bytes per TCP packet, "
                             "so it includes headers. Durations are seconds in both. Checked on the data before scoring."),
        "not_mapped": {"state/conn_state": "Argus and Zeek connection-state codes have no one-to-one correspondence"},
        "label_task": "binary attack vs normal; attack taxonomies are not mapped",
        "model": "RF 200 trees, min_samples_leaf=2, class_weight=balanced, seed 42; fitted on the UNSW-NB15 training file; no tuning on ToN-IoT",
        "within_dataset_unsw_official_test": within_unsw,
        "transfer_ton_iot_all_rows": transfer,
        "transfer_ton_iot_deduplicated_rows": transfer_dedup,
        "within_ton_iot_same_fields_grouped_5fold_by_src_ip": within_ton,
        "transfer_by_ton_iot_attack_type": per_type,
        "field_direction_univariate_auc": direction,
        "field_medians": medians,
        "ton_iot_rows_dropped_non_numeric": invalid,
        "sources_sha256": {"unsw_train": sha256(UNSW_TRAIN), "unsw_test": sha256(UNSW_TEST), "ton_iot_network": sha256(TON)},
        "runtime_seconds": round(time.perf_counter() - start, 1),
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for key in ("within_dataset_unsw_official_test", "transfer_ton_iot_all_rows", "within_ton_iot_same_fields_grouped_5fold_by_src_ip"):
        m = summary[key]
        print(f"{key}: balanced accuracy {m['balanced_accuracy']:.3f}, ROC-AUC {m['roc_auc']:.3f}, "
              f"recall normal {m['recall_normal']:.3f}, recall attack {m['recall_attack']:.3f}")
    print(json.dumps(per_type, indent=1))
    print(json.dumps(direction, indent=1))


if __name__ == "__main__":
    sys.exit(main())
