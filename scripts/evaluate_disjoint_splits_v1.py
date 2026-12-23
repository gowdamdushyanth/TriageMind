"""Capture-, time- and host-disjoint validation (23 Dec 2026).

Asked by the project guide (point 46): perform time-disjoint, host-disjoint or capture-disjoint validation. Earlier tests drew
training and test flows at random from one capture, which the report itself calls optimistic. Three tests are made here. In
each, a model trained on the other capture, time or hosts is compared with a model trained on the same one, on exactly the
same test flows, so the difference is the price of the split. Nothing in the app is chosen or changed.

A  UNSW-NB15, all 10 categories, the 42 fields of the app, capture-disjoint
   The full records (data/datasets/unsw_nb15/full_prepared_v1.parquet) come from two capture sessions: 22-23 January 2015
   (1,087,203 records) and 18 February 2015 (1,452,844), told apart by Stime. Records are de-duplicated on (42 fields,
   category) within each session. For each test session T and other session S, with n_c = min(10,000, half of the distinct
   records of category c in T):
     same        n_c records of c drawn from T (the usual random split)
     other       n_c records of c drawn from S (all of them where S has fewer)
     other_full  up to 10,000 records of c from S: what a team would train on before the capture it must protect
   Test: the distinct records of T not drawn for "same" whose 42-field vector occurs nowhere in S and not in the "same"
   sample, so no model has seen a test vector. Model: a Random Forest like the members of the app's classifier (one-hot
   proto, service and state; 200 trees; balanced class weights per tree; seed 20261223); the full three-model classifier is
   not retrained here. Measures: macro-F1 over the 10 categories, recall per category, normal traffic kept, attacks detected
   (any attack category); a paired bootstrap of macro-F1 same minus other (1,000 draws, resampling flows within each true
   category).
B  BoT-IoT, attack against normal, six shared fields, time-disjoint
   Every normal record and 1 in 256 attack records (as in results/cross_dataset_adaptation_v1, now also with stime and saddr;
   cached under data/derived/). Ordered by stime, the earlier half and the later half of the records. Test: the later half.
C  ToN-IoT, attack against normal, six shared fields, host-disjoint
   train_test_network.csv. Its 51 source addresses are split into two groups at random (seed 20261223) within the hosts that
   mostly attack and within the others, so both groups hold both kinds. Both directions are run.
   For B and C, as in the report's few-shot test (k = 50, 200, 1,000 labelled flows of the network to protect, k/2 normal and
   k/2 attack, 3 seeds, Random Forest alone on these flows, ROC-AUC): "disjoint" draws the labels from the other half or host
   group, "same" draws them from the test half or group (the earlier random draw). Both are scored on the same flows: the
   test half or group, de-duplicated, without any vector of the other half or group and without the "same" labels.

Usage: python -I scripts/evaluate_disjoint_splits_v1.py   -> results/disjoint_splits_v1/summary.json
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/datasets/unsw_nb15/full_prepared_v1.parquet"
BOT_RAW = ROOT / "data/datasets/bot_iot/raw.zip"
BOT_CACHE = ROOT / "data/derived/bot_iot_shared_fields_time_v1.parquet"
TON = ROOT / "data/datasets/ton_iot/train_test_network.csv"
TON_MAP = {"dur": "duration", "proto": "proto", "spkts": "src_pkts", "dpkts": "dst_pkts", "sbytes": "src_ip_bytes", "dbytes": "dst_ip_bytes"}
OUT = ROOT / "results/disjoint_splits_v1"
SEED, CAP, DRAWS, SHOTS, SHOT_SEEDS = 20261223, 10_000, 1000, (50, 200, 1000), (1, 2, 3)
FIELDS42 = ["dur", "proto", "service", "state", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl", "sload", "dload", "sloss",
            "dloss", "sinpkt", "dinpkt", "sjit", "djit", "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean", "dmean",
            "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
            "ct_dst_src_ltm", "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst", "is_sm_ips_ports"]
TEXT = ["proto", "service", "state"]
SIX = ["proto", "dur", "spkts", "dpkts", "sbytes", "dbytes"]
FEBRUARY_STARTS = 1_423_000_000  # 3 Feb 2015: between the two capture sessions


def forest(text: list[str], classes_balanced: str) -> Pipeline:
    pre = ColumnTransformer([("text", OneHotEncoder(handle_unknown="ignore"), text)], remainder="passthrough")
    return Pipeline([("pre", pre), ("rf", RandomForestClassifier(n_estimators=200, class_weight=classes_balanced, random_state=SEED,
                                                                 n_jobs=-1))])


def vectors(frame: pd.DataFrame, fields: list[str]) -> pd.Series:
    return pd.util.hash_pandas_object(frame[fields], index=False)


# ---------------------------------------------------------------------------------------------------------------- part A
def part_a() -> dict:
    data = pd.read_parquet(FULL, columns=[*FIELDS42, "attack_cat", "Stime"])
    data["session"] = np.where(data["Stime"] < FEBRUARY_STARTS, "January", "February")
    data["vector"] = vectors(data, FIELDS42)
    data = data.drop_duplicates(subset=["session", "vector", "attack_cat"]).reset_index(drop=True)
    classes = sorted(data["attack_cat"].unique())
    out = {"distinct_records": pd.crosstab(data["attack_cat"], data["session"]).to_dict()}
    rng = np.random.default_rng(SEED)
    for target, other in (("February", "January"), ("January", "February")):
        t, s = data[data["session"] == target], data[data["session"] == other]
        counts = {c: int(min(CAP, (t["attack_cat"] == c).sum() // 2)) for c in classes}

        def draw(frame: pd.DataFrame, sizes: dict) -> pd.DataFrame:
            parts = []
            for c in classes:
                rows = frame.index[frame["attack_cat"] == c].to_numpy()
                parts.append(rng.choice(rows, size=min(sizes[c], len(rows)), replace=False))
            return frame.loc[np.concatenate(parts)]

        same = draw(t, counts)
        trains = {"same": same, "other": draw(s, counts), "other_full": draw(s, {c: CAP for c in classes})}
        test = t.drop(index=same.index)
        before = len(test)
        test = test[~test["vector"].isin(set(s["vector"])) & ~test["vector"].isin(set(same["vector"]))]
        truth = test["attack_cat"].to_numpy()
        predictions, block = {}, {"test_session": target, "trained_on_other": other, "test_records": int(len(test)),
                                  "test_records_removed_as_seen": int(before - len(test)),
                                  "test_by_category": pd.Series(truth).value_counts().to_dict(), "models": {}}
        for name, train in trains.items():
            started = time.perf_counter()
            model = forest(TEXT, "balanced_subsample").fit(train[FIELDS42], train["attack_cat"])
            predicted = model.predict(test[FIELDS42])
            predictions[name] = predicted
            recall = {c: round(float((predicted[truth == c] == c).mean()), 4) for c in classes if (truth == c).any()}
            block["models"][name] = {
                "training_records": int(len(train)), "training_by_category": train["attack_cat"].value_counts().to_dict(),
                "macro_f1": round(float(f1_score(truth, predicted, labels=classes, average="macro", zero_division=0)), 4),
                "recall": recall, "normal_kept": recall.get("Normal"),
                "attacks_detected": round(float((predicted[truth != "Normal"] != "Normal").mean()), 4),
                "seconds": round(time.perf_counter() - started, 1)}
            print("A", target, name, block["models"][name]["macro_f1"], flush=True)
        # Paired bootstrap of macro-F1 (same minus other): resample flows within each true category. Drawing n_c flows with
        # replacement from category c is the same as one multinomial draw over its (same, other) prediction pairs.
        code = {c: i for i, c in enumerate(classes)}
        y, a, b = (np.vectorize(code.get)(v) for v in (truth, predictions["same"], predictions["other"]))
        k = len(classes)
        joint = {c: np.bincount(a[y == c] * k + b[y == c], minlength=k * k) for c in range(k) if (y == c).any()}

        def macro(confusion: np.ndarray) -> float:
            hit, said, real = np.diag(confusion), confusion.sum(axis=0), confusion.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                f1 = np.where(hit > 0, 2 * hit / (said + real), 0.0)
            return float(f1.mean())

        gains = []
        for _ in range(DRAWS):
            same_cm, other_cm = np.zeros((k, k)), np.zeros((k, k))
            for c, counts in joint.items():
                drawn = rng.multinomial(counts.sum(), counts / counts.sum()).reshape(k, k)
                same_cm[c], other_cm[c] = drawn.sum(axis=1), drawn.sum(axis=0)
            gains.append(macro(same_cm) - macro(other_cm))
        check = np.zeros((k, k))
        for c, counts in joint.items():
            check[c] = counts.reshape(k, k).sum(axis=1)
        if abs(macro(check) - block["models"]["same"]["macro_f1"]) > 1e-3:
            raise SystemExit("The bootstrap's macro-F1 does not match scikit-learn's")
        block["macro_f1_same_minus_other"] = {"mean": round(float(np.mean(gains)), 4),
                                              "ci95": np.round(np.percentile(gains, [2.5, 97.5]), 4).tolist()}
        out[f"test_{target}"] = block
    return out


# ------------------------------------------------------------------------------------------------------------- parts B, C
def binary_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["proto"] = frame["proto"].astype(str).str.strip().str.lower()
    for c in SIX[1:]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame = frame.dropna(subset=SIX)
    frame["vector"] = vectors(frame, [*SIX, "label"])
    return frame


def few_shot(pool: pd.DataFrame, group: pd.DataFrame) -> dict:
    """pool: the other half or host group (labels for "disjoint"); group: the half or group to protect."""
    pool = pool.drop_duplicates(subset="vector")
    group = group.drop_duplicates(subset="vector")
    base = group[~group["vector"].isin(set(pool["vector"]))]
    result = {"pool_flows": {"normal": int((pool.label == 0).sum()), "attack": int((pool.label == 1).sum())},
              "test_flows_before_labels": {"normal": int((base.label == 0).sum()), "attack": int((base.label == 1).sum())}}
    for k in SHOTS:
        if min((pool.label == 0).sum(), (pool.label == 1).sum(), (base.label == 0).sum() - k, (base.label == 1).sum() - k) < k // 2:
            result[f"k={k}"] = "skipped: too few flows of one kind"
            continue
        runs = {"disjoint": [], "same": []}
        for seed in SHOT_SEEDS:
            same = base.groupby("label", group_keys=False).sample(n=k // 2, random_state=seed)
            disjoint = pool.groupby("label", group_keys=False).sample(n=k // 2, random_state=seed)
            test = base.drop(index=same.index)
            for name, labels in (("same", same), ("disjoint", disjoint)):
                model = forest(["proto"], "balanced").fit(labels[SIX], labels["label"])
                runs[name].append(float(roc_auc_score(test["label"], model.predict_proba(test[SIX])[:, 1])))
        result[f"k={k}"] = {name: {"roc_auc_mean": round(float(np.mean(v)), 4), "by_seed": np.round(v, 4).tolist()} for name, v in runs.items()}
    return result


def load_bot_iot() -> pd.DataFrame:
    if BOT_CACHE.exists():
        return pd.read_parquet(BOT_CACHE)
    keep = []
    with zipfile.ZipFile(BOT_RAW) as archive:
        header = next(n for n in archive.namelist() if n.endswith("Feature_Names.csv"))
        with archive.open(header) as stream:
            columns = [c.strip() for c in next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8")))]
        members = sorted((n for n in archive.namelist() if "UNSW_2018_IoT_Botnet_Dataset_" in n and n.endswith(".csv")
                          and "Feature_Names" not in n), key=lambda n: int(Path(n).stem.rsplit("_", 1)[1]))
        for member in members:
            with archive.open(member) as stream:
                for chunk in pd.read_csv(stream, names=columns, usecols=["pkSeqID", "stime", "saddr", *SIX, "attack"],
                                         chunksize=500_000, low_memory=False, dtype={"proto": str, "saddr": str}):
                    attack = chunk["attack"].astype(int)
                    attacks = chunk[attack == 1]
                    first = attacks["pkSeqID"].astype(str).map(lambda v: hashlib.sha256(v.encode()).digest()[0])
                    keep += [chunk[attack == 0], attacks[first == 0]]
            print("  read", member, flush=True)
    bot = pd.concat(keep, ignore_index=True).rename(columns={"attack": "label"})
    bot["stime"] = pd.to_numeric(bot["stime"], errors="coerce")
    BOT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    bot.to_parquet(BOT_CACHE, index=False)
    return bot


def part_b() -> dict:
    bot = binary_frame(load_bot_iot()).dropna(subset=["stime"]).sort_values(["stime", "pkSeqID"], kind="mergesort").reset_index(drop=True)
    middle = len(bot) // 2
    earlier, later = bot.iloc[:middle], bot.iloc[middle:]
    out = {"records": {"normal": int((bot.label == 0).sum()), "attack_sampled": int((bot.label == 1).sum())},
           "split_time_utc": datetime.fromtimestamp(float(bot["stime"].iloc[middle]), timezone.utc).isoformat(timespec="seconds"),
           "earlier_half": {"normal": int((earlier.label == 0).sum()), "attack": int((earlier.label == 1).sum())},
           "later_half": {"normal": int((later.label == 0).sum()), "attack": int((later.label == 1).sum())}}
    out["protect_later_half_labels_from_earlier"] = few_shot(earlier, later)
    print("B done", flush=True)
    return out


def part_c() -> dict:
    ton = pd.read_csv(TON, usecols=["src_ip", *TON_MAP.values(), "label"], low_memory=False).rename(columns={v: k for k, v in TON_MAP.items()})
    ton = binary_frame(ton)
    share = ton.groupby("src_ip")["label"].mean()
    rng = np.random.default_rng(SEED)
    group = {}
    for kind in (share[share >= 0.5].index, share[share < 0.5].index):
        hosts = rng.permutation(sorted(kind))
        group |= {h: i % 2 for i, h in enumerate(hosts)}
    ton["group"] = ton["src_ip"].map(group)
    out = {"source_hosts": int(len(share)), "attacking_hosts": int((share >= 0.5).sum()),
           "groups": {g: {"hosts": int(sum(v == g for v in group.values())), "normal": int(((ton.group == g) & (ton.label == 0)).sum()),
                          "attack": int(((ton.group == g) & (ton.label == 1)).sum())} for g in (0, 1)}}
    for protect in (0, 1):
        out[f"protect_group_{protect}_labels_from_group_{1 - protect}"] = few_shot(ton[ton.group == 1 - protect], ton[ton.group == protect])
    print("C done", flush=True)
    return out


def main() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit(f"Already run: {OUT}")
    started = time.perf_counter()
    summary = {"experiment": "disjoint_splits_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__,
               "A_unsw_capture_disjoint": part_a(), "B_bot_iot_time_disjoint": part_b(), "C_ton_iot_host_disjoint": part_c(),
               "seconds": round(time.perf_counter() - started, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "plan"}, indent=1, default=int))


if __name__ == "__main__":
    main()
