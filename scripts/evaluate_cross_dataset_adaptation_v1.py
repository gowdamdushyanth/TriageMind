"""Cross-dataset transfer on shared flow fields: why zero-shot transfer fails and what adaptation recovers.

Synopsis section 25 asks for training on UNSW-NB15, evaluation on compatible ToN-IoT / BoT-IoT tasks, and a
report of the performance change and failure patterns. results/failure_analysis_v1 and
results/cross_dataset_ton_iot_transfer_v1 showed that a UNSW-NB15 model ranks the other datasets' traffic
worse than chance (ROC-AUC 0.37 on BoT-IoT, 0.23 on ToN-IoT) because the shared fields point the opposite
way: in UNSW-NB15 longer, larger, two-way flows are mostly normal, in BoT-IoT and ToN-IoT mostly attacks.
This script measures what can and cannot be recovered.

Datasets (binary normal/attack), each de-duplicated on (shared fields, label):
  UNSW-NB15  official training + testing files
  ToN-IoT    train_test_network.csv (fields mapped as in scripts/evaluate_unsw_to_ton_iot_transfer_v1.py)
  BoT-IoT    every normal record and 1 in 256 attack records chosen by a hash of pkSeqID
             (loader shared with scripts/analyze_transfer_and_unsw_errors_v1.py; cached under data/derived/)
Shared fields: protocol, duration, packets and bytes in each direction.

All runs use the same Random Forest (200 trees, min_samples_leaf 2, balanced class weights, seed 42).
  zero_shot       train on one dataset, test on another (6 directions)
  leave_one_out   train on the other two datasets, test on the third
  rank            the two above after replacing each numeric field by its percentile within its own
                  dataset (uses no labels; removes scale and unit differences, not opposite directions)
  few_shot        k labelled target flows (k/2 normal + k/2 attack; k = 50, 200, 1000; 3 seeds) added to the
                  two source datasets, tested on the remaining target flows; compared with the same k
                  target flows used alone
Each source is subsampled to at most 100,000 flows (stratified, seed 42) to bound run time.
  within_target_random_half   reference: train on a random half of the target, test on the other half
                  (not grouped, so optimistic)
Metrics: ROC-AUC (threshold-free) and balanced accuracy at probability 0.5.

Output: results/cross_dataset_adaptation_v1/summary.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

UNSW = [ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv", ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"]
TON = ROOT / "data/datasets/ton_iot/train_test_network.csv"
TON_MAP = {"dur": "duration", "proto": "proto", "spkts": "src_pkts", "dpkts": "dst_pkts", "sbytes": "src_ip_bytes",
           "dbytes": "dst_ip_bytes"}
BOT_CACHE = ROOT / "data/derived/bot_iot_shared_fields_sample_v1.parquet"
OUT = ROOT / "results/cross_dataset_adaptation_v1"
NUMERIC = ["dur", "spkts", "dpkts", "sbytes", "dbytes"]
FIELDS = ["proto", *NUMERIC]
SOURCE_CAP, SEED, SHOTS, SHOT_SEEDS = 100_000, 42, (50, 200, 1000), (1, 2, 3)


def model() -> Pipeline:
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["proto"])], remainder="passthrough")
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)
    return Pipeline([("pre", pre), ("rf", rf)])


def clean(frame: pd.DataFrame, label: pd.Series) -> pd.DataFrame:
    frame = frame[FIELDS].copy()
    frame["proto"] = frame["proto"].astype(str).str.strip().str.lower()
    for c in NUMERIC:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    frame["label"] = label.astype(int).to_numpy()
    frame = frame.dropna().drop_duplicates().reset_index(drop=True)
    return frame


def load() -> dict[str, pd.DataFrame]:
    unsw = pd.concat([pd.read_csv(p, usecols=[*FIELDS, "label"], low_memory=False) for p in UNSW], ignore_index=True)
    ton = pd.read_csv(TON, usecols=[*TON_MAP.values(), "label"], low_memory=False).rename(columns={v: k for k, v in TON_MAP.items()})
    if BOT_CACHE.exists():
        bot = pd.read_parquet(BOT_CACHE)
    else:
        from analyze_transfer_and_unsw_errors_v1 import load_bot_iot

        print("reading BoT-IoT raw.zip (several minutes; cached afterwards)...", flush=True)
        bot = load_bot_iot()
        BOT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        bot.to_parquet(BOT_CACHE, index=False)
    return {"UNSW-NB15": clean(unsw, unsw["label"]), "ToN-IoT": clean(ton, ton["label"]),
            "BoT-IoT": clean(bot, bot["attack"])}


def ranked(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    out = {}
    for name, frame in data.items():
        frame = frame.copy()
        for c in NUMERIC:
            frame[c] = frame[c].rank(pct=True)
        out[name] = frame
    return out


def cap(frame: pd.DataFrame) -> pd.DataFrame:
    if len(frame) <= SOURCE_CAP:
        return frame
    share = SOURCE_CAP / len(frame)
    return frame.groupby("label", group_keys=False).sample(frac=share, random_state=SEED)


def score(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    fitted = model().fit(train[FIELDS], train["label"])
    p = fitted.predict_proba(test[FIELDS])[:, 1]
    y = test["label"].to_numpy()
    return {"roc_auc": float(roc_auc_score(y, p)), "balanced_accuracy": float(balanced_accuracy_score(y, p >= 0.5)),
            "train_rows": int(len(train)), "test_rows": int(len(test))}


def shots(frame: pd.DataFrame, k: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    picked = frame.groupby("label", group_keys=False).sample(n=k // 2, random_state=seed)
    return picked, frame.drop(index=picked.index)


def main() -> None:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    started = time.perf_counter()
    raw = load()
    names = list(raw)
    summary: dict = {"experiment": "cross_dataset_adaptation_v1", "fields": FIELDS,
                     "rows_after_dedup": {n: {"normal": int((f.label == 0).sum()), "attack": int((f.label == 1).sum())}
                                          for n, f in raw.items()},
                     "field_direction_roc_auc_larger_means_attack": {
                         n: {c: float(roc_auc_score(f["label"], f[c])) for c in NUMERIC} for n, f in raw.items()}}
    print(json.dumps(summary["rows_after_dedup"]), flush=True)
    for variant, data in (("raw", raw), ("rank", ranked(raw))):
        block = {"zero_shot": {}, "leave_one_out": {}, "within_target_random_half": {}}
        for target in names:
            for source in names:
                if source != target:
                    block["zero_shot"][f"{source} -> {target}"] = score(cap(data[source]), data[target])
            others = [cap(data[n]) for n in names if n != target]
            block["leave_one_out"][f"others -> {target}"] = score(pd.concat(others, ignore_index=True), data[target])
            half = data[target].sample(frac=0.5, random_state=SEED)
            block["within_target_random_half"][target] = score(cap(half), data[target].drop(index=half.index))
            print(variant, target, "zero-shot/LOO done", round(time.perf_counter() - started), "s", flush=True)
        few = {}
        for target in names:
            sources = pd.concat([cap(data[n]) for n in names if n != target], ignore_index=True)
            for k in SHOTS:
                runs = {"with_sources": [], "target_only": []}
                for seed in SHOT_SEEDS:
                    picked, rest = shots(data[target], k, seed)
                    runs["with_sources"].append(score(pd.concat([sources, picked], ignore_index=True), rest)["roc_auc"])
                    runs["target_only"].append(score(picked, rest)["roc_auc"])
                few[f"{target} k={k}"] = {m: {"roc_auc_mean": float(np.mean(v)), "roc_auc_by_seed": v} for m, v in runs.items()}
            print(variant, target, "few-shot done", round(time.perf_counter() - started), "s", flush=True)
        block["few_shot"] = few
        summary[variant] = block
    summary["runtime_seconds"] = round(time.perf_counter() - started, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for variant in ("raw", "rank"):
        print(f"\n[{variant}] ROC-AUC")
        for key, m in {**summary[variant]["zero_shot"], **summary[variant]["leave_one_out"]}.items():
            print(f"  {key:28s} {m['roc_auc']:.3f}  (balanced accuracy {m['balanced_accuracy']:.3f})")
        for key, m in summary[variant]["within_target_random_half"].items():
            print(f"  within {key:21s} {m['roc_auc']:.3f}")
        for key, m in summary[variant]["few_shot"].items():
            print(f"  few-shot {key:19s} with sources {m['with_sources']['roc_auc_mean']:.3f} | "
                  f"target only {m['target_only']['roc_auc_mean']:.3f}")
    print("saved", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
