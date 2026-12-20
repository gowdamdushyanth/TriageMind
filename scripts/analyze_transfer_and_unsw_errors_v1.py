"""Failure analysis for two results that look poor, to show what causes them (read-only; nothing is tuned).

1. UNSW-NB15 -> BoT-IoT transfer (results/cross_dataset_bot_iot_transfer_v1, ROC-AUC 0.37):
   * can the same 7 shared fields separate BoT-IoT Normal from attacks inside BoT-IoT? (50/50 stratified)
   * does each field point the same way in both datasets? (univariate ROC-AUC, medians)
   * transfer ROC-AUC per BoT-IoT attack category
   The BoT-IoT rows are drawn with the same rule as the transfer run (every Normal row, attack rows whose
   SHA-256(pkSeqID) starts with byte 0).

2. UNSW-NB15 official test (results/unsw_nb15_multiclass): why are about 40% of Normal flows predicted as
   attacks by the saved Random Forest (models/unsw_nb15_multiclass/random_forest.joblib)?
   * which classes they are predicted as, and their TTL profile (sttl/dttl) against training classes
   * for those flows, the label mix of training rows with the same 7-field pattern
     (sttl, dttl, proto, service, state, spkts, dpkts)

Output: results/failure_analysis_v1/summary.json (refuses to overwrite). About 5 minutes (BoT-IoT archive scan).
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

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
UNSW_TRAIN = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
UNSW_TEST = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"
BOT_RAW = ROOT / "data/datasets/bot_iot/raw.zip"
RF_MODEL = ROOT / "models/unsw_nb15_multiclass/random_forest.joblib"
OUTPUT = ROOT / "results/failure_analysis_v1"
SHARED = ["dur", "proto", "state", "spkts", "dpkts", "sbytes", "dbytes"]
NUMERIC = ["dur", "spkts", "dpkts", "sbytes", "dbytes"]


def transfer_model() -> Pipeline:
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["proto", "state"])], remainder="passthrough")
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=42, n_jobs=-1)
    return Pipeline([("pre", pre), ("rf", rf)])


def load_bot_iot() -> pd.DataFrame:
    keep = []
    with zipfile.ZipFile(BOT_RAW) as archive:
        header = next(n for n in archive.namelist() if n.endswith("Feature_Names.csv"))
        with archive.open(header) as stream:
            columns = [c.strip() for c in next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8")))]
        members = sorted((n for n in archive.namelist() if "UNSW_2018_IoT_Botnet_Dataset_" in n and n.endswith(".csv")
                          and "Feature_Names" not in n), key=lambda n: int(Path(n).stem.rsplit("_", 1)[1]))
        for member in members:
            with archive.open(member) as stream:
                for chunk in pd.read_csv(stream, names=columns, usecols=["pkSeqID", *SHARED, "attack", "category"],
                                         chunksize=500_000, low_memory=False,
                                         dtype={"proto": str, "state": str, "category": str}):
                    attack = chunk["attack"].astype(int)
                    attacks = chunk[attack == 1]
                    first = attacks["pkSeqID"].astype(str).map(lambda v: hashlib.sha256(v.encode()).digest()[0])
                    keep += [chunk[attack == 0], attacks[first == 0]]
    bot = pd.concat(keep, ignore_index=True)
    for c in NUMERIC:
        bot[c] = pd.to_numeric(bot[c], errors="coerce")
    return bot.dropna(subset=SHARED).reset_index(drop=True)


def bot_iot_part(train: pd.DataFrame) -> dict:
    bot = load_bot_iot()
    y = bot["attack"].astype(int).to_numpy()
    a, b = train_test_split(bot, test_size=0.5, stratify=y, random_state=42)
    inside = transfer_model().fit(a[SHARED], a["attack"].astype(int))
    model = transfer_model().fit(train[SHARED], train["label"].astype(int))
    score = model.predict_proba(bot[SHARED])[:, 1]
    per_category = {}
    for cat in sorted(bot.loc[y == 1, "category"].unique()):
        sel = (y == 0) | (bot["category"] == cat).to_numpy()
        per_category[cat] = {"n_attack": int((bot["category"] == cat).sum()), "roc_auc_vs_normal": float(roc_auc_score(y[sel], score[sel]))}
    return {
        "rows": {"normal": int((y == 0).sum()), "attack_sampled": int((y == 1).sum())},
        "within_bot_iot_same_7_fields_roc_auc": float(roc_auc_score(b["attack"].astype(int), inside.predict_proba(b[SHARED])[:, 1])),
        "unsw_to_bot_iot_roc_auc_reproduced": float(roc_auc_score(y, score)),
        "transfer_roc_auc_by_bot_iot_category": per_category,
        "field_direction_univariate_auc": {c: {"unsw_train": float(roc_auc_score(train["label"], train[c])),
                                               "bot_iot": float(roc_auc_score(y, bot[c]))} for c in NUMERIC},
        "field_medians": {c: {"unsw_normal": float(train.loc[train.label == 0, c].median()),
                              "unsw_attack": float(train.loc[train.label == 1, c].median()),
                              "bot_normal": float(bot.loc[y == 0, c].median()), "bot_attack": float(bot.loc[y == 1, c].median())}
                          for c in NUMERIC},
        "reading": "AUC > 0.5 means larger values go with attacks. A field whose direction flips between datasets cannot transfer.",
    }


def unsw_part() -> dict:
    train = pd.read_csv(UNSW_TRAIN, low_memory=False)
    test = pd.read_csv(UNSW_TEST, low_memory=False)
    model = joblib.load(RF_MODEL)
    test["pred"] = model.predict(test.drop(columns=["id", "label", "attack_cat"]))
    normal = test[test["attack_cat"] == "Normal"]
    predicted_as = normal["pred"].value_counts().to_dict()
    to_fuzzers = normal[normal["pred"] == "Fuzzers"]
    key = ["sttl", "dttl", "proto", "service", "state", "spkts", "dpkts"]
    mix = train.groupby(key)["attack_cat"].agg(lambda s: s.value_counts(normalize=True).to_dict()).rename("mix").reset_index()
    joined = to_fuzzers[key].merge(mix, on=key, how="left")
    known = joined["mix"].notna()

    def sttl_share(frame: pd.DataFrame) -> dict:
        return {str(k): round(float(v), 4) for k, v in frame["sttl"].value_counts(normalize=True).head(4).items()}

    return {
        "official_test_accuracy_reproduced": float((test["pred"] == test["attack_cat"]).mean()),
        "normal_test_flows": int(len(normal)),
        "normal_predicted_as": {k: int(v) for k, v in predicted_as.items()},
        "sttl_share": {"test_normal_predicted_fuzzers": sttl_share(to_fuzzers),
                       "test_normal_predicted_normal": sttl_share(normal[normal["pred"] == "Normal"]),
                       "train_normal": sttl_share(train[train["attack_cat"] == "Normal"]),
                       "train_fuzzers": sttl_share(train[train["attack_cat"] == "Fuzzers"]),
                       "test_normal_all": sttl_share(normal)},
        "normal_to_fuzzers_same_pattern_in_training": {
            "share_with_pattern_seen_in_training": float(known.mean()),
            "mean_training_share_fuzzers": float(joined.loc[known, "mix"].map(lambda d: d.get("Fuzzers", 0.0)).mean()),
            "mean_training_share_normal": float(joined.loc[known, "mix"].map(lambda d: d.get("Normal", 0.0)).mean()),
            "pattern_fields": key,
        },
        "class_share": {"train": train["attack_cat"].value_counts(normalize=True).round(4).to_dict(),
                        "test": test["attack_cat"].value_counts(normalize=True).round(4).to_dict()},
        "reading": ("sttl 254 is the TTL of the testbed's attacking hosts. When test Normal flows carry it and their exact "
                    "pattern is labelled Fuzzers more often than Normal in training, no model using these features can "
                    "separate them; this is a property of the data, not of the code."),
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    start = time.perf_counter()
    train = pd.read_csv(UNSW_TRAIN, usecols=[*SHARED, "label"], low_memory=False)
    summary = {"experiment": "failure_analysis_v1", "unsw_multiclass_normal_errors": unsw_part(),
               "unsw_to_bot_iot_transfer": bot_iot_part(train)}
    summary["runtime_seconds"] = round(time.perf_counter() - start, 1)
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=1)[:4000])


if __name__ == "__main__":
    sys.exit(main())
