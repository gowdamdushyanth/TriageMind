"""A warning for data from another network (plan fixed 27 Dec 2026, before any score was calculated).

Why: trained on UNSW-NB15, the shared-field model ranks the traffic of ToN-IoT and BoT-IoT worse than chance
(results/cross_dataset_adaptation_v1), and the app does not say so when a file from another network is uploaded. Published
work asks a model to notice this itself (Rabanser et al., NeurIPS 2019; Yang et al., CADE, USENIX Security 2021), and existing
detectors found a good part of the unknown attack traffic (Corsini and Yang, IEEE CNS 2023). It is measured before it is used.
(Corrected after the run, 27 Dec 2026: the first text said wrongly that Corsini and Yang found such methods to work badly.
Nothing in the method, the data or the rule was changed.)
Check   src/pipeline/network_check.py: six shared fields, one score per flow; a flow above the cut-off is "unfamiliar"; a file is
        warned about when enough of its flows are unfamiliar.
Data    All flows are de-duplicated on the six fields. Reference and cut-offs: official UNSW-NB15 training file only.
Step 1  choose (development): fit on 80% of the distinct training flows; cut-off = 99th percentile of the scores of the other
        20%. Three methods: "range" (each number within what was seen for the protocol), "isolation" (isolation forest),
        "neighbour" (distance to the 5th nearest training flow of the protocol). The development network is ToN-IoT. Chosen: the
        method that finds the largest share of ToN-IoT flows (mean of normal and attack traffic) unfamiliar; if a simpler one
        (order above) is within 0.02, the simpler one.
        File rule: at least 3 unfamiliar flows and a share of at least s. s = the smallest of 5, 10, 15, 20, 30, 50% for which at
        most 1% of 1,000 random files of 50 held-out training flows are warned about, for mixed files and for files of each
        single category with at least 50 held-out flows. If even 50% does not reach this, the file rule is not used.
        The method is then fitted on the whole training file; the cut-off stays.
Step 2  evaluate (once): files of 20, 50 and 100 flows, 1,000 of each kind.
        Same network (warnings are false): the official test file; the unused records of the full UNSW-NB15 files, January and
        February session apart; mixed as they come and half attack, half normal.
        Other networks (warnings are right): BoT-IoT (recorded with the same tool as UNSW-NB15) and the four UWF-ZeekData
        releases (another tool); normal only, attack only, half and half.
        Also, on the official test file: is the app's classifier wrong more often on unfamiliar flows? (its saved predictions)
Rule    adopted as a warning in the app if, for files of 50 flows, at most 5% are warned about on each same-network set and at
        least 80% on BoT-IoT and on UWF-ZeekData (half and half; mean of the four releases). If only the same-network part holds,
        the result is reported and the app shows the unfamiliar flows without a promise about other networks. If the
        same-network part fails, nothing is shown.
Limits  A familiar flow is no proof: two networks can share the shape of their flows and still differ in what an attack looks
        like. The app needs all 42 fields; the check uses six, because only these exist in every data set.

Usage: python scripts/evaluate_network_check_v1.py choose | evaluate
Output: configs/network_check_v1.json, models/network_check_v1/check.joblib (not in git), results/network_check_v1/
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from src.model_file import record_model  # noqa: E402
from src.pipeline.network_check import FIELDS, METHODS, NetworkCheck, file_warning  # noqa: E402

DATA = ROOT / "data/datasets"
TRAIN, TEST = (DATA / "unsw_nb15" / f"UNSW_NB15_{n}-set.csv" for n in ("training", "testing"))
FULL, BOT = DATA / "unsw_nb15/full_prepared_v1.parquet", ROOT / "data/derived/bot_iot_shared_fields_sample_v1.parquet"
TON, UWF = DATA / "ton_iot/train_test_network.csv", DATA / "uwf_zeekdata"
TON_MAP = {"duration": "dur", "src_pkts": "spkts", "dst_pkts": "dpkts", "src_ip_bytes": "sbytes", "dst_ip_bytes": "dbytes"}
UWF_MAP = {"duration": "dur", "orig_pkts": "spkts", "resp_pkts": "dpkts", "orig_ip_bytes": "sbytes", "resp_ip_bytes": "dbytes"}
PREDICTIONS = ROOT / "results/analyst_workload_v1/per_flow.csv.gz"
CONFIG, MODEL, OUT = ROOT / "configs/network_check_v1.json", ROOT / "models/network_check_v1/check.joblib", ROOT / "results/network_check_v1"
SEED, FILES, SIZE, AT_LEAST, SHARES, QUANTILE = 20261227, 1000, 50, 3, (.05, .10, .15, .20, .30, .50), .99
FEBRUARY_STARTS = 1_423_000_000


def tidy(frame: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    """The six fields as numbers, records without them left out, one row per distinct flow."""
    frame = frame[[*FIELDS, *extra]].copy()
    frame["proto"] = frame["proto"].astype(str).str.strip().str.lower()
    for c in FIELDS[1:]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return frame.dropna(subset=list(FIELDS)).drop_duplicates([*FIELDS, *extra]).reset_index(drop=True)


def unsw(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, usecols=[*FIELDS, "attack_cat", "label", "id"], low_memory=False)
    frame["attack_cat"] = frame["attack_cat"].astype(str).str.strip()
    return frame


def ton() -> pd.DataFrame:
    return tidy(pd.read_csv(TON, usecols=["proto", *TON_MAP, "label"], low_memory=False).rename(columns=TON_MAP), ["label"])


def warned(unfamiliar: np.ndarray, size: int, share: float, rng: np.random.Generator) -> float:
    """The share of random files of ``size`` flows that would be warned about."""
    size = min(size, len(unfamiliar))
    return float(np.mean([file_warning(rng.choice(unfamiliar, size, replace=False), share, AT_LEAST) for _ in range(FILES)]))


def half_and_half(unfamiliar: np.ndarray, label: np.ndarray, size: int, share: float, rng: np.random.Generator) -> float:
    normal, attack = unfamiliar[label == 0], unfamiliar[label == 1]
    return float(np.mean([file_warning(np.concatenate([rng.choice(part, size // 2, replace=len(part) < size // 2) for part in (normal, attack)]),
                                       share, AT_LEAST) for _ in range(FILES)]))


def choose() -> None:
    if CONFIG.exists():
        raise SystemExit(f"Already chosen: {CONFIG}")
    train = tidy(unsw(TRAIN), ["attack_cat"])
    rng = np.random.default_rng(SEED)
    vectors = train.groupby(list(FIELDS), sort=False).ngroup().to_numpy()  # one flow shape stays on one side
    held = np.isin(vectors, rng.choice(vectors.max() + 1, (vectors.max() + 1) // 5, replace=False))
    known, away, other = train[~held], train[held], ton()
    report, fitted = {}, {}
    for method in METHODS:
        check = NetworkCheck(method).fit(known)
        scores = check.score(away)
        check.cutoff = float(np.quantile(scores[np.isfinite(scores)], QUANTILE))
        flags = check.unfamiliar(other)
        parts = {k: float(flags[other["label"] == v].mean()) for k, v in (("normal", 0), ("attack", 1))}
        report[method] = {"cutoff": check.cutoff, "held_out_training_unfamiliar": float(check.unfamiliar(away).mean()),
                          "ton_iot_unfamiliar": {**parts, "mean": float(np.mean(list(parts.values())))}}
        fitted[method] = check
        print(method, json.dumps(report[method]), flush=True)
    best = max(report[m]["ton_iot_unfamiliar"]["mean"] for m in METHODS)
    chosen = next(m for m in METHODS if report[m]["ton_iot_unfamiliar"]["mean"] >= best - .02)
    flags, share = fitted[chosen].unfamiliar(away), None
    kinds = {"mixed": np.ones(len(away), bool), **{c: (away["attack_cat"] == c).to_numpy() for c in sorted(away["attack_cat"].unique())
                                                 if (away["attack_cat"] == c).sum() >= SIZE}}
    false_warnings = {f"{s:.0%}": {k: warned(flags[rows], SIZE, s, np.random.default_rng(SEED)) for k, rows in kinds.items()} for s in SHARES}
    for s in SHARES:
        if max(false_warnings[f"{s:.0%}"].values()) <= .01:
            share = s
            break
    final = NetworkCheck(chosen).fit(train)
    final.cutoff = fitted[chosen].cutoff
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODEL, compress=3)
    record_model(MODEL, built_by="scripts/evaluate_network_check_v1.py", settings="configs/network_check_v1.json")
    OUT.mkdir(parents=True)
    (OUT / "choice.json").write_text(json.dumps({"created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "methods": report,
                                                 "chosen": chosen, "distinct_training_flows": len(train), "held_out": int(held.sum()), "ton_iot_flows": len(other),
                                                 "false_file_warnings_held_out_training": false_warnings, "share": share}, indent=2), encoding="utf-8")
    CONFIG.write_text(json.dumps({"method": chosen, "cutoff": final.cutoff, "file_share": share, "file_at_least": AT_LEAST,
                                  "model": MODEL.relative_to(ROOT).as_posix(), "fields": list(FIELDS), "chosen_on": "official UNSW-NB15 training file; "
                                  "development network ToN-IoT (results/network_check_v1/choice.json)"}, indent=2) + "\n", encoding="utf-8")
    print("chosen", chosen, "share", share, json.dumps(false_warnings.get(f"{share:.0%}") if share else false_warnings["50%"]))


def networks() -> dict[str, tuple[str, pd.DataFrame]]:
    sets = {"official test file": ("same", tidy(unsw(TEST), ["label"]))}
    full = pd.read_parquet(FULL, columns=[*FIELDS, "label", "Stime", "independent"])
    full = full[full["independent"]]
    late = full["Stime"] >= FEBRUARY_STARTS
    sets["unused UNSW records, January"] = ("same", tidy(full[~late], ["label"]))
    sets["unused UNSW records, February"] = ("same", tidy(full[late], ["label"]))
    sets["BoT-IoT"] = ("other", tidy(pd.read_parquet(BOT).rename(columns={"attack": "label"}), ["label"]))
    for folder in sorted(p for p in UWF.iterdir() if p.is_dir()):
        parts = [pd.read_parquet(f, columns=["proto", *UWF_MAP, "label_binary"]) for f in sorted(folder.rglob("*.parquet"))]
        frame = pd.concat(parts, ignore_index=True).rename(columns={**UWF_MAP, "label_binary": "label"})
        frame["label"] = frame["label"].astype(str).str.strip().str.lower().isin(("true", "1", "1.0")).astype(int)
        sets[folder.name] = ("other", tidy(frame, ["label"]))
    return sets


def evaluate() -> None:
    if (OUT / "summary.json").exists():
        raise SystemExit("Already evaluated")
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))
    check, share = joblib.load(MODEL), settings["file_share"]
    if share is None:
        raise SystemExit("No file rule was found in step 1")
    result = {}
    for name, (kind, frame) in networks().items():
        flags, label = check.unfamiliar(frame), frame["label"].astype(int).to_numpy()
        entry = {"kind": kind, "distinct_flows": {"normal": int((label == 0).sum()), "attack": int((label == 1).sum())},
                 "unfamiliar_flows": {k: (float(flags[label == v].mean()) if (label == v).any() else None) for k, v in (("normal", 0), ("attack", 1))},
                 "files_warned": {}}
        for size in (20, SIZE, 100):
            rng = np.random.default_rng(SEED + size)
            entry["files_warned"][str(size)] = {"as they come": warned(flags, size, share, rng),
                                                **{k: warned(flags[label == v], size, share, rng) for k, v in (("normal only", 0), ("attack only", 1)) if (label == v).any()}}
            if len(np.unique(label)) == 2:
                entry["files_warned"][str(size)]["half and half"] = half_and_half(flags, label, size, share, rng)
        result[name] = entry
        print(name, json.dumps(entry), flush=True)
    test, saved = unsw(TEST), pd.read_csv(PREDICTIONS).set_index("official_test_id")
    flags = check.unfamiliar(test)
    wrong = (saved.loc[test["id"], "predicted"].to_numpy() != test["attack_cat"].to_numpy())
    missed = (saved.loc[test["id"], "predicted"].to_numpy() == "Normal") & (test["label"] == 1).to_numpy()
    errors = {k: {"flows": int(rows.sum()), "wrong_category": float(wrong[rows].mean()), "attacks_called_normal": int(missed[rows].sum())}
              for k, rows in (("unfamiliar", flags), ("familiar", ~flags))}
    same = {n: max(v for k, v in e["files_warned"][str(SIZE)].items() if k in ("as they come", "half and half")) for n, e in result.items() if e["kind"] == "same"}
    uwf = [e["files_warned"][str(SIZE)].get("half and half") for n, e in result.items() if n.startswith("UWF")]
    other = {"BoT-IoT": result["BoT-IoT"]["files_warned"][str(SIZE)]["half and half"], "UWF-ZeekData": float(np.mean([v for v in uwf if v is not None]))}
    quiet, finds = max(same.values()) <= .05, min(other.values()) >= .80
    outcome = "adopted" if quiet and finds else "shown without a promise about other networks" if quiet else "not used"
    (OUT / "summary.json").write_text(json.dumps({
        "experiment": "network_check_v1", "created_local": datetime.now().isoformat(timespec="seconds"), "plan": __doc__, "settings": settings, "sets": result,
        "classifier_on_official_test_file": errors, "rule": {"same_network_files_warned": same, "other_network_files_warned": other, "outcome": outcome}},
        indent=2), encoding="utf-8")
    print(json.dumps(errors), "\n", json.dumps(same), json.dumps(other), outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("choose", "evaluate"))
    {"choose": choose, "evaluate": evaluate}[parser.parse_args().step]()
