"""Prepare the full UNSW-NB15 records for an independent final test of the app's classifier (22 Dec 2026). No model is used.

Why: the guide asked (point 24) not to rely on the official test file, which was used three times to adopt a change, and to
validate on data that played no part in any choice. The two official files (175,341 + 82,332 flows) were drawn from the four
full CSV files of the dataset (2.5 million records). Records of the full files whose values do not occur in either official
file were never seen in training and never used to choose anything, so they can serve as a fresh test.

Input: UNSW-NB15_1.csv to UNSW-NB15_4.csv in data/datasets/unsw_nb15/full_csv/ (no header; the column names are those of
NUSW-NB15_features.csv). Copy used: Zenodo record 10140548 (doi 10.5281/zenodo.10140548), checked against the MD5 values
published there and against the record and category counts of Moustafa and Slay (2015).

Steps
1 Read the four files; strip spaces from the category; 'Backdoors' -> 'Backdoor'; an empty category is Normal.
2 Map the columns to the 42 fields of the official files (Spkts -> spkts, smeansz -> smean, res_bdy_len ->
  response_body_len, ...). Empty values of ct_flw_http_mthd, is_ftp_login and ct_ftp_cmd become 0.
  'rate' is not in the full files. It is recomputed as (spkts + dpkts - 1) / dur, and 0 when dur is 0; this reproduces the
  value of the official files for 99.5% of their flows (the rest last a few microseconds and their printed duration is rounded).
3 Check the mapping on the same flows in both sources: TCP flows whose text and integer fields (with the random TCP start
  numbers) occur exactly once in both are compared field by field. Also: how many official records have an identical
  41-field vector (all fields except rate) in the full files.
4 Mark every full record whose 41-field vector occurs in the official training file or the official test file. The other
  records form the independent test set.

Usage: python -I scripts/prepare_unsw_full_v1.py
Output: data/datasets/unsw_nb15/full_prepared_v1.parquet (not in git) and results/unsw_full_preparation_v1/summary.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "data/datasets/unsw_nb15/full_csv"
OFFICIAL = {"train": ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv",
            "test": ROOT / "data/datasets/unsw_nb15/UNSW_NB15_testing-set.csv"}
PREPARED = ROOT / "data/datasets/unsw_nb15/full_prepared_v1.parquet"
OUT = ROOT / "results/unsw_full_preparation_v1"
ZENODO_MD5 = {"UNSW-NB15_1.csv": "560dcc5981b3f6ab98027a16b053c9c1", "UNSW-NB15_2.csv": "59215357fbed7c76efc6a404a8607688",
              "UNSW-NB15_3.csv": "75e8567341edb760a23f803b920b69d4", "UNSW-NB15_4.csv": "f55875cab7f037fdad40b5b737e7db5e"}
# Moustafa and Slay (2015), MilCIS, Table of record counts
PAPER = {"total": 2540044, "Normal": 2218761, "attacks": 321283, "Generic": 215481, "Exploits": 44525, "Fuzzers": 24246,
         "DoS": 16353, "Reconnaissance": 13987, "Analysis": 2677, "Backdoor": 2329, "Shellcode": 1511, "Worms": 174}
NAMES = ["srcip", "sport", "dstip", "dsport", "proto", "state", "dur", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss",
         "service", "Sload", "Dload", "Spkts", "Dpkts", "swin", "dwin", "stcpb", "dtcpb", "smeansz", "dmeansz", "trans_depth",
         "res_bdy_len", "Sjit", "Djit", "Stime", "Ltime", "Sintpkt", "Dintpkt", "tcprtt", "synack", "ackdat", "is_sm_ips_ports",
         "ct_state_ttl", "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src", "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm",
         "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "Label"]
RENAME = {"Spkts": "spkts", "Dpkts": "dpkts", "Sload": "sload", "Dload": "dload", "Sintpkt": "sinpkt", "Dintpkt": "dinpkt",
          "Sjit": "sjit", "Djit": "djit", "smeansz": "smean", "dmeansz": "dmean", "res_bdy_len": "response_body_len"}
TEXT = ["proto", "service", "state"]
BLANK_IS_ZERO = ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"]


def file_hash(path: Path, name: str) -> str:
    digest = hashlib.new(name)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fields() -> list[str]:
    columns = json.loads((ROOT / "models/unsw_nb15_blend_v3/metadata.json").read_text(encoding="utf-8"))["feature_columns"]
    assert len(columns) == 42 and "rate" in columns
    return columns


def recomputed_rate(frame: pd.DataFrame) -> np.ndarray:
    packets = frame["spkts"].to_numpy(float) + frame["dpkts"].to_numpy(float)
    dur = frame["dur"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(dur > 0, (packets - 1) / dur, 0.0)


def vector_hash(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return pd.util.hash_pandas_object(frame[columns], index=False)


def main() -> None:
    if (OUT / "summary.json").exists():
        sys.exit(f"{OUT} exists; delete it on purpose to prepare again")
    columns = fields()
    numeric = [c for c in columns if c not in TEXT]
    shared = [c for c in columns if c != "rate"]

    files, parts = {}, []
    for i in range(1, 5):
        path = FULL / f"UNSW-NB15_{i}.csv"
        md5 = file_hash(path, "md5")
        files[path.name] = {"bytes": path.stat().st_size, "md5": md5, "md5_matches_zenodo": md5 == ZENODO_MD5[path.name],
                            "sha256": file_hash(path, "sha256")}
        if md5 != ZENODO_MD5[path.name]:
            sys.exit(f"{path.name}: MD5 differs from the Zenodo record")
        frame = pd.read_csv(path, header=None, names=NAMES, dtype=str, keep_default_na=False, encoding="latin1")
        frame["source_file"] = i
        files[path.name]["records"] = int(len(frame))
        parts.append(frame)
    full = pd.concat(parts, ignore_index=True).rename(columns=RENAME)
    full["attack_cat"] = full["attack_cat"].str.strip().replace({"": "Normal", "Backdoors": "Backdoor"})
    full["label"] = full["Label"].str.strip().astype(int)
    blanks = {c: int((full[c].str.strip() == "").sum()) for c in BLANK_IS_ZERO}
    for c in TEXT:
        full[c] = full[c].str.strip()
    for c in numeric:
        if c == "rate":
            continue
        values = full[c].str.strip()
        if c in BLANK_IS_ZERO:
            values = values.replace("", "0")
        full[c] = pd.to_numeric(values, errors="raise")
    full["rate"] = recomputed_rate(full)

    counts = full["attack_cat"].value_counts().to_dict()
    against_paper = {k: {"files": int(counts.get(k, 0)) if k not in ("total", "attacks") else
                         int(len(full) if k == "total" else (full["label"] == 1).sum()), "paper": v} for k, v in PAPER.items()}
    for v in against_paper.values():
        v["difference"] = v["files"] - v["paper"]
    label_agrees = bool(((full["label"] == 1) == (full["attack_cat"] != "Normal")).all())

    official = {name: pd.read_csv(path, low_memory=False) for name, path in OFFICIAL.items()}
    for name, frame in official.items():
        frame["official_file"] = name
        frame["attack_cat"] = frame["attack_cat"].str.strip().replace({"": "Normal"})
        for c in TEXT:
            frame[c] = frame[c].astype(str).str.strip()

    # 3a. same flows in both sources: field by field
    key = TEXT + ["spkts", "dpkts", "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss", "swin", "dwin", "stcpb", "dtcpb",
                  "smean", "dmean", "trans_depth", "response_body_len"]
    both = pd.concat([official["train"], official["test"]], ignore_index=True)
    tcp_official = both[(both["proto"] == "tcp") & (both["stcpb"] != 0)].drop_duplicates(key, keep=False)
    tcp_full = full[(full["proto"] == "tcp") & (full["stcpb"] != 0)].drop_duplicates(key, keep=False)
    pairs = tcp_official.merge(tcp_full, on=key, suffixes=("_o", "_f"))
    field_agreement = {}
    for c in [c for c in numeric if c not in key and c != "rate"]:
        a, b = pairs[c + "_o"].to_numpy(float), pairs[c + "_f"].to_numpy(float)
        field_agreement[c] = float(np.isclose(a, b, rtol=1e-6, atol=1e-9).mean())
    category_agreement = float((pairs["attack_cat_o"] == pairs["attack_cat_f"]).mean())
    rate_official = np.concatenate([official[n]["rate"].to_numpy(float) for n in ("train", "test")])
    rate_again = np.concatenate([recomputed_rate(official[n]) for n in ("train", "test")])
    rate_agreement = float(np.isclose(rate_again, rate_official, rtol=1e-5, atol=1e-5).mean())

    # 3b and 4. identical 41-field vectors (equal values hash equally only with equal types)
    for n in ("train", "test"):
        different = {c: (str(full[c].dtype), str(official[n][c].dtype)) for c in shared if full[c].dtype != official[n][c].dtype}
        if different:
            sys.exit(f"column types differ from the official {n} file: {different}")
    h_full = vector_hash(full, shared)
    h_train, h_test = (set(vector_hash(official[n], shared)) for n in ("train", "test"))
    official_found = {n: float(vector_hash(official[n], shared).isin(set(h_full)).mean()) for n in ("train", "test")}
    full["in_official_train"] = h_full.isin(h_train).to_numpy()
    full["in_official_test"] = h_full.isin(h_test).to_numpy()
    full["independent"] = ~(full["in_official_train"] | full["in_official_test"])
    full["vector_hash"] = h_full.to_numpy()

    independent = full[full["independent"]]
    keep = columns + ["attack_cat", "label", "source_file", "Stime", "in_official_train", "in_official_test", "independent", "vector_hash"]
    full["Stime"] = pd.to_numeric(full["Stime"], errors="coerce")
    full[keep].to_parquet(PREPARED, index=False)

    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": {"zenodo_record": "https://zenodo.org/records/10140548", "doi": "10.5281/zenodo.10140548",
                   "note": "re-upload of the four CSV files of UNSW-NB15 (CC BY 4.0); official page refused automated access"},
        "files": files,
        "records_against_paper": against_paper,
        "label_agrees_with_category": label_agrees,
        "blank_values_set_to_zero": blanks,
        "mapping_check": {"tcp_flows_matched_one_to_one": int(len(pairs)),
                          "matched_per_official_file": {str(k): int(v) for k, v in pairs["official_file"].value_counts().items()},
                          "matched_per_full_file": {str(k): int(v) for k, v in pairs["source_file"].value_counts().sort_index().items()},
                          "share_of_equal_values_per_field": field_agreement, "category_agreement": category_agreement,
                          "rate_formula": "(spkts + dpkts - 1) / dur, 0 when dur is 0",
                          "rate_formula_agrees_on_official_files": rate_agreement,
                          "official_records_with_identical_vector_in_full_files": official_found},
        "independent_set": {
            "rule": "full record whose 41 shared field values (all but rate) occur in neither official file",
            "records": int(len(independent)),
            "per_category": independent["attack_cat"].value_counts().to_dict(),
            "excluded_records": int((~full["independent"]).sum()),
            "excluded_per_category": full.loc[~full["independent"], "attack_cat"].value_counts().to_dict(),
            "distinct_vectors": int(independent["vector_hash"].nunique()),
            "per_source_file": independent["source_file"].value_counts().sort_index().to_dict()},
        "prepared_file": {"path": str(PREPARED.relative_to(ROOT)).replace("\\", "/"), "sha256": file_hash(PREPARED, "sha256")},
    }
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=int), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("records_against_paper", "mapping_check", "independent_set")}, indent=1, default=int))


if __name__ == "__main__":
    main()
