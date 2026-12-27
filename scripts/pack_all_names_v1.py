"""Save what another computer needs to build the all-names model again without the full recording of UNSW-NB15 (27 Dec 2026).

Nothing is chosen here. scripts/all_names_v1.py took the names of every training flow from the full recording (2.5 million records). This script
packs these names, one bit per flow and name, together with the lists that the adopted model gives for 5,000 training flows. The build step in
scripts/build_app_models_v5.py learns the model from them and compares its lists. It also records the SHA-256 of the model that the app opens.

Usage: python scripts/pack_all_names_v1.py   -> results/all_names_v1/training_names.npz, models/unsw_nb15_all_names_v1/metadata.json
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from all_names_v1 import NEW, OUT, SHARED, all_names, attack_records, names_for, official  # noqa: E402
from prepare_unsw_full_v1 import fields, vector_hash  # noqa: E402
from src.model_file import record_model  # noqa: E402

PACKED, CHECKED = OUT / "training_names.npz", 5_000


def main() -> None:
    bundle = joblib.load(NEW / "all_names.joblib")  # written by all_names_v1.py on this computer
    classes, train, records = bundle["classes"], official("train"), attack_records()
    pairs = pd.MultiIndex.from_arrays([vector_hash(train, SHARED), train["attack_cat"]]).unique()
    records = records[pd.MultiIndex.from_arrays([records["vector"], records["cat"]]).isin(pairs)]  # as in choose()
    truth = all_names(train, records, classes)[0]
    rows = np.random.default_rng(0).choice(len(train), CHECKED, replace=False)
    own = train["attack_cat"].iloc[rows].map({c: i for i, c in enumerate(classes)}).to_numpy()
    answer = names_for(bundle, train[fields()].iloc[rows], own)
    np.savez_compressed(PACKED, classes=np.array(classes), names=np.packbits(truth, axis=1), rows=rows, answer=np.packbits(answer, axis=1))
    record_model(NEW / "all_names.joblib", built_by="scripts/all_names_v1.py", choice="results/all_names_v1/choice.json")
    print(f"{len(train):,} flows, {truth.sum():,} names, {PACKED.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
