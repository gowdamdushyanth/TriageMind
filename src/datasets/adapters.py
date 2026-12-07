"""Read-only adapters for the six local datasets.

Adapters retain source columns and label semantics. In particular, no network
attack label, GUIDE IncidentGrade, VCDB field, or WitFoo automated label is
converted to TriageMind's four-band severity.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd

from src.evidence.vcdb import iter_vcdb_records


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data/datasets"

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "UNSW-NB15": {
        "modality": "network_flow",
        "granularity": "prepartitioned network-flow record",
        "source_labels": ["label", "attack_cat"],
        "label_semantics": "normal/attack and attack category; not incident severity",
    },
    "ToN-IoT": {
        "modality": "network_flow",
        "granularity": "combined network-flow row",
        "source_labels": ["label", "type"],
        "label_semantics": "binary flow label and source category; derivation of local combined CSV is unresolved",
    },
    "BoT-IoT": {
        "modality": "network_flow_and_ground_truth",
        "granularity": "network-flow row in raw shards; source-defined ground-truth row in separate archive",
        "source_labels": ["attack", "category", "subcategory"],
        "label_semantics": "source attack/category fields; do not merge the two archives implicitly",
    },
    "Microsoft GUIDE": {
        "modality": "security_alert_evidence",
        "granularity": "evidence row grouped by OrgId and IncidentId",
        "source_labels": ["IncidentGrade"],
        "label_semantics": "TruePositive/BenignPositive/FalsePositive triage outcome, not severity",
    },
    "VCDB": {
        "modality": "public_incident_record",
        "granularity": "incident",
        "source_labels": [],
        "label_semantics": "VERIS-coded attributes and source status; no four-band severity target",
    },
    "WitFoo Precinct6": {
        "modality": "security_event_and_incident_graph",
        "granularity": "sanitized signal, incident-linked signal, and incident graph",
        "source_labels": ["label_binary", "suspicion_score", "severity", "disposition_category"],
        "label_semantics": "automated/source fields; not analyst-adjudicated TriageMind severity",
    },
}


def load_unsw_table(split: str, data_root: Path = DATA_ROOT) -> pd.DataFrame:
    """Load one original UNSW partition without dropping or changing columns."""

    paths = {
        "train": data_root / "unsw_nb15/UNSW_NB15_training-set.csv",
        "test": data_root / "unsw_nb15/UNSW_NB15_testing-set.csv",
    }
    if split not in paths:
        raise ValueError("UNSW split must be 'train' or 'test'.")
    return pd.read_csv(paths[split])


def load_ton_iot_table(path: Path = DATA_ROOT / "ton_iot/train_test_network.csv") -> pd.DataFrame:
    """Load the local combined ToN-IoT network table as supplied."""

    return pd.read_csv(path, low_memory=False)


def iter_bot_iot_raw_shards(
    archive_path: Path = DATA_ROOT / "bot_iot/raw.zip",
    *,
    chunksize: int = 100_000,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield raw BoT-IoT CSV chunks with the embedded feature-name row.

    This does not merge the separate Ground Truth archive or relabel rows.
    """

    with zipfile.ZipFile(archive_path) as archive:
        feature_member = next(
            (
                name
                for name in archive.namelist()
                if name.endswith("UNSW_2018_IoT_Botnet_Dataset_Feature_Names.csv")
            ),
            None,
        )
        if feature_member is None:
            raise FileNotFoundError("BoT-IoT feature-name CSV is missing from raw.zip.")
        with archive.open(feature_member) as handle:
            feature_names = next(pd.read_csv(handle, header=None, dtype=str).itertuples(index=False, name=None))
        shard_members = sorted(
            name
            for name in archive.namelist()
            if name.startswith("Entire Dataset/")
            and name.lower().endswith(".csv")
            and name != feature_member
        )
        if not shard_members:
            raise FileNotFoundError("No BoT-IoT raw CSV shards found in raw.zip.")
        for member in shard_members:
            with archive.open(member) as handle:
                for frame in pd.read_csv(
                    handle,
                    header=None,
                    names=list(feature_names),
                    chunksize=chunksize,
                    low_memory=False,
                ):
                    yield member, frame


def iter_bot_iot_ground_truth(
    archive_path: Path = DATA_ROOT / "bot_iot/Ground Truth.zip",
    *,
    chunksize: int = 100_000,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield source-labelled ground-truth files separately, preserving columns."""

    with zipfile.ZipFile(archive_path) as archive:
        members = sorted(
            name for name in archive.namelist() if name.lower().endswith(".csv")
        )
        for member in members:
            with archive.open(member) as handle:
                for frame in pd.read_csv(
                    handle, sep=";", chunksize=chunksize, low_memory=False
                ):
                    yield member, frame


def iter_guide_chunks(
    path: Path = DATA_ROOT / "guide/GUIDE_Train.csv",
    *,
    chunksize: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Stream the raw GUIDE evidence table, preserving IncidentGrade verbatim."""

    yield from pd.read_csv(path, chunksize=chunksize, low_memory=False)


def iter_vcdb_incidents(
    archive_path: Path = DATA_ROOT / "vcdb/raw/VCDB-master.zip",
):
    """Iterate source JSON records from the original archive without extraction."""

    yield from iter_vcdb_records(archive_path)


def read_witfoo_table(
    table: str,
    dataset_root: Path = DATA_ROOT / "WitFoo_Precinct6/raw",
    *,
    columns: list[str] | None = None,
):
    """Read one named Parquet table without normalizing its source schema."""

    paths = {
        "signals": dataset_root / "signals/signals.parquet",
        "incident_signals": dataset_root / "signals/incident_signals.parquet",
        "nodes": dataset_root / "graph/nodes.parquet",
        "edges": dataset_root / "graph/edges-00000.parquet",
        "attack_reports": dataset_root / "graph/attack_reports.parquet",
    }
    if table not in paths:
        raise ValueError(f"Unsupported WitFoo table: {table}")
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("PyArrow is required to read WitFoo Parquet files.") from exc
    return parquet.read_table(paths[table], columns=columns)


def iter_ton_iot_chunks(
    path: Path = DATA_ROOT / "ton_iot/train_test_network.csv",
    *,
    chunksize: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Stream ToN-IoT rows without translating labels or feature units."""

    yield from pd.read_csv(path, chunksize=chunksize, low_memory=False)

