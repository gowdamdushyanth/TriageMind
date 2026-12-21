"""Loads a saved model only if the file is exactly the one that was recorded when it was built."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_recorded_model(path: Path, metadata: Mapping[str, Any]) -> Any:
    """``metadata`` is the model's own metadata.json. A changed or damaged file is refused before it is opened."""
    import joblib

    recorded = str(metadata.get("artifact_sha256", "")).lower()
    if not recorded:
        raise ValueError(f"No SHA-256 is recorded for the model {Path(path).name}.")
    if file_sha256(path) != recorded:
        raise ValueError(f"The model {Path(path).name} is not the recorded one (its SHA-256 differs). Delete its folder and run scripts/build_app_models_v5.py.")
    return joblib.load(path)
