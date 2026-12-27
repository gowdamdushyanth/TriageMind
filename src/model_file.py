"""Loads a saved model only if the file is exactly the one that was recorded when it was built."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record_model(path: Path, **more: Any) -> None:
    """Write metadata.json next to a model that was just saved, with the SHA-256 that ``load_beside`` compares."""
    Path(path).with_name("metadata.json").write_text(json.dumps({"artifact": Path(path).name, "artifact_sha256": file_sha256(path), **more}, indent=2), encoding="utf-8")


def load_beside(path: Path) -> Any:
    """Load a model whose metadata.json lies in the same folder."""
    notes = Path(path).with_name("metadata.json")
    return load_recorded_model(path, json.loads(notes.read_text(encoding="utf-8")) if notes.is_file() else {})


def load_recorded_model(path: Path, metadata: Mapping[str, Any]) -> Any:
    """``metadata`` is the model's own metadata.json. A changed or damaged file is refused before it is opened."""
    import joblib

    recorded = str(metadata.get("artifact_sha256", "")).lower()
    if not recorded:
        raise ValueError(f"No SHA-256 is recorded for the model {Path(path).name}.")
    if file_sha256(path) != recorded:
        raise ValueError(f"The model {Path(path).name} is not the recorded one (its SHA-256 differs). Delete its folder and build it again (scripts/build_app_models_v5.py for the app).")
    return joblib.load(path)
