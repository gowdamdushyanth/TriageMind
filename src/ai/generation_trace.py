"""Opt-in local archive for authorized Gemini research runs."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DEFAULT_TRACE_DIR = Path(__file__).resolve().parents[2] / "data" / "grounding" / "authorized_generation_runs"
DEFAULT_SHADOW_TRACE_DIR = Path(__file__).resolve().parents[2] / "data" / "grounding" / "shadow_evaluation_v2"


def archive_generation_trace(payload: dict[str, Any], directory: str | Path = DEFAULT_TRACE_DIR) -> Path:
    """Write a unique trace atomically; callers must obtain user opt-in first."""
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record.setdefault("trace_schema", "triagemind_gemini_trace_v1")
    record.setdefault("created_at_utc", datetime.now(timezone.utc).isoformat())
    record.setdefault("run_id", uuid.uuid4().hex)
    filename = f"{record['created_at_utc'][:10]}_{record['run_id']}.json"
    final_path = output_dir / filename
    temp_path = output_dir / f".{filename}.{uuid.uuid4().hex}.tmp"
    encoded = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
    try:
        with temp_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        # Unique run IDs mean this must not replace an existing artifact.
        if final_path.exists():
            raise FileExistsError(f"Refusing to replace existing trace: {final_path}")
        temp_path.rename(final_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return final_path


def archive_shadow_generation_trace(
    payload: dict[str, Any],
    directory: str | Path = DEFAULT_SHADOW_TRACE_DIR,
) -> Path:
    """Archive an explicitly opted-in raw generation outside user-facing data.

    The shadow directory is excluded from version control. Callers must still
    obtain authorization to retain the submitted logs and model output.
    """
    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    record = dict(payload)
    record["trace_schema"] = "triagemind_shadow_generation_trace_v2"
    record.setdefault("created_at_utc", datetime.now(timezone.utc).isoformat())
    record.setdefault("run_id", uuid.uuid4().hex)
    record["shadow_only"] = True
    record["user_facing_accepted"] = False
    filename = f"{record['created_at_utc'][:10]}_{record['run_id']}.json"
    final_path = output_dir / filename
    temp_path = output_dir / f".{filename}.{uuid.uuid4().hex}.tmp"
    encoded = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
    try:
        with temp_path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if final_path.exists():
            raise FileExistsError(f"Refusing to replace existing shadow trace: {final_path}")
        temp_path.rename(final_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return final_path
