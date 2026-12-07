"""Prepare blinded severity evidence packets; this script never assigns labels.

Run from the project root. It reads the VCDB ZIP and WitFoo incident-signal
Parquet, writes separate reviewer forms, and stores the source-key mapping only
under data/risk_assessment/private/. Existing outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evidence.models import EvidencePacket
from src.evidence.vcdb import VCDB_ARCHIVE, iter_vcdb_records, make_vcdb_packet, vcdb_candidate
from src.evidence.witfoo import (
    WITFOO_SIGNALS,
    WITFOO_WITHHELD_FIELDS,
    load_witfoo_signal_groups,
    make_witfoo_packet,
    witfoo_candidate,
)
from src.severity.rubric import (
    CONFIDENCE_LEVELS,
    EVIDENCE_STATES,
    IMPACT_DIMENSIONS,
    IMPACT_LEVELS,
    SEVERITY_LABELS,
)

VCDB_PATH = PROJECT_ROOT / VCDB_ARCHIVE
WITFOO_PATH = PROJECT_ROOT / WITFOO_SIGNALS


DEFAULT_OUTPUT = PROJECT_ROOT / "data/risk_assessment/severity_review_v2"
DEFAULT_PRIVATE = PROJECT_ROOT / "data/risk_assessment/private/severity_review_v2"

COMMON_COLUMNS = (
    "case_id",
    "source_dataset",
    "source_version",
    "record_granularity",
    "source_record_id",
    "source_reference",
    "evidence_packet_reference",
    "evidence_items_file_reference",
    "available_evidence_ids",
    "evidence_summary",
    "packet_limitations",
    "attribution",
    "source_label_handling",
)
DIMENSION_COLUMNS = tuple(
    column
    for dimension in IMPACT_DIMENSIONS
    for column in (
        f"{dimension}_status",
        f"{dimension}_level",
        f"{dimension}_evidence_ids",
        f"{dimension}_notes",
    )
)
REVIEW_COLUMNS = (
    "evidence_sufficiency",
    "severity",
    "confidence_level",
    "likelihood_rating_0_4",
    "likelihood_evidence_ids",
    "impact_rating_0_4",
    "impact_evidence_ids",
    "rationale",
    "missing_information",
    "contradictory_evidence",
    "reviewer_notes",
)
REVIEWER_COLUMNS = (*COMMON_COLUMNS, *DIMENSION_COLUMNS, *REVIEW_COLUMNS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_cell(value: Any) -> str:
    """Avoid spreadsheet formula execution while retaining raw packets in JSONL."""

    if value is None:
        return ""
    text = value if isinstance(value, str) else str(value)
    if text[:1] in ("=", "+", "-", "@"):
        return "'" + text
    return text


def _select_vcdb(count: int, seed: int) -> tuple[list[tuple[str, dict[str, Any]]], dict[str, int]]:
    candidates: list[tuple[str, dict[str, Any]]] = []
    records_scanned = 0
    parse_errors = 0
    parsed_records_with_ai_marker_seen = 0
    for member, record, error in iter_vcdb_records(VCDB_PATH):
        records_scanned += 1
        if error:
            parse_errors += 1
            continue
        assert record is not None
        notes = str((record.get("plus") or {}).get("analyst_notes") or "").lower()
        if any(token in notes for token in ("encoded by ai", "claude", "gpt")):
            parsed_records_with_ai_marker_seen += 1
        if vcdb_candidate(record):
            candidates.append((member, record))

    candidates.sort(key=lambda pair: str(pair[1].get("incident_id") or pair[0]))
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected: list[tuple[str, dict[str, Any]]] = []
    seen_victims: set[str] = set()
    for member, record in candidates:
        victim = record.get("victim") or {}
        group = str(victim.get("victim_id") or record.get("source_id") or record.get("incident_id") or member)
        if group in seen_victims:
            continue
        seen_victims.add(group)
        selected.append((member, record))
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Requested {count} VCDB cases; only {len(selected)} eligible unique-victim cases were found.")
    return selected, {
        "record_json_files_scanned": records_scanned,
        "parse_errors": parse_errors,
        "parsed_records_with_ai_marker_seen": parsed_records_with_ai_marker_seen,
        "candidate_records_before_unique_victim_sampling": len(candidates),
        "selected_unique_victim_cases": len(selected),
    }


def _select_witfoo(count: int, seed: int) -> tuple[list[EvidencePacket], dict[str, int]]:
    groups, profile = load_witfoo_signal_groups(WITFOO_PATH)
    candidates = [
        (incident_id, rows)
        for incident_id, rows in groups.items()
        if witfoo_candidate(incident_id, rows)
    ]
    candidates.sort(key=lambda pair: pair[0])
    random.Random(seed).shuffle(candidates)
    chosen = candidates[:count]
    if len(chosen) != count:
        raise ValueError(f"Requested {count} WitFoo cases; only {len(chosen)} eligible cases were found.")
    packets = [make_witfoo_packet(incident_id, rows) for incident_id, rows in chosen]
    profile["eligible_incidents_with_2_to_20_nonoverlapping_signals"] = len(candidates)
    profile["selected_cases"] = len(packets)
    profile["selected_signal_count"] = sum(len(packet.evidence_items) for packet in packets)
    return packets, profile


def _packet_common(packet: EvidencePacket) -> dict[str, str]:
    label_handling = (
        "No severity label is supplied; source coding is not converted to severity."
        if packet.source_dataset == "VCDB"
        else "Automated labels, scores, technique tags, disposition, and generated report text are withheld."
    )
    return {
        "case_id": packet.case_id,
        "source_dataset": packet.source_dataset,
        "source_version": packet.source_version,
        "record_granularity": packet.record_granularity,
        "source_record_id": packet.source_record_id,
        "source_reference": packet.source_reference,
        "evidence_packet_reference": "evidence_packets.jsonl#case_id=" + packet.case_id,
        "evidence_items_file_reference": "evidence_items.csv#case_id=" + packet.case_id,
        "available_evidence_ids": ";".join(item.evidence_id for item in packet.evidence_items),
        "evidence_summary": packet.evidence_summary,
        "evidence_items_json": json.dumps([item.__dict__ for item in packet.evidence_items], ensure_ascii=False),
        "packet_limitations": json.dumps(packet.limitations, ensure_ascii=False),
        "attribution": packet.attribution,
        "source_label_handling": label_handling,
    }


def _review_row(packet: EvidencePacket) -> dict[str, str]:
    row = _packet_common(packet)
    for dimension in IMPACT_DIMENSIONS:
        row.update(
            {
                f"{dimension}_status": "",
                f"{dimension}_level": "",
                f"{dimension}_evidence_ids": "",
                f"{dimension}_notes": "",
            }
        )
    row.update({column: "" for column in REVIEW_COLUMNS})
    return {column: row.get(column, "") for column in REVIEWER_COLUMNS}


def _write_csv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _safe_cell(row.get(key, "")) for key in columns})


def _write_adjudication_template(path: Path, packets: list[EvidencePacket]) -> None:
    columns = (
        *COMMON_COLUMNS,
        "reviewer_1_evidence_sufficiency",
        "reviewer_1_severity",
        "reviewer_1_confidence",
        "reviewer_1_likelihood_rating_0_4",
        "reviewer_1_impact_rating_0_4",
        "reviewer_1_rationale",
        "reviewer_2_evidence_sufficiency",
        "reviewer_2_severity",
        "reviewer_2_confidence",
        "reviewer_2_likelihood_rating_0_4",
        "reviewer_2_impact_rating_0_4",
        "reviewer_2_rationale",
        "adjudicator_final_severity",
        "adjudication_explanation",
        "adjudication_status",
        "unresolved_reason",
    )
    rows = []
    for packet in packets:
        row = _packet_common(packet)
        row.update({column: "" for column in columns if column not in row})
        # A blank template has not entered adjudication yet. Reserve
        # UNRESOLVED for a human adjudicator's explicit final decision.
        row["adjudication_status"] = "PENDING"
        rows.append(row)
    _write_csv(path, rows, columns)


def _write_evidence_items(path: Path, packets: list[EvidencePacket]) -> None:
    """Write a spreadsheet-friendly normalized evidence table."""

    columns = (
        "case_id",
        "evidence_id",
        "evidence_class",
        "evidence_text",
        "source_path",
        "source_record_id",
        "source_pointer",
        "source_url",
        "source_timestamp",
        "limitations",
    )
    rows = []
    for packet in packets:
        for item in packet.evidence_items:
            rows.append(
                {
                    "case_id": packet.case_id,
                    "evidence_id": item.evidence_id,
                    "evidence_class": item.evidence_class,
                    "evidence_text": item.text,
                    "source_path": item.source_path,
                    "source_record_id": item.source_record_id,
                    "source_pointer": item.source_pointer,
                    "source_url": item.source_url,
                    "source_timestamp": item.source_timestamp,
                    "limitations": json.dumps(item.limitations, ensure_ascii=False),
                }
            )
    _write_csv(path, rows, columns)


def _validate_spreadsheet_cell_lengths(paths: list[Path], max_chars: int = 30_000) -> dict[str, int]:
    """Fail preparation if a CSV cell is too long for common spreadsheet tools."""

    maxima: dict[str, int] = {}
    for path in paths:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            next(reader, None)
            maximum = max(
                (len(cell) for row in reader for cell in row),
                default=0,
            )
        maxima[path.name] = maximum
        if maximum > max_chars:
            raise ValueError(
                f"{path.name} has a {maximum}-character cell; maximum allowed is {max_chars}."
            )
    return maxima


def prepare_pack(
    output_dir: Path = DEFAULT_OUTPUT,
    private_dir: Path = DEFAULT_PRIVATE,
    *,
    vcdb_count: int = 50,
    witfoo_count: int = 50,
    seed: int = 20261205,
) -> dict[str, Any]:
    if vcdb_count < 0 or witfoo_count < 0 or vcdb_count + witfoo_count == 0:
        raise ValueError("Choose positive annotation counts for VCDB and/or WitFoo.")
    if output_dir.exists() or private_dir.exists():
        raise FileExistsError("Output or private-key directory already exists; refusing to overwrite.")

    vcdb_selected, vcdb_profile = _select_vcdb(vcdb_count, seed) if vcdb_count else ([], {})
    witfoo_packets, witfoo_profile = _select_witfoo(witfoo_count, seed + 1) if witfoo_count else ([], {})
    vcdb_packets = [make_vcdb_packet(record, member) for member, record in vcdb_selected]
    packets = vcdb_packets + witfoo_packets
    if len({packet.case_id for packet in packets}) != len(packets):
        raise ValueError("Generated case IDs are not unique.")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    private_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="severity_pack_", dir=output_dir.parent) as temp_public_name:
        temp_public = Path(temp_public_name)
        temp_private = Path(tempfile.mkdtemp(prefix="severity_key_", dir=private_dir.parent))
        try:
            packets_path = temp_public / "evidence_packets.jsonl"
            with packets_path.open("w", encoding="utf-8", newline="\n") as handle:
                for packet in packets:
                    handle.write(json.dumps(packet.to_dict(), ensure_ascii=False) + "\n")

            base_rows = [_review_row(packet) for packet in packets]
            order_1 = list(base_rows)
            order_2 = list(base_rows)
            random.Random(seed + 11).shuffle(order_1)
            random.Random(seed + 29).shuffle(order_2)
            _write_csv(temp_public / "reviewer_1.csv", order_1, REVIEWER_COLUMNS)
            _write_csv(temp_public / "reviewer_2.csv", order_2, REVIEWER_COLUMNS)
            _write_adjudication_template(temp_public / "adjudication_template.csv", packets)
            _write_evidence_items(temp_public / "evidence_items.csv", packets)

            key_columns = ("case_id", "source_dataset", "source_version", "source_record_id", "source_reference", "source_packet_pointer")
            key_rows = []
            for packet in packets:
                key_rows.append(
                    {
                        "case_id": packet.case_id,
                        "source_dataset": packet.source_dataset,
                        "source_version": packet.source_version,
                        "source_record_id": packet.source_record_id,
                        "source_reference": packet.source_reference,
                        "source_packet_pointer": packet.evidence_items[0].source_path if packet.evidence_items else "",
                    }
                )
            _write_csv(temp_private / "case_source_key.csv", key_rows, key_columns)

            allowed_values = {
                "severity": list(SEVERITY_LABELS),
                "evidence_sufficiency": ["SUFFICIENT", "INSUFFICIENT"],
                "confidence_level": list(CONFIDENCE_LEVELS),
                "impact_dimension_status": list(EVIDENCE_STATES),
                "impact_dimension_level": list(IMPACT_LEVELS),
                "likelihood_and_impact_rating": [0, 1, 2, 3, 4],
                "adjudication_status": ["PENDING", "ADJUDICATED", "UNRESOLVED"],
                "risk_index_formula": "100 * (likelihood_rating_0_4 / 4) * (impact_rating_0_4 / 4)",
            }
            (temp_public / "allowed_values.json").write_text(
                json.dumps(allowed_values, indent=2) + "\n", encoding="utf-8"
            )
            (temp_public / "README.md").write_text(
                "# Independent Severity Review Pack v2\n\n"
                "This pack contains source-backed evidence and blank response fields. "
                "It contains no severity labels. Give Reviewer 1 `reviewer_1.csv` plus "
                "`evidence_items.csv`; give Reviewer 2 `reviewer_2.csv` plus that same evidence table. "
                "Each reviewer must keep their response file private. Do not share ratings or rationale "
                "until both files are returned and locked. Do not provide the private "
                "source-key CSV or adjudication template to either reviewer.\n\n"
                "Filter `evidence_items.csv` by `case_id` to inspect the case evidence, with one item per row. "
                "The reviewer forms contain the same cases/context but randomized row orders; evidence IDs "
                "refer to that table. `evidence_packets.jsonl` preserves full packet serialization. "
                "The coordinator-only adjudication template starts with status PENDING; only an adjudicator may change it to ADJUDICATED or UNRESOLVED after both reviews.\n\n"
                "Follow `docs/SEVERITY_FRAMEWORK.md` and `docs/REVIEWER_ANNOTATION_GUIDE.md`. "
                "Use `INSUFFICIENT` evidence status and leave severity blank rather than guessing. "
                "Do not map VCDB, GUIDE, network-flow, or WitFoo source labels to TriageMind severity.\n\n"
                "The numeric risk index is an unvalidated, non-probability impact×likelihood "
                "index computed after review. It does not automatically determine severity.\n",
                encoding="utf-8",
            )

            source_inputs = {
                "vcdb_archive": {
                    "path": str(VCDB_PATH.relative_to(PROJECT_ROOT)),
                    "size_bytes": VCDB_PATH.stat().st_size,
                    "sha256": _sha256(VCDB_PATH),
                },
                "witfoo_incident_signals": {
                    "path": str(WITFOO_PATH.relative_to(PROJECT_ROOT)),
                    "size_bytes": WITFOO_PATH.stat().st_size,
                    "sha256": _sha256(WITFOO_PATH),
                },
            }
            cell_maxima = _validate_spreadsheet_cell_lengths(
                [
                    temp_public / "reviewer_1.csv",
                    temp_public / "reviewer_2.csv",
                    temp_public / "adjudication_template.csv",
                    temp_public / "evidence_items.csv",
                ]
            )
            manifest = {
                "status": "prepared_blank_human_review_forms",
                "created_by": "prepare_severity_review_pack.py",
                "preparation_script_sha256": _sha256(Path(__file__).resolve()),
                "python_version": platform.python_version(),
                "selection_seed": seed,
                "selection": {
                    "vcdb_count": vcdb_count,
                    "witfoo_count": witfoo_count,
                    "vcdb_rule": "Reviewed/Finalized, summary, HTTP(S) source reference, at least one CIA field, and no AI/Claude/GPT marker in analyst notes; one record per victim_id/source_id group.",
                    "witfoo_rule": "2–20 incident-linked signals; all signals belong only to one incident; dataset label/score/ATT&CK/disposition/report fields excluded.",
                    "reviewer_orders": "same cases/context; independent deterministic row shuffles",
                },
                "source_profile": {"vcdb": vcdb_profile, "witfoo": witfoo_profile},
                "source_inputs": source_inputs,
                "case_count": len(packets),
                "case_ids": sorted(packet.case_id for packet in packets),
                "human_labels_entered": False,
                "severity_labels": list(SEVERITY_LABELS),
                "risk_index_is_validated": False,
                "risk_index_is_probability": False,
                "withheld_witfoo_fields": list(WITFOO_WITHHELD_FIELDS),
                "spreadsheet_formula_safety": "CSV cells beginning with =, +, -, or @ are apostrophe-prefixed; evidence_packets.jsonl preserves packet text.",
                "spreadsheet_cell_validation": {
                    "maximum_characters": 30_000,
                    "observed_max_by_csv": cell_maxima,
                },
                "outputs": {},
            }
            for name in ("evidence_packets.jsonl", "evidence_items.csv", "reviewer_1.csv", "reviewer_2.csv", "adjudication_template.csv", "allowed_values.json", "README.md"):
                path = temp_public / name
                manifest["outputs"][name] = {"size_bytes": path.stat().st_size, "sha256": _sha256(path)}
            key_path = temp_private / "case_source_key.csv"
            manifest["private_key"] = {
                "path": str((private_dir / "case_source_key.csv").relative_to(PROJECT_ROOT)),
                "size_bytes": key_path.stat().st_size,
                "sha256": _sha256(key_path),
            }
            (temp_public / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            # Final paths were checked as absent above; these are new outputs only.
            os.replace(temp_public, output_dir)
            os.replace(temp_private, private_dir)
        except Exception:
            if temp_private.exists():
                import shutil

                shutil.rmtree(temp_private)
            raise
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--private-dir", type=Path, default=DEFAULT_PRIVATE)
    parser.add_argument("--vcdb-count", type=int, default=50)
    parser.add_argument("--witfoo-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    manifest = prepare_pack(
        args.output_dir,
        args.private_dir,
        vcdb_count=args.vcdb_count,
        witfoo_count=args.witfoo_count,
        seed=args.seed,
    )
    print(json.dumps({key: manifest[key] for key in ("status", "case_count", "source_profile", "outputs", "private_key")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

