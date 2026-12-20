"""Combine the 14 Dec 2026 independent reviews with the returned R3 adjudications.

Validates the original inputs, preserves their hashes, and writes a new 300-case
human-label artifact. It does not edit reviewer files, the blank legacy template,
models, or model-evaluation results.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.flow_studies import final_labels, parse_severity_form  # noqa: E402

PACK = ROOT / "data/human_study_v1/severity_v2_main300"
R1 = PACK / "returned/received_20261214/reviewer_1_main_received.csv"
R2 = PACK / "returned/received_20261214/reviewer_2_main_received.csv"
R3 = PACK / "adjudication_20261214/returned/adjudication_main_20261214.csv"
MANIFEST = PACK / "adjudication_20261214/manifest.json"
DEFAULT_OUT = ROOT / "results/human_study_v1/severity_main/run_20261216_r3_adjudication_v1"
LABEL_COLUMNS = ("case_id", "final_sufficiency", "final_severity", "label_source", "adjudicator_id", "adjudication_note")
ORDER = ("Low", "Medium", "High", "Critical")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f"Refusing to overwrite existing output directory: {out}")
    if not out.is_relative_to(ROOT.resolve()):
        raise SystemExit("Output must remain inside the TriageMind project.")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    r1_rows, r2_rows, r3_rows = read_csv(R1), read_csv(R2), read_csv(R3)
    input_paths = {"reviewer_1": R1, "reviewer_2": R2, "reviewer_3_adjudication": R3}
    for slot, path in ((1, R1), (2, R2)):
        relative = path.relative_to(ROOT).as_posix()
        if sha256(path) != manifest["inputs_sha256"][relative]:
            raise SystemExit(f"Reviewer {slot} input hash differs from adjudication manifest.")

    a = parse_severity_form(r1_rows, "R1")
    b = parse_severity_form(r2_rows, "R2")
    if len(a) != 300 or set(a) != set(b):
        raise SystemExit("The independent review files must contain the same 300 cases.")
    disagreements = {
        case for case in a
        if (a[case]["sufficiency"], a[case]["severity"]) != (b[case]["sufficiency"], b[case]["severity"])
    }
    r3_ids = [row.get("case_id", "").strip() for row in r3_rows]
    if len(r3_rows) != len(disagreements) or len(set(r3_ids)) != len(r3_ids) or set(r3_ids) != disagreements:
        raise SystemExit("R3 adjudications do not match the current disagreement set exactly.")
    if any(row.get("adjudicator_id", "").strip() != "R3" for row in r3_rows):
        raise SystemExit("Expected a single adjudicator ID, R3.")
    if any(not row.get("note", "").strip() for row in r3_rows):
        raise SystemExit("Every adjudication must include its written rationale.")

    labels = final_labels(a, b, r3_rows)
    if len(labels) != 300 or any(value not in ORDER for value in labels.values()):
        raise SystemExit("Final label set is incomplete or contains an invalid severity.")
    r3_by_case = {row["case_id"].strip(): row for row in r3_rows}
    output_rows = []
    for case in sorted(labels):
        first = (a[case]["sufficiency"], a[case]["severity"])
        second = (b[case]["sufficiency"], b[case]["severity"])
        adjudicated = case in disagreements
        source = r3_by_case.get(case, {})
        output_rows.append({
            "case_id": case,
            "final_sufficiency": "SUFFICIENT" if labels[case] is not None else "INSUFFICIENT",
            "final_severity": labels[case] or "",
            "label_source": "R3_ADJUDICATED" if adjudicated else "R1_R2_AGREEMENT",
            "adjudicator_id": source.get("adjudicator_id", ""),
            "adjudication_note": source.get("note", ""),
        })

    out.mkdir(parents=True)
    labels_path = out / "final_labels.csv"
    with labels_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)

    class_counts = Counter(labels.values())
    summary = {
        "study": "TriageMind 14 Dec 2026 independent severity review, adjudicated",
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "status": "HUMAN_LABELS_ADJUDICATED; MODEL_EVALUATION_NOT_RUN",
        "cases": len(labels),
        "reviewer_agreements_used": len(labels) - len(disagreements),
        "r3_adjudications": len(disagreements),
        "insufficient_evidence_final": sum(row["final_sufficiency"] == "INSUFFICIENT" for row in output_rows),
        "final_class_counts": {label: class_counts[label] for label in ORDER},
        "input_sha256": {name: sha256(path) for name, path in input_paths.items()},
        "final_labels_sha256": sha256(labels_path),
        "limitation": "All labels in this artifact are independent human judgments. This artifact is not a model evaluation; check whether flow records were used during model fitting or selection before calling any evaluation held out.",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
