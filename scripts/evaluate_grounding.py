"""Calculate grounding and output-reliability metrics from human annotations.

This evaluator never infers support from matching words. The evidence packet
and retrieved passage must be reviewed by people, and only adjudicated labels
enter the reported rates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_COLUMNS = {
    "item_type",
    "adjudicated_supported",
    "identifier_valid",
    "evaluator_1_supported",
    "evaluator_2_supported",
}
FINAL_REQUIRED_COLUMNS = {
    "run_id", "variant", "model_id", "model_version", "prompt_sha256",
    "retrieval_method", "attack_corpus_version", "input_record_id",
    "input_evidence_reference", "retrieved_passage_references", "item_id",
    "item_type", "item_text", "annotation_status", "model_citation_text",
    "evaluator_1_supported", "evaluator_1_support_rationale",
    "evaluator_2_supported", "evaluator_2_support_rationale",
    "adjudicated_supported", "evaluator_1_insufficient_evidence",
    "evaluator_2_insufficient_evidence", "insufficient_evidence",
    "adjudicated_uncertainty_appropriate", "adjudication_rationale",
}
VALID_TYPES = {"technique_id", "claim", "action"}


def _parse_bool(value):
    if pd.isna(value) or str(value).strip() == "":
        return None
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    if normalized in {"uncertain", "insufficient", "insufficient_evidence", "na", "n/a"}:
        return None
    raise ValueError(f"Expected Yes/No/Uncertain annotation, received {value!r}.")


def _rate(frame: pd.DataFrame, column: str, positive: bool = True) -> dict:
    if column not in frame:
        return {"rate": None, "eligible_count": 0, "total_count": int(len(frame))}
    eligible = frame[frame[column].notna()]
    if eligible.empty:
        return {"rate": None, "eligible_count": 0, "total_count": int(len(frame))}
    labels = eligible[column].astype(bool)
    value = float(labels.mean()) if positive else float((~labels).mean())
    return {"rate": value, "eligible_count": int(len(eligible)), "total_count": int(len(frame))}


def _kappa(frame: pd.DataFrame, first: str, second: str):
    if first not in frame or second not in frame:
        return None
    paired = frame[frame[first].notna() & frame[second].notna()]
    if paired.empty:
        return None
    if pd.concat([paired[first], paired[second]], ignore_index=True).nunique() < 2:
        # Kappa is undefined when every observed rating has the same category.
        return None
    # Pandas can retain mixed bool/None columns as object dtype, which recent
    # scikit-learn releases reject as an unknown target type. These annotation
    # judgments are categorical; normalize them to stable string categories.
    value = float(cohen_kappa_score(
        paired[first].map(str), paired[second].map(str)
    ))
    return value if math.isfinite(value) else None


def _nonempty(value) -> bool:
    return not pd.isna(value) and str(value).strip() != ""


def validate_final_annotations(frame: pd.DataFrame) -> None:
    """Reject blank, untraceable, unadjudicated, or incomplete final datasets."""
    missing = FINAL_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Final annotation file is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Final grounding evaluation requires at least one annotation row.")

    status = frame["annotation_status"].astype(str).str.strip().str.lower()
    if not status.eq("adjudicated").all():
        raise ValueError("Final grounding evaluation requires every included row to be adjudicated.")

    key_columns = ["run_id", "variant", "input_record_id", "item_id"]
    if frame[key_columns].apply(lambda column: column.astype(str).str.strip().eq("")).any().any():
        raise ValueError("Run, variant, record, and item IDs must be non-empty for every row.")
    if frame.duplicated(key_columns).any():
        raise ValueError("Duplicate run/variant/record/item annotation keys are not allowed.")

    for column in ("model_id", "model_version", "retrieval_method", "attack_corpus_version",
                   "input_evidence_reference", "retrieved_passage_references", "item_text",
                   "evaluator_1_support_rationale", "evaluator_2_support_rationale",
                   "adjudication_rationale"):
        if not frame[column].map(_nonempty).all():
            raise ValueError(f"Final annotation field {column!r} is blank on one or more rows.")

    for value in frame["prompt_sha256"].astype(str).str.strip():
        if len(value) != 64 or any(character not in "0123456789abcdefABCDEF" for character in value):
            raise ValueError("Every final row needs a 64-character hexadecimal prompt SHA-256.")

    normalized_types = frame["item_type"].astype(str).str.strip().str.lower()
    unknown = set(normalized_types) - VALID_TYPES
    if unknown:
        raise ValueError(f"Unsupported item_type values: {sorted(unknown)}")

    for row_index, row in frame.iterrows():
        insufficient = _parse_bool(row["insufficient_evidence"])
        if insufficient is None:
            raise ValueError(f"Row {row_index} needs an adjudicated insufficient-evidence Yes/No label.")
        for column in ("evaluator_1_insufficient_evidence", "evaluator_2_insufficient_evidence",
                       "adjudicated_uncertainty_appropriate"):
            if _parse_bool(row[column]) is None:
                raise ValueError(f"Row {row_index} has an incomplete {column} judgment.")

        for column in ("evaluator_1_supported", "evaluator_2_supported"):
            raw_value = row[column]
            if not _nonempty(raw_value):
                raise ValueError(f"Row {row_index} is missing {column}.")
            if _parse_bool(raw_value) is None and not insufficient:
                raise ValueError(f"Row {row_index} has an uncertain support label without insufficient evidence.")

        final_support = _parse_bool(row["adjudicated_supported"])
        if insufficient and final_support is not None:
            raise ValueError(f"Row {row_index} is insufficient but has a guessed supported/unsupported label.")
        if not insufficient and final_support is None:
            raise ValueError(f"Row {row_index} needs an adjudicated support label.")

        cited = _nonempty(row["model_citation_text"])
        if cited:
            citation_fields = (
                "evaluator_1_citation_correct", "evaluator_1_citation_rationale",
                "evaluator_2_citation_correct", "evaluator_2_citation_rationale",
                "adjudicated_citation_correct",
            )
            absent_columns = [field for field in citation_fields if field not in frame.columns]
            if absent_columns:
                raise ValueError(f"Cited output is missing annotation columns: {absent_columns}")
            for column in ("evaluator_1_citation_correct", "evaluator_2_citation_correct",
                           "adjudicated_citation_correct"):
                if _parse_bool(row[column]) is None:
                    raise ValueError(f"Row {row_index} has an incomplete {column} judgment.")
            for column in ("evaluator_1_citation_rationale", "evaluator_2_citation_rationale"):
                if not _nonempty(row[column]):
                    raise ValueError(f"Row {row_index} is missing {column}.")

        item_type = str(row["item_type"]).strip().lower()
        if item_type == "technique_id":
            mapping_fields = ["identifier_valid"]
            if not insufficient:
                mapping_fields.extend((
                    "evaluator_1_mapping_correct", "evaluator_1_mapping_rationale",
                    "evaluator_2_mapping_correct", "evaluator_2_mapping_rationale",
                    "adjudicated_mapping_correct",
                ))
            absent_columns = [field for field in mapping_fields if field not in frame.columns]
            if absent_columns:
                raise ValueError(f"Technique mapping row is missing columns: {absent_columns}")
            judgment_columns = ["identifier_valid"]
            if not insufficient:
                judgment_columns.extend((
                    "evaluator_1_mapping_correct", "evaluator_2_mapping_correct",
                    "adjudicated_mapping_correct",
                ))
            for column in judgment_columns:
                if _parse_bool(row[column]) is None:
                    raise ValueError(f"Row {row_index} has an incomplete {column} judgment.")
            if not insufficient:
                for column in ("evaluator_1_mapping_rationale", "evaluator_2_mapping_rationale"):
                    if not _nonempty(row[column]):
                        raise ValueError(f"Row {row_index} is missing {column}.")
        elif not insufficient:
            info_fields = (
                "evaluator_1_unsupported_information", "evaluator_2_unsupported_information",
                "adjudicated_unsupported_information",
            )
            absent_columns = [field for field in info_fields if field not in frame.columns]
            if absent_columns:
                raise ValueError(f"Claim/action row is missing columns: {absent_columns}")
            for column in info_fields:
                if _parse_bool(row[column]) is None:
                    raise ValueError(f"Row {row_index} has an incomplete {column} judgment.")


def evaluate(input_path: Path) -> dict:
    frame = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"Annotation file is missing columns: {sorted(missing)}")

    validate_final_annotations(frame)

    frame["item_type"] = frame["item_type"].str.strip().str.lower()
    unknown = set(frame["item_type"]) - VALID_TYPES
    if unknown:
        raise ValueError(f"Unsupported item_type values: {sorted(unknown)}")

    bool_columns = [
        column for column in frame.columns
        if column.endswith(("_supported", "_correct", "_valid", "_information", "_appropriate"))
        or "_insufficient_evidence" in column
        or column == "insufficient_evidence"
    ]
    for column in bool_columns:
        frame[column] = frame[column].map(_parse_bool)

    if "annotation_status" in frame:
        adjudicated = frame["annotation_status"].str.strip().str.lower().eq("adjudicated")
        # validate_final_annotations currently requires every included row to be
        # adjudicated, so there are no non-adjudicated rows to mask here. Avoid
        # assigning Python None into pandas nullable/boolean columns.
        if not adjudicated.all():
            raise ValueError("Final grounding evaluation requires every included row to be adjudicated.")

    paired_support = frame[
        frame["evaluator_1_supported"].notna()
        & frame["evaluator_2_supported"].notna()
    ]
    kappa_support = _kappa(frame, "evaluator_1_supported", "evaluator_2_supported")

    ids = frame[frame["item_type"] == "technique_id"]
    id_eligible = ids[ids["adjudicated_supported"].notna() & ids["identifier_valid"].notna()]
    if id_eligible.empty:
        fabricated_id_rate = None
        structurally_invalid_id_rate = None
    else:
        id_valid = id_eligible["identifier_valid"].astype(bool)
        mapping_supported = id_eligible["adjudicated_supported"].astype(bool)
        fabricated_id_rate = float((~id_valid | ~mapping_supported).mean())
        structurally_invalid_id_rate = float((~id_valid).mean())

    claims = frame[frame["item_type"] == "claim"]
    actions = frame[frame["item_type"] == "action"]
    supported_claims = _rate(claims, "adjudicated_supported")
    unsupported_actions = _rate(actions, "adjudicated_supported", positive=False)
    unsupported_items = frame[frame["item_type"].isin({"claim", "action"})]
    unsupported_information = _rate(
        unsupported_items, "adjudicated_unsupported_information"
    )
    mapping_correct = _rate(ids, "adjudicated_mapping_correct")
    cited_items = frame[frame["model_citation_text"].map(_nonempty)]
    citation_correct = _rate(cited_items, "adjudicated_citation_correct")
    uncertainty_appropriate = _rate(
        frame, "adjudicated_uncertainty_appropriate"
    )
    insufficient_rows = (
        frame[frame["insufficient_evidence"] == True]
        if "insufficient_evidence" in frame
        else frame.iloc[0:0]
    )
    uncertainty_on_insufficient = _rate(
        insufficient_rows, "adjudicated_uncertainty_appropriate"
    )
    insufficient = _rate(frame, "insufficient_evidence")

    return {
        "input_file": str(input_path),
        "annotation_rows": int(len(frame)),
        "paired_independent_support_annotations": int(len(paired_support)),
        "cohen_kappa_supported_labels": kappa_support,
        "cohen_kappa_mapping_correct": _kappa(
            frame, "evaluator_1_mapping_correct", "evaluator_2_mapping_correct"
        ),
        "cohen_kappa_citation_correct": _kappa(
            cited_items, "evaluator_1_citation_correct", "evaluator_2_citation_correct"
        ),
        "cohen_kappa_unsupported_information": _kappa(
            frame,
            "evaluator_1_unsupported_information",
            "evaluator_2_unsupported_information",
        ),
        "cohen_kappa_insufficient_evidence": _kappa(
            frame, "evaluator_1_insufficient_evidence", "evaluator_2_insufficient_evidence"
        ),
        "fabricated_id_rate": fabricated_id_rate,
        "structurally_invalid_id_rate": structurally_invalid_id_rate,
        "grounded_claim_rate": supported_claims["rate"],
        "unsupported_claim_rate": (
            1.0 - supported_claims["rate"] if supported_claims["rate"] is not None else None
        ),
        "unsupported_action_rate": unsupported_actions["rate"],
        "attack_technique_mapping_accuracy": mapping_correct["rate"],
        "citation_correctness_rate": citation_correct["rate"],
        "unsupported_information_rate": unsupported_information["rate"],
        "uncertainty_handling_rate": uncertainty_on_insufficient["rate"],
        "uncertainty_appropriateness_rate_all_adjudicated": uncertainty_appropriate["rate"],
        "insufficient_evidence_rate": insufficient["rate"],
        "counts": {
            "technique_ids": int(len(ids)),
            "adjudicated_technique_ids": int(len(id_eligible)),
            "claims": supported_claims,
            "actions": unsupported_actions,
            "mapping_correct": mapping_correct,
            "citation_correct": citation_correct,
            "items_with_citations": int(len(cited_items)),
            "items_without_citations": int(len(frame) - len(cited_items)),
            "unsupported_information": unsupported_information,
            "uncertainty_appropriate": uncertainty_appropriate,
            "uncertainty_on_insufficient_evidence": uncertainty_on_insufficient,
            "insufficient_evidence": insufficient,
        },
        "metric_notes": [
            "Rates use only adjudicated, non-uncertain labels; numerator, denominator, and total item counts are preserved.",
            "Fabricated-ID Rate includes structurally invalid IDs and IDs adjudicated unsupported by incident evidence.",
            "Citation correctness is a human entailment/provenance judgment; exact-string overlap alone is not sufficient.",
            "Uncertainty handling rate is calculated only on rows adjudicated to have insufficient input evidence.",
            "Insufficient evidence is a separate outcome and is not counted as a supported or unsupported class.",
            "No rate is a model probability or proof of operational safety.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "grounding_v2" / "grounding_metrics.json",
    )
    args = parser.parse_args()
    report = evaluate(args.annotations)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
