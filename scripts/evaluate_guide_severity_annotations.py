"""Merge returned blind GUIDE ratings and summarize pre-adjudication quality.

This script does not generate severity labels or model predictions. It checks
the two independent files, joins their organization-grouped split only after
ratings are returned, and reports agreement/support for human adjudication.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RATER_1 = ROOT / "data/risk_assessment/guide_severity_annotation_v2_annotator_1.csv"
DEFAULT_RATER_2 = ROOT / "data/risk_assessment/guide_severity_annotation_v2_annotator_2.csv"
DEFAULT_KEY = ROOT / "data/risk_assessment/private/guide_severity_sample_key.csv"
DEFAULT_OUT = ROOT / "data/risk_assessment/private/guide_severity_annotation_v2_audit"
ID = "incident_sample_id"
LABELS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def normalize_label(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip().upper()
    if not text:
        return ""
    if text not in LABELS:
        raise ValueError(f"Invalid severity label {value!r}; allowed values: {LABELS}")
    return text


def as_excluded(value: object) -> bool:
    if pd.isna(value) or not str(value).strip():
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "y", "exclude", "excluded"}


def insufficient_flags(merged: pd.DataFrame, reviewer_number: int) -> pd.Series:
    """Read explicit v2 flags and remain compatible with existing v1 sheets."""
    index = str(reviewer_number)
    flag = merged.get(
        f"evaluator_{index}_insufficient_evidence_flag",
        pd.Series("", index=merged.index),
    ).map(as_excluded)
    legacy = merged.get(
        f"evaluator_{index}_excluded_from_primary_evaluation",
        pd.Series("", index=merged.index),
    ).map(as_excluded)
    return flag | legacy


def raw_agreement(mask: pd.Series, first: pd.Series, second: pd.Series) -> dict:
    """Return exact-match count and proportion on the requested record subset."""
    total = int(mask.sum())
    if total == 0:
        return {"matching_pairs": 0, "total_pairs": 0, "proportion": None}
    matches = int((first[mask] == second[mask]).sum())
    return {
        "matching_pairs": matches,
        "total_pairs": total,
        "proportion": matches / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rater-1", type=Path, default=DEFAULT_RATER_1)
    parser.add_argument("--rater-2", type=Path, default=DEFAULT_RATER_2)
    parser.add_argument("--private-key", type=Path, default=DEFAULT_KEY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    for path in (args.rater_1, args.rater_2, args.private_key):
        if not path.exists():
            raise FileNotFoundError(path)

    rater1 = pd.read_csv(args.rater_1, keep_default_na=False)
    rater2 = pd.read_csv(args.rater_2, keep_default_na=False)
    key = pd.read_csv(args.private_key, keep_default_na=False)
    for label in ("evaluator_1_severity", "evaluator_2_severity"):
        required = {ID, label}
        frame = rater1 if label.startswith("evaluator_1") else rater2
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label} file is missing columns: {sorted(missing)}")
    if rater1[ID].duplicated().any() or rater2[ID].duplicated().any():
        raise ValueError("Reviewer files must contain each incident_sample_id at most once")
    if set(rater1[ID]) != set(rater2[ID]):
        raise ValueError("The two reviewer files do not contain the same incident IDs")
    if key[ID].duplicated().any() or set(key[ID]) != set(rater1[ID]):
        raise ValueError("Private sample key does not match the reviewer incident IDs")

    rater1["evaluator_1_severity"] = rater1["evaluator_1_severity"].map(normalize_label)
    rater2["evaluator_2_severity"] = rater2["evaluator_2_severity"].map(normalize_label)
    merged = rater1.merge(rater2, on=ID, how="inner", suffixes=("_r1", "_r2"), validate="one_to_one")
    merged = merged.merge(key[[ID, "sampling_split"]], on=ID, how="left", validate="one_to_one")

    e1 = merged["evaluator_1_severity"]
    e2 = merged["evaluator_2_severity"]
    valid_pair = e1.isin(LABELS) & e2.isin(LABELS)
    excluded1 = insufficient_flags(merged, 1)
    excluded2 = insufficient_flags(merged, 2)
    eligible_pair = valid_pair & ~excluded1 & ~excluded2
    inclusion1 = ~excluded1
    inclusion2 = ~excluded2

    def kappa(mask, a, b, weights=None, labels=None):
        if int(mask.sum()) < 2:
            return None
        value = float(cohen_kappa_score(
            a[mask], b[mask], labels=labels, weights=weights
        ))
        return value if math.isfinite(value) else None

    agreement = {
        "sampled_incidents": int(len(merged)),
        "complete_severity_rating_pairs": int(valid_pair.sum()),
        "eligible_pairs_after_both_exclusions": int(eligible_pair.sum()),
        "rater_1_excluded": int(excluded1.sum()),
        "rater_2_excluded": int(excluded2.sum()),
        "both_raters_excluded": int((excluded1 & excluded2).sum()),
        "one_or_more_raters_excluded": int((excluded1 | excluded2).sum()),
        "raw_label_agreement_all_complete_pairs": raw_agreement(valid_pair, e1, e2),
        "raw_label_agreement_eligible_pairs": raw_agreement(eligible_pair, e1, e2),
        "raw_label_cohen_kappa": kappa(valid_pair, e1, e2, labels=LABELS),
        "raw_label_quadratic_weighted_cohen_kappa": kappa(
            valid_pair, e1, e2, weights="quadratic", labels=LABELS
        ),
        "eligible_label_cohen_kappa": kappa(
            eligible_pair, e1, e2, labels=LABELS
        ),
        "eligible_label_quadratic_weighted_cohen_kappa": kappa(
            eligible_pair, e1, e2, weights="quadratic", labels=LABELS
        ),
        "inclusion_decision_cohen_kappa": kappa(
            pd.Series(True, index=merged.index),
            inclusion1.astype(str), inclusion2.astype(str),
            labels=["False", "True"],
        ),
        "insufficient_evidence_decision_raw_agreement": raw_agreement(
            pd.Series(True, index=merged.index), inclusion1, inclusion2
        ),
        "label_order": LABELS,
        "class_support_rater_1_all_ratings": {label: int((e1 == label).sum()) for label in LABELS},
        "class_support_rater_2_all_ratings": {label: int((e2 == label).sum()) for label in LABELS},
        "eligible_pair_support_by_consensus_class": {
            label: int(((e1 == label) & (e2 == label) & eligible_pair).sum()) for label in LABELS
        },
        "interpretation": "Agreement statistics only; no risk model predictions or severity performance are evaluated here.",
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pair_confusion = pd.DataFrame(
        confusion_matrix(e1[eligible_pair], e2[eligible_pair], labels=LABELS),
        index=[f"Rater_1_{label}" for label in LABELS],
        columns=[f"Rater_2_{label}" for label in LABELS],
    )
    pair_confusion.to_csv(args.output_dir / "pre_adjudication_confusion_matrix.csv")
    merged.to_csv(args.output_dir / "adjudication_ready_with_private_split.csv", index=False)
    (args.output_dir / "annotation_agreement.json").write_text(
        json.dumps(agreement, indent=2), encoding="utf-8"
    )
    print(json.dumps(agreement, indent=2))


if __name__ == "__main__":
    main()
