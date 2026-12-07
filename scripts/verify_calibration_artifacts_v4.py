"""Independently recompute calibration metrics from preserved prediction CSVs.

This verifier does not read source CSV data, fit models/calibrators, tune
thresholds, or write to historical result directories. It refuses to replace
its versioned output directory.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/calibration_abstention_v4/recalculation_v2"
BIN_COUNT = 15


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ece_rows(confidence: np.ndarray, correct: np.ndarray, *, label: str, kind: str) -> tuple[float, list[dict]]:
    rows = []
    n = len(confidence)
    total = 0.0
    for index in range(BIN_COUNT):
        lower, upper = index / BIN_COUNT, (index + 1) / BIN_COUNT
        mask = (confidence >= lower) & ((confidence <= upper) if index == BIN_COUNT - 1 else (confidence < upper))
        count = int(mask.sum())
        if not count:
            rows.append({"series": label, "kind": kind, "bin": index, "lower": lower, "upper": upper, "count": 0, "mean_confidence": None, "empirical_accuracy": None, "absolute_gap": None})
            continue
        mean_conf = float(confidence[mask].mean())
        empirical = float(correct[mask].mean())
        gap = abs(mean_conf - empirical)
        total += (count / n) * gap
        rows.append({"series": label, "kind": kind, "bin": index, "lower": lower, "upper": upper, "count": count, "mean_confidence": mean_conf, "empirical_accuracy": empirical, "absolute_gap": gap})
    return total, rows


def load_rows(path: Path, *, v3: bool, requested_method: str | None = None) -> tuple[list[dict], list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, float | None]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not v3 and requested_method is not None:
        rows = [row for row in rows if row["method"] == requested_method]
    if not rows:
        raise ValueError(f"No prediction rows: {path}")
    label_key = "true_attack_category" if v3 else "true_label"
    pred_key = "predicted_attack_category" if v3 else "predicted_label"
    prob_columns = [name for name in rows[0] if name.startswith("probability_")]
    classes = [name.removeprefix("probability_") for name in prob_columns]
    y_true = np.asarray([r[label_key] for r in rows], dtype=object)
    y_pred = np.asarray([r[pred_key] for r in rows], dtype=object)
    probabilities = np.asarray([[float(r[c]) for c in prob_columns] for r in rows], dtype=np.float64)
    if not np.isfinite(probabilities).all() or (probabilities < -1e-12).any():
        raise ValueError(f"Invalid probability values: {path}")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError(f"Probability rows do not sum to one: {path}")
    argmax_pred = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    argmax_match = np.asarray([a == b for a, b in zip(y_pred, argmax_pred, strict=True)])
    if not argmax_match.all():
        raise ValueError(f"Saved predictions differ from probability argmax on {int((~argmax_match).sum())} rows: {path}")

    if v3:
        accepted = np.asarray([r["accepted_by_frozen_threshold"].lower() == "true" for r in rows])
        confidence = probabilities.max(axis=1)
        frozen = json.loads((path.parent / "frozen_threshold.json").read_text(encoding="utf-8"))
        if frozen.get("status") != "FROZEN_BEFORE_TEST_EVALUATION" or frozen.get("selected_calibration_method") != "isotonic":
            raise ValueError("v3 frozen threshold artifact is not the expected pre-test isotonic selection")
        threshold = float(frozen["threshold"])
        if not np.array_equal(accepted, confidence >= threshold):
            raise ValueError("v3 accept flags disagree with the frozen threshold")
        method = "isotonic"
    else:
        method = rows[0]["method"]
        if any(r["method"] != method for r in rows):
            raise ValueError("Expected one method per v1/v2 filtered prediction file")
        threshold_text = rows[0]["threshold_selected_on_validation"]
        if threshold_text.strip():
            confidence = probabilities.max(axis=1)
            accepted = np.asarray([r["abstain"].lower() == "false" for r in rows])
            threshold = float(threshold_text)
            if not np.array_equal(accepted, confidence >= threshold):
                raise ValueError(f"Saved abstention flags disagree with frozen threshold: {path}")
        else:
            # The historical uncalibrated rows have no threshold policy; their
            # `abstain=False` values do not represent a validated acceptance rule.
            accepted = None
            threshold = None

    return rows, classes, y_true, y_pred, probabilities, accepted, threshold


def score(path: Path, *, v3: bool, series_prefix: str, requested_method: str | None = None) -> tuple[dict, list[dict]]:
    rows, classes, y_true, y_pred, p, accepted, meta = load_rows(path, v3=v3, requested_method=requested_method)
    threshold = meta
    one_hot = np.column_stack([y_true == c for c in classes]).astype(np.float64)
    confidence = p.max(axis=1)
    correct = y_pred == y_true
    top_ece, bins = ece_rows(confidence, correct, label=f"{series_prefix}:top_label", kind="top_label")
    classwise = []
    for column, cls in enumerate(classes):
        ece_value, class_bins = ece_rows(p[:, column], one_hot[:, column], label=f"{series_prefix}:{cls}", kind="one_vs_rest")
        classwise.append(ece_value)
        bins.extend(class_bins)
    selective_y = y_true[accepted] if accepted is not None else None
    selective_pred = y_pred[accepted] if accepted is not None else None
    accepted_count = int(accepted.sum()) if accepted is not None else None
    rejected_count = int(len(rows) - accepted_count) if accepted_count is not None else None
    metrics = {
        "source_csv": str(path.relative_to(ROOT)),
        "source_sha256": sha256(path),
        "rows": len(rows),
        "class_order": classes,
        "probability_row_sum_max_error": float(np.max(np.abs(p.sum(axis=1) - 1.0))),
        "probability_argmax_matches_saved_predictions": True,
        "multiclass_brier_score": float(np.mean(np.sum((p - one_hot) ** 2, axis=1))),
        "top_label_ece_15_equal_width_bins": top_ece,
        "classwise_ece_15_equal_width_bins_macro": float(np.mean(classwise)),
        "classwise_ece_15_equal_width_bins": dict(zip(classes, classwise, strict=True)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0)),
        "abstention_threshold_from_frozen_artifact": threshold,
        "accepted_rows": accepted_count,
        "rejected_rows": rejected_count,
        "coverage": float(accepted.mean()) if accepted is not None else None,
        "rejection_rate": float(1.0 - accepted.mean()) if accepted is not None else None,
        "accepted_accuracy": float(accuracy_score(selective_y, selective_pred)) if accepted is not None else None,
        "accepted_macro_f1_with_all_classes": float(f1_score(selective_y, selective_pred, labels=classes, average="macro", zero_division=0)) if accepted is not None else None,
        "accepted_set_error": float(1.0 - accuracy_score(selective_y, selective_pred)) if accepted is not None else None,
    }
    return metrics, bins


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-directory", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    output = Path(args.output_directory)
    if not output.is_absolute():
        output = ROOT / output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite verification output: {output}")
    jobs = [
        (ROOT / "results/unsw_nb15_calibration_abstention_v1/official_test_predictions.csv", False, "v1:uncalibrated"),
        (ROOT / "results/unsw_nb15_calibration_abstention_v1/official_test_predictions.csv", False, "v1:isotonic"),
        (ROOT / "results/unsw_nb15_calibration_abstention_v2/official_test_predictions.csv", False, "v2:uncalibrated"),
        (ROOT / "results/unsw_nb15_calibration_abstention_v2/official_test_predictions.csv", False, "v2:isotonic"),
        (ROOT / "results/unsw_calibration_abstention_v3/internal_group_test_predictions.csv", True, "v3:isotonic_internal_group_test"),
    ]
    scores: dict[str, dict] = {}
    bins_all: list[dict] = []
    for path, v3, _ in jobs:
        if not path.is_file():
            raise FileNotFoundError(path)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            methods = sorted({r["method"] for r in csv.DictReader(stream)}) if not v3 else ["isotonic"]
        for method in methods:
            metrics, bins = score(path, v3=v3, series_prefix=f"{path.parent.name}:{method}", requested_method=method if not v3 else None)
            scores[f"{path.parent.name}:{method}"] = metrics
            bins_all.extend(bins)

    # v1 and v2 intentionally preserve separate runs. Exact metric equality
    # is recorded, not assumed to mean independent replication.
    v1 = scores["unsw_nb15_calibration_abstention_v1:isotonic"]
    v2 = scores["unsw_nb15_calibration_abstention_v2:isotonic"]
    identical_v1_v2_metrics = all(
        abs(float(v1[key]) - float(v2[key])) <= 1e-12
        for key in ("multiclass_brier_score", "top_label_ece_15_equal_width_bins", "accuracy", "balanced_accuracy", "macro_f1")
    )
    output.mkdir(parents=True)
    (output / "independent_recalculation.json").write_text(json.dumps({
        "status": "RECOMPUTED_FROM_SAVED_PROBABILITY_ROWS; NO_FITTING_OR_TUNING",
        "official_test_metrics_are_not_independent_unseen_vector_validation": True,
        "v1_v2_isotonic_metric_vectors_equal_within_1e_12": identical_v1_v2_metrics,
        "verifier_script_sha256": sha256(Path(__file__).resolve()),
        "results": scores,
    }, indent=2), encoding="utf-8")
    with (output / "reliability_bins.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(bins_all[0]))
        writer.writeheader()
        writer.writerows(bins_all)
    print(json.dumps({"output": str(output.relative_to(ROOT)) if output.is_relative_to(ROOT) else str(output), "v1_v2_isotonic_equal": identical_v1_v2_metrics, "results": {k: {m: v[m] for m in ("rows", "multiclass_brier_score", "top_label_ece_15_equal_width_bins", "classwise_ece_15_equal_width_bins_macro", "accuracy", "balanced_accuracy", "macro_f1", "coverage", "rejection_rate", "accepted_accuracy", "accepted_set_error")} for k,v in scores.items()}}, indent=2))


if __name__ == "__main__":
    main()
