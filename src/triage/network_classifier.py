"""Inference helpers for the saved UNSW-NB15 attack-category model."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "unsw_nb15_multiclass" / "random_forest.joblib"
)
EXCLUDED_COLUMNS = {"id", "label", "attack_cat"}
MAX_CSV_UPLOAD_BYTES = 50 * 1024 * 1024


def validate_upload_size(size_bytes: int, max_bytes: int = MAX_CSV_UPLOAD_BYTES) -> None:
    """Reject oversized uploads before decoding them into an in-memory frame."""
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
        raise ValueError("CSV upload size must be a non-negative integer.")
    if size_bytes > max_bytes:
        raise ValueError(
            f"CSV is {size_bytes / (1024 * 1024):.1f} MiB; the research UI "
            f"limit is {max_bytes / (1024 * 1024):.0f} MiB. Use a reviewed "
            "offline batch workflow for larger files."
        )


def load_attack_classifier(model_path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    """Load the fitted UNSW-NB15 pipeline and check its inference contract."""

    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Attack-category model not found: {path}")

    model = joblib.load(path)
    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is None:
        raise ValueError(
            "The saved model does not expose its expected feature names. "
            "Retrain it with scripts/train_unsw_multiclass.py."
        )

    if not hasattr(model, "predict_proba"):
        raise TypeError("The saved attack-category model has no predict_proba method.")
    fitted_classifier = (
        model.named_steps.get("classifier")
        if hasattr(model, "named_steps")
        else None
    )
    if fitted_classifier is None or not hasattr(fitted_classifier, "classes_"):
        raise ValueError("The saved model is missing its fitted class labels.")

    return model


def predict_attack_categories(model: Any, rows: pd.DataFrame) -> pd.DataFrame:
    """Predict attack categories from UNSW-NB15 compatible flow records.

    The function drops known label/identifier fields before inference, checks
    the trained feature contract, and returns the supplied rows with model
    outputs. Scores are model probabilities and must not be interpreted as
    calibrated confidence or operational severity.
    """

    if not isinstance(rows, pd.DataFrame):
        raise TypeError("Flow records must be supplied as a pandas DataFrame.")
    if rows.empty:
        raise ValueError("The uploaded file contains no flow records.")

    expected = list(getattr(model, "feature_names_in_", []))
    if not expected:
        raise ValueError("The classifier is missing its expected feature schema.")

    model_rows = rows.drop(
        columns=[column for column in EXCLUDED_COLUMNS if column in rows.columns],
        errors="ignore",
    )
    missing = [column for column in expected if column not in model_rows.columns]
    if missing:
        preview = ", ".join(missing[:8])
        suffix = " …" if len(missing) > 8 else ""
        raise ValueError(
            f"The CSV is missing {len(missing)} required UNSW-NB15 feature(s): "
            f"{preview}{suffix}"
        )

    features = model_rows.loc[:, expected]
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    classes = list(model.named_steps["classifier"].classes_)

    output = rows.copy()
    output["predicted_attack_category"] = predictions
    output["model_score_uncalibrated"] = probabilities.max(axis=1)

    top_indices = probabilities.argsort(axis=1)[:, ::-1]
    for rank in range(min(3, len(classes))):
        selected = top_indices[:, rank]
        output[f"candidate_{rank + 1}"] = [classes[index] for index in selected]
        output[f"candidate_{rank + 1}_score"] = probabilities[
            range(len(output)), selected
        ]

    return output


def format_flow_context(
    row: pd.Series,
    feature_names: list[str],
    predicted_category: str,
    model_score: float,
) -> str:
    """Create a value-preserving textual representation of one flow row."""

    lines = [
        "Source: UNSW-NB15-compatible network-flow record",
        f"Predicted attack category: {predicted_category}",
        f"Classifier score (uncalibrated): {model_score:.6f}",
        "Observed feature values:",
    ]
    for feature in feature_names:
        if feature in row.index:
            lines.append(f"{feature}: {row[feature]}")

    lines.append(
        "The predicted category is a model output, not severity or confirmed behavior."
    )
    return "\n".join(lines)


def verify_flow_candidates(
    candidates: list[dict[str, Any]],
    verify_technique_id,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Check retrieved IDs against the local corpus; do not imply relevance."""

    verified: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for candidate in candidates:
        technique_id = candidate.get("id") if isinstance(candidate, dict) else None
        if isinstance(technique_id, str) and verify_technique_id(technique_id):
            verified.append(candidate)
        else:
            rejected.append(candidate if isinstance(candidate, dict) else {"value": candidate})
    return verified, rejected
