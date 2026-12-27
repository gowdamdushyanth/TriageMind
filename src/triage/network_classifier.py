"""Inference helpers for the saved UNSW-NB15 attack-category model."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.model_file import load_beside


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

    model = load_beside(path)  # refused if the file is not the recorded one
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


def build_training_reference_row(
    training_features: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """Build a deterministic per-feature median/mode reference from training data.

    This reference is used only for a one-feature-at-a-time prediction
    sensitivity diagnostic. It is not a SHAP background distribution and does
    not represent a jointly observed network flow.
    """

    if not isinstance(training_features, pd.DataFrame) or training_features.empty:
        raise ValueError("Training reference data must be a non-empty DataFrame.")
    if not feature_names or any(name in EXCLUDED_COLUMNS for name in feature_names):
        raise ValueError("A non-empty predictor-only feature list is required.")

    missing = [name for name in feature_names if name not in training_features.columns]
    if missing:
        raise ValueError(f"Training reference is missing predictors: {missing[:8]}")

    reference: dict[str, Any] = {}
    for name in feature_names:
        values = training_features[name].dropna()
        if values.empty:
            raise ValueError(f"Training predictor {name!r} has no observed values.")
        if pd.api.types.is_numeric_dtype(values.dtype):
            reference[name] = float(values.median())
        else:
            modes = values.mode(dropna=True)
            if modes.empty:
                raise ValueError(f"Training predictor {name!r} has no usable mode.")
            # pandas mode returns deterministic sorted values for ties.
            reference[name] = modes.iloc[0]

    return pd.DataFrame([reference], columns=feature_names)


def single_feature_reference_sensitivity(
    model: Any,
    row: pd.Series | pd.DataFrame,
    reference_row: pd.Series | pd.DataFrame,
) -> pd.DataFrame:
    """Measure probability changes after replacing one feature at a time.

    The reported delta is for the original row's top predicted class. This is
    a model-sensitivity diagnostic, not a causal attribution, SHAP value,
    feature importance estimate, or evidence that the reference is realistic.
    """

    expected = list(getattr(model, "feature_names_in_", []))
    if not expected:
        raise ValueError("The classifier is missing its expected feature schema.")

    if isinstance(row, pd.Series):
        row_frame = row.to_frame().T
    elif isinstance(row, pd.DataFrame):
        row_frame = row.copy()
    else:
        raise TypeError("The selected flow must be a pandas Series or DataFrame.")
    if len(row_frame) != 1:
        raise ValueError("Sensitivity analysis requires exactly one flow row.")

    if isinstance(reference_row, pd.Series):
        reference_frame = reference_row.to_frame().T
    elif isinstance(reference_row, pd.DataFrame):
        reference_frame = reference_row.copy()
    else:
        raise TypeError("The reference must be a pandas Series or DataFrame.")
    if len(reference_frame) != 1:
        raise ValueError("The reference must contain exactly one row.")

    missing_row = [name for name in expected if name not in row_frame.columns]
    missing_reference = [name for name in expected if name not in reference_frame.columns]
    if missing_row:
        raise ValueError(f"Selected flow is missing predictors: {missing_row[:8]}")
    if missing_reference:
        raise ValueError(f"Reference is missing predictors: {missing_reference[:8]}")

    original = row_frame.loc[:, expected].copy()
    reference = reference_frame.loc[:, expected].iloc[0]
    original_probabilities = np.asarray(model.predict_proba(original), dtype=float)
    classes = np.asarray(
        getattr(
            getattr(model, "named_steps", {}).get("classifier"),
            "classes_",
            getattr(model, "classes_", []),
        ),
        dtype=object,
    )
    if (
        original_probabilities.shape != (1, len(classes))
        or len(classes) == 0
        or not np.isfinite(original_probabilities).all()
    ):
        raise ValueError("The classifier returned invalid probability output.")

    class_index = int(np.argmax(original_probabilities[0]))
    predicted_class = str(classes[class_index])
    original_probability = float(original_probabilities[0, class_index])
    rows: list[dict[str, Any]] = []

    for feature in expected:
        perturbed = original.copy()
        perturbed.loc[perturbed.index[0], feature] = reference[feature]
        perturbed_probabilities = np.asarray(model.predict_proba(perturbed), dtype=float)
        if (
            perturbed_probabilities.shape != (1, len(classes))
            or not np.isfinite(perturbed_probabilities).all()
        ):
            raise ValueError("The classifier returned invalid perturbed probabilities.")
        substituted_probability = float(perturbed_probabilities[0, class_index])
        rows.append(
            {
                "feature": feature,
                "observed_value": original.iloc[0][feature],
                "training_reference_value": reference[feature],
                "original_predicted_class": predicted_class,
                "original_class_probability": original_probability,
                "substituted_class_probability": substituted_probability,
                "probability_delta": substituted_probability - original_probability,
            }
        )

    return (
        pd.DataFrame(rows)
        .assign(absolute_delta=lambda frame: frame["probability_delta"].abs())
        .sort_values(["absolute_delta", "feature"], ascending=[False, True])
        .drop(columns="absolute_delta")
        .reset_index(drop=True)
    )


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
