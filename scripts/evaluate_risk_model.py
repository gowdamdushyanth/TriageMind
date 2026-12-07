"""Evaluate TriageMind risk bands against reference severity labels.

The current dataset contains illustrative synthetic labels.
Results are pipeline diagnostics, not evidence of real-world accuracy.
"""

from pathlib import Path
import sys

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.risk.risk_assessment import assess_risk_components


LABELS = ["Informational", "Low", "Medium", "High", "Critical"]


def main():
    input_path = ROOT / "data" / "risk_assessment" / "labelled_incidents.csv"
    output_dir = ROOT / "results" / "risk_assessment"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)

    required_columns = {
        "incident_id",
        "category",
        "reference_severity",
        "labeling_rationale",
        "label_source",
        "logs",
    }

    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if df.empty:
        raise ValueError("Dataset contains no incidents.")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Dataset contains missing required values.")

    invalid_labels = sorted(set(df["reference_severity"]) - set(LABELS))
    if invalid_labels:
        raise ValueError(f"Unsupported reference severity labels: {invalid_labels}")

    results = []

    for _, row in df.iterrows():
        assessment = assess_risk_components(
            logs=str(row["logs"]),
            severity=str(row["reference_severity"]),
            confidence=0.80,
            category=str(row["category"]),
        )

        components = assessment.components

        results.append(
            {
                "incident_id": row["incident_id"],
                "category": row["category"],
                "reference_severity": row["reference_severity"],
                "risk_score": assessment.result.score,
                "risk_band": assessment.result.severity,
                "attack_probability": components.attack_probability,
                "consequence": components.consequence,
                "exploitability": components.exploitability,
                "impact": components.impact,
                "threat_intensity": components.threat_intensity,
                "labeling_rationale": row["labeling_rationale"],
                "label_source": row["label_source"],
            }
        )

    result_df = pd.DataFrame(results)

    predictions_path = output_dir / "risk_evaluation_predictions.csv"
    result_df.to_csv(predictions_path, index=False)

    y_true = result_df["reference_severity"]
    y_pred = result_df["risk_band"]

    print("\nTriageMind Risk Assessment — Pipeline Evaluation")
    print("=" * 70)
    print(f"Incidents evaluated: {len(result_df)}")

    print("\nRisk score and band by incident:")
    print(
        result_df[
            [
                "incident_id",
                "reference_severity",
                "risk_score",
                "risk_band",
            ]
        ].to_string(index=False)
    )

    print("\nComponent-level diagnostics:")
    component_columns = [
        "attack_probability",
        "consequence",
        "exploitability",
        "impact",
        "threat_intensity",
    ]
    print(
        result_df[
            ["incident_id", "reference_severity"] + component_columns
        ].to_string(index=False)
    )

    print("\nDiagnostic metrics (interpret cautiously):")
    print(f"Accuracy:          {accuracy_score(y_true, y_pred):.3f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_true, y_pred):.3f}")
    print(
        "Macro F1:          "
        f"{f1_score(y_true, y_pred, labels=LABELS, average='macro', zero_division=0):.3f}"
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(y_true, y_pred, labels=LABELS)
    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{label}" for label in LABELS],
        columns=[f"Predicted_{label}" for label in LABELS],
    )

    matrix_path = output_dir / "risk_confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    print("\nConfusion matrix:")
    print(matrix_df.to_string())

    print("\nIMPORTANT INTERPRETATION")
    print(
        "The risk score is calculated independently of the supplied severity. "
        "The reference labels are illustrative synthetic labels and have not "
        "been expert-validated. These metrics are preliminary diagnostics, "
        "not estimates of real-world predictive performance. Component-level "
        "scores are displayed to help identify weaknesses in the heuristic. "
        "Do not tune weights solely to fit this small dataset."
    )

    print(f"\nSaved predictions: {predictions_path}")
    print(f"Saved confusion matrix: {matrix_path}")


if __name__ == "__main__":
    main()