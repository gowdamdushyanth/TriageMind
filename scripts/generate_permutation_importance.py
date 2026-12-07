"""Generate permutation feature importance for TriageMind's UNSW-NB15 model.

Uses the existing trained Random Forest and official UNSW-NB15 test split.
Outputs a CSV table and a plot under results/unsw_nb15/.
"""

from pathlib import Path
import json
import sys
import warnings

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score
import joblib


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "datasets" / "unsw_nb15"
MODEL_PATH = ROOT / "models" / "unsw_nb15" / "random_forest.joblib"
OUTPUT_DIR = ROOT / "results" / "unsw_nb15"
GRAPH_DIR = OUTPUT_DIR / "graphs"

TEST_PATH = DATA_DIR / "UNSW_NB15_testing-set.csv"

TARGET_COLUMN = "label"
EXCLUDED_COLUMNS = ["id", "label", "attack_cat"]

RANDOM_STATE = 42
N_REPEATS = 5
TOP_N = 20


def main():
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    required_files = [MODEL_PATH, TEST_PATH]
    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        print("Required files are missing:")
        for path in missing:
            print(f" - {path}")
        sys.exit(1)

    print("Loading UNSW-NB15 test dataset...")
    test_df = pd.read_csv(TEST_PATH, low_memory=False)

    if TARGET_COLUMN not in test_df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    y_test = test_df[TARGET_COLUMN].astype(int)

    feature_columns = [
        column
        for column in test_df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    X_test = test_df[feature_columns].copy()

    print(f"Test rows: {len(X_test):,}")
    print(f"Input columns before preprocessing: {len(feature_columns)}")

    print("Loading trained Random Forest pipeline...")
    model = joblib.load(MODEL_PATH)

    print("Checking model performance...")
    predictions = model.predict(X_test)

    baseline_accuracy = accuracy_score(y_test, predictions)
    baseline_macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0,
    )

    print(f"Baseline accuracy: {baseline_accuracy:.4f}")
    print(f"Baseline macro F1: {baseline_macro_f1:.4f}")

    print(
        f"Calculating permutation importance "
        f"({N_REPEATS} repeats per feature)..."
    )
    print("This may take several minutes.")

    with warnings.catch_warnings():
        warnings.simplefilter("default")

        result = permutation_importance(
            estimator=model,
            X=X_test,
            y=y_test,
            scoring="f1_macro",
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    # Permutation importance is measured as the decrease in macro F1
    # after shuffling a feature. Negative values are possible.
    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values(
        "importance_mean",
        ascending=False,
    ).reset_index(drop=True)

    csv_path = OUTPUT_DIR / "permutation_importance.csv"
    importance_df.to_csv(csv_path, index=False)

    top_features = importance_df.head(TOP_N).sort_values(
        "importance_mean",
        ascending=True,
    )

    plt.figure(figsize=(11, 8))
    plt.barh(
        top_features["feature"],
        top_features["importance_mean"],
        xerr=top_features["importance_std"],
    )
    plt.xlabel("Decrease in macro F1 after feature permutation")
    plt.ylabel("Feature")
    plt.title("UNSW-NB15 Random Forest — Permutation Importance")
    plt.tight_layout()

    graph_path = GRAPH_DIR / "05_permutation_importance.png"
    plt.savefig(graph_path, dpi=200, bbox_inches="tight")
    plt.close()

    summary = {
        "model": "Random Forest",
        "dataset": "UNSW-NB15 official test split",
        "test_rows": int(len(X_test)),
        "input_columns_before_preprocessing": int(len(feature_columns)),
        "scoring_metric": "macro_f1",
        "n_repeats": N_REPEATS,
        "random_state": RANDOM_STATE,
        "baseline_accuracy": float(baseline_accuracy),
        "baseline_macro_f1": float(baseline_macro_f1),
        "method": (
            "Permutation importance: mean decrease in macro F1 "
            "after shuffling each input feature."
        ),
        "limitations": [
            "Evaluation uses the official provided test split.",
            "Importance measures predictive reliance, not causality.",
            "Correlated features can share or obscure importance.",
            "Negative importance values are possible.",
            "This is permutation importance, not SHAP.",
        ],
    }

    summary_path = OUTPUT_DIR / "permutation_importance_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\nTop 10 features:")
    print(importance_df.head(10).to_string(index=False))

    print("\nSaved results:")
    print(f"CSV:     {csv_path.relative_to(ROOT)}")
    print(f"Graph:   {graph_path.relative_to(ROOT)}")
    print(f"Summary: {summary_path.relative_to(ROOT)}")

    print("\nPermutation importance completed successfully.")


if __name__ == "__main__":
    main()