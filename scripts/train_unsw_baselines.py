from pathlib import Path
import json
import time

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "datasets" / "unsw_nb15"
MODEL_DIR = ROOT / "models" / "unsw_nb15"
RESULT_DIR = ROOT / "results" / "unsw_nb15"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

RANDOM_STATE = 42


def main():
    start_time = time.time()

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 2. Load official training and testing datasets
    # --------------------------------------------------

    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            "UNSW-NB15 files were not found. Check the dataset folder."
        )

    print("Loading UNSW-NB15 datasets...")

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    required_columns = {"id", "label", "attack_cat"}

    for name, df in [("training", train_df), ("testing", test_df)]:
        missing = required_columns - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} dataset is missing required columns: {missing}"
            )

    if set(train_df.columns) != set(test_df.columns):
        raise ValueError(
            "Training and testing columns do not match. "
            "Inspect the datasets before continuing."
        )

    # --------------------------------------------------
    # 3. Separate features and target
    # --------------------------------------------------

    # Binary classification:
    # 0 = Normal traffic
    # 1 = Attack traffic

    X_train = train_df.drop(
        columns=["id", "label", "attack_cat"]
    )
    y_train = train_df["label"].astype(int)

    X_test = test_df.drop(
        columns=["id", "label", "attack_cat"]
    )
    y_test = test_df["label"].astype(int)

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("Training labels must contain only 0 and 1.")

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("Testing labels must contain only 0 and 1.")

    categorical_columns = ["proto", "service", "state"]
    numeric_columns = [
        column
        for column in X_train.columns
        if column not in categorical_columns
    ]

    print(f"Training rows: {len(X_train):,}")
    print(f"Testing rows:  {len(X_test):,}")
    print(f"Input features: {len(X_train.columns)}")
    print(f"Training attack rate: {y_train.mean():.2%}")
    print(f"Testing attack rate:  {y_test.mean():.2%}")

    # --------------------------------------------------
    # 4. Create preprocessing pipelines
    # --------------------------------------------------

    def create_preprocessor(scale_numeric=False):
        numeric_transformer = (
            StandardScaler() if scale_numeric else "passthrough"
        )

        return ColumnTransformer(
            transformers=[
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    categorical_columns,
                ),
                (
                    "numeric",
                    numeric_transformer,
                    numeric_columns,
                ),
            ]
        )

    # --------------------------------------------------
    # 5. Define baseline and main ML models
    # --------------------------------------------------

    models = {
        "majority_classifier": Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(),
                ),
                (
                    "classifier",
                    DummyClassifier(strategy="most_frequent"),
                ),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(scale_numeric=True),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(),
                ),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    create_preprocessor(),
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    # --------------------------------------------------
    # 6. Train, evaluate, and save results
    # --------------------------------------------------

    all_results = []

    for model_name, model in models.items():
        print(f"\n{'=' * 55}")
        print(f"Training: {model_name}")
        print("=" * 55)

        training_start = time.time()

        model.fit(X_train, y_train)

        training_seconds = time.time() - training_start

        predictions = model.predict(X_test)
        probabilities = (
            model.predict_proba(X_test)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )

        result = {
            "model": model_name,
            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(y_test, predictions)
            ),
            "precision_macro": float(
                precision_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "recall_macro": float(
                recall_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_macro": float(
                f1_score(
                    y_test,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "f1_weighted": float(
                f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "training_seconds": round(training_seconds, 2),
            "confusion_matrix": confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["Normal", "Attack"],
                output_dict=True,
                zero_division=0,
            ),
        }

        if probabilities is not None:
            result["roc_auc"] = float(
                roc_auc_score(y_test, probabilities)
            )
            result["pr_auc_average_precision"] = float(
                average_precision_score(y_test, probabilities)
            )

        model_path = MODEL_DIR / f"{model_name}.joblib"
        joblib.dump(model, model_path)

        all_results.append(result)

        print(f"Accuracy:          {result['accuracy']:.4f}")
        print(f"Balanced accuracy: {result['balanced_accuracy']:.4f}")
        print(f"Macro F1:          {result['f1_macro']:.4f}")

        if "roc_auc" in result:
            print(f"ROC-AUC:           {result['roc_auc']:.4f}")
            print(
                "PR-AUC (average precision): "
                f"{result['pr_auc_average_precision']:.4f}"
            )

        print(f"Model saved: {model_path}")

    # --------------------------------------------------
    # 7. Save machine-readable evaluation results
    # --------------------------------------------------

    results_json = RESULT_DIR / "baseline_metrics.json"

    with results_json.open("w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    summary = pd.DataFrame(
        [
            {
                key: result[key]
                for key in [
                    "model",
                    "accuracy",
                    "balanced_accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                    "f1_weighted",
                    "roc_auc",
                    "pr_auc_average_precision",
                    "training_seconds",
                ]
                if key in result
            }
            for result in all_results
        ]
    )

    summary_path = RESULT_DIR / "baseline_metrics.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 55)
    print("BASELINE COMPARISON")
    print("=" * 55)
    print(summary.to_string(index=False))

    print(f"\nMetrics JSON: {results_json}")
    print(f"Metrics CSV:  {summary_path}")
    print(f"Total time:   {(time.time() - start_time) / 60:.2f} minutes")

    print(
        "\nImportant: These are initial binary-classification results. "
        "They do not yet validate the severity model, MITRE retrieval, "
        "or the complete TriageMind system."
    )


if __name__ == "__main__":
    main()