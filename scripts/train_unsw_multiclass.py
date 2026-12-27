"""TriageMind: UNSW-NB15 multi-class (attack category) experiment.

What this script does
---------------------
1. Loads the official UNSW-NB15 training and testing CSV files.
2. Reports exact-duplicate and train/test overlap statistics.
3. Splits the TRAINING file only into fit (80%) and validation (20%) parts
   and uses the validation part to choose between "default" and
   "balanced" class weights for each model.
4. Refits each chosen configuration on the full training file and
   evaluates it ONCE on the official testing file.
5. Repeats the Random Forest with five seeds (mean and std reported).
6. Saves metrics, per-class tables, confusion matrices and graphs.

What it does NOT do
-------------------
- It never overwrites the existing binary results or models.
  Everything goes to:
      models/unsw_nb15_multiclass/
      results/unsw_nb15_multiclass/
- It never tunes anything on the testing file.

Usage (from the project folder):
    python scripts/train_unsw_multiclass.py
"""

from pathlib import Path
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn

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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier


# --------------------------------------------------
# Paths and configuration
# --------------------------------------------------

# An optional first argument overrides the project folder (used for testing).
if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
    ROOT = Path(sys.argv[1]).resolve()
else:
    ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "datasets" / "unsw_nb15"
MODEL_DIR = ROOT / "models" / "unsw_nb15_multiclass"
RESULT_DIR = ROOT / "results" / "unsw_nb15_multiclass"
GRAPH_DIR = RESULT_DIR / "graphs"

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

SEED = 42
RF_SEEDS = [42, 43, 44, 45, 46]
NON_FEATURE_COLUMNS = ["id", "label", "attack_cat"]
CATEGORICAL_COLUMNS = ["proto", "service", "state"]

MODEL_FAMILIES = ["logistic_regression", "decision_tree", "random_forest"]
CONFIGS = ["default", "balanced"]


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def build_model(name, config, seed, numeric_columns):
    """Create one model pipeline."""

    scale = name == "logistic_regression"

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            (
                "numeric",
                StandardScaler() if scale else "passthrough",
                numeric_columns,
            ),
        ]
    )

    class_weight = "balanced" if config == "balanced" else None

    if name == "majority_classifier":
        classifier = DummyClassifier(strategy="most_frequent")
    elif name == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=1000,
            random_state=seed,
            class_weight=class_weight,
        )
    elif name == "decision_tree":
        classifier = DecisionTreeClassifier(
            random_state=seed,
            class_weight=class_weight,
        )
    elif name == "random_forest":
        # min_samples_leaf=2 keeps the saved model much smaller than
        # the unrestricted binary forest.
        classifier = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=-1,
            class_weight=class_weight,
        )
    else:
        raise ValueError(f"Unknown model: {name}")

    return Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", classifier)]
    )


def evaluate(model, X, y):
    """Return metrics, per-class report and confusion matrix."""

    classes = list(model.named_steps["classifier"].classes_)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    metrics = {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision_macro": float(
            precision_score(y, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y, predictions, average="macro", zero_division=0)
        ),
        "f1_weighted": float(
            f1_score(y, predictions, average="weighted", zero_division=0)
        ),
    }

    try:
        metrics["roc_auc_ovr_macro"] = float(
            roc_auc_score(
                y,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=classes,
            )
        )
    except ValueError:
        metrics["roc_auc_ovr_macro"] = None

    try:
        y_binary = label_binarize(y, classes=classes)
        metrics["pr_auc_ovr_macro"] = float(
            np.mean(
                [
                    average_precision_score(y_binary[:, i], probabilities[:, i])
                    for i in range(len(classes))
                ]
            )
        )
    except ValueError:
        metrics["pr_auc_ovr_macro"] = None

    matrix = confusion_matrix(y, predictions, labels=classes)
    report = classification_report(
        y,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    return metrics, report, matrix, classes


def make_graphs(per_class, matrix_normalized, classes):
    """Create graphs. Failure here must not lose the saved metrics."""

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as error:  # noqa: BLE001
        print(f"\nGraphs skipped (matplotlib unavailable): {error}")
        return

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)

    models_to_plot = ["logistic_regression", "decision_tree", "random_forest"]

    for metric in ["precision", "recall", "f1"]:
        fig, ax = plt.subplots(figsize=(13, 5.5))
        x = np.arange(len(classes))
        width = 0.27

        for i, model_name in enumerate(models_to_plot):
            subset = per_class[per_class["model"] == model_name]
            values = [
                float(subset[subset["class"] == c][metric].iloc[0])
                for c in classes
            ]
            ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=model_name.replace("_", " ").title(),
            )

        ax.set_xticks(x)
        ax.set_xticklabels(classes, rotation=30, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(metric.upper() if metric == "f1" else metric.title())
        ax.set_title(f"UNSW-NB15 (10 classes): class-wise {metric}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            GRAPH_DIR / f"02_mc_{metric}_comparison.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix_normalized, vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Random Forest: normalised confusion matrix (10 classes)")

    for i in range(len(classes)):
        for j in range(len(classes)):
            value = matrix_normalized[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value < 0.5 else "black",
            )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(
        GRAPH_DIR / "03_mc_random_forest_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nGraphs saved in: {GRAPH_DIR}")


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def main():
    start = time.time()

    if not TRAIN_FILE.exists() or not TEST_FILE.exists():
        raise FileNotFoundError(
            f"UNSW-NB15 files not found in {DATA_DIR}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading UNSW-NB15 datasets...")
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    for name, frame in [("training", train_df), ("testing", test_df)]:
        missing = set(NON_FEATURE_COLUMNS) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} file is missing columns: {missing}")
        if frame["attack_cat"].isna().any():
            raise ValueError(f"{name} file has missing attack_cat values.")

    if set(train_df.columns) != set(test_df.columns):
        raise ValueError("Training and testing columns do not match.")

    feature_columns = [
        c for c in train_df.columns if c not in NON_FEATURE_COLUMNS
    ]
    numeric_columns = [
        c for c in feature_columns if c not in CATEGORICAL_COLUMNS
    ]

    X_train = train_df[feature_columns]
    y_train = train_df["attack_cat"].astype(str).str.strip()
    X_test = test_df[feature_columns]
    y_test = test_df["attack_cat"].astype(str).str.strip()

    print(f"Training rows: {len(X_train):,}   Testing rows: {len(X_test):,}")
    print(f"Input features: {len(feature_columns)}")
    print("\nTraining class counts:")
    print(y_train.value_counts().to_string())
    print("\nTesting class counts:")
    print(y_test.value_counts().to_string())

    unseen = set(y_test.unique()) - set(y_train.unique())
    if unseen:
        raise ValueError(f"Test classes absent from training: {unseen}")

    # ---------------- Overlap and duplicate statistics ----------------
    train_hash = pd.util.hash_pandas_object(X_train, index=False)
    test_hash = pd.util.hash_pandas_object(X_test, index=False)
    overlap = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "exact_duplicate_feature_rows_in_train": int(
            train_hash.duplicated().sum()
        ),
        "test_rows_with_feature_vector_also_in_train": int(
            test_hash.isin(set(train_hash)).sum()
        ),
    }
    overlap["test_rows_overlap_percent"] = round(
        100.0 * overlap["test_rows_with_feature_vector_also_in_train"]
        / max(1, overlap["test_rows"]),
        3,
    )
    print("\nOverlap statistics:")
    print(json.dumps(overlap, indent=2))

    # ---------------- Validation split (training file only) ----------------
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.20,
        random_state=SEED,
        stratify=y_train,
    )

    selection_rows = []
    chosen_config = {}

    for family in MODEL_FAMILIES:
        best_score, best_config = -1.0, "default"

        for config in CONFIGS:
            print(f"\n[validation] {family} / {config} ...")
            t0 = time.time()
            model = build_model(family, config, SEED, numeric_columns)
            model.fit(X_fit, y_fit)
            score = float(
                f1_score(
                    y_val,
                    model.predict(X_val),
                    average="macro",
                    zero_division=0,
                )
            )
            seconds = round(time.time() - t0, 1)
            print(f"  validation macro F1 = {score:.4f}  ({seconds} s)")
            selection_rows.append(
                {
                    "model": family,
                    "config": config,
                    "validation_macro_f1": score,
                    "seconds": seconds,
                }
            )
            if score > best_score:
                best_score, best_config = score, config

        chosen_config[family] = best_config
        print(f"  -> chosen for {family}: {best_config}")

    pd.DataFrame(selection_rows).to_csv(
        RESULT_DIR / "validation_selection.csv", index=False
    )

    # ---------------- Final evaluation on the official test file ----------------
    final_rows = []
    per_class_rows = []
    rf_matrix = None
    rf_classes = None

    # Majority baseline (no configuration choice needed).
    plan = [("majority_classifier", "default", SEED)]
    plan += [(f, chosen_config[f], SEED) for f in MODEL_FAMILIES]

    for name, config, seed in plan:
        print(f"\n[final] {name} / {config} (seed {seed}) ...")
        t0 = time.time()
        model = build_model(name, config, seed, numeric_columns)
        model.fit(X_train, y_train)
        training_seconds = round(time.time() - t0, 1)

        metrics, report, matrix, classes = evaluate(model, X_test, y_test)
        metrics.update(
            {"model": name, "config": config, "seed": seed,
             "training_seconds": training_seconds}
        )
        final_rows.append(metrics)

        for class_name in classes:
            per_class_rows.append(
                {
                    "model": name,
                    "class": class_name,
                    "precision": report[class_name]["precision"],
                    "recall": report[class_name]["recall"],
                    "f1": report[class_name]["f1-score"],
                    "support": int(report[class_name]["support"]),
                }
            )

        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        if name == "random_forest":  # the app loads this one and compares its SHA-256
            sys.path.insert(0, str(ROOT))
            from src.model_file import record_model

            record_model(MODEL_DIR / "random_forest.joblib", built_by="scripts/train_unsw_multiclass.py")

        if name == "random_forest":
            rf_matrix = matrix
            rf_classes = classes

        print(
            f"  accuracy={metrics['accuracy']:.4f}  "
            f"balanced_acc={metrics['balanced_accuracy']:.4f}  "
            f"macro_F1={metrics['f1_macro']:.4f}"
        )

    # ---------------- Random Forest: five seeds ----------------
    seed_rows = []
    for seed in RF_SEEDS:
        print(f"\n[seeds] random_forest seed {seed} ...")
        model = build_model(
            "random_forest", chosen_config["random_forest"], seed, numeric_columns
        )
        model.fit(X_train, y_train)
        metrics, _, _, _ = evaluate(model, X_test, y_test)
        metrics["seed"] = seed
        seed_rows.append(metrics)
        print(f"  macro_F1={metrics['f1_macro']:.4f}")

    seed_df = pd.DataFrame(seed_rows)
    seed_summary = {}
    for column in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted"]:
        seed_summary[column] = {
            "mean": float(seed_df[column].mean()),
            "std": float(seed_df[column].std(ddof=1)),
        }

    # ---------------- Save everything ----------------
    summary_df = pd.DataFrame(final_rows)
    summary_df.to_csv(RESULT_DIR / "multiclass_metrics.csv", index=False)

    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(RESULT_DIR / "per_class_metrics.csv", index=False)
    seed_df.to_csv(RESULT_DIR / "random_forest_seed_results.csv", index=False)

    matrix_normalized = rf_matrix / rf_matrix.sum(axis=1, keepdims=True)
    pd.DataFrame(rf_matrix, index=rf_classes, columns=rf_classes).to_csv(
        RESULT_DIR / "random_forest_confusion_matrix_counts.csv"
    )
    pd.DataFrame(matrix_normalized, index=rf_classes, columns=rf_classes).to_csv(
        RESULT_DIR / "random_forest_confusion_matrix_normalized.csv"
    )

    output = {
        "experiment": "UNSW-NB15 multi-class attack-category classification",
        "classes": rf_classes,
        "features_used": len(feature_columns),
        "overlap_statistics": overlap,
        "validation_split": "80/20 stratified split of the TRAINING file only",
        "chosen_configuration": chosen_config,
        "final_results_official_test_split": final_rows,
        "random_forest_five_seed_summary": seed_summary,
        "environment": {
            "python": sys.version.split()[0],
            "scikit_learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "limitations": [
            "Final results come from the official UNSW-NB15 test split; "
            "this is not external validation.",
            "The test file was used only for final evaluation, never for "
            "model or configuration selection.",
            "Classes with very few records (for example Worms) give noisy "
            "per-class estimates.",
            "Seeds change only the model's randomness, not the data split, "
            "so the reported spread underestimates real uncertainty.",
            "Reported overlap statistics show how many test records have an "
            "identical feature vector in the training file.",
        ],
        "total_minutes": round((time.time() - start) / 60, 2),
    }
    (RESULT_DIR / "multiclass_metrics.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS (official UNSW-NB15 test split)")
    print("=" * 60)
    print(
        summary_df[
            ["model", "config", "accuracy", "balanced_accuracy",
             "f1_macro", "f1_weighted", "roc_auc_ovr_macro",
             "pr_auc_ovr_macro", "training_seconds"]
        ].round(4).to_string(index=False)
    )

    print("\nRandom Forest, five seeds (mean +/- std):")
    for column, values in seed_summary.items():
        print(f"  {column}: {values['mean']:.4f} +/- {values['std']:.4f}")

    print("\nWeakest classes for the Random Forest (by F1):")
    rf_per_class = per_class_df[per_class_df["model"] == "random_forest"]
    print(
        rf_per_class.sort_values("f1").head(4)[
            ["class", "precision", "recall", "f1", "support"]
        ].round(3).to_string(index=False)
    )

    make_graphs(per_class_df, matrix_normalized, rf_classes)

    print(f"\nResults: {RESULT_DIR}")
    print(f"Models:  {MODEL_DIR}")
    print(f"Total time: {(time.time() - start) / 60:.1f} minutes")
    print(
        "\nIMPORTANT: official test-split results only; not external "
        "validation."
    )


if __name__ == "__main__":
    main()
