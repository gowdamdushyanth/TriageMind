"""Generate synopsis figures from the saved UNSW-NB15 multiclass artifacts.

This script does not train models or overwrite experiment metrics. Feature
importance is the saved Random Forest's impurity-based importance and should
be interpreted as a descriptive model diagnostic, not causal evidence.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_FILE = PROJECT_ROOT / "data" / "datasets" / "unsw_nb15" / "UNSW_NB15_training-set.csv"
TEST_FILE = PROJECT_ROOT / "data" / "datasets" / "unsw_nb15" / "UNSW_NB15_testing-set.csv"
MODEL_FILE = PROJECT_ROOT / "models" / "unsw_nb15_multiclass" / "random_forest.joblib"
METRICS_FILE = PROJECT_ROOT / "results" / "unsw_nb15_multiclass" / "multiclass_metrics.json"
RESULT_DIR = PROJECT_ROOT / "results" / "unsw_nb15_multiclass"
GRAPH_DIR = RESULT_DIR / "graphs"
LABEL = "attack_cat"
NON_FEATURE_COLUMNS = {"id", "label", LABEL}


def main() -> None:
    for path in (TRAIN_FILE, TEST_FILE, MODEL_FILE, METRICS_FILE):
        if not path.exists():
            raise FileNotFoundError(f"Required audited artifact is missing: {path}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    model = joblib.load(MODEL_FILE)
    metadata = json.loads(METRICS_FILE.read_text(encoding="utf-8"))

    for name, frame in (("training", train), ("testing", test)):
        if LABEL not in frame:
            raise ValueError(f"{name} data has no {LABEL!r} column")

    train_counts = train[LABEL].astype(str).str.strip().value_counts()
    test_counts = test[LABEL].astype(str).str.strip().value_counts()
    classes = list(model.named_steps["classifier"].classes_)
    counts = pd.DataFrame({
        "class": classes,
        "train_count": [int(train_counts.get(c, 0)) for c in classes],
        "test_count": [int(test_counts.get(c, 0)) for c in classes],
    })
    counts.to_csv(RESULT_DIR / "class_distribution.csv", index=False)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    positions = range(len(classes))
    width = 0.42
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar([x - width / 2 for x in positions], counts["train_count"], width,
           label="Training partition")
    ax.bar([x + width / 2 for x in positions], counts["test_count"], width,
           label="Official test partition")
    ax.set_yscale("log")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_ylabel("Rows (log scale)")
    ax.set_title("UNSW-NB15 attack-category distribution by partition")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "01_mc_class_distribution.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed_names = preprocessor.get_feature_names_out()
    importances = pd.DataFrame({
        "transformed_feature": transformed_names,
        "importance": classifier.feature_importances_,
    }).sort_values("importance", ascending=False, kind="stable")
    importances.to_csv(RESULT_DIR / "random_forest_impurity_importance.csv", index=False)

    top = importances.head(20).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(top["transformed_feature"], top["importance"], color="#3568a8")
    ax.set_xlabel("Mean decrease in impurity (normalized importance)")
    ax.set_title("UNSW-NB15 Random Forest: top 20 impurity importances")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(GRAPH_DIR / "04_mc_random_forest_impurity_importance.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)

    print(f"Saved class distribution and feature importance under {RESULT_DIR}")
    print(f"Training rows={len(train):,}; test rows={len(test):,}; "
          f"overlap={metadata.get('overlap_statistics', {}).get('test_rows_overlap_percent')}%")


if __name__ == "__main__":
    main()
