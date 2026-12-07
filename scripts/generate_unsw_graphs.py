from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "datasets" / "unsw_nb15"
RESULT_DIR = ROOT / "results" / "unsw_nb15"
MODEL_DIR = ROOT / "models" / "unsw_nb15"
GRAPH_DIR = RESULT_DIR / "graphs"

GRAPH_DIR.mkdir(parents=True, exist_ok=True)


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {filename}")


# 1. UNSW-NB15 class distribution
train = pd.read_csv(DATA_DIR / "UNSW_NB15_training-set.csv")

counts = train["attack_cat"].value_counts()

plt.figure(figsize=(10, 6))
counts.sort_values().plot(kind="barh")
plt.title("UNSW-NB15 Training Dataset: Class Distribution")
plt.xlabel("Number of Records")
plt.ylabel("Traffic Category")
save_plot("01_class_distribution.png")


# Load evaluation metrics
with open(RESULT_DIR / "baseline_metrics.json", encoding="utf-8") as file:
    results = json.load(file)


# 2. Class-wise precision, recall and F1
class_names = ["Normal", "Attack"]
model_names = ["logistic_regression", "decision_tree", "random_forest"]

for metric in ["precision", "recall", "f1-score"]:
    plt.figure(figsize=(9, 5))

    x = np.arange(len(class_names))
    width = 0.25

    for index, model_name in enumerate(model_names):
        result = next(item for item in results if item["model"] == model_name)
        report = result["classification_report"]

        values = [
            report[name][metric]
            for name in class_names
        ]

        plt.bar(
            x + (index - 1) * width,
            values,
            width,
            label=model_name.replace("_", " ").title(),
        )

    plt.xticks(x, class_names)
    plt.ylim(0, 1.05)
    plt.ylabel(metric.title())
    plt.title(f"Model Comparison: Class-wise {metric.title()}")
    plt.legend()
    save_plot(f"02_{metric.replace('-', '_')}_comparison.png")


# 3. Normalized Random Forest confusion matrix
rf_result = next(
    item for item in results if item["model"] == "random_forest"
)

cm = np.array(rf_result["confusion_matrix"], dtype=float)
row_totals = cm.sum(axis=1, keepdims=True)
normalized_cm = np.divide(
    cm,
    row_totals,
    out=np.zeros_like(cm),
    where=row_totals != 0,
)

fig, ax = plt.subplots(figsize=(6, 5))
display = ConfusionMatrixDisplay(
    confusion_matrix=normalized_cm,
    display_labels=["Normal", "Attack"],
)
display.plot(
    ax=ax,
    values_format=".2f",
    colorbar=False,
)
ax.set_title("Random Forest: Normalized Confusion Matrix")
save_plot("03_random_forest_confusion_matrix.png")


# 4. Random Forest feature importance
import joblib

model_path = MODEL_DIR / "random_forest.joblib"
model = joblib.load(model_path)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
importance = classifier.feature_importances_

top_indices = np.argsort(importance)[-20:]

plt.figure(figsize=(10, 8))
plt.barh(
    feature_names[top_indices],
    importance[top_indices],
)
plt.title("Random Forest: Top 20 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
save_plot("04_random_forest_feature_importance.png")


print("\nGraph generation complete.")
print(f"Output folder: {GRAPH_DIR}")
print(
    "\nNote: MITRE retrieval and grounding comparison graphs "
    "require their respective evaluation experiments first."
)