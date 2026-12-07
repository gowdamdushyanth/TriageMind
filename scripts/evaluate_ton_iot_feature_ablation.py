from pathlib import Path
import json

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT
    / "data"
    / "datasets"
    / "ton_iot"
    / "train_test_network.csv"
)

RESULT_DIR = ROOT / "results" / "ton_iot"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED = {
    "label", "type",
    "src_ip", "dst_ip",
    "dns_query", "ssl_subject", "ssl_issuer",
    "http_uri", "http_user_agent",
    "http_orig_mime_types", "http_resp_mime_types",
    "weird_addl",
}


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Match the deduplication used in the original ToN-IoT baseline.
    df = df.drop_duplicates().reset_index(drop=True)

    y = df["label"].astype(int)
    X = df.drop(columns=list(EXCLUDED), errors="ignore")

    # Retain only numeric columns for this experiment.
    X = X.select_dtypes(include=["number"]).copy()

    # Remove columns that are entirely missing or constant.
    X = X.loc[:, X.nunique(dropna=False) > 1]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            min_samples_leaf=2,
        )),
    ])

    print("Training numeric-only Random Forest...")
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    results = {
        "experiment": "numeric_features_only",
        "rows_after_deduplication": int(len(df)),
        "feature_count": int(X.shape[1]),
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, pred)
        ),
        "macro_f1": float(
            f1_score(y_test, pred, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "features": list(X.columns),
    }

    output = RESULT_DIR / "numeric_only_metrics.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nNUMERIC-ONLY RESULTS")
    print(json.dumps(results, indent=2))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test,
        pred,
        target_names=["Normal", "Attack"],
        zero_division=0,
    ))

    print("\nSaved:", output)


if __name__ == "__main__":
    main()