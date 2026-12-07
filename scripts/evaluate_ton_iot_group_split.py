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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "datasets" / "ton_iot" / "train_test_network.csv"
OUT_DIR = ROOT / "results" / "ton_iot"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED = {
    "label", "type",
    "src_ip", "dst_ip",
    "dns_query", "ssl_subject", "ssl_issuer",
    "http_uri", "http_user_agent",
    "http_orig_mime_types", "http_resp_mime_types",
    "weird_addl",
}


def main():
    df = pd.read_csv(DATA_PATH, low_memory=False).drop_duplicates().reset_index(drop=True)

    if "src_ip" not in df.columns or "label" not in df.columns:
        raise ValueError("Dataset must contain src_ip and label columns.")

    # Group by source IP so the same source host cannot appear in both splits.
    groups = df["src_ip"].fillna("MISSING_SOURCE_IP").astype(str)
    y = df["label"].astype(int)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(df, y, groups=groups))

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    X_train = train_df.drop(columns=list(EXCLUDED), errors="ignore")
    X_test = test_df.drop(columns=list(EXCLUDED), errors="ignore")

    # Infer feature types using training data only.
    categorical = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric = X_train.select_dtypes(include=["number", "bool"]).columns.tolist()

    # Drop constant columns based on training data only.
    categorical = [c for c in categorical if X_train[c].nunique(dropna=False) > 1]
    numeric = [c for c in numeric if X_train[c].nunique(dropna=False) > 1]
    features = categorical + numeric

    if not features:
        raise ValueError("No usable features remain.")

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            min_samples_leaf=2,
        )),
    ])

    print("Training source-IP-grouped model...")
    model.fit(X_train[features], y_train)

    pred = model.predict(X_test[features])
    prob = model.predict_proba(X_test[features])[:, 1]

    results = {
        "experiment": "source_ip_grouped_split",
        "rows_after_deduplication": int(len(df)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_unique_source_ips": int(groups.iloc[train_idx].nunique()),
        "test_unique_source_ips": int(groups.iloc[test_idx].nunique()),
        "source_ip_overlap": int(
            len(set(groups.iloc[train_idx]) & set(groups.iloc[test_idx]))
        ),
        "train_label_counts": {
            str(k): int(v) for k, v in y_train.value_counts().sort_index().items()
        },
        "test_label_counts": {
            str(k): int(v) for k, v in y_test.value_counts().sort_index().items()
        },
        "feature_count_before_encoding": len(features),
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "classification_report": classification_report(
            y_test, pred, output_dict=True, zero_division=0
        ),
        "features": features,
    }

    if y_test.nunique() == 2:
        results["roc_auc"] = float(roc_auc_score(y_test, prob))
    else:
        results["roc_auc"] = None
        results["roc_auc_note"] = "ROC-AUC unavailable because test data contains only one class."

    output = OUT_DIR / "group_split_metrics.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nRESULTS")
    print(json.dumps(results, indent=2))
    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, pred, zero_division=0))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()