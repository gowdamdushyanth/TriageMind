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
DATA = ROOT / "data/datasets/ton_iot/train_test_network.csv"
OUTPUT_DIR = ROOT / "results/ton_iot"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXCLUDED = {
    "label", "type", "src_ip", "dst_ip",
    "dns_query", "ssl_subject", "ssl_issuer",
    "http_uri", "http_user_agent",
    "http_orig_mime_types", "http_resp_mime_types",
    "weird_addl",
}


def main():
    df = pd.read_csv(DATA, low_memory=False).drop_duplicates().reset_index(drop=True)
    y = df["label"].astype(int)
    groups = df["src_ip"].fillna("MISSING_SOURCE_IP").astype(str)

    # Try multiple deterministic group splits and select a usable test set.
    splitter = GroupShuffleSplit(
        n_splits=500,
        test_size=0.20,
        random_state=42,
    )

    candidates = []

    for train_idx, test_idx in splitter.split(df, y, groups):
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Require both classes in both sets and at least 10% attacks in test.
        if y_train.nunique() != 2 or y_test.nunique() != 2:
            continue

        attack_fraction = float(y_test.mean())
        if attack_fraction < 0.10 or attack_fraction > 0.90:
            continue

        train_groups = set(groups.iloc[train_idx])
        test_groups = set(groups.iloc[test_idx])

        if train_groups & test_groups:
            continue

        # Prefer a test set with a more balanced class distribution.
        balance_distance = abs(attack_fraction - 0.5)
        candidates.append((
            balance_distance,
            train_idx,
            test_idx,
            attack_fraction,
        ))

    if not candidates:
        raise RuntimeError(
            "No suitable grouped split found. "
            "The dataset's source-IP/class structure may prevent it."
        )

    candidates.sort(key=lambda item: item[0])
    _, train_idx, test_idx, attack_fraction = candidates[0]

    train_df = df.iloc[train_idx]
    test_df = df.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    X_train = train_df.drop(columns=list(EXCLUDED), errors="ignore")
    X_test = test_df.drop(columns=list(EXCLUDED), errors="ignore")

    # Detect feature types from training data only.
    categorical = X_train.select_dtypes(
        include=["object", "category", "str"]
    ).columns.tolist()
    numeric = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical = [
        c for c in categorical
        if X_train[c].nunique(dropna=False) > 1
    ]
    numeric = [
        c for c in numeric
        if X_train[c].nunique(dropna=False) > 1
    ]
    features = categorical + numeric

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

    print("Training on grouped source IPs...")
    model.fit(X_train[features], y_train)

    predictions = model.predict(X_test[features])
    probabilities = model.predict_proba(X_test[features])[:, 1]

    results = {
        "experiment": "balanced_source_ip_grouped_diagnostic",
        "rows_after_deduplication": int(len(df)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_unique_source_ips": int(groups.iloc[train_idx].nunique()),
        "test_unique_source_ips": int(groups.iloc[test_idx].nunique()),
        "source_ip_overlap": len(
            set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
        ),
        "train_label_counts": {
            str(k): int(v)
            for k, v in y_train.value_counts().sort_index().items()
        },
        "test_label_counts": {
            str(k): int(v)
            for k, v in y_test.value_counts().sort_index().items()
        },
        "test_attack_fraction": attack_fraction,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, predictions)
        ),
        "macro_f1": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
        "features": features,
        "warning": (
            "This is a grouped diagnostic split, not an independent "
            "external-dataset validation. Results depend on which source "
            "IPs are held out."
        ),
    }

    output = OUTPUT_DIR / "balanced_group_metrics.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nRESULTS")
    print(json.dumps(results, indent=2))
    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_test, predictions, zero_division=0))
    print("\nSaved:", output)


if __name__ == "__main__":
    main()