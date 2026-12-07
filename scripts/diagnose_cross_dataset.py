from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

UNSW_PATH = ROOT / "data/datasets/unsw_nb15/UNSW_NB15_training-set.csv"
TON_PATH = ROOT / "data/datasets/ton_iot/train_test_network.csv"
MODEL_PATH = ROOT / "models/unsw_nb15/random_forest.joblib"
OUTPUT_PATH = ROOT / "results/cross_dataset/cross_dataset_diagnostics.json"


def summarize(name, labels, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "dataset": name,
        "rows": int(len(labels)),
        "label_counts": {
            str(k): int(v)
            for k, v in labels.value_counts().sort_index().items()
        },
        "mean_probability_normal": float(
            np.mean(probabilities[labels.to_numpy() == 0])
        ),
        "mean_probability_attack": float(
            np.mean(probabilities[labels.to_numpy() == 1])
        ),
        "predicted_normal": int((predictions == 0).sum()),
        "predicted_attack": int((predictions == 1).sum()),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "roc_auc_inverted": float(roc_auc_score(labels, 1 - probabilities)),
    }


def main():
    unsw = pd.read_csv(UNSW_PATH, low_memory=False)
    ton = pd.read_csv(TON_PATH, low_memory=False)
    model = joblib.load(MODEL_PATH)

    y_unsw = pd.to_numeric(unsw["label"], errors="raise").astype(int)
    y_ton = pd.to_numeric(ton["label"], errors="raise").astype(int)

    expected = list(model.feature_names_in_)
    missing = [col for col in expected if col not in unsw.columns]

    if missing:
        raise ValueError(f"UNSW CSV is missing required model features: {missing}")

    # Evaluate the existing model on the full UNSW feature schema.
    X_unsw = unsw[expected].copy()

    print("Scoring UNSW with the original 42-feature model...")
    unsw_prob = model.predict_proba(X_unsw)[:, 1]

    # Separate experiment: train a small model on UNSW using only the
    # explicitly mapped shared-feature candidates, then test on ToN-IoT.
    mapping = {
        "proto": "proto",
        "service": "service",
        "dur": "duration",
        "spkts": "src_pkts",
        "dpkts": "dst_pkts",
        "sbytes": "src_bytes",
        "dbytes": "dst_bytes",
        "trans_depth": "http_trans_depth",
        "response_body_len": "http_response_body_len",
    }

    X_train = pd.DataFrame({
        source: unsw[source] for source in mapping
    })
    X_test = pd.DataFrame({
        source: ton[target] for source, target in mapping.items()
    })

    numeric = [
        "dur", "spkts", "dpkts", "sbytes", "dbytes",
        "trans_depth", "response_body_len",
    ]
    categorical = ["proto", "service"]

    for col in numeric:
        X_train[col] = pd.to_numeric(X_train[col], errors="coerce")
        X_test[col] = pd.to_numeric(X_test[col], errors="coerce")

    for col in categorical:
        X_train[col] = X_train[col].fillna("UNKNOWN").astype(str).str.strip().str.lower()
        X_test[col] = X_test[col].fillna("UNKNOWN").astype(str).str.strip().str.lower()

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)

    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])

    shared_model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
            min_samples_leaf=2,
        )),
    ])

    print("Training the separate shared-feature diagnostic model on UNSW...")
    shared_model.fit(X_train, y_unsw)

    print("Scoring ToN-IoT with the shared-feature diagnostic model...")
    ton_prob = shared_model.predict_proba(X_test)[:, 1]

    results = {
        "original_model_unsw_training_data": summarize(
            "UNSW-NB15 training data, original 42-feature model",
            y_unsw,
            unsw_prob,
        ),
        "shared_feature_model_ton_iot": summarize(
            "ToN-IoT, separate 9-feature model trained on UNSW",
            y_ton,
            ton_prob,
        ),
        "feature_mapping": mapping,
        "limitations": [
            "UNSW training-set scores are not independent evaluation.",
            "The shared-feature model is newly trained and does not modify the saved model.",
            "Feature units and collection methods may differ across datasets.",
            "ToN-IoT is evaluated without training on its labels.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nDIAGNOSTIC RESULTS")
    print(json.dumps(results, indent=2))
    print("\nSaved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()