from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/datasets/unsw_nb15")

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"


def main():
    print("Loading training and testing datasets...")

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    print(f"Training rows: {len(train):,}")
    print(f"Testing rows:  {len(test):,}")

    # Check whether IDs overlap between files.
    train_ids = set(train["id"])
    test_ids = set(test["id"])

    print("\n--- ID overlap ---")
    print(f"Training unique IDs: {len(train_ids):,}")
    print(f"Testing unique IDs:  {len(test_ids):,}")
    print(f"IDs appearing in both files: {len(train_ids & test_ids):,}")

    # Compare exact feature records, excluding IDs and labels.
    excluded_columns = ["id", "label", "attack_cat"]

    feature_columns = [
        column
        for column in train.columns
        if column not in excluded_columns
    ]

    train_features = train[feature_columns]
    test_features = test[feature_columns]

    train_signatures = pd.util.hash_pandas_object(
        train_features, index=False
    )

    test_signatures = pd.util.hash_pandas_object(
        test_features, index=False
    )

    train_hashes = set(train_signatures)
    test_hashes = set(test_signatures)

    shared_hashes = train_hashes & test_hashes

    print("\n--- Feature overlap ---")
    print(
        "Distinct training feature signatures:",
        f"{len(train_hashes):,}",
    )
    print(
        "Distinct testing feature signatures:",
        f"{len(test_hashes):,}",
    )
    print(
        "Shared feature signatures:",
        f"{len(shared_hashes):,}",
    )

    # Check for records with identical features but different labels.
    train_check = train[feature_columns + ["label"]].copy()
    test_check = test[feature_columns + ["label"]].copy()

    train_check = train_check.drop_duplicates()
    test_check = test_check.drop_duplicates()

    comparison = train_check.merge(
        test_check,
        on=feature_columns,
        how="inner",
        suffixes=("_train", "_test"),
    )

    print(
        "\nRecords with matching features but different binary labels:",
        int(
            (
                comparison["label_train"]
                != comparison["label_test"]
            ).sum(),
        ),
    )

    print("\nOverlap check completed. No files were modified.")


if __name__ == "__main__":
    main()