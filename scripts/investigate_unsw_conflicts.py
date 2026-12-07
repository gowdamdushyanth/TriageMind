from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/datasets/unsw_nb15")

TRAIN_FILE = DATA_DIR / "UNSW_NB15_training-set.csv"
TEST_FILE = DATA_DIR / "UNSW_NB15_testing-set.csv"

EXCLUDED_COLUMNS = ["id", "label", "attack_cat"]


def main():
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    feature_columns = [
        column
        for column in train.columns
        if column not in EXCLUDED_COLUMNS
    ]

    train_records = train[feature_columns + ["label", "attack_cat"]]
    test_records = test[feature_columns + ["label", "attack_cat"]]

    # Identify feature patterns that occur with multiple binary labels.
    combined = pd.concat(
        [
            train_records.assign(dataset="training"),
            test_records.assign(dataset="testing"),
        ],
        ignore_index=True,
    )

    label_counts = (
        combined.groupby(feature_columns, dropna=False)["label"]
        .nunique()
    )

    conflicting_patterns = label_counts[label_counts > 1]

    print("Distinct feature patterns with conflicting binary labels:")
    print(len(conflicting_patterns))

    if conflicting_patterns.empty:
        print("No conflicting patterns found.")
        return

    # Retrieve examples for inspection.
    example_index = conflicting_patterns.index[0]

    if not isinstance(example_index, tuple):
        example_index = (example_index,)

    mask = pd.Series(True, index=combined.index)

    for column, value in zip(feature_columns, example_index):
        mask &= combined[column].eq(value)

    examples = combined.loc[
        mask,
        feature_columns + ["label", "attack_cat", "dataset"],
    ]

    print("\nExample of a conflicting feature pattern:")
    print(examples.to_string(index=False))

    print("\nBinary-label counts for the example:")
    print(examples["label"].value_counts().sort_index())

    print("\nAttack categories for the example:")
    print(examples["attack_cat"].value_counts(dropna=False))

    print("\nNo dataset files were modified.")


if __name__ == "__main__":
    main()