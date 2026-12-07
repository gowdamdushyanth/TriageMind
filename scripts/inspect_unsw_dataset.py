from pathlib import Path

import pandas as pd


DATA_DIR = Path("data/datasets/unsw_nb15")

FILES = [
    "UNSW_NB15_training-set.csv",
    "UNSW_NB15_testing-set.csv",
]


def inspect_dataset(filename):
    file_path = DATA_DIR / filename

    print("\n" + "=" * 60)
    print(f"FILE: {filename}")
    print("=" * 60)

    df = pd.read_csv(file_path)

    # Basic dataset information
    print(f"Total records: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")

    # Binary classification labels
    print("\nBinary labels (0 = Normal, 1 = Attack):")
    print(df["label"].value_counts(dropna=False).sort_index())

    # Attack categories
    print("\nAttack categories:")
    print(df["attack_cat"].fillna("MISSING").value_counts())

    # Missing values and duplicate rows
    print(f"\nTotal missing values: {df.isna().sum().sum():,}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    # Column data types
    print("\nColumn data types:")
    print(df.dtypes.to_string())

    # Identifier check
    print("\nIdentifier check:")
    print("Unique IDs:", df["id"].nunique())
    print("First 10 IDs:", df["id"].head(10).tolist())

    # Binary label validation
    unexpected_labels = (
        set(df["label"].dropna().unique()) - {0, 1}
    )

    print("\nLabel validation:")
    print("Unexpected binary labels:", sorted(unexpected_labels))

    # Categorical feature inspection
    print("\nCategorical feature values:")

    for column in ["proto", "service", "state"]:
        print(f"\n{column}: {df[column].nunique()} unique values")
        print(df[column].value_counts().head(10).to_dict())


def main():
    for filename in FILES:
        inspect_dataset(filename)


if __name__ == "__main__":
    main()