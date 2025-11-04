import argparse
import os
import pandas as pd

from eda import run_eda
from cleaning import clean_missing, handle_outliers
from features import engineer_features, scale_features


def normalize_columns(df):
    """
    Normalize column names: lowercase, remove spaces.
    Bank CSV usually loads incorrectly if delimiter is wrong.
    """
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def fix_bad_csv(df):
    """
    If the dataset loads as ONE big column (common Kaggle bank.csv issue),
    this function splits it correctly using commas.
    """
    if df.shape[1] == 1:
        print("\n⚠️ Detected single-column CSV. Fixing by splitting on commas...")
        df = df.iloc[:, 0].str.split(",", expand=True)
        df.columns = [
            "age", "job", "marital", "education", "default",
            "balance", "housing", "loan", "contact", "day",
            "month", "duration", "campaign", "pdays",
            "previous", "poutcome", "deposit"
        ]
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_csv", required=True, help="Path to bank.csv")
    args = parser.parse_args()

    # Create folders
    os.makedirs("plots", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    print("\n============================================================")
    print(f"✅ Loading dataset: {args.dataset_csv}")
    print("============================================================")

    df = pd.read_csv(args.dataset_csv)

    # Fix single-column problem if needed
    df = fix_bad_csv(df)

    # Normalize column names
    df = normalize_columns(df)

    print("\n============================================================")
    print("Dataset Info")
    print("============================================================")
    print(df.info())
    print(df.describe(include="all").transpose())

    # Run EDA (plots saved inside /plots)
    run_eda(df)

    # Cleaning
    df = clean_missing(df)
    df = handle_outliers(df)

    # Feature engineering
    df = engineer_features(df)

    # Scaling numerical columns
    df = scale_features(df)

    # Save output
    out_path = "data/processed/processed_bank.csv"
    df.to_csv(out_path, index=False)

    print(f"\n✅ Processed dataset saved to: {out_path}")
    print("\n🎉 Project (Bank Marketing) completed successfully!")


if __name__ == "__main__":
    main()
