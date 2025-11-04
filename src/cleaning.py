import pandas as pd
import numpy as np


def clean_missing(df):
    """
    Fill missing values:
    - Categorical → mode
    - Numeric → median
    """
    print("\n=== Handling missing values ===")
    df = df.copy()

    # Categorical
    cat_cols = [c for c in df.columns if df[c].dtype == "object"]
    for col in cat_cols:
        if df[col].isna().any():
            mode_value = df[col].mode().iloc[0]
            df[col] = df[col].fillna(mode_value)

    # Numeric
    num_cols = [c for c in df.columns if df[c].dtype != "object"]
    for col in num_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    print("✅ Missing values cleaned.")
    return df


def handle_outliers(df):
    """
    Apply IQR capping to numeric columns.
    """
    print("\n=== Handling outliers (IQR method) ===")
    df = df.copy()

    num_cols = [c for c in df.columns if df[c].dtype != "object"]

    for col in num_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df[col] = df[col].clip(lower=lower, upper=upper)

    print("✅ Outliers capped.")
    return df
