import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def engineer_features(df):
    """
    Add feature engineering for bank marketing dataset.
    """
    print("\n=== Engineering Features ===")
    df = df.copy()

    # Binary encoding for yes/no fields
    yes_no_cols = ["default", "housing", "loan", "deposit"]
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({"yes": 1, "no": 0})

    # Create campaign efficiency (new feature)
    if "campaign" in df.columns and "previous" in df.columns:
        df["campaign_efficiency"] = df["previous"] / (df["campaign"] + 1)

    # Contact duration category
    if "duration" in df.columns:
        df["duration_category"] = pd.cut(
            df["duration"],
            bins=[0, 200, 600, 2000],
            labels=["short", "medium", "long"],
            include_lowest=True
        )

    print("✅ Features engineered.")
    return df


def scale_features(df):
    """
    Scale numeric columns using MinMaxScaler.
    """
    print("\n=== Scaling Numeric Features ===")
    df = df.copy()

    scaler = MinMaxScaler()
    num_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    if num_cols:
        df[num_cols] = scaler.fit_transform(df[num_cols])

    print("✅ Scaling complete.")
    return df
