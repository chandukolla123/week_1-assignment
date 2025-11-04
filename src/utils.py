import pandas as pd
import os

def load_dataset(path):
    print("\n============================================================")
    print(f"✅ Loading dataset: {path}")
    print("============================================================")

    # FIX: Bank dataset uses semicolon separator
    df = pd.read_csv(path, sep=';')

    print("\n============================================================")
    print("Dataset Info")
    print("============================================================")
    print(df.info())
    print(df.describe(include='all').transpose())

    return df


def save_dataset(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n✅ Processed dataset saved to: {path}")
