from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Churn.csv"


def load_data():
    """Load and preprocess the Telco churn dataset from the repository root."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}. Keep Churn.csv in the project root."
        )

    df = pd.read_csv(DATASET_PATH)

    if "Churn" not in df.columns:
        raise ValueError("Dataset must contain a 'Churn' target column.")

    # Convert TotalCharges to numeric when it exists in the Telco dataset.
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df = df.dropna().copy()
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    if df["Churn"].isna().any():
        raise ValueError("Unexpected values found in the Churn column.")

    df = df.drop(columns=["customerID"], errors="ignore")
    df = pd.get_dummies(df, drop_first=False)

    return df
