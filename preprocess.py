import pandas as pd

def load_data():
    df = pd.read_csv("data/Churn.csv")

    df.dropna(inplace=True)

    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    df.drop("customerID", axis=1, inplace=True)

    df = pd.get_dummies(df)

    return df