from pathlib import Path
import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from preprocess import load_data


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
COLUMNS_PATH = BASE_DIR / "columns.pkl"


def train():
    df = load_data()
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    # Save artifacts where predict.py loads them.
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model, file)

    with COLUMNS_PATH.open("wb") as file:
        pickle.dump(list(X.columns), file)

    predictions = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, zero_division=0))
    print(f"Model saved to: {MODEL_PATH}")
    print(f"Feature columns saved to: {COLUMNS_PATH}")


if __name__ == "__main__":
    train()
