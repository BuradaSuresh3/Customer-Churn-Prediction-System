from pathlib import Path
import pickle

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
COLUMNS_PATH = BASE_DIR / "columns.pkl"


def _load_artifacts():
    if not MODEL_PATH.exists() or not COLUMNS_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts are missing. Run 'python train.py' before starting the API."
        )

    with MODEL_PATH.open("rb") as file:
        model = pickle.load(file)

    with COLUMNS_PATH.open("rb") as file:
        columns = pickle.load(file)

    return model, list(columns)


def predict(input_data):
    model, columns = _load_artifacts()

    input_frame = pd.DataFrame([input_data])
    input_frame = pd.get_dummies(input_frame)
    input_frame = input_frame.reindex(columns=columns, fill_value=0)

    prediction = int(model.predict(input_frame)[0])
    probability = float(model.predict_proba(input_frame)[0][1])

    return prediction, probability
