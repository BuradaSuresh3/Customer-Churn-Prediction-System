import pickle
import pandas as pd

# Load model + columns
model = pickle.load(open("model/model.pkl", "rb"))
columns = pickle.load(open("model/columns.pkl", "rb"))

def predict(input_data):
    # Convert input to DataFrame
    df = pd.DataFrame([input_data])

    # Apply same preprocessing
    df = pd.get_dummies(df)

    # Align with training columns
    df = df.reindex(columns=columns, fill_value=0)

    # Prediction + probability
    prediction = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    return int(prediction), float(prob)