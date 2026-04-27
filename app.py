from flask import Flask, request, jsonify
from src.predict import predict
import pandas as pd

app = Flask(__name__)

@app.route("/")
def home():
    return "ML API Running"


@app.route("/predict", methods=["POST"])
def get_prediction():
    try:
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400

        data = request.json

        if not data:
            return jsonify({"error": "No input provided"}), 400

        # Required fields
        required_fields = ["tenure", "MonthlyCharges"]

        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        # Type validation
        if not isinstance(data["tenure"], (int, float)):
            return jsonify({"error": "tenure must be numeric"}), 400

        if not isinstance(data["MonthlyCharges"], (int, float)):
            return jsonify({"error": "MonthlyCharges must be numeric"}), 400

        # Prediction
        prediction, prob = predict(data)

        # Logging
        log = pd.DataFrame([{
            "input": data,
            "prediction": prediction,
            "probability": prob
        }])
        log.to_csv("logs/logs.csv", mode='a', header=False, index=False)

        return jsonify({
            "prediction": prediction,
            "probability": prob
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)