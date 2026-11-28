from pathlib import Path
import csv
import json

from flask import Flask, jsonify, request

from predict import predict


BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "logs.csv"

app = Flask(__name__)


@app.get("/")
def home():
    return jsonify({"status": "running", "message": "Customer Churn Prediction API"})


@app.post("/predict")
def get_prediction():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Send a valid JSON object."}), 400

    required_fields = ("tenure", "MonthlyCharges")
    missing = [field for field in required_fields if field not in data]
    if missing:
        return jsonify({"error": f"Missing required fields: {', '.join(missing)}"}), 400

    for field in required_fields:
        value = data[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return jsonify({"error": f"{field} must be numeric."}), 400
        if value < 0:
            return jsonify({"error": f"{field} cannot be negative."}), 400

    try:
        prediction, probability = predict(data)

        file_exists = LOG_PATH.exists()
        with LOG_PATH.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["input", "prediction", "probability"],
            )
            if not file_exists or LOG_PATH.stat().st_size == 0:
                writer.writeheader()
            writer.writerow({
                "input": json.dumps(data),
                "prediction": prediction,
                "probability": probability,
            })

        return jsonify({
            "prediction": prediction,
            "probability": probability,
            "result": "Likely to churn" if prediction == 1 else "Likely to stay",
        })

    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception:
        app.logger.exception("Prediction request failed")
        return jsonify({"error": "Prediction failed. Check the API logs."}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
