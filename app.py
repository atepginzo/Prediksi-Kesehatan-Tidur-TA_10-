from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from joblib import load

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "knn_sleep_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

FEATURE_COLUMNS = [
    "Age",
    "Sleep Duration",
    "Quality of Sleep",
    "Physical Activity Level",
    "Stress Level",
    "Heart Rate",
    "Daily Steps",
]

app = Flask(__name__)

# Load artifacts once at startup
model = load(MODEL_PATH)
scaler = load(SCALER_PATH)

LABEL_MAP: Dict[str, str] = {
    "None": "Sehat",
    "Insomnia": "Insomnia",
    "Sleep Apnea": "Sleep Apnea",
}


@app.route("/")
def index() -> Any:
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict() -> Any:
    try:
        data = request.get_json() if request.is_json else request.form

        features = [
            float(data.get("age", 0)),
            float(data.get("sleep_duration", 0)),
            float(data.get("sleep_quality", 0)),
            float(data.get("physical_activity", 0)),
            float(data.get("stress_level", 0)),
            float(data.get("heart_rate", 0)),
            float(data.get("daily_steps", 0)),
        ]

        # Align with scaler feature names to avoid warnings/errors
        df_input = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        scaled = scaler.transform(df_input)
        prediction = model.predict(scaled)[0]
        label = LABEL_MAP.get(str(prediction), "Tidak Diketahui")

        return jsonify({"result": label})
    except Exception as exc:  # pylint: disable=broad-except
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
