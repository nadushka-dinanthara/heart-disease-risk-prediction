import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from flask import Flask, render_template, request
import pandas as pd
import joblib
from src.preprocessing import encode_features, scale_features
from src.risk_scoring import risk_scores
from src.predict import predict_risk  # we still use this for probability

app = Flask(__name__)

# Load model, scaler, and feature columns
model = joblib.load("../models/logistic_model.pkl")
scaler = joblib.load("../models/scaler.pkl")
feature_cols = joblib.load("../models/features.pkl")

# Demo patients
demo_patients = {
    "Low": {"age": 28, "sex":0, "cp":0, "trestbps":110, "chol":180, "fbs":0,
            "restecg":0, "thalach":190, "exang":0, "oldpeak":0.0, "slope":2, "ca":0, "thal":2},
    "Medium": {"age": 55, "sex":1, "cp":2, "trestbps":140, "chol":250, "fbs":0,
               "restecg":1, "thalach":150, "exang":0, "oldpeak":1.5, "slope":2, "ca":0, "thal":2},
    "High": {"age":65, "sex":1, "cp":3, "trestbps":160, "chol":300, "fbs":1,
             "restecg":2, "thalach":120, "exang":1, "oldpeak":3.0, "slope":1, "ca":2, "thal":3}
}

@app.route("/", methods=["GET", "POST"])
def index():
    risk_results = None

    if request.method == "POST":
        demo_level = request.form.get("demo_level")
        if demo_level in demo_patients:
            patient_data = demo_patients[demo_level]
            new_patient = pd.DataFrame([patient_data])
        else:
            # Normal form submission
            patient_data = {k: float(v) for k,v in request.form.items()}
            new_patient = pd.DataFrame([patient_data])

        # Preprocess
        df_encoded = encode_features(new_patient)
        df_scaled, _ = scale_features(df_encoded)

        # Add missing one-hot columns
        for col in feature_cols:
            if col not in df_scaled.columns:
                df_scaled[col] = 0
        df_scaled = df_scaled[feature_cols]

        # Predict
        probabilities = model.predict_proba(df_scaled)[:, 1]

        # Use demo=True for demo patients
        risk_results = risk_scores(probabilities, demo=(demo_level in demo_patients))

    return render_template("index.html", risk_results=risk_results)

if __name__ == "__main__":
    app.run(debug=True)
