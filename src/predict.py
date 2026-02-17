import pandas as pd
import joblib
from src.preprocessing import encode_features, scale_features

MODEL_FILE = "models/logistic_model.pkl"
SCALER_FILE = "models/scaler.pkl"
FEATURES_FILE = "models/features.pkl"

def predict_risk(new_data):
    """
    Predict heart disease risk for new patients.
    new_data: pandas DataFrame with raw patient inputs.
    """
    # Step 1: Load trained model, scaler, and feature columns
    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    feature_cols = joblib.load(FEATURES_FILE)

    # Step 2: Preprocess new patient data
    df_encoded = encode_features(new_data)
    df_scaled, _ = scale_features(df_encoded)

    # Step 3: Add any missing one-hot columns with 0
    for col in feature_cols:
        if col not in df_scaled.columns:
            df_scaled[col] = 0

    # Step 4: Reorder columns to match training
    df_scaled = df_scaled[feature_cols]

    # Step 5: Predict probabilities
    probabilities = model.predict_proba(df_scaled)[:, 1]
    return probabilities
