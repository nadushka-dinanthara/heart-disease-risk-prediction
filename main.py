import pandas as pd
from src.train import train_model
from src.predict import predict_risk
from src.risk_scoring import risk_scores

# Path to your dataset
DATA_FILE = "data/raw/heart.csv"

def main():
    print("=== Heart Disease Risk Prediction ===\n")

    # Step 1: Train the model
    print("Training model...")
    train_model(DATA_FILE)  # Pass dataset path
    print("\nModel training completed!\n")

    # Step 2: Example prediction for new patients
    print("Predicting risk for new patients...\n")
    new_patients = pd.DataFrame([
        {
            "age": 55, "sex": 1, "cp": 2, "trestbps": 140, "chol": 250,
            "fbs": 0, "restecg": 1, "thalach": 150, "exang": 0,
            "oldpeak": 1.5, "slope": 2, "ca": 0, "thal": 2
        },
        {
            "age": 45, "sex": 0, "cp": 1, "trestbps": 130, "chol": 220,
            "fbs": 0, "restecg": 0, "thalach": 170, "exang": 0,
            "oldpeak": 0.5, "slope": 2, "ca": 1, "thal": 3
        }
    ])

    # Step 3: Predict probabilities and risk levels
    probabilities = predict_risk(new_patients)
    results = risk_scores(probabilities)

    # Step 4: Display results
    for i, (score, level) in enumerate(results):
        print(f"Patient {i+1}: Risk Score = {score:.2f}, Risk Level = {level}")

if __name__ == "__main__":
    main()
