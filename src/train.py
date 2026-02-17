import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
from src.preprocessing import preprocess

MODEL_FILE = "models/logistic_model.pkl"
SCALER_FILE = "models/scaler.pkl"
FEATURES_FILE = "models/features.pkl"

def train_model(data_file):
    # Step 1: Preprocess dataset
    df, scaler = preprocess(data_file)

    # Step 2: Separate features and target
    X = df.drop('target', axis=1)
    y = df['target']

    # Step 3: Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Step 4: Train Logistic Regression
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Step 5: Evaluate model
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

    # Step 6: Save model, scaler, and feature columns
    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump(list(X.columns), FEATURES_FILE)
    print(f"Model saved to {MODEL_FILE}")
