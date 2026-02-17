Heart Disease Risk Prediction

A Flask-based web application that predicts heart disease risk using a trained Logistic Regression model. Users can input patient information manually or select demo patients to see Low, Medium, or High risk results. The project also includes proper preprocessing, scaling, and risk scoring.

Features

Binary Logistic Regression model for heart disease risk prediction.

Risk levels categorized as Low, Medium, and High.

Demo patient buttons for quick testing.

Manual form input for custom patient data.

Full preprocessing pipeline:

Missing value handling

Feature encoding (one-hot)

Scaling numeric features

Compatible with a Flask web interface.

Folder Structure
heart-disease-risk-prediction/
│
├─ app/
│  ├─ app.py                 # Flask application
│  ├─ __init__.py            # optional, makes 'app' a package
│  └─ templates/
│       └─ index.html        # Frontend HTML
│
├─ src/
│  ├─ preprocessing.py       # Preprocessing functions
│  ├─ train.py               # Model training
│  ├─ predict.py             # Prediction functions
│  └─ risk_scoring.py        # Converts probabilities to risk levels
│
├─ models/
│  ├─ logistic_model.pkl     # Trained Logistic Regression model
│  ├─ scaler.pkl             # Scaler for numeric features
│  └─ features.pkl           # Feature columns used during training
│
├─ data/
│  └─ raw/
│       └─ heart.csv         # Heart disease dataset
│
├─ static/
│  └─ style.css              # Custom styling for UI
│
└─ main.py                   # Optional CLI script to train model and test predictions

Installation

Clone the repository:

git clone <your-repo-url>
cd heart-disease-risk-prediction


Create and activate a virtual environment:

python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate


Install required packages:

pip install -r requirements.txt

Usage
Train the Model
python main.py


Trains the Logistic Regression model on data/raw/heart.csv.

Saves the model, scaler, and feature columns in models/.

Run the Web Application

Navigate to the app/ folder:

cd app


Run Flask:

python app.py


Open your browser at:

http://127.0.0.1:5000/


Use the Demo buttons or manual form to predict heart disease risk.

| Risk Level | Age | Sex | CP | Treastbps | Chol | FBS | RestECG | Thalach | ExAng | Oldpeak | Slope | CA | Thal |
| ---------- | --- | --- | -- | --------- | ---- | --- | ------- | ------- | ----- | ------- | ----- | -- | ---- |
| Low        | 28  | 0   | 0  | 110       | 180  | 0   | 0       | 190     | 0     | 0.0     | 2     | 0  | 2    |
| Medium     | 55  | 1   | 2  | 140       | 250  | 0   | 1       | 150     | 0     | 1.5     | 2     | 0  | 2    |
| High       | 65  | 1   | 3  | 160       | 300  | 1   | 2       | 120     | 1     | 3.0     | 1     | 2  | 3    |


Dependencies

Python 3.9+

Flask

pandas

scikit-learn

joblib

Notes

Ensure that models/ contains logistic_model.pkl, scaler.pkl, and features.pkl before running the web app.

Feature columns must match the model’s training features; missing one-hot encoded columns are automatically added with 0 during preprocessing.

CSS styling is in static/style.css.