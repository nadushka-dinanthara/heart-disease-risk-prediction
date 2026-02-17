import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    """Load the dataset from CSV."""
    try:
        df = pd.read_csv(file_path)
        print(f"Dataset loaded successfully: {file_path}")
        return df
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found at: {file_path}")

def clean_data(df):
    """Clean missing values and invalid entries."""
    # Replace '?' or empty strings with NaN
    df.replace('?', pd.NA, inplace=True)
    df.replace('', pd.NA, inplace=True)

    # Drop rows with missing values
    df.dropna(inplace=True)

    return df

def encode_features(df):
    """Encode categorical features and ensure all numeric columns are correct type."""
    categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal', 'ca']

    # Convert categorical columns to numeric (coerce invalid entries to NaN)
    for col in categorical_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows that became NaN after coercion
    df.dropna(inplace=True)

    # One-hot encoding for selected categorical columns
    df = pd.get_dummies(df, columns=['cp', 'restecg', 'slope', 'thal'], drop_first=True)
    return df

def scale_features(df):
    """Scale numeric features for Logistic Regression."""
    scaler = StandardScaler()
    numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']

    # Only scale columns that exist in the dataframe
    cols_to_scale = [col for col in numeric_cols if col in df.columns]
    df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
    return df, scaler

def preprocess(file_path):
    """Full preprocessing pipeline."""
    df = load_data(file_path)
    df = clean_data(df)
    df = encode_features(df)
    df, scaler = scale_features(df)
    return df, scaler
