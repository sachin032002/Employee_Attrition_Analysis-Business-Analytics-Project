# train_model.py
import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

# Configuration Paths
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "attrition_predictor.pkl")
# Ensure the model directory exists
os.makedirs(MODEL_DIR, exist_ok=True)

# Feature Lists (Must match the front-end inputs and the app.py expected features)
NUMERICAL_FEATURES = ['Num_Feature_0', 'Num_Feature_1'] # Age, Monthly Income
CATEGORICAL_FEATURES = ['Gender', 'OverTime', 'MaritalStatus', 'Dept']

def generate_synthetic_data(n=1000, random_state=42):
    """Generates synthetic employee data with a simulated Attrition outcome."""
    np.random.seed(random_state)
    data = {
        'Num_Feature_0': np.random.randint(22, 60, n),
        'Num_Feature_1': np.random.randint(2500, 18000, n),
        'Gender': np.random.choice(['Male', 'Female'], n),
        'OverTime': np.random.choice(['Yes', 'No'], n, p=[0.3, 0.7]),
        'MaritalStatus': np.random.choice(['Single', 'Married', 'Divorced'], n),
        'Dept': np.random.choice(['R&D', 'Sales', 'HR'], n, p=[0.5, 0.4, 0.1]),
        'Attrition': np.random.choice([0, 1], n, p=[0.85, 0.15])
    }
    df = pd.DataFrame(data)
    # Simulate high attrition risk for low-income, overworked employees
    df.loc[(df['OverTime'] == 'Yes') & (df['Num_Feature_1'] < 5000), 'Attrition'] = 1
    # Simulate low attrition risk for high-income employees
    df.loc[(df['OverTime'] == 'Yes') & (df['Num_Feature_1'] >= 10000), 'Attrition'] = 0
    return df

def train_and_save():
    """Trains the preprocessing pipeline and model, then saves the pipeline."""
    df = generate_synthetic_data(1000)
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df['Attrition']

    # Use all data for a more robust production pipeline, but split for evaluation context
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 1. Preprocessor: Scales numerical data and One-Hot Encodes categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            # sparse_output=False ensures a dense NumPy array output
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES)
        ],
        remainder='passthrough'
    )

    # 2. Pipeline: Applies preprocessing, then trains the classifier
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('clf', LogisticRegression(solver='liblinear', random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    # Save the complete pipeline object
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model trained and saved to: {MODEL_PATH}")

if __name__ == '__main__':
    train_and_save()