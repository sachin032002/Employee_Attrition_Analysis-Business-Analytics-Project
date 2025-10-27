# app.py
import os
import joblib
import pandas as pd
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS # Used to prevent cross-origin errors

# Configuration Paths
MODEL_PATH = os.path.join("model", "attrition_predictor.pkl")
LOG_PATH = os.path.join("logs", "prediction_log.xlsx")

# Expected Features (Must match front-end form IDs)
EXPECTED_FEATURES = [
    'Num_Feature_0', 'Num_Feature_1', 'Gender', 'OverTime', 'MaritalStatus', 'Dept'
]

# Flask App Setup
app = Flask(__name__, static_folder='frontend')
CORS(app) # Enable CORS for all routes

# Load model pipeline
model_pipeline = None
if os.path.exists(MODEL_PATH):
    try:
        model_pipeline = joblib.load(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Failed loading model: {e}")
else:
    print("Model file not found. Please run train_model.py first.")

# API Endpoint for Prediction
@app.route('/predict', methods=['POST'])
def predict_attrition():
    """Receives employee data, predicts attrition, and logs the result."""
    if model_pipeline is None:
        return jsonify({'error': 'Model not loaded. Run train_model.py first.'}), 500
    try:
        data = request.get_json(force=True)
        input_df = pd.DataFrame([ {k: data[k] for k in EXPECTED_FEATURES} ])
        
        # Predict probability of the positive class (Attrition = 1)
        proba = model_pipeline.predict_proba(input_df)[0][1]
        pred_class = int(model_pipeline.predict(input_df)[0])
        proba_pct = round(proba * 100, 2)

        # Determine result label
        result = 'Attrition' if pred_class == 1 else 'Stay'

        # --- Logging ---
        log_row = input_df.copy()
        log_row['Prediction_Probability'] = proba_pct
        log_row['Prediction_Result'] = result
        log_row['Timestamp'] = datetime.now()
        
        os.makedirs('logs', exist_ok=True)
        
        # Read existing log or start new
        if os.path.exists(LOG_PATH):
            existing = pd.read_excel(LOG_PATH, engine='openpyxl')
            new_log = pd.concat([existing, log_row], ignore_index=True)
        else:
            new_log = log_row

        new_log.to_excel(LOG_PATH, index=False, engine='openpyxl')
        
        # Return prediction result
        return jsonify({
            'attrition_probability': proba_pct,
            'result_label': 'High Risk' if proba_pct >= 50 else 'Low / Moderate Risk',
            'status': 'Success'
        }), 200

    except Exception as e:
        print(f"Error in /predict: {e}")
        return jsonify({'error': str(e)}), 500

# API Endpoint to Fetch Logs for Chart/Table
@app.route('/logs', methods=['GET'])
def get_logs():
    """Returns all prediction logs as JSON for the front-end chart/table."""
    try:
        if os.path.exists(LOG_PATH):
            df = pd.read_excel(LOG_PATH, engine='openpyxl')
            # Convert Timestamps to ISO format for JSON serialization
            df['Timestamp'] = df['Timestamp'].apply(lambda x: x.isoformat() if pd.notna(x) else None)
            logs = df.to_dict(orient='records')
            return jsonify(logs), 200
        else:
            # Return empty list if no logs yet
            return jsonify([]), 200
    except Exception as e:
        print(f"Error in /logs: {e}")
        return jsonify({'error': f'Failed to retrieve logs: {e}'}), 500

# API Endpoint to Download Logs
@app.route('/download_logs')
def download_logs():
    """Serves the Excel log file for download."""
    try:
        if os.path.exists(LOG_PATH):
            # Assumes LOG_PATH is relative to the root, adjusted for send_from_directory usage
            return send_from_directory('logs', 'prediction_log.xlsx', as_attachment=True)
        else:
            return jsonify({'error': 'Log file not found'}), 404
    except Exception as e:
        print(f"Error in /download_logs: {e}")
        return jsonify({'error': str(e)}), 500

# Serve the index.html file
@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

if __name__ == '__main__':
    # Ensure all dependencies are met before running
    app.run(debug=True, port=5000)