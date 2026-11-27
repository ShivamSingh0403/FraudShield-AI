"""
Transaction Prediction Engine for FraudShield AI
Loads pre-trained pipelines and models to classify incoming transactions in real time,
computes risk scores, risk levels, and logs results into SQLite.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

from src.database import insert_prediction
from src.preprocessing import engineer_features, BASE_NUMERICAL_COLS, CATEGORICAL_COLS

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

MODEL_FILE_MAP = {
    'Random Forest Classifier': 'random_forest.joblib',
    'Logistic Regression': 'logistic_regression.joblib',
    'Multiple Linear Regression': 'linear_regression.joblib'
}

def load_pipeline_artifacts(model_name: str, use_leakfree: bool = False) -> Tuple[Any, Any]:
    """Load the preprocessor and selected model artifact."""
    prefix = "leakfree_" if use_leakfree else "standard_"
    preprocessor_path = os.path.join(MODELS_DIR, f"{prefix}preprocessor.joblib")
    
    file_key = MODEL_FILE_MAP.get(model_name, 'random_forest.joblib')
    model_path = os.path.join(MODELS_DIR, f"{prefix}{file_key}")
    
    if not os.path.exists(preprocessor_path) or not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model or preprocessor artifact not found for '{model_name}'. "
            f"Please run the Model Training pipeline first."
        )
        
    preprocessor = joblib.load(preprocessor_path)
    model = joblib.load(model_path)
    return preprocessor, model

def classify_risk_level(prob: float) -> str:
    """Map probability / risk score into standardized risk tier."""
    if prob < 0.25:
        return "LOW RISK"
    elif prob < 0.50:
        return "MODERATE RISK"
    elif prob < 0.80:
        return "HIGH RISK"
    else:
        return "CRITICAL RISK"

def predict_transaction(
    raw_inputs: Dict[str, Any],
    model_name: str = 'Random Forest Classifier',
    threshold: float = 0.5,
    use_leakfree: bool = False,
    save_to_db: bool = True
) -> Dict[str, Any]:
    """
    Perform full inference on a transaction input dictionary.
    """
    preprocessor, model = load_pipeline_artifacts(model_name, use_leakfree=use_leakfree)
    
    # Construct DataFrame from inputs and engineer temporal features
    df_single = pd.DataFrame([raw_inputs])
    df_single = engineer_features(df_single)

    # Ensure all expected categorical and numerical columns exist
    for col in BASE_NUMERICAL_COLS:
        if col not in df_single.columns:
            df_single[col] = 0.0
    for col in CATEGORICAL_COLS:
        if col not in df_single.columns:
            df_single[col] = "Unknown"

    # Preprocess using fitted ColumnTransformer
    X_single_transformed = preprocessor.transform(df_single)
    
    is_regression = 'Linear Regression' in model_name
    
    if is_regression:
        raw_output = float(model.predict(X_single_transformed)[0])
        score = max(0.0, min(1.0, raw_output))  # Bound between 0 and 1 for display
        is_fraud = raw_output >= threshold
        prob_display = float(score)
        prob_note = f"Linear regression output: {raw_output:.4f} (Unbounded continuous projection; bounded score: {score:.2%})"
    else:
        prob = float(model.predict_proba(X_single_transformed)[0, 1])
        is_fraud = prob >= threshold
        prob_display = float(prob)
        prob_note = f"Calibrated class posterior: {prob:.2%}"

    pred_label = "FRAUDULENT" if is_fraud else "GENUINE"
    risk_tier = classify_risk_level(prob_display)

    txn_id = raw_inputs.get('Transaction_ID', f"TXN_{int(datetime.now().timestamp()*1000)%1000000:06d}")
    
    result = {
        'transaction_id': txn_id,
        'model_used': model_name,
        'threshold': threshold,
        'prediction': pred_label,
        'is_fraud': bool(is_fraud),
        'fraud_probability': prob_display,
        'risk_level': risk_tier,
        'note': prob_note,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'amount': float(raw_inputs.get('Transaction_Amount', 0.0)),
        'transaction_type': str(raw_inputs.get('Transaction_Type', 'Online')),
        'location': str(raw_inputs.get('Location', 'Unknown')),
        'device_type': str(raw_inputs.get('Device_Type', 'Unknown')),
        'merchant_category': str(raw_inputs.get('Merchant_Category', 'General')),
        'auth_method': str(raw_inputs.get('Authentication_Method', 'Unknown')),
        'card_type': str(raw_inputs.get('Card_Type', 'Unknown')),
        'account_balance': float(raw_inputs.get('Account_Balance', 0.0)),
        'risk_score_input': float(raw_inputs.get('Risk_Score', 0.0)),
        'failed_txn_count': int(raw_inputs.get('Failed_Transaction_Count_7d', 0)),
        'raw_inputs': raw_inputs
    }

    if save_to_db:
        try:
            insert_prediction(result)
        except Exception as e:
            print(f"Warning: Failed to save prediction to DB: {e}")

    return result
