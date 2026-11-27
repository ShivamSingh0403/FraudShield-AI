"""
Comprehensive Quality Audit Test Suite for FraudShield AI
Tests all backend modules, models, pipelines, inference, database, reports, and page renders.
"""

import os
import sys
import json
import pandas as pd
import numpy as np

# Ensure root directory in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

def audit_data_loader():
    print("[1/7] Auditing Data Loader...")
    from src.data_loader import load_raw_data, get_dataset_metadata
    df = load_raw_data()
    assert len(df) == 50000, f"Expected 50000 rows, got {len(df)}"
    assert len(df.columns) == 21, f"Expected 21 columns, got {len(df.columns)}"
    assert df['Fraud_Label'].nunique() == 2, "Fraud_Label should have binary values 0 and 1"
    
    meta = get_dataset_metadata(df)
    assert meta['total_records'] == 50000
    assert meta['genuine_count'] == 33933
    assert meta['fraud_count'] == 16067
    assert meta['missing_values'] == 0
    assert meta['duplicate_rows'] == 0
    print("  --> Data Loader PASS: 50,000 records, 21 columns, 0 nulls, 0 duplicates.")

def audit_preprocessing_and_leakage():
    print("[2/7] Auditing Preprocessing & Leakage Handling...")
    from src.preprocessing import prepare_train_test_data, engineer_features, LEAKY_FEATURES
    from src.data_loader import load_raw_data
    df = load_raw_data()

    # 1. Standard pipeline
    data_std = prepare_train_test_data(df, test_size=0.2, random_state=42, exclude_leaky=False)
    assert data_std['X_train'].shape[0] == 40000
    assert data_std['X_test'].shape[0] == 10000
    assert not np.isnan(data_std['X_train']).any(), "X_train contains NaN values"
    assert not np.isnan(data_std['X_test']).any(), "X_test contains NaN values"

    # 2. Leak-free pipeline
    data_lf = prepare_train_test_data(df, test_size=0.2, random_state=42, exclude_leaky=True)
    assert data_lf['X_train'].shape[0] == 40000
    for leak in LEAKY_FEATURES:
        assert leak not in data_lf['numerical_cols'], f"Leaky feature {leak} leaked into leakfree pipeline!"

    # 3. Robustness of engineer_features
    # Case A: with Timestamp
    df_sample = df.head(5).copy()
    ef_a = engineer_features(df_sample)
    assert 'Transaction_Hour' in ef_a.columns
    assert 'Timestamp' not in ef_a.columns

    # Case B: without Timestamp, with existing temporal features
    dict_b = {'Transaction_Amount': 100.0, 'Transaction_Hour': 15, 'Transaction_Day': 10}
    ef_b = engineer_features(pd.DataFrame([dict_b]))
    assert ef_b['Transaction_Hour'].iloc[0] == 15
    assert ef_b['Transaction_Weekday'].iloc[0] == 2  # default applied

    print("  --> Preprocessing & Leakage PASS: 80:20 split verified, zero leakage.")

def audit_model_training():
    print("[3/7] Auditing Model Training & Single Model Execution...")
    from src.train_models import train_single_model, run_training_pipeline
    
    # Test single model training
    summary_lr = train_single_model("Multiple Linear Regression", exclude_leaky=False)
    assert "Linear Regression" in summary_lr['models']
    
    summary_rf = train_single_model("Random Forest Classifier", exclude_leaky=False)
    assert "Random Forest" in summary_rf['models']
    
    # Check that model files exist on disk
    for f in ['standard_linear_regression.joblib', 'standard_random_forest.joblib', 'standard_preprocessor.joblib']:
        assert os.path.exists(os.path.join(ROOT_DIR, 'models', f)), f"Missing model file {f}"
        
    print("  --> Model Training PASS: Multiple Linear Regression and Random Forest trained & persisted.")

def audit_database_operations():
    print("[4/7] Auditing Database CRUD Operations...")
    from src.database import init_db, insert_prediction, fetch_predictions, get_history_stats
    init_db()

    # Insert test record
    test_id = f"TEST_{int(np.random.randint(100000, 999999))}"
    rec = {
        'transaction_id': test_id,
        'model_used': 'Random Forest Classifier',
        'amount': 250.75,
        'transaction_type': 'Online',
        'location': 'New York',
        'device_type': 'Laptop',
        'merchant_category': 'Electronics',
        'auth_method': 'OTP',
        'card_type': 'Mastercard',
        'account_balance': 15000.0,
        'risk_score_input': 0.15,
        'failed_txn_count': 0,
        'prediction': 'GENUINE',
        'fraud_probability': 0.05,
        'risk_level': 'LOW RISK',
        'raw_inputs': {'test': True}
    }
    row_id = insert_prediction(rec)
    assert row_id > 0, "Failed to insert prediction into SQLite"

    # Fetch with filter
    df_gen = fetch_predictions(filter_pred="Genuine")
    assert any(df_gen['transaction_id'] == test_id), "Inserted test transaction not found in query"

    # Search
    df_search = fetch_predictions(search_term=test_id)
    assert len(df_search) == 1, f"Search failed to locate test transaction {test_id}"

    # Stats
    stats = get_history_stats()
    assert stats['total'] >= 1
    assert stats['genuine'] >= 1
    print("  --> Database Operations PASS: Insert, filter, search, and aggregate stats validated.")

def audit_prediction_engine():
    print("[5/7] Auditing Prediction Engine Across All Models and Formats...")
    from src.predict import predict_transaction
    from src.data_loader import load_raw_data
    df = load_raw_data()

    models = ['Random Forest Classifier', 'Logistic Regression', 'Multiple Linear Regression']

    # Test 1: Direct Raw CSV Row Ingestion (with Timestamp, User_ID, etc.)
    raw_row_gen = df[df['Fraud_Label'] == 0].iloc[0].to_dict()
    for m in models:
        res = predict_transaction(raw_row_gen, model_name=m, save_to_db=False)
        assert res['prediction'] in ['GENUINE', 'FRAUDULENT']
        assert 0.0 <= res['fraud_probability'] <= 1.0
        assert res['risk_level'] in ['LOW RISK', 'MODERATE RISK', 'HIGH RISK', 'CRITICAL RISK']

    # Test 2: Fraudulent Row from Dataset
    raw_row_fraud = df[df['Fraud_Label'] == 1].iloc[0].to_dict()
    res_fraud = predict_transaction(raw_row_fraud, model_name='Random Forest Classifier', save_to_db=False)
    assert res_fraud['prediction'] == 'FRAUDULENT', "Random Forest failed to flag known fraudulent dataset record"
    assert res_fraud['is_fraud'] is True

    # Test 3: Threshold adjustment
    res_th1 = predict_transaction(raw_row_gen, model_name='Logistic Regression', threshold=0.10, save_to_db=False)
    res_th2 = predict_transaction(raw_row_gen, model_name='Logistic Regression', threshold=0.90, save_to_db=False)
    assert res_th1['threshold'] == 0.10
    assert res_th2['threshold'] == 0.90

    # Test 4: Leak-Free Pipeline Prediction
    for m in models:
        res_lf = predict_transaction(raw_row_gen, model_name=m, use_leakfree=True, save_to_db=False)
        assert res_lf['prediction'] in ['GENUINE', 'FRAUDULENT']

    print("  --> Prediction Engine PASS: Evaluated across all 3 models, thresholds, and raw formats.")

def audit_reporting_and_artifacts():
    print("[6/7] Auditing Report Generation & Deliverables...")
    from src.generate_pdf import generate_academic_pdf_report
    pdf_path = os.path.join(ROOT_DIR, "artifacts", "FraudShield_AI_Academic_Report.pdf")
    gen_path = generate_academic_pdf_report(pdf_path)
    assert os.path.exists(gen_path), "PDF report generation failed"
    assert os.path.getsize(gen_path) > 50000, "PDF report file size suspiciously small"

    # Verify static artifacts
    artifacts = [
        'standard_roc_curves_comparison.png',
        'standard_metrics_comparison.png',
        'standard_cm_random_forest.png',
        'standard_cm_logistic_regression.png',
        'standard_cm_linear_regression.png',
        'eda_target_distribution.png',
        'eda_correlation_heatmap.png'
    ]
    for art in artifacts:
        p = os.path.join(ROOT_DIR, "artifacts", art)
        assert os.path.exists(p), f"Missing visual artifact: {art}"

    print(f"  --> Report Generation PASS: Academic PDF generated ({os.path.getsize(gen_path):,} bytes) and all plots verified.")

def audit_streamlit_app_and_pages():
    print("[7/7] Auditing Streamlit App and Page Modules...")
    import app
    from pages import (
        overview, dataset_explorer, eda_dashboard,
        model_training, model_comparison, fraud_prediction,
        transaction_history, reports, about
    )

    page_modules = [
        overview, dataset_explorer, eda_dashboard,
        model_training, model_comparison, fraud_prediction,
        transaction_history, reports, about
    ]
    for p in page_modules:
        assert hasattr(p, 'render'), f"Page module {p.__name__} missing render() entrypoint!"

    print("  --> Streamlit App & Pages PASS: All 9 page modules successfully verified.")

if __name__ == '__main__':
    print("=================================================================")
    print("           FRAUDSHIELD AI: QUALITY ASSURANCE AUDIT               ")
    print("=================================================================")
    audit_data_loader()
    audit_preprocessing_and_leakage()
    audit_model_training()
    audit_database_operations()
    audit_prediction_engine()
    audit_reporting_and_artifacts()
    audit_streamlit_app_and_pages()
    print("=================================================================")
    print("     ALL 7 QUALITY AUDIT SUITES PASSED SUCCESSFULLY! (100%)       ")
    print("=================================================================")
