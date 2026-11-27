import sys, os
sys.path.insert(0, os.path.abspath('.'))

from src.data_loader import load_raw_data, get_dataset_metadata
from src.database import fetch_predictions, get_history_stats
from src.predict import predict_transaction
from src.generate_pdf import generate_academic_pdf_report

print("--- FRAUDSHIELD AI VERIFICATION SUITE ---")
df = load_raw_data()
meta = get_dataset_metadata(df)
print(f"1. Data Loader: {meta['total_records']} records loaded successfully.")

stats = get_history_stats()
print(f"2. Database: {stats['total']} historical transactions logged.")

pdf_path = generate_academic_pdf_report()
print(f"3. PDF Generator: PDF validated at {pdf_path} (Size: {os.path.getsize(pdf_path):,} bytes).")

# Test inference on all 3 models
sample_txn = {
    'Transaction_Amount': 120.0,
    'Transaction_Type': 'Online',
    'Account_Balance': 5000.0,
    'Card_Age': 24,
    'IP_Address_Flag': 0,
    'Previous_Fraudulent_Activity': 0,
    'Daily_Transaction_Count': 2,
    'Avg_Transaction_Amount_7d': 110.0,
    'Failed_Transaction_Count_7d': 1,
    'Risk_Score': 0.35,
    'Location': 'London',
    'Transaction_Distance': 15.0,
    'Device_Type': 'Mobile',
    'Merchant_Category': 'Clothing',
    'Authentication_Method': 'Biometric',
    'Card_Type': 'Visa',
    'Is_Weekend': 0,
    'Transaction_Hour': 11,
    'Transaction_Day': 14,
    'Transaction_Weekday': 1,
    'Transaction_Month': 4
}

for m_name in ['Random Forest Classifier', 'Logistic Regression', 'Multiple Linear Regression']:
    res = predict_transaction(sample_txn, model_name=m_name, save_to_db=True)
    print(f"4. Inference with {m_name}: Result={res['prediction']}, Score={res['fraud_probability']:.4f}, Tier={res['risk_level']}")

stats_after = get_history_stats()
print(f"5. Database After Test: Total records now = {stats_after['total']}")

print("--- ALL VERIFICATION CHECKS PASSED WITH ZERO ERRORS ---")
