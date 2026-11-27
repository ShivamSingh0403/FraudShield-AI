"""
Data Loader Module for FraudShield AI
Loads the synthetic financial fraud dataset, validates schema, and provides cached data access.
"""

import os
import pandas as pd
from typing import Tuple, Dict, Any

DATA_PATHS = [
    os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'synthetic_fraud_dataset.csv'),
    os.path.join(os.path.dirname(os.path.dirname(__file__)), 'synthetic_fraud_dataset.csv'),
    'data/synthetic_fraud_dataset.csv',
    'synthetic_fraud_dataset.csv'
]

def get_dataset_path() -> str:
    """Find the path of the dataset file."""
    for path in DATA_PATHS:
        if os.path.exists(path):
            return os.path.abspath(path)
    raise FileNotFoundError("Could not find 'synthetic_fraud_dataset.csv' in expected directories.")

def load_raw_data() -> pd.DataFrame:
    """Load the raw CSV dataset into a pandas DataFrame."""
    path = get_dataset_path()
    df = pd.read_csv(path)
    return df

def get_dataset_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract metadata and high-level statistics from the dataset."""
    total_records = len(df)
    fraud_count = int(df['Fraud_Label'].sum()) if 'Fraud_Label' in df.columns else 0
    genuine_count = total_records - fraud_count
    fraud_rate = (fraud_count / total_records * 100) if total_records > 0 else 0.0

    return {
        'total_records': total_records,
        'total_columns': len(df.columns),
        'genuine_count': genuine_count,
        'fraud_count': fraud_count,
        'fraud_percentage': round(fraud_rate, 2),
        'missing_values': int(df.isnull().sum().sum()),
        'duplicate_rows': int(df.duplicated().sum()),
        'columns': list(df.columns),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()}
    }
