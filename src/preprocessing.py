"""
Preprocessing and Feature Engineering Module for FraudShield AI
Extracts temporal features, encodes categoricals, scales numerics,
and ensures zero data leakage by fitting transformers strictly on training sets.
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# Target and ID columns
TARGET_COL = 'Fraud_Label'
ID_COLS = ['Transaction_ID', 'User_ID']
TIMESTAMP_COL = 'Timestamp'

# Leaky features discovered in dataset synthesis
LEAKY_FEATURES = ['Risk_Score', 'Failed_Transaction_Count_7d']

# Categorical columns in raw dataset
CATEGORICAL_COLS = [
    'Transaction_Type',
    'Device_Type',
    'Location',
    'Merchant_Category',
    'Card_Type',
    'Authentication_Method'
]

# Base Numerical features
BASE_NUMERICAL_COLS = [
    'Transaction_Amount',
    'Account_Balance',
    'IP_Address_Flag',
    'Previous_Fraudulent_Activity',
    'Daily_Transaction_Count',
    'Avg_Transaction_Amount_7d',
    'Failed_Transaction_Count_7d',
    'Card_Age',
    'Transaction_Distance',
    'Risk_Score',
    'Is_Weekend'
]

# Engineered temporal features
TEMPORAL_COLS = [
    'Transaction_Hour',
    'Transaction_Day',
    'Transaction_Weekday',
    'Transaction_Month'
]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract temporal features from Timestamp and drop identifier columns."""
    df_copy = df.copy()

    # Drop identifiers if present
    for id_col in ID_COLS:
        if id_col in df_copy.columns:
            df_copy = df_copy.drop(columns=[id_col])

    # Extract temporal features from Timestamp if available
    if TIMESTAMP_COL in df_copy.columns:
        dt_series = pd.to_datetime(df_copy[TIMESTAMP_COL], errors='coerce')
        if 'Transaction_Hour' not in df_copy.columns or df_copy['Transaction_Hour'].isnull().any():
            df_copy['Transaction_Hour'] = dt_series.dt.hour.fillna(12).astype(int)
        if 'Transaction_Day' not in df_copy.columns or df_copy['Transaction_Day'].isnull().any():
            df_copy['Transaction_Day'] = dt_series.dt.day.fillna(15).astype(int)
        if 'Transaction_Weekday' not in df_copy.columns or df_copy['Transaction_Weekday'].isnull().any():
            df_copy['Transaction_Weekday'] = dt_series.dt.weekday.fillna(2).astype(int)
        if 'Transaction_Month' not in df_copy.columns or df_copy['Transaction_Month'].isnull().any():
            df_copy['Transaction_Month'] = dt_series.dt.month.fillna(6).astype(int)
        df_copy = df_copy.drop(columns=[TIMESTAMP_COL])

    # Ensure temporal columns exist with safe defaults
    if 'Transaction_Hour' not in df_copy.columns:
        df_copy['Transaction_Hour'] = 12
    if 'Transaction_Day' not in df_copy.columns:
        df_copy['Transaction_Day'] = 15
    if 'Transaction_Weekday' not in df_copy.columns:
        df_copy['Transaction_Weekday'] = 2
    if 'Transaction_Month' not in df_copy.columns:
        df_copy['Transaction_Month'] = 6

    return df_copy

def get_feature_lists(exclude_leaky: bool = False) -> Tuple[List[str], List[str]]:
    """Return lists of numerical and categorical feature names."""
    num_cols = [c for c in BASE_NUMERICAL_COLS if not (exclude_leaky and c in LEAKY_FEATURES)]
    num_cols.extend(TEMPORAL_COLS)
    cat_cols = list(CATEGORICAL_COLS)
    return num_cols, cat_cols

def create_preprocessor(numerical_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    """Create a ColumnTransformer for scaling numerics and one-hot encoding categoricals."""
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ],
        remainder='drop'
    )
    return preprocessor

def prepare_train_test_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    exclude_leaky: bool = False
) -> Dict[str, Any]:
    """
    Complete pipeline to engineer features, split into 80:20 stratified train-test sets,
    and fit transformers strictly on X_train to prevent data leakage.
    """
    df_processed = engineer_features(df)

    if TARGET_COL not in df_processed.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in DataFrame.")

    # Exclude leaky features if requested
    if exclude_leaky:
        for leak_col in LEAKY_FEATURES:
            if leak_col in df_processed.columns:
                df_processed = df_processed.drop(columns=[leak_col])

    num_cols, cat_cols = get_feature_lists(exclude_leaky=exclude_leaky)

    # Feature matrix X and target y
    X = df_processed[num_cols + cat_cols]
    y = df_processed[TARGET_COL].astype(int)

    # Stratified Train-Test Split (80:20)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )

    # Fit preprocessor ONLY on X_train_raw to prevent leakage
    preprocessor = create_preprocessor(num_cols, cat_cols)
    preprocessor.fit(X_train_raw)

    # Transform both train and test sets
    X_train_transformed = preprocessor.transform(X_train_raw)
    X_test_transformed = preprocessor.transform(X_test_raw)

    # Extract transformed feature names
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_feature_names = list(cat_encoder.get_feature_names_out(cat_cols))
    all_feature_names = num_cols + cat_feature_names

    return {
        'X_train_raw': X_train_raw,
        'X_test_raw': X_test_raw,
        'X_train': X_train_transformed,
        'X_test': X_test_transformed,
        'y_train': y_train,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'numerical_cols': num_cols,
        'categorical_cols': cat_cols,
        'feature_names': all_feature_names,
        'exclude_leaky': exclude_leaky
    }
