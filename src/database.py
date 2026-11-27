"""
SQLite Database Module for FraudShield AI
Persists real transaction predictions, supports search, filtering, and export.
"""

import os
import sqlite3
import json
import pandas as pd
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'fraudshield.db')

def get_connection():
    """Establish connection to SQLite database."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables if they do not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS transaction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            transaction_id TEXT NOT NULL,
            model_used TEXT NOT NULL,
            amount REAL NOT NULL,
            transaction_type TEXT,
            location TEXT,
            device_type TEXT,
            merchant_category TEXT,
            auth_method TEXT,
            card_type TEXT,
            account_balance REAL,
            risk_score_input REAL,
            failed_txn_count INTEGER,
            prediction TEXT NOT NULL,
            fraud_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            raw_details_json TEXT
        )
    ''')
    conn.commit()
    conn.close()

def insert_prediction(data: Dict[str, Any]) -> int:
    """Insert a single transaction prediction into SQLite history."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    
    timestamp = data.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    raw_json = json.dumps(data.get('raw_inputs', {}))
    
    cursor.execute('''
        INSERT INTO transaction_history (
            timestamp, transaction_id, model_used, amount, transaction_type,
            location, device_type, merchant_category, auth_method, card_type,
            account_balance, risk_score_input, failed_txn_count, prediction,
            fraud_probability, risk_level, raw_details_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        timestamp,
        data.get('transaction_id', f"TXN_{int(datetime.now().timestamp()*1000)%1000000:06d}"),
        data.get('model_used', 'Random Forest'),
        float(data.get('amount', 0.0)),
        data.get('transaction_type', 'Online'),
        data.get('location', 'Unknown'),
        data.get('device_type', 'Mobile'),
        data.get('merchant_category', 'General'),
        data.get('auth_method', 'PIN'),
        data.get('card_type', 'Visa'),
        float(data.get('account_balance', 0.0)),
        float(data.get('risk_score_input', 0.0)),
        int(data.get('failed_txn_count', 0)),
        data.get('prediction', 'GENUINE'),
        float(data.get('fraud_probability', 0.0)),
        data.get('risk_level', 'LOW RISK'),
        raw_json
    ))
    
    row_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return row_id

def fetch_predictions(
    limit: int = 100,
    filter_pred: Optional[str] = None,
    search_term: Optional[str] = None
) -> pd.DataFrame:
    """Fetch stored predictions as a pandas DataFrame with optional filters."""
    init_db()
    conn = get_connection()
    
    query = "SELECT * FROM transaction_history WHERE 1=1"
    params = []
    
    if filter_pred and filter_pred != "All":
        query += " AND prediction = ?"
        params.append(filter_pred.upper())
        
    if search_term and search_term.strip():
        term = f"%{search_term.strip()}%"
        query += " AND (transaction_id LIKE ? OR location LIKE ? OR model_used LIKE ?)"
        params.extend([term, term, term])
        
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df

def get_history_stats() -> Dict[str, Any]:
    """Calculate aggregate statistics of past predictions."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM transaction_history")
    total = cursor.fetchone()[0]
    
    cursor.execute("SELECT COUNT(*) FROM transaction_history WHERE prediction = 'FRAUDULENT'")
    fraud_count = cursor.fetchone()[0]
    
    genuine_count = total - fraud_count
    rate = (fraud_count / total * 100) if total > 0 else 0.0
    
    conn.close()
    return {
        'total': total,
        'genuine': genuine_count,
        'fraud': fraud_count,
        'fraud_rate': round(rate, 2)
    }

def clear_all_history():
    """Clear all records from transaction history."""
    init_db()
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM transaction_history")
    conn.commit()
    conn.close()
