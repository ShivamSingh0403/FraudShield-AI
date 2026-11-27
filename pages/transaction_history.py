"""
Page 7: Transaction History Audit Trail for FraudShield AI
"""

import streamlit as st
import pandas as pd
from src.database import fetch_predictions, get_history_stats, clear_all_history

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Transaction Prediction History & Audit Trail</h1>
            <p style="color: #475569; font-size: 1.05rem;">Real-time persistent SQLite audit trail of all transactions evaluated by the system.</p>
        </div>
    """, unsafe_allow_html=True)

    stats = get_history_stats()

    # KPI Top Bar
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Transactions Scored", f"{stats['total']:,}")
    with c2:
        st.metric("Genuine Predictions", f"{stats['genuine']:,}")
    with c3:
        st.metric("Fraudulent Flagged", f"{stats['fraud']:,}")
    with c4:
        st.metric("Historical Fraud Rate", f"{stats['fraud_rate']:.1f}%")

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # Filter & Search Controls
    col_search, col_filter, col_limit, col_clear = st.columns([1.5, 1, 1, 1])

    with col_search:
        search_term = st.text_input("🔍 Search Txn ID / Location / Model", placeholder="e.g. TXN_")
    with col_filter:
        pred_filter = st.selectbox("Filter Prediction", options=["All", "Genuine", "Fraudulent"])
    with col_limit:
        limit = st.selectbox("Max Rows", options=[50, 100, 250, 500], index=1)
    with col_clear:
        st.write("")
        st.write("")
        if st.button("🗑️ Clear History", type="secondary"):
            clear_all_history()
            st.rerun()

    # Query Data from SQLite
    df_history = fetch_predictions(limit=limit, filter_pred=pred_filter, search_term=search_term)

    if len(df_history) == 0:
        st.info("No transaction history records match the current criteria. Make predictions on the 'Fraud Prediction' page to generate records.")
        return

    # Format Display
    st.markdown(f"**Displaying {len(df_history)} recent transactions from SQLite database:**")
    
    # Prettify table
    display_df = df_history[[
        'id', 'timestamp', 'transaction_id', 'model_used', 'amount',
        'transaction_type', 'location', 'device_type', 'prediction',
        'fraud_probability', 'risk_level'
    ]].copy()

    display_df['amount'] = display_df['amount'].apply(lambda x: f"${x:,.2f}")
    display_df['fraud_probability'] = display_df['fraud_probability'].apply(lambda x: f"{x:.2%}")

    st.dataframe(display_df, use_container_width=True, height=400)

    # Export to CSV
    csv_bytes = df_history.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Full Audit Log to CSV",
        data=csv_bytes,
        file_name="fraudshield_transaction_history.csv",
        mime="text/csv"
    )
