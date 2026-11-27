"""
Page 2: Dataset Explorer for FraudShield AI
"""

import streamlit as st
import pandas as pd
from src.data_loader import load_raw_data

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Dataset Explorer</h1>
            <p style="color: #475569; font-size: 1.05rem;">Search, filter, and inspect raw transaction telemetry and distributions.</p>
        </div>
    """, unsafe_allow_html=True)

    df = load_raw_data()

    # Filter Sidebar / Controls
    st.markdown("### Transaction Filters & Search")
    with st.expander("Filter Options & Query Controls", expanded=True):
        f_col1, f_col2, f_col3, f_col4 = st.columns(4)

        with f_col1:
            search_query = st.text_input("🔍 Search (Txn ID or User ID)", placeholder="e.g. TXN_33553")
            fraud_filter = st.selectbox("Fraud Status", options=["All", "Genuine (0)", "Fraudulent (1)"])

        with f_col2:
            txn_types = ["All"] + sorted(df['Transaction_Type'].unique().tolist())
            selected_type = st.selectbox("Transaction Type", options=txn_types)
            locations = ["All"] + sorted(df['Location'].unique().tolist())
            selected_location = st.selectbox("Location", options=locations)

        with f_col3:
            devices = ["All"] + sorted(df['Device_Type'].unique().tolist())
            selected_device = st.selectbox("Device Type", options=devices)
            auth_methods = ["All"] + sorted(df['Authentication_Method'].unique().tolist())
            selected_auth = st.selectbox("Authentication Method", options=auth_methods)

        with f_col4:
            min_amt = float(df['Transaction_Amount'].min())
            max_amt = float(df['Transaction_Amount'].max())
            amount_range = st.slider("Transaction Amount ($)", min_value=min_amt, max_value=max_amt, value=(min_amt, max_amt))

    # Apply Filters
    filtered_df = df.copy()

    if search_query.strip():
        term = search_query.strip().lower()
        filtered_df = filtered_df[
            filtered_df['Transaction_ID'].str.lower().str.contains(term) |
            filtered_df['User_ID'].str.lower().str.contains(term)
        ]

    if fraud_filter == "Genuine (0)":
        filtered_df = filtered_df[filtered_df['Fraud_Label'] == 0]
    elif fraud_filter == "Fraudulent (1)":
        filtered_df = filtered_df[filtered_df['Fraud_Label'] == 1]

    if selected_type != "All":
        filtered_df = filtered_df[filtered_df['Transaction_Type'] == selected_type]

    if selected_location != "All":
        filtered_df = filtered_df[filtered_df['Location'] == selected_location]

    if selected_device != "All":
        filtered_df = filtered_df[filtered_df['Device_Type'] == selected_device]

    if selected_auth != "All":
        filtered_df = filtered_df[filtered_df['Authentication_Method'] == selected_auth]

    filtered_df = filtered_df[
        (filtered_df['Transaction_Amount'] >= amount_range[0]) &
        (filtered_df['Transaction_Amount'] <= amount_range[1])
    ]

    # Quick Count Display
    st.markdown(f"**Showing {len(filtered_df):,} matching transactions out of {len(df):,} total records.**")

    # Display Table
    st.dataframe(filtered_df, use_container_width=True, height=450)

    # Download Button
    csv_data = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Dataset as CSV",
        data=csv_data,
        file_name="fraudshield_filtered_transactions.csv",
        mime="text/csv"
    )

    # Statistical Summaries Section
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("### Numerical Feature Summary Statistics")
    num_summary = filtered_df.describe().T[['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']]
    st.dataframe(num_summary.style.format("{:.2f}"), use_container_width=True)
