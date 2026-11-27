"""
Page 6: Real-Time Fraud Prediction Engine for FraudShield AI
"""

import streamlit as st
import pandas as pd
from datetime import datetime

from src.predict import predict_transaction

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Live Transaction Scoring & Fraud Prediction</h1>
            <p style="color: #475569; font-size: 1.05rem;">Submit individual transaction parameters to the trained pipeline for instantaneous inference and risk tier assessment.</p>
        </div>
    """, unsafe_allow_html=True)

    # Demo Pre-fill presets
    col_demo1, col_demo2, col_demo3 = st.columns([1, 1, 2])
    with col_demo1:
        load_gen = st.button("🟢 Load Genuine Sample", use_container_width=True)
    with col_demo2:
        load_fraud = st.button("🔴 Load Fraudulent Sample", use_container_width=True)

    # Session State Initialization for Inputs
    if 'p_amt' not in st.session_state or load_gen:
        st.session_state.p_amt = 48.75
        st.session_state.p_type = 'POS'
        st.session_state.p_bal = 35200.0
        st.session_state.p_age = 180
        st.session_state.p_ip = 0
        st.session_state.p_prev = 0
        st.session_state.p_cnt = 4
        st.session_state.p_avg = 52.0
        st.session_state.p_fail = 0
        st.session_state.p_risk = 0.1245
        st.session_state.p_loc = 'New York'
        st.session_state.p_dist = 8.5
        st.session_state.p_dev = 'Mobile'
        st.session_state.p_merch = 'Groceries'
        st.session_state.p_auth = 'PIN'
        st.session_state.p_card = 'Visa'
        st.session_state.p_wknd = 0
        st.session_state.p_wkday = 2
        st.session_state.p_hour = 14
        st.session_state.p_day = 12
        st.session_state.p_month = 5

    if load_fraud:
        st.session_state.p_amt = 890.50
        st.session_state.p_type = 'Online'
        st.session_state.p_bal = 1450.0
        st.session_state.p_age = 12
        st.session_state.p_ip = 1
        st.session_state.p_prev = 1
        st.session_state.p_cnt = 22
        st.session_state.p_avg = 650.0
        st.session_state.p_fail = 4
        st.session_state.p_risk = 0.9450
        st.session_state.p_loc = 'Tokyo'
        st.session_state.p_dist = 4250.0
        st.session_state.p_dev = 'Laptop'
        st.session_state.p_merch = 'Travel'
        st.session_state.p_auth = 'Password'
        st.session_state.p_card = 'Amex'
        st.session_state.p_wknd = 1
        st.session_state.p_wkday = 5
        st.session_state.p_hour = 3
        st.session_state.p_day = 28
        st.session_state.p_month = 11

    # Form Configuration & Model Selector
    st.markdown("### Transaction Telemetry Inputs")
    with st.form("fraud_prediction_form"):
        # Top Bar: Model and Threshold
        m_col1, m_col2, m_col3 = st.columns([1.5, 1, 1])
        with m_col1:
            selected_model = st.selectbox(
                "Prediction Model Architecture",
                options=["Random Forest Classifier", "Logistic Regression", "Multiple Linear Regression"],
                index=0
            )
        with m_col2:
            threshold = st.slider("Decision Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
        with m_col3:
            use_leakfree = st.checkbox("Use Leak-Free Pipeline", value=False, help="Infers using models trained without Risk_Score and Failed_Transaction_Count_7d")

        st.markdown("<hr style='margin: 0.75rem 0; border: none; border-top: 1px solid #E2E8F0;'>", unsafe_allow_html=True)

        # Form Inputs 4-Column Layout
        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.markdown("##### 💳 Financial Details")
            amt = st.number_input("Transaction Amount ($)", min_value=0.0, max_value=100000.0, value=float(st.session_state.p_amt), step=1.0)
            bal = st.number_input("Account Balance ($)", min_value=0.0, max_value=1000000.0, value=float(st.session_state.p_bal), step=100.0)
            avg_amt = st.number_input("Avg Amount (7 Days) ($)", min_value=0.0, max_value=100000.0, value=float(st.session_state.p_avg), step=10.0)
            daily_cnt = st.number_input("Daily Txn Count", min_value=0, max_value=100, value=int(st.session_state.p_cnt))
            failed_cnt = st.number_input("Failed Txn Count (7 Days)", min_value=0, max_value=10, value=int(st.session_state.p_fail))

        with c2:
            st.markdown("##### 🔒 Risk & Security")
            risk_score = st.number_input("Pre-computed Risk Score", min_value=0.0000, max_value=1.0000, value=float(st.session_state.p_risk), step=0.01, format="%.4f")
            ip_flag = st.selectbox("IP Address Flag (VPN/Proxy)", options=[0, 1], format_func=lambda x: "0 (Legitimate IP)" if x==0 else "1 (Suspicious/Proxy IP)", index=int(st.session_state.p_ip))
            prev_fraud = st.selectbox("Previous Fraudulent Activity", options=[0, 1], format_func=lambda x: "0 (Clean History)" if x==0 else "1 (Prior Flagged Incidents)", index=int(st.session_state.p_prev))
            auth_method = st.selectbox("Authentication Method", options=['Biometric', 'Password', 'OTP', 'PIN'], index=['Biometric', 'Password', 'OTP', 'PIN'].index(st.session_state.p_auth))
            card_age = st.number_input("Card Age (Months)", min_value=0, max_value=400, value=int(st.session_state.p_age))

        with c3:
            st.markdown("##### 📍 Channel & Merchant")
            txn_type = st.selectbox("Transaction Type", options=['POS', 'Bank Transfer', 'Online', 'ATM Withdrawal'], index=['POS', 'Bank Transfer', 'Online', 'ATM Withdrawal'].index(st.session_state.p_type))
            merch_cat = st.selectbox("Merchant Category", options=['Travel', 'Clothing', 'Restaurants', 'Electronics', 'Groceries'], index=['Travel', 'Clothing', 'Restaurants', 'Electronics', 'Groceries'].index(st.session_state.p_merch))
            card_type = st.selectbox("Card Brand / Type", options=['Amex', 'Discover', 'Mastercard', 'Visa'], index=['Amex', 'Discover', 'Mastercard', 'Visa'].index(st.session_state.p_card))
            dev_type = st.selectbox("Device Type", options=['Laptop', 'Mobile', 'Tablet'], index=['Laptop', 'Mobile', 'Tablet'].index(st.session_state.p_dev))
            loc = st.selectbox("Location", options=['Sydney', 'New York', 'Mumbai', 'Tokyo', 'London'], index=['Sydney', 'New York', 'Mumbai', 'Tokyo', 'London'].index(st.session_state.p_loc))

        with c4:
            st.markdown("##### ⏱️ Temporal & Spatial")
            dist = st.number_input("Distance from Home (km)", min_value=0.0, max_value=25000.0, value=float(st.session_state.p_dist), step=10.0)
            hour = st.slider("Transaction Hour (0 - 23)", min_value=0, max_value=23, value=int(st.session_state.p_hour))
            day = st.slider("Transaction Day (1 - 31)", min_value=1, max_value=31, value=int(st.session_state.p_day))
            month = st.slider("Transaction Month (1 - 12)", min_value=1, max_value=12, value=int(st.session_state.p_month))
            weekday = st.selectbox(
                "Transaction Weekday",
                options=[0, 1, 2, 3, 4, 5, 6],
                format_func=lambda x: ['Monday (0)', 'Tuesday (1)', 'Wednesday (2)', 'Thursday (3)', 'Friday (4)', 'Saturday (5)', 'Sunday (6)'][x],
                index=int(st.session_state.get('p_wkday', 2))
            )
            weekend = st.selectbox("Weekend Indicator", options=[0, 1], format_func=lambda x: "0 (Weekday)" if x==0 else "1 (Weekend)", index=int(st.session_state.p_wknd))

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("🔍 PREDICT FRAUD", type="primary", use_container_width=True)

    # Execution and Results
    if submit_btn:
        input_data = {
            'Transaction_Amount': amt,
            'Transaction_Type': txn_type,
            'Account_Balance': bal,
            'Card_Age': card_age,
            'IP_Address_Flag': ip_flag,
            'Previous_Fraudulent_Activity': prev_fraud,
            'Daily_Transaction_Count': daily_cnt,
            'Avg_Transaction_Amount_7d': avg_amt,
            'Failed_Transaction_Count_7d': failed_cnt,
            'Risk_Score': risk_score,
            'Location': loc,
            'Transaction_Distance': dist,
            'Device_Type': dev_type,
            'Merchant_Category': merch_cat,
            'Authentication_Method': auth_method,
            'Card_Type': card_type,
            'Is_Weekend': weekend,
            'Transaction_Hour': hour,
            'Transaction_Day': day,
            'Transaction_Weekday': weekday,
            'Transaction_Month': month
        }

        try:
            with st.spinner("Analyzing telemetry with trained model..."):
                res = predict_transaction(
                    input_data,
                    model_name=selected_model,
                    threshold=threshold,
                    use_leakfree=use_leakfree,
                    save_to_db=True
                )

            st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
            st.markdown("### Real-Time Decision Assessment")

            is_fraud = res['is_fraud']
            badge_color = "#EF4444" if is_fraud else "#10B981"
            badge_bg = "#FEF2F2" if is_fraud else "#ECFDF5"
            badge_border = "#F87171" if is_fraud else "#34D399"
            badge_icon = "🚨 FRAUDULENT TRANSACTION DETECTED" if is_fraud else "✅ GENUINE TRANSACTION VERIFIED"

            # Results Display Card
            st.markdown(f"""
                <div style="background: {badge_bg}; border: 2px solid {badge_border}; border-radius: 12px; padding: 1.5rem; margin-bottom: 1.5rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                        <span style="font-size: 1.4rem; font-weight: 800; color: {badge_color};">{badge_icon}</span>
                        <span style="background: {badge_color}; color: white; padding: 6px 14px; border-radius: 20px; font-weight: 700; font-size: 0.9rem;">
                            {res['risk_level']}
                        </span>
                    </div>
                    <div style="font-size: 1.05rem; color: #1E293B; line-height: 1.6;">
                        <b>Transaction ID:</b> <code>{res['transaction_id']}</code> &nbsp;|&nbsp;
                        <b>Model:</b> {res['model_used']} &nbsp;|&nbsp;
                        <b>Decision Threshold:</b> {threshold:.2f}
                    </div>
                </div>
            """, unsafe_allow_html=True)

            # Details Metric Columns
            rc1, rc2, rc3, rc4 = st.columns(4)
            with rc1:
                st.metric("Fraud Probability / Score", f"{res['fraud_probability']:.2%}")
            with rc2:
                st.metric("Risk Classification", res['risk_level'])
            with rc3:
                st.metric("Transaction Amount", f"${amt:,.2f}")
            with rc4:
                st.metric("Audit Status", "Logged in Database")

            st.info(f"📋 **Diagnostic Output:** {res['note']}")

        except Exception as e:
            st.error(f"Error during inference: {e}")
