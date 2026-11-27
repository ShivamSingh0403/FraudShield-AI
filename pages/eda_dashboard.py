"""
Page 3: Exploratory Data Analysis (EDA) for FraudShield AI
"""

import streamlit as st
import pandas as pd
from src.data_loader import load_raw_data
from src.eda import (
    plot_fraud_distribution_plotly,
    plot_transaction_amount_hist_plotly,
    plot_correlation_heatmap_plotly,
    plot_risk_score_distribution_plotly,
    plot_fraud_by_category_plotly,
    get_leakage_audit
)

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Exploratory Data Analysis</h1>
            <p style="color: #475569; font-size: 1.05rem;">Deep behavioral analytics, class balance inspection, and statistical feature audits.</p>
        </div>
    """, unsafe_allow_html=True)

    df = load_raw_data()

    # Tabbed Interface for Clean Exploration
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Distributions & Amount Analysis",
        "🗺️ Categorical Fraud Patterns",
        "🔥 Correlation Matrix",
        "🔬 Academic Data Leakage Audit"
    ])

    with tab1:
        st.markdown("### Transaction Volume & Amount Analysis")
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plot_fraud_distribution_plotly(df), use_container_width=True)
        with col2:
            st.plotly_chart(plot_risk_score_distribution_plotly(df), use_container_width=True)

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        st.plotly_chart(plot_transaction_amount_hist_plotly(df), use_container_width=True)

    with tab2:
        st.markdown("### Fraud Breakdown by Operational Channels")
        row1_col1, row1_col2 = st.columns(2)
        with row1_col1:
            st.plotly_chart(plot_fraud_by_category_plotly(df, 'Transaction_Type', 'Fraud Rate by Transaction Type'), use_container_width=True)
        with row1_col2:
            st.plotly_chart(plot_fraud_by_category_plotly(df, 'Location', 'Fraud Rate by Geographical Location'), use_container_width=True)

        row2_col1, row2_col2 = st.columns(2)
        with row2_col1:
            st.plotly_chart(plot_fraud_by_category_plotly(df, 'Device_Type', 'Fraud Rate by Hardware Device'), use_container_width=True)
        with row2_col2:
            st.plotly_chart(plot_fraud_by_category_plotly(df, 'Authentication_Method', 'Fraud Rate by Security Protocol'), use_container_width=True)

        st.info("💡 Academic Insight: Notice that across Transaction Type, Location, Device Type, and Authentication Method, the empirical fraud incidence remains virtually constant at ~31.8% to 32.6%. This indicates that in this synthetic dataset generator, these categories were generated independently with uniform priors.")

    with tab3:
        st.markdown("### Numerical Feature Correlation Analysis")
        st.plotly_chart(plot_correlation_heatmap_plotly(df), use_container_width=True)

        num_cols = df.select_dtypes(include=['float64', 'int64']).columns
        corr_series = df[num_cols].corr()['Fraud_Label'].sort_values(ascending=False)
        st.markdown("#### Correlation Ranking with Target (Fraud_Label)")
        st.dataframe(pd.DataFrame({'Correlation Coefficient': corr_series.round(4)}), use_container_width=True)

    with tab4:
        st.markdown("### Rigorous Academic Audit: Target Leakage Investigation")
        st.markdown("""
            In accordance with sound data science methodology, we audited whether any features were generated
            using `Fraud_Label` or post-transaction information.
        """)

        audit = get_leakage_audit(df)

        st.markdown("#### 1. Analysis of `Failed_Transaction_Count_7d`")
        st.markdown("""
            Examine the cross-tabulation below. For genuine transactions (`Fraud_Label = 0`), the maximum failed count is **3**.
            A failed transaction count of **4** appears exclusively in fraudulent records!
        """)
        ft_df = pd.DataFrame(audit['ft_crosstab'])
        ft_df.columns = ['Genuine (0)', 'Fraudulent (1)']
        ft_df.index.name = 'Failed_Txn_Count'
        st.dataframe(ft_df, use_container_width=True)

        st.markdown("#### 2. Analysis of `Risk_Score`")
        st.markdown(f"""
            - Genuine Max Risk Score: **{audit['risk_score_gen_max']:.4f}** (Never exceeds 0.8500)
            - Fraudulent Max Risk Score: **{audit['risk_score_fraud_max']:.4f}** (Reaches 1.0000)
            - Any transaction with `Risk_Score > 0.8500` is **100% deterministic fraud**.
        """)

        st.markdown("#### 3. Deterministic Decision Rule Identification")
        st.markdown("""
            The logical condition below achieves **100% precision and 100% recall** across the entire 50,000-row dataset:
            <div style="background: #F1F5F9; border: 1px solid #CBD5E1; padding: 12px; border-radius: 8px; font-family: monospace; font-size: 1rem; margin: 10px 0;">
                (Risk_Score > 0.85) | (Failed_Transaction_Count_7d == 4) &hArr; Fraud_Label == 1
            </div>
        """, unsafe_allow_html=True)

        comb_df = pd.DataFrame(audit['combined_crosstab'])
        comb_df.columns = ['Actual Genuine (0)', 'Actual Fraudulent (1)']
        comb_df.index = ['Rule False', 'Rule True']
        st.dataframe(comb_df, use_container_width=True)

        st.success("✅ Finding: This verifies synthetic target leakage. Our project supports both the Standard Pipeline (showing tree models exploiting this rule) and the Leakage-Inspected Pipeline (evaluating realistic behavioral signals).")
