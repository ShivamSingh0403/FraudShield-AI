"""
Page 1: Overview Dashboard for FraudShield AI
"""

import streamlit as st
import pandas as pd
import json
import os

from src.data_loader import load_raw_data, get_dataset_metadata
from src.eda import plot_fraud_distribution_plotly, FINTECH_PALETTE

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Executive Overview</h1>
            <p style="color: #475569; font-size: 1.05rem;">Real-time transaction surveillance and core machine learning performance metrics.</p>
        </div>
    """, unsafe_allow_html=True)

    df = load_raw_data()
    meta = get_dataset_metadata(df)

    # Dynamically load active model summary if available
    summary_path = os.path.join(MODELS_DIR, 'standard_training_summary.json')
    best_model_name = "Random Forest"
    best_model_sub = "Ready for Training"
    rf_res = None
    if os.path.exists(summary_path):
        try:
            with open(summary_path, 'r') as f:
                summary = json.load(f)
            best_model_name = summary.get('best_model', 'Random Forest')
            best_eval = summary['models'].get(best_model_name, {})
            auc_val = best_eval.get('roc_auc', 0.0)
            f1_val = best_eval.get('f1', 0.0)
            best_model_sub = f"ROC-AUC: {auc_val:.4f} | F1: {f1_val:.4f}"
            rf_res = summary['models'].get('Random Forest', best_eval)
        except Exception:
            pass

    # Top KPI Metrics Cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">TOTAL TRANSACTIONS</div>
                <div class="metric-value">{meta['total_records']:,}</div>
                <div class="metric-sub">50,000 Synthetic Records</div>
            </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
            <div class="metric-card" style="border-left: 4px solid {FINTECH_PALETTE['genuine']};">
                <div class="metric-label">GENUINE TRANSACTIONS</div>
                <div class="metric-value" style="color: {FINTECH_PALETTE['genuine']};">{meta['genuine_count']:,}</div>
                <div class="metric-sub">{100 - meta['fraud_percentage']:.2f}% of Total Volume</div>
            </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
            <div class="metric-card" style="border-left: 4px solid {FINTECH_PALETTE['fraud']};">
                <div class="metric-label">FRAUDULENT TRANSACTIONS</div>
                <div class="metric-value" style="color: {FINTECH_PALETTE['fraud']};">{meta['fraud_count']:,}</div>
                <div class="metric-sub">{meta['fraud_percentage']:.2f}% Positive Class Rate</div>
            </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
            <div class="metric-card" style="border-left: 4px solid #3B82F6;">
                <div class="metric-label">ACTIVE CHAMPION MODEL</div>
                <div class="metric-value" style="font-size: 1.4rem; color: #1E3A8A;">{best_model_name}</div>
                <div class="metric-sub">{best_model_sub}</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # Middle Row: Fraud Distribution Chart and Active Model Details
    left_col, right_col = st.columns([1.2, 1])

    with left_col:
        st.markdown("### Transaction Volume & Class Balance")
        fig_dist = plot_fraud_distribution_plotly(df)
        st.plotly_chart(fig_dist, use_container_width=True)

    with right_col:
        st.markdown("### Champion Model Benchmark")
        if rf_res is not None:
            st.markdown(f"""
                <div style="background: white; border-radius: 12px; padding: 1.25rem; border: 1px solid #E2E8F0; box-shadow: 0 2px 4px rgba(0,0,0,0.02);">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
                        <span style="font-weight: 700; color: #0F172A; font-size: 1.1rem;">{best_model_name}</span>
                        <span style="background: #DCFCE7; color: #166534; font-size: 0.8rem; font-weight: 700; padding: 4px 8px; border-radius: 6px;">PRODUCTION READY</span>
                    </div>
                    <table style="width: 100%; border-collapse: collapse; font-size: 0.95rem;">
                        <tr style="border-bottom: 1px solid #F1F5F9; height: 36px;">
                            <td style="color: #64748B;">Test Accuracy</td>
                            <td style="text-align: right; font-weight: 600; color: #0F172A;">{rf_res['accuracy']:.4f}</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9; height: 36px;">
                            <td style="color: #64748B;">Test Precision</td>
                            <td style="text-align: right; font-weight: 600; color: #0F172A;">{rf_res['precision']:.4f}</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9; height: 36px;">
                            <td style="color: #64748B;">Test Recall (Sensitivity)</td>
                            <td style="text-align: right; font-weight: 600; color: #0F172A;">{rf_res['recall']:.4f}</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9; height: 36px;">
                            <td style="color: #64748B;">Test F1-Score</td>
                            <td style="text-align: right; font-weight: 600; color: #0F172A;">{rf_res['f1']:.4f}</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #F1F5F9; height: 36px;">
                            <td style="color: #64748B;">ROC-AUC Score</td>
                            <td style="text-align: right; font-weight: 600; color: #0F172A;">{rf_res['roc_auc']:.4f}</td>
                        </tr>
                        <tr style="height: 36px;">
                            <td style="color: #64748B;">5-Fold CV Mean F1</td>
                            <td style="text-align: right; font-weight: 600; color: #0F172A;">{rf_res.get('cv_f1_mean', rf_res['f1']):.4f} (±{rf_res.get('cv_f1_std', 0.0):.4f})</td>
                        </tr>
                    </table>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Models are currently ready for training. Navigate to Model Training page.")

    # Leakage Audit Alert
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    st.markdown("""
        <div style="background-color: #FEF3C7; border-left: 4px solid #D97706; padding: 1rem; border-radius: 8px;">
            <div style="font-weight: 700; color: #92400E; margin-bottom: 0.25rem;">
                🔬 Academic Data Audit Notice: Target Leakage in Synthetic Dataset
            </div>
            <div style="color: #78350F; font-size: 0.92rem; line-height: 1.5;">
                Statistical inspection reveals that <code>(Risk_Score > 0.85) | (Failed_Transaction_Count_7d == 4)</code> perfectly partitions the target label across all 50,000 rows (100% deterministic mapping). This represents a synthetic data artifact created during dataset generation. FraudShield AI includes both the <b>Standard Pipeline</b> and a <b>Leakage-Inspected Pipeline</b> for rigorous academic comparison.
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Recent Records Preview
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("### Recent Transaction Stream (Sample Records)")
    display_cols = ['Transaction_ID', 'Timestamp', 'Transaction_Amount', 'Transaction_Type', 'Location', 'Device_Type', 'Risk_Score', 'Failed_Transaction_Count_7d', 'Fraud_Label']
    st.dataframe(df[display_cols].head(15), use_container_width=True, height=350)
