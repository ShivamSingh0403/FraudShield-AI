"""
Page 5: Model Comparison & Diagnostics for FraudShield AI
"""

import streamlit as st
import json
import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.evaluate_models import plot_confusion_matrix_figure

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Model Benchmarking & Diagnostics</h1>
            <p style="color: #475569; font-size: 1.05rem;">Comparative metrics, ROC curves, feature importances, and classification confusion matrices.</p>
        </div>
    """, unsafe_allow_html=True)

    pipe_choice = st.radio(
        "Select Pipeline Mode for Evaluation:",
        options=["Standard Pipeline (All Features)", "Leakage-Inspected Pipeline (Leak-Free)"],
        horizontal=True
    )
    exclude_leaky = "Leak-Free" in pipe_choice
    prefix = "leakfree_" if exclude_leaky else "standard_"

    summary_file = os.path.join(MODELS_DIR, f"{prefix}training_summary.json")
    if not os.path.exists(summary_file):
        st.error("Model summary not found for this pipeline. Please train models first on the Model Training page.")
        return

    with open(summary_file, 'r') as f:
        summary = json.load(f)

    models_dict = summary['models']
    model_names = list(models_dict.keys())

    # 1. Comparison Metrics Bar Chart
    st.markdown("### Comparative Performance Metrics (Hold-out Test Set)")
    
    chart_data = []
    for m_name, m_eval in models_dict.items():
        chart_data.append({'Model': m_name, 'Metric': 'Accuracy', 'Score': m_eval['accuracy']})
        chart_data.append({'Model': m_name, 'Metric': 'Precision', 'Score': m_eval['precision']})
        chart_data.append({'Model': m_name, 'Metric': 'Recall', 'Score': m_eval['recall']})
        chart_data.append({'Model': m_name, 'Metric': 'F1-Score', 'Score': m_eval['f1']})
        chart_data.append({'Model': m_name, 'Metric': 'ROC-AUC', 'Score': m_eval['roc_auc']})

    df_chart = pd.DataFrame(chart_data)
    fig_bar = px.bar(
        df_chart,
        x='Metric',
        y='Score',
        color='Model',
        barmode='group',
        color_discrete_sequence=['#94A3B8', '#3B82F6', '#10B981'],
        title='Benchmark Comparison Across Evaluation Criteria'
    )
    fig_bar.update_layout(
        yaxis_range=[0.0, 1.05],
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend_title_text='Model',
        margin=dict(t=50, b=20, l=20, r=20)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # 2. Interactive Multi-Model ROC Curves
    col_roc, col_rec = st.columns([1.4, 1])

    with col_roc:
        st.markdown("### Receiver Operating Characteristic (ROC)")
        fig_roc = go.Figure()
        colors = {'Multiple Linear Regression': '#94A3B8', 'Linear Regression': '#94A3B8', 'Logistic Regression': '#3B82F6', 'Random Forest': '#10B981'}
        
        for m_name, m_eval in models_dict.items():
            fpr = m_eval.get('fpr', [0, 1])
            tpr = m_eval.get('tpr', [0, 1])
            auc_val = m_eval.get('roc_auc', 0.5)
            fig_roc.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f"{m_name} (AUC={auc_val:.4f})",
                line=dict(color=colors.get(m_name, '#6366F1'), width=2.5)
            ))

        fig_roc.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Chance (AUC=0.5000)',
            line=dict(color='#CBD5E1', dash='dash', width=1.5)
        ))

        fig_roc.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate (1 - Specificity)',
            yaxis_title='True Positive Rate (Recall)',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(t=50, b=20, l=20, r=20),
            legend=dict(x=0.45, y=0.1)
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_rec:
        st.markdown("### Metric Selection Rationale")
        st.markdown(f"""
            <div style="background: white; border: 1px solid #E2E8F0; border-radius: 10px; padding: 1.25rem;">
                <h4 style="margin-top: 0; color: #0F172A;">Why Accuracy Alone Fails in Fraud Detection:</h4>
                <p style="color: #475569; font-size: 0.92rem; line-height: 1.5;">
                    Financial fraud datasets exhibit natural class imbalance. A trivial naive classifier that predicts every single transaction as 'Genuine' would achieve an accuracy of <b>67.87%</b> while missing <b>100% of all fraud attacks</b>.
                </p>
                <p style="color: #475569; font-size: 0.92rem; line-height: 1.5;">
                    Therefore, the optimal fraud champion model must be selected based on <b>F1-Score</b> (harmonic mean of Precision and Recall) and <b>ROC-AUC</b> (discrimination capability across varying threshold levels).
                </p>
                <div style="background: #F0FDF4; border-left: 3px solid #16A34A; padding: 8px 12px; border-radius: 4px; margin-top: 8px;">
                    <b style="color: #15803D;">Selected Champion Model:</b><br>
                    <span style="font-size: 0.95rem; font-weight: 700; color: #14532D;">{summary['best_model']}</span>
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # 3. Confusion Matrices
    st.markdown("### Confusion Matrices Breakdown")
    num_models = len(models_dict)
    cm_cols = st.columns(max(1, num_models))

    for i, (m_name, m_eval) in enumerate(models_dict.items()):
        with cm_cols[i]:
            st.markdown(f"**{m_name}**")
            cm = m_eval['confusion_matrix']
            total = sum(cm[0]) + sum(cm[1])
            st.markdown(f"""
                <div style="background: white; border: 1px solid #E2E8F0; border-radius: 8px; padding: 1rem; text-align: center;">
                    <table style="width: 100%; border-collapse: collapse; font-size: 0.9rem;">
                        <tr style="background: #F8FAFC;">
                            <th></th><th>Pred Genuine</th><th>Pred Fraud</th>
                        </tr>
                        <tr>
                            <th style="background: #F8FAFC; text-align: left;">Act Genuine</th>
                            <td style="background: #ECFDF5; color: #065F46; padding: 10px; font-weight: 700;">TN: {cm[0][0]:,}<br><span style="font-size: 0.75rem;">({cm[0][0]/total*100:.1f}%)</span></td>
                            <td style="background: #FEF2F2; color: #991B1B; padding: 10px; font-weight: 700;">FP: {cm[0][1]:,}<br><span style="font-size: 0.75rem;">({cm[0][1]/total*100:.1f}%)</span></td>
                        </tr>
                        <tr>
                            <th style="background: #F8FAFC; text-align: left;">Act Fraud</th>
                            <td style="background: #FEF2F2; color: #991B1B; padding: 10px; font-weight: 700;">FN: {cm[1][0]:,}<br><span style="font-size: 0.75rem;">({cm[1][0]/total*100:.1f}%)</span></td>
                            <td style="background: #ECFDF5; color: #065F46; padding: 10px; font-weight: 700;">TP: {cm[1][1]:,}<br><span style="font-size: 0.75rem;">({cm[1][1]/total*100:.1f}%)</span></td>
                        </tr>
                    </table>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # 4. Feature Importance for Random Forest
    rf_eval = models_dict.get('Random Forest', {})
    if 'feature_importances' in rf_eval:
        st.markdown("### Top Predictive Feature Importances (Random Forest)")
        feat_df = pd.DataFrame(list(rf_eval['feature_importances'].items()), columns=['Feature', 'Importance'])
        feat_df = feat_df.sort_values(by='Importance', ascending=True).tail(15)

        fig_feat = px.bar(
            feat_df,
            x='Importance',
            y='Feature',
            orientation='h',
            color='Importance',
            color_continuous_scale='Blues',
            title='MDI Feature Importance Breakdown'
        )
        fig_feat.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            margin=dict(t=50, b=20, l=20, r=20)
        )
        st.plotly_chart(fig_feat, use_container_width=True)
