"""
Page 4: Model Training for FraudShield AI
"""

import streamlit as st
import json
import os
import pandas as pd
from src.train_models import run_training_pipeline, train_single_model

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

def load_summary(exclude_leaky: bool = False):
    prefix = "leakfree_" if exclude_leaky else "standard_"
    path = os.path.join(MODELS_DIR, f"{prefix}training_summary.json")
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return None

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Machine Learning Model Training</h1>
            <p style="color: #475569; font-size: 1.05rem;">Train, tune, cross-validate, and persist machine learning models on the stratified dataset.</p>
        </div>
    """, unsafe_allow_html=True)

    # Pipeline Selector
    st.markdown("### Training Pipeline Configuration")
    pipe_col1, pipe_col2 = st.columns([1.5, 1])
    with pipe_col1:
        pipeline_mode = st.radio(
            "Select Training Architecture Pipeline:",
            options=["Standard Pipeline (All 21 Features)", "Leakage-Inspected Pipeline (Exclude Synthetic Leaky Columns)"],
            help="Standard uses all columns including Risk_Score. Leakage-Inspected evaluates real behavioral signals."
        )
        exclude_leaky = "Leakage-Inspected" in pipeline_mode

    with pipe_col2:
        st.markdown(f"""
            <div style="background: white; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; font-size: 0.9rem;">
                <b>Dataset Split:</b> 80% Train (40,000) / 20% Test (10,000)<br>
                <b>Split Strategy:</b> Stratified by Fraud_Label (seed=42)<br>
                <b>Cross-Validation:</b> 5-Fold Stratified K-Fold (Random Forest)<br>
                <b>Class Balancing:</b> Balanced weights applied
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Action Controls: Scope & Execution
    st.markdown("### Execution Scope")
    action_col1, action_col2, action_col3 = st.columns([1.2, 1.5, 1])
    with action_col1:
        train_scope = st.radio("Training Scope:", options=["Train All Models", "Train Individual Model"], horizontal=True)
    with action_col2:
        if train_scope == "Train Individual Model":
            target_model = st.selectbox("Select Model Architecture to Train:", options=["Random Forest Classifier", "Logistic Regression", "Multiple Linear Regression"])
        else:
            target_model = "All Models"
            st.markdown("<div style='color: #64748B; font-size: 0.9rem; padding-top: 15px;'>Trains Linear Regression, Logistic Regression, and Random Forest</div>", unsafe_allow_html=True)
    with action_col3:
        st.write("")
        st.write("")
        start_btn = st.button("🚀 Execute Training", type="primary", use_container_width=True)

    # Training Execution
    if start_btn:
        progress_bar = st.progress(0)
        status_text = st.empty()

        def update_progress(percent, msg):
            progress_bar.progress(percent)
            status_text.markdown(f"**Step [{percent}%]:** {msg}")

        with st.spinner(f"Executing training for {target_model}..."):
            if train_scope == "Train All Models":
                summary = run_training_pipeline(exclude_leaky=exclude_leaky, progress_callback=update_progress)
                st.success(f"🎉 All models retrained successfully! Active Champion: {summary['best_model']}")
            else:
                summary = train_single_model(target_model, exclude_leaky=exclude_leaky, progress_callback=update_progress)
                st.success(f"🎉 {target_model} retrained and persisted successfully!")

    # Load Existing Summary for Selected Pipeline
    summary = load_summary(exclude_leaky=exclude_leaky)

    if summary is None:
        st.warning("⚠️ No trained artifacts found for this pipeline. Click 'Retrain Selected Pipeline' above to generate models.")
        return

    st.markdown("---")
    st.markdown("### Active Pipeline Evaluation Results (Hold-out Test Set: 10,000 Rows)")

    # Model Performance Cards
    c1, c2, c3 = st.columns(3)

    # 1. Linear Regression
    with c1:
        if 'Linear Regression' in summary['models']:
            lr = summary['models']['Linear Regression']
            st.markdown(f"""
                <div class="metric-card" style="border-top: 4px solid #94A3B8;">
                    <div style="font-weight: 700; color: #1E293B; font-size: 1.1rem; margin-bottom: 0.5rem;">Multiple Linear Regression</div>
                    <div style="font-size: 0.85rem; color: #64748B; margin-bottom: 0.75rem;">Continuous regression projection with 0.5 threshold</div>
                    <hr style="margin: 0.5rem 0; border: none; border-top: 1px solid #F1F5F9;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Accuracy:</span> <b>{lr['accuracy']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Precision:</span> <b>{lr['precision']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Recall:</span> <b>{lr['recall']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>F1-Score:</span> <b>{lr['f1']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>ROC-AUC:</span> <b>{lr['roc_auc']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>R²:</span> <b>{lr.get('r2', 0):.4f}</b></div>
                    <div style="display: flex; justify-content: space-between;"><span>RMSE:</span> <b>{lr.get('rmse', 0):.4f}</b></div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Multiple Linear Regression not yet trained for this pipeline.")

    # 2. Logistic Regression
    with c2:
        if 'Logistic Regression' in summary['models']:
            log_reg = summary['models']['Logistic Regression']
            st.markdown(f"""
                <div class="metric-card" style="border-top: 4px solid #3B82F6;">
                    <div style="font-weight: 700; color: #1E293B; font-size: 1.1rem; margin-bottom: 0.5rem;">Logistic Regression</div>
                    <div style="font-size: 0.85rem; color: #64748B; margin-bottom: 0.75rem;">L2-regularized log-odds classifier with balanced weights</div>
                    <hr style="margin: 0.5rem 0; border: none; border-top: 1px solid #F1F5F9;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Accuracy:</span> <b>{log_reg['accuracy']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Precision:</span> <b>{log_reg['precision']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Recall:</span> <b>{log_reg['recall']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>F1-Score:</span> <b>{log_reg['f1']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>ROC-AUC:</span> <b>{log_reg['roc_auc']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Class Balancing:</span> <b>Balanced</b></div>
                    <div style="display: flex; justify-content: space-between;"><span>Solver:</span> <b>L-BFGS</b></div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Logistic Regression not yet trained for this pipeline.")

    # 3. Random Forest
    with c3:
        if 'Random Forest' in summary['models']:
            rf = summary['models']['Random Forest']
            st.markdown(f"""
                <div class="metric-card" style="border-top: 4px solid #10B981;">
                    <div style="font-weight: 700; color: #1E293B; font-size: 1.1rem; margin-bottom: 0.5rem;">Random Forest Classifier</div>
                    <div style="font-size: 0.85rem; color: #64748B; margin-bottom: 0.75rem;">100 Trees ensemble with Stratified 5-Fold CV</div>
                    <hr style="margin: 0.5rem 0; border: none; border-top: 1px solid #F1F5F9;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Accuracy:</span> <b>{rf['accuracy']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Precision:</span> <b>{rf['precision']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>Recall:</span> <b>{rf['recall']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>F1-Score:</span> <b>{rf['f1']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>ROC-AUC:</span> <b>{rf['roc_auc']:.4f}</b></div>
                    <div style="display: flex; justify-content: space-between; margin-bottom: 4px;"><span>5-Fold Mean F1:</span> <b>{rf.get('cv_f1_mean', rf['f1']):.4f}</b></div>
                    <div style="display: flex; justify-content: space-between;"><span>5-Fold Std F1:</span> <b>±{rf.get('cv_f1_std', 0.0):.4f}</b></div>
                </div>
            """, unsafe_allow_html=True)
        else:
            st.info("Random Forest not yet trained for this pipeline.")

    # Comparative Table
    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
    st.markdown("### Model Comparison Matrix")
    comp_rows = []
    for m_name, m_eval in summary['models'].items():
        comp_rows.append({
            'Model Name': m_name,
            'Accuracy': m_eval['accuracy'],
            'Precision': m_eval['precision'],
            'Recall': m_eval['recall'],
            'F1-Score': m_eval['f1'],
            'ROC-AUC': m_eval['roc_auc']
        })
    if comp_rows:
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df.style.highlight_max(axis=0, subset=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'], color='#DCFCE7').format({
            'Accuracy': '{:.4f}', 'Precision': '{:.4f}', 'Recall': '{:.4f}', 'F1-Score': '{:.4f}', 'ROC-AUC': '{:.4f}'
        }), use_container_width=True)
