"""
Page 8: Reports & Exports for FraudShield AI
"""

import streamlit as st
import json
import os
import pandas as pd
from src.generate_pdf import generate_academic_pdf_report
from src.data_loader import load_raw_data

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Reports & Academic Deliverables</h1>
            <p style="color: #475569; font-size: 1.05rem;">Export machine learning benchmarks, classification reports, diagnostic plots, and formal academic PDF documentation.</p>
        </div>
    """, unsafe_allow_html=True)

    # 1. Master PDF Report Download Card
    st.markdown(f"""
        <div style="background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%); border-radius: 12px; padding: 1.75rem; color: white; margin-bottom: 2rem;">
            <h2 style="color: white; margin-top: 0; font-size: 1.5rem;">📄 Comprehensive Academic Project Report (PDF)</h2>
            <p style="color: #E2E8F0; font-size: 0.95rem; line-height: 1.5; max-width: 800px;">
                Includes executive summary, methodology, mathematical formulations, 50,000 transaction dataset audits, 
                80:20 stratified test set benchmarks, confusion matrices, and data leakage investigation.
            </p>
        </div>
    """, unsafe_allow_html=True)

    pdf_path = os.path.join(ARTIFACTS_DIR, "FraudShield_AI_Academic_Report.pdf")
    if not os.path.exists(pdf_path):
        generate_academic_pdf_report(pdf_path)

    with open(pdf_path, "rb") as pdf_file:
        pdf_bytes = pdf_file.read()

    st.download_button(
        label="📥 DOWNLOAD ACADEMIC PDF REPORT",
        data=pdf_bytes,
        file_name="FraudShield_AI_Academic_Report.pdf",
        mime="application/pdf",
        type="primary"
    )

    st.markdown("<div style='height: 2rem;'></div>", unsafe_allow_html=True)

    # 2. Tabbed Section for CSV Reports & Graphics
    tab_csv, tab_plots, tab_text = st.tabs([
        "📊 CSV Data Reports",
        "🖼️ High-Resolution Graphic Artifacts",
        "📝 Text Classification Reports"
    ])

    with tab_csv:
        st.markdown("### Export Structured CSV Deliverables")
        
        summary_path = os.path.join(MODELS_DIR, 'standard_training_summary.json')
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                bench = json.load(f)

            # Table 1: Model Comparison
            rows = []
            for name, m in bench['models'].items():
                rows.append({
                    'Model Name': name,
                    'Accuracy': m['accuracy'],
                    'Precision': m['precision'],
                    'Recall': m['recall'],
                    'F1-Score': m['f1'],
                    'ROC-AUC': m['roc_auc'],
                    'TN': m['tn'], 'FP': m['fp'], 'FN': m['fn'], 'TP': m['tp']
                })
            df_comp = pd.DataFrame(rows)
            st.markdown("#### 1. Model Comparison Metrics")
            st.dataframe(df_comp, use_container_width=True)

            csv_comp = df_comp.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Model Comparison CSV",
                data=csv_comp,
                file_name="fraudshield_model_comparison_metrics.csv",
                mime="text/csv"
            )

            # Table 2: Feature Importances
            rf_eval = bench['models'].get('Random Forest', {})
            if 'feature_importances' in rf_eval:
                st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
                st.markdown("#### 2. Random Forest Feature Importance Ranking")
                df_imp = pd.DataFrame(list(rf_eval['feature_importances'].items()), columns=['Feature', 'Importance'])
                st.dataframe(df_imp, use_container_width=True)

                csv_imp = df_imp.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Feature Importances CSV",
                    data=csv_imp,
                    file_name="fraudshield_feature_importances.csv",
                    mime="text/csv"
                )

            # Table 3: Detailed Scikit-Learn Classification Reports
            class_report_rows = []
            for name, m in bench['models'].items():
                rep_dict = m.get('classification_report_dict', {})
                for cls_name in ['Genuine (0)', 'Fraud (1)', 'macro avg', 'weighted avg']:
                    if cls_name in rep_dict:
                        class_report_rows.append({
                            'Model': name,
                            'Class': cls_name,
                            'Precision': round(rep_dict[cls_name].get('precision', 0), 4),
                            'Recall': round(rep_dict[cls_name].get('recall', 0), 4),
                            'F1-Score': round(rep_dict[cls_name].get('f1-score', 0), 4),
                            'Support': rep_dict[cls_name].get('support', 0)
                        })
            if class_report_rows:
                st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
                st.markdown("#### 3. Detailed Class-by-Class Classification Report")
                df_cls = pd.DataFrame(class_report_rows)
                st.dataframe(df_cls, use_container_width=True)
                st.download_button(
                    label="📥 Download Classification Reports CSV",
                    data=df_cls.to_csv(index=False).encode('utf-8'),
                    file_name="fraudshield_classification_reports.csv",
                    mime="text/csv"
                )

        # Table 4: Dataset Analysis & Summary Report
        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### 4. Dataset Telemetry & Summary Statistics Report")
        raw_df = load_raw_data()
        ds_summary = raw_df.describe().T.reset_index().rename(columns={'index': 'Feature'})
        st.dataframe(ds_summary, use_container_width=True)
        st.download_button(
            label="📥 Download Dataset Analysis CSV",
            data=ds_summary.to_csv(index=False).encode('utf-8'),
            file_name="fraudshield_dataset_analysis_report.csv",
            mime="text/csv"
        )

    with tab_plots:
        st.markdown("### Publication-Ready Visual Artifacts (PNG)")
        st.markdown("Click on any artifact below to download high-resolution graphics for slides and documentation.")

        plot_files = [
            ("Standard ROC Comparison", "standard_roc_curves_comparison.png"),
            ("Standard Metrics Comparison Bar", "standard_metrics_comparison.png"),
            ("Random Forest Confusion Matrix", "standard_cm_random_forest.png"),
            ("Logistic Regression Confusion Matrix", "standard_cm_logistic_regression.png"),
            ("Linear Regression Confusion Matrix", "standard_cm_linear_regression.png"),
            ("Target Distribution Pie", "eda_target_distribution.png"),
            ("Feature Correlation Heatmap", "eda_correlation_heatmap.png"),
            ("Risk Score Distribution", "eda_risk_score_distribution.png")
        ]

        p_cols = st.columns(2)
        for i, (title, filename) in enumerate(plot_files):
            file_p = os.path.join(ARTIFACTS_DIR, filename)
            col = p_cols[i % 2]
            with col:
                st.markdown(f"**{title}**")
                if os.path.exists(file_p):
                    st.image(file_p, use_container_width=True)
                    with open(file_p, "rb") as img_f:
                        st.download_button(
                            label=f"📥 Download {filename}",
                            data=img_f.read(),
                            file_name=filename,
                            mime="image/png",
                            key=f"dl_{filename}"
                        )
                else:
                    st.info(f"Artifact {filename} will be generated upon training pipeline execution.")
                st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    with tab_text:
        st.markdown("### Raw Scikit-Learn Classification Reports")
        summary_path = os.path.join(MODELS_DIR, 'standard_training_summary.json')
        if os.path.exists(summary_path):
            with open(summary_path, 'r') as f:
                bench = json.load(f)

            for m_name, m_eval in bench['models'].items():
                st.markdown(f"#### {m_name}")
                st.code(m_eval.get('classification_report_str', 'N/A'), language='text')
                st.caption(f"Explanation: {m_eval.get('explanation', '')}")
                st.markdown("---")
