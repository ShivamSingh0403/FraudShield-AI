"""
FraudShield AI - Intelligent Financial Transaction Monitoring System
Main Streamlit Application Entrypoint
"""

import streamlit as st
import os
import sys

# Ensure project root is in sys.path
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

# Set page config
st.set_page_config(
    page_title="FraudShield AI | Intelligent Financial Transaction Monitoring",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Fintech CSS
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Main container background */
    .stApp {
        background-color: #F8FAFC;
    }

    /* Metric card custom styling */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05), 0 1px 2px 0 rgba(0, 0, 0, 0.03);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.08), 0 2px 4px -1px rgba(0, 0, 0, 0.04);
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 700;
        color: #64748B;
        letter-spacing: 0.05em;
        margin-bottom: 0.4rem;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.82rem;
        color: #94A3B8;
        margin-top: 0.35rem;
    }

    /* Primary buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        letter-spacing: 0.02em;
        transition: all 0.2s ease;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2 {
        color: #0F172A;
    }

    /* Clean Streamlit elements */
    header[data-testid="stHeader"] {
        background: rgba(248, 250, 252, 0.8);
        backdrop-filter: blur(8px);
    }
</style>
""", unsafe_allow_html=True)

# Import page modules
from pages import (
    overview,
    dataset_explorer,
    eda_dashboard,
    model_training,
    model_comparison,
    fraud_prediction,
    transaction_history,
    reports,
    about
)

def main():
    # Sidebar Branding
    with st.sidebar:
        st.markdown("""
            <div style="padding: 0.75rem 0 1.25rem 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 1rem;">
                <div style="display: flex; align-items: center; gap: 10px;">
                    <span style="font-size: 2rem;">🛡️</span>
                    <div>
                        <div style="font-size: 1.25rem; font-weight: 800; color: #0F172A; letter-spacing: -0.02em;">FRAUDSHIELD AI</div>
                        <div style="font-size: 0.72rem; font-weight: 600; color: #3B82F6; text-transform: uppercase; letter-spacing: 0.05em;">Financial Transaction Monitoring</div>
                    </div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        # Navigation Menu
        nav_selection = st.radio(
            "System Navigation",
            options=[
                "Executive Overview",
                "Dataset Explorer",
                "Exploratory Data Analysis",
                "Model Training",
                "Model Comparison",
                "Live Fraud Prediction",
                "Transaction History",
                "Reports & Exports",
                "About Project"
            ],
            index=0,
            label_visibility="collapsed"
        )

        st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

        # Sidebar Live Environment Status Widget
        st.markdown("""
            <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 10px 12px; font-size: 0.8rem;">
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 6px;">TELEMETRY STATUS</div>
                <div style="color: #64748B; margin-bottom: 3px;">• Dataset: <b>50,000 Records</b></div>
                <div style="color: #64748B; margin-bottom: 3px;">• Target: <b>Fraud_Label (32.1%)</b></div>
                <div style="color: #64748B; margin-bottom: 3px;">• Champion: <b>Random Forest</b></div>
                <div style="color: #64748B;">• Persistence: <b>SQLite Active</b></div>
            </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        st.caption("FraudShield AI v1.0 • Academic Edition")

    # Routing to corresponding page
    if nav_selection == "Executive Overview":
        overview.render()
    elif nav_selection == "Dataset Explorer":
        dataset_explorer.render()
    elif nav_selection == "Exploratory Data Analysis":
        eda_dashboard.render()
    elif nav_selection == "Model Training":
        model_training.render()
    elif nav_selection == "Model Comparison":
        model_comparison.render()
    elif nav_selection == "Live Fraud Prediction":
        fraud_prediction.render()
    elif nav_selection == "Transaction History":
        transaction_history.render()
    elif nav_selection == "Reports & Exports":
        reports.render()
    elif nav_selection == "About Project":
        about.render()

if __name__ == "__main__":
    main()
