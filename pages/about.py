"""
Page 9: About Project & Technical Documentation for FraudShield AI
"""

import streamlit as st

def render():
    st.markdown("""
        <div style="margin-bottom: 1.5rem;">
            <h1 style="color: #0F172A; margin-bottom: 0.25rem;">Academic Project Documentation</h1>
            <p style="color: #475569; font-size: 1.05rem;">Technical background, mathematical formulation, system architecture, and academic audit findings.</p>
        </div>
    """, unsafe_allow_html=True)

    # Project Introduction
    st.markdown("### 1. Project Introduction & Problem Statement")
    st.markdown("""
        **FRAUDSHIELD AI** is an academic-level intelligent financial transaction monitoring platform designed to detect 
        unauthorized and fraudulent payment card and banking transactions in real-time. 
        
        As global payment ecosystems expand into real-time digital settlement (POS, web gateways, wire transfers, and ATM networks), 
        financial institutions confront an escalating wave of sophisticated fraud attacks. According to industry estimates, 
        global payment card fraud accounts for tens of billions of dollars in annual losses. Traditional rule-based rule-engines 
        suffer from high false-positive rates and fail to adapt to evolving attack vectors. Machine learning models provide 
        probabilistic risk scoring capable of identifying non-linear anomalies in high-dimensional telemetry.
    """)

    # Objectives
    st.markdown("### 2. Project Objectives")
    st.markdown("""
        1. **End-to-End ML Pipeline:** Implement feature extraction, categorical encoding, scaling, and stratified 80:20 partitioning without data leakage.
        2. **Multi-Paradigm Comparative Study:** Train and compare Multiple Linear Regression, Logistic Regression, and Random Forest Classifier on genuine test sets.
        3. **Data Leakage & Target Artifact Audit:** Investigate synthetic features (`Risk_Score`, `Failed_Transaction_Count_7d`) and document deterministic label boundaries.
        4. **Production-Grade Analytics Dashboard:** Deliver a responsive, fintech-styled Streamlit interface featuring live transaction inference and persistent SQLite audit trails.
    """)

    # System Architecture
    st.markdown("### 3. System Architecture")
    st.markdown("""
        ```
        +-----------------------------------------------------------------------------------+
        |                               FRAUDSHIELD AI ARCHITECTURE                         |
        +-----------------------------------------------------------------------------------+
                                                  |
                    [ Raw Data Ingestion: synthetic_fraud_dataset.csv (50,000 rows) ]
                                                  |
                                                  v
                   [ Feature Engineering: Temporal Extraction (Hour, Day, Month, Wknd) ]
                                                  |
                                                  v
                    [ Preprocessing: StandardScaler (Numerics) + OneHotEncoder (Cats) ]
                          (Fitted strictly on 80% Stratified Training Partition)
                                                  |
            +-------------------------------------+-------------------------------------+
            |                                     |                                     |
            v                                     v                                     v
    [ Model 1: Linear Regression ]     [ Model 2: Logistic Regression ]     [ Model 3: Random Forest ]
    (Continuous Projection / Thresh)   (Log-Odds / Balanced Weights)        (100 Trees / 5-Fold CV)
            |                                     |                                     |
            +-------------------------------------+-------------------------------------+
                                                  |
                                                  v
                    [ Model Persistence & Artifact Generation (Joblib & Artifacts) ]
                                                  |
                                                  v
                    [ Streamlit Multi-Page UI & SQLite Audit Logging (fraudshield.db) ]
        ```
    """)

    # Algorithms Formulations
    st.markdown("### 4. Machine Learning Algorithms & Mathematical Formulation")
    st.markdown("""
        #### Model 1: Multiple Linear Regression
        Multiple linear regression assumes a linear relationship between the continuous target $y$ and the feature vector $\\mathbf{x}$:
        $$\\hat{y} = \\mathbf{w}^T \\mathbf{x} + b$$
        Trained via Ordinary Least Squares (OLS) minimizing $\\sum (y_i - \\hat{y}_i)^2$. When applied to binary classification, a threshold (e.g. 0.5) is applied:
        $$\\text{Pred} = \\begin{cases} 1 & \\text{if } \\hat{y} \\ge 0.5 \\\\ 0 & \\text{if } \\hat{y} < 0.5 \\end{cases}$$
        *Crucial Caveat:* OLS output $\\hat{y}$ is not constrained to $[0, 1]$ and does not represent a calibrated posterior probability $P(Y=1|X)$.

        #### Model 2: Logistic Regression
        Logistic regression models the log-odds (logit) of fraud as a linear combination of predictors:
        $$\\log \\left( \\frac{P(Y=1|\\mathbf{x})}{1 - P(Y=1|\\mathbf{x})} \\right) = \\mathbf{w}^T \\mathbf{x} + b$$
        Passing through the standard sigmoid activation function:
        $$P(Y=1|\\mathbf{x}) = \\sigma(\\mathbf{w}^T \\mathbf{x} + b) = \\frac{1}{1 + e^{-(\\mathbf{w}^T \\mathbf{x} + b)}}$$
        Cost function utilizes binary cross-entropy with L2 regularization and balanced class weights.

        #### Model 3: Random Forest Classifier
        Random Forest is an ensemble meta-estimator fitting 100 randomized decision trees on bootstrap subsamples (bagging). Split quality is evaluated via Gini impurity:
        $$Gini(t) = 1 - \\sum_{k=0}^{1} p_k^2$$
        Final predictions aggregate across all ensemble trees via majority soft voting.
    """)

    # Limitations & Future Scope
    st.markdown("### 5. Project Limitations & Future Scope")
    st.markdown("""
        - **Synthetic Generator Artifacts:** In this synthetic dataset, categorical features were generated uniformly across classes, and the target is deterministically separable via `(Risk_Score > 0.85) | (Failed_Transaction_Count_7d == 4)`. Real banking datasets feature subtle, evolving correlations.
        - **Concept Drift:** Real-world fraud patterns mutate rapidly as adversaries modify behavior to evade detection thresholds.
        - **Future Scope:** Implementation of streaming graph neural networks (GNNs) for account syndicates, self-supervised anomaly detection (Autoencoders/Isolation Forests), and automated model retraining pipelines via Apache Kafka.
    """)
