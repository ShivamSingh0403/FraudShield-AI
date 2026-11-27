# 🛡️ FRAUDSHIELD AI
### Intelligent Financial Transaction Monitoring System
*Academic Machine Learning Project for Financial Fraud Detection*

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Problem Statement & Objectives](#problem-statement--objectives)
3. [Dataset Description & Telemetry](#dataset-description--telemetry)
4. [Statistical Findings & Target Leakage Audit](#statistical-findings--target-leakage-audit)
5. [Machine Learning Algorithms](#machine-learning-algorithms)
6. [System Architecture](#system-architecture)
7. [Technology Stack](#technology-stack)
8. [Project Structure](#project-structure)
9. [Installation & Setup](#installation--setup)
10. [Model Training & Persistence](#model-training--persistence)
11. [Running the Interactive Dashboard](#running-the-interactive-dashboard)
12. [Evaluation Metrics & Comparative Results](#evaluation-metrics--comparative-results)
13. [Limitations & Future Scope](#limitations--future-scope)

---

## 1. Project Overview

**FraudShield AI** is an academic-level, production-grade Financial Fraud Detection machine learning platform. It analyzes transaction streams, flags anomalies, evaluates multi-paradigm machine learning models, and provides an interactive fintech web dashboard for real-time inference and transaction auditing.

---

## 2. Problem Statement & Objectives

### Problem Statement
Modern electronic banking, online merchant gateways, ATM withdrawals, and Point-of-Sale (POS) networks process billions of transactions daily. Fraudulent actors continuously exploit systemic vulnerabilities, causing severe financial losses and reputational damage. Detecting fraud requires models capable of separating subtle fraudulent signatures from vast amounts of genuine activity with minimal latency and high precision.

### Objectives
- **Data Preprocessing & Leakage Prevention:** Transform temporal features, scale numerical attributes, and encode categoricals strictly fitting transformers on training partitions.
- **Model Implementations & Benchmarks:** Train Multiple Linear Regression, Logistic Regression (with balanced class weights), and Random Forest Classifier (with 5-fold cross-validation).
- **Academic Audit of Synthetic Dataset:** Investigate deterministic rules and feature artifacts in `Risk_Score` and `Failed_Transaction_Count_7d`.
- **Interactive Multi-Page Web Dashboard:** Deliver a modern fintech web interface built with Streamlit and Plotly, supported by SQLite persistence.

---

## 3. Dataset Description & Telemetry

The system utilizes `synthetic_fraud_dataset.csv`, consisting of **50,000 transaction records** and **21 attributes**:

| Attribute | Data Type | Domain / Description |
| :--- | :--- | :--- |
| `Transaction_ID` | String | Unique transaction alphanumeric identifier (`TXN_XXXXX`) |
| `User_ID` | String | Unique customer identifier (`USER_XXXX`) |
| `Transaction_Amount` | Float | Value of the transaction in USD ($0.00 – $1,174.14) |
| `Transaction_Type` | Categorical | POS, Bank Transfer, Online, ATM Withdrawal |
| `Timestamp` | Datetime | Transaction timestamp (2023-01-01 to 2023-12-31) |
| `Account_Balance` | Float | Remaining customer balance ($500.48 – $99,998.31) |
| `Device_Type` | Categorical | Hardware terminal: Laptop, Mobile, Tablet |
| `Location` | Categorical | Geographical hub: London, Mumbai, New York, Sydney, Tokyo |
| `Merchant_Category` | Categorical | Retail sector: Clothing, Electronics, Groceries, Restaurants, Travel |
| `IP_Address_Flag` | Binary | 0 = Normal IP, 1 = Suspicious / VPN Proxy IP |
| `Previous_Fraudulent_Activity` | Binary | 0 = Clean history, 1 = Prior suspicious incidents |
| `Daily_Transaction_Count` | Integer | Number of transactions initiated within past 24 hours (0 – 19) |
| `Avg_Transaction_Amount_7d` | Float | 7-day trailing average transaction amount ($10.00 – $499.99) |
| `Failed_Transaction_Count_7d` | Integer | Number of failed transactions in past 7 days (0 – 4) |
| `Card_Type` | Categorical | Card brand: Amex, Discover, Mastercard, Visa |
| `Card_Age` | Integer | Account / card lifespan in months (1 – 360) |
| `Transaction_Distance` | Float | Distance from customer home origin in km (0.01 – 9,997.77 km) |
| `Authentication_Method` | Categorical | Security protocol: Biometric, Password, OTP, PIN |
| `Risk_Score` | Float | Pre-transaction risk score (0.0001 – 1.0000) |
| `Is_Weekend` | Binary | 0 = Weekday, 1 = Weekend |
| `Fraud_Label` | Binary | **Target Variable**: 0 = Genuine, 1 = Fraudulent |

### Class Distribution
- **Genuine Transactions (0):** 33,933 (67.87%)
- **Fraudulent Transactions (1):** 16,067 (32.13%)
- **Total Records:** 50,000

---

## 4. Statistical Findings & Target Leakage Audit

During our exploratory data analysis, statistical auditing revealed a **deterministic target leakage rule** embedded within the dataset:

1. **`Failed_Transaction_Count_7d` Anomaly:**
   - For Genuine transactions (`Fraud_Label = 0`), the maximum failed count is **3**.
   - A failed count of **4** appears exclusively in fraudulent records (9,954 instances).

2. **`Risk_Score` Anomaly:**
   - For Genuine transactions (`Fraud_Label = 0`), `Risk_Score` ranges between **0.0001 and 0.8500**.
   - Any transaction with `Risk_Score > 0.8500` is **100% deterministic fraud** (7,589 instances).

3. **Deterministic Separation Rule:**
   $$\text{Fraud\_Label} = 1 \iff (\text{Risk\_Score} > 0.85) \lor (\text{Failed\_Transaction\_Count\_7d} == 4)$$
   This single logical formula achieves **100.00% precision and 100.00% recall** across all 50,000 rows.

### Dual-Pipeline Methodology
To maintain academic rigor and transparency:
- **Standard Pipeline:** Evaluates all features, showing how non-linear models (Random Forest) capture this decision boundary.
- **Leakage-Inspected Pipeline:** Retrains models without `Risk_Score` and `Failed_Transaction_Count_7d`, demonstrating baseline performance when evaluating behavioral telemetry alone.

---

## 5. Machine Learning Algorithms

### Model 1: Multiple Linear Regression
- **Implementation:** `sklearn.linear_model.LinearRegression`
- **Mechanism:** Ordinary Least Squares continuous projection:
  $$\hat{y} = \mathbf{w}^T \mathbf{x} + b$$
- **Classification Threshold:** $0.5$ decision boundary.
- **Regression Diagnostics:** $R^2 = 0.3931$, $\text{RMSE} = 0.3638$, $\text{MAE} = 0.3048$.
- **Methodological Note:** Linear regression outputs unbounded values on the real line ($(-\infty, \infty)$) and does not output calibrated posterior probabilities $P(Y=1|X)$.

### Model 2: Logistic Regression
- **Implementation:** `sklearn.linear_model.LogisticRegression(class_weight='balanced', max_iter=1000)`
- **Mechanism:** Models log-odds using the sigmoid function:
  $$P(Y=1|\mathbf{x}) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$
- **Balancing:** Penalizes false negatives on the minority fraud class.

### Model 3: Random Forest Classifier
- **Implementation:** `sklearn.ensemble.RandomForestClassifier(n_estimators=100, max_depth=12, class_weight='balanced')`
- **Mechanism:** Bagging ensemble of 100 decision trees with Gini impurity splitting and bootstrap sampling.
- **Validation:** 5-Fold Stratified Cross-Validation on the training partition.

---

## 6. System Architecture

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

---

## 7. Technology Stack

- **Core & Data Processing:** Python 3.13, Pandas, NumPy
- **Machine Learning & Pipeline:** Scikit-Learn, Joblib
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Web Application & UI/UX:** Streamlit, Custom Responsive CSS
- **Database Persistence:** SQLite3
- **Document Reporting:** ReportLab (Academic PDF Generator)

---

## 8. Project Structure

```
FraudShield AI/
├── data/
│   └── synthetic_fraud_dataset.csv     # 50,000 records raw dataset
├── models/
│   ├── standard_linear_regression.joblib
│   ├── standard_logistic_regression.joblib
│   ├── standard_random_forest.joblib
│   ├── standard_preprocessor.joblib
│   ├── standard_training_summary.json
│   ├── leakfree_linear_regression.joblib
│   ├── leakfree_logistic_regression.joblib
│   ├── leakfree_random_forest.joblib
│   ├── leakfree_preprocessor.joblib
│   └── leakfree_training_summary.json
├── artifacts/
│   ├── eda_target_distribution.png
│   ├── eda_correlation_heatmap.png
│   ├── eda_risk_score_distribution.png
│   ├── eda_failed_transactions.png
│   ├── standard_roc_curves_comparison.png
│   ├── standard_metrics_comparison.png
│   ├── standard_cm_random_forest.png
│   ├── standard_cm_logistic_regression.png
│   ├── standard_cm_linear_regression.png
│   └── FraudShield_AI_Academic_Report.pdf
├── src/
│   ├── __init__.py
│   ├── data_loader.py                  # Dataset ingestion and telemetry
│   ├── preprocessing.py                # Temporal engineering & leakage-free transformers
│   ├── eda.py                          # Plotly & Seaborn visual analytics & leakage audit
│   ├── train_models.py                 # Multi-model training & cross-validation
│   ├── evaluate_models.py              # Performance calculation & diagnostic curves
│   ├── predict.py                      # Real-time transaction inference engine
│   ├── database.py                     # SQLite transaction audit storage
│   └── generate_pdf.py                 # Academic PDF compiler
├── pages/
│   ├── __init__.py
│   ├── overview.py                     # Executive metrics & active champion summary
│   ├── dataset_explorer.py             # Telemetry filtering, search, & CSV export
│   ├── eda_dashboard.py                # Visual distributions & academic leakage audit
│   ├── model_training.py               # Retraining control & cross-validation metrics
│   ├── model_comparison.py             # ROC curves, confusion matrices, & importances
│   ├── fraud_prediction.py             # Live transaction input form & risk tiering
│   ├── transaction_history.py          # SQLite prediction audit log & export
│   ├── reports.py                      # Academic PDF & CSV download center
│   └── about.py                        # Methodology, architecture & references
├── app.py                              # Main Streamlit dashboard application
├── fraudshield.db                      # SQLite history database
├── requirements.txt                    # Project dependencies
├── README.md                           # Technical documentation
└── .gitignore                          # Ignored temporary files
```

---

## 9. Installation & Setup

### 1. Clone or Open Workspace
```bash
cd "c:\Users\user\Desktop\FraudShield AI"
```

### 2. Create and Activate Virtual Environment
```bash
python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Windows Command Prompt:
.\venv\Scripts\activate.bat
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 10. Model Training & Persistence

To train all three models from scratch and regenerate all serialized models and diagnostic figures:
```bash
python src/train_models.py
```
This script trains both the **Standard Pipeline** and the **Leakage-Inspected Pipeline**, evaluates them on the hold-out 10,000-sample test set, and saves models to `models/` and visual artifacts to `artifacts/`.

---

## 11. Running the Interactive Dashboard

Launch the Streamlit web dashboard:
```bash
streamlit run app.py
```
Open your browser and navigate to: `http://localhost:8501`

### Dashboard Pages
1. **Executive Overview:** High-level KPIs, class balance donut chart, champion benchmark, and live stream sample.
2. **Dataset Explorer:** Filter by transaction type, location, device, and fraud status; search by ID; download filtered CSVs.
3. **Exploratory Data Analysis:** Plotly distributions, category fraud patterns, correlation heatmaps, and target leakage cross-tabulations.
4. **Model Training:** Interactive training controls, pipeline switcher, progress indicators, and cross-validation summaries.
5. **Model Comparison:** Accuracy, Precision, Recall, F1, and ROC-AUC comparisons, interactive ROC curves, confusion matrices, and feature importances.
6. **Live Fraud Prediction:** Form input matching dataset columns, threshold slider, real-time risk tiering, and one-click sample presets.
7. **Transaction History:** Persistent SQLite table tracking past predictions, searchable and exportable to CSV.
8. **Reports & Exports:** One-click download of the formal Academic PDF Report, CSV metrics, and high-res PNG plots.
9. **About Project:** Mathematical formulations, architecture diagrams, limitations, and future directions.

---

## 12. Evaluation Metrics & Comparative Results

### Hold-out Test Set (10,000 Transactions — Stratified 80:20 Split)

#### Standard Pipeline (All Features)
| Model Architecture | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC Score | Primary Diagnostic Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Random Forest Classifier** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | Captures synthetic non-linear boundary |
| **Logistic Regression** | 0.7884 | 0.6361 | 0.7977 | 0.7078 | 0.8900 | High linear sensitivity with balanced weights |
| **Multiple Linear Regression** | 0.8028 | 0.7106 | 0.6517 | 0.6799 | 0.8893 | Continuous projection (0.5 threshold) |

#### Confusion Matrix (Standard Pipeline - Test Set)
- **Random Forest:** TN = 6,787, FP = 0, FN = 0, TP = 3,213
- **Logistic Regression:** TN = 5,321, FP = 1,466, FN = 650, TP = 2,563
- **Linear Regression:** TN = 5,934, FP = 853, FN = 1,119, TP = 2,094

---

## 13. Limitations & Future Scope

### Limitations
1. **Synthetic Data Artifacts:** Real-world banking fraud is characterized by non-stationary data streams and subtle correlations, unlike the synthetic deterministic rule identified here.
2. **Concept Drift:** Fraudsters actively alter attack patterns (e.g. card testing, micro-charges) to circumvent fixed risk scores.

### Future Scope
- **Streaming Pipeline:** Integration of Apache Kafka and Flink for sub-millisecond transaction scoring.
- **Graph Neural Networks (GNNs):** Graph convolutional architectures to discover complex fraud syndicates sharing IP/device fingerprints.
- **Semi-Supervised / Anomaly Models:** Deep Autoencoders and Isolation Forests for detecting previously unseen zero-day fraud mechanisms.
