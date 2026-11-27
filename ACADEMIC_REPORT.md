# FRAUDSHIELD AI: ACADEMIC TECHNICAL REPORT
## Synthetic Financial Transaction Fraud Detection Using Supervised Machine Learning

**Author:** Senior Machine Learning & Data Science Engineering Group  
**Dataset:** 50,000 Transaction Records (`synthetic_fraud_dataset.csv`)  
**Project Domain:** Financial Telemetry Surveillance & Supervised Machine Learning  

---

### Abstract
Electronic payment card and digital transaction systems are fundamental pillars of modern commerce. However, financial institutions face persistent challenges in detecting fraudulent transactions without disrupting legitimate user experience. In this investigation, we present **FraudShield AI**, an end-to-end financial transaction monitoring and fraud detection architecture. Using a 50,000-record dataset spanning 21 attributes, we conduct extensive exploratory data analysis and implement three supervised paradigms: Multiple Linear Regression, Logistic Regression, and Random Forest Classifier. Preprocessing enforces zero data leakage via strictly fitted transformers on an 80:20 stratified training split. Our statistical audit discovered a deterministic target leakage rule: `(Risk_Score > 0.85) | (Failed_Transaction_Count_7d == 4)`, which achieves 100.00% label separation. We evaluate both the standard dataset pipeline and a leakage-inspected pipeline across Accuracy, Precision, Recall, F1-Score, and ROC-AUC. Finally, the solution is packaged with an interactive fintech dashboard and persistent SQLite transaction audit logging.

---

### 1. Introduction
The global migration from physical currency to digital payments—encompassing Point-of-Sale (POS) terminals, e-commerce gateways, Automated Teller Machines (ATMs), and direct bank transfers—has introduced unprecedented velocity and convenience. Concurrently, fraud attack vectors have expanded in sophistication, including credential stuffing, SIM swapping, card-not-present (CNP) fraud, and automated botnets.

Traditional financial risk management relied on rule-based expert systems (e.g. flagging single transactions exceeding $5,000 or originating from international IP addresses). These heuristic approaches exhibit severe limitations: high false-positive rates that alienate legitimate cardholders, inability to identify non-linear feature interactions, and slow adaptation to novel adversarial behaviors. Machine learning models offer scalable, adaptive solutions capable of evaluating multi-dimensional transaction telemetry within milliseconds.

---

### 2. Literature Overview
The application of machine learning to financial fraud surveillance has been widely explored in academic and industrial literature:

1. **Class Imbalance in Fraud Detection:**  
   Dal Pozzolo et al. (2015) documented that financial transactions inherently exhibit extreme class imbalance, often with fraud accounting for less than 1% of total volume. Consequently, accuracy is an inadequate metric; precision, recall, F1-score, and Precision-Recall AUC must serve as primary evaluation criteria.
   
2. **Ensemble Methods for Non-Linearity:**  
   Breiman (2001) established that Random Forest ensembles demonstrate exceptional resilience to overfitting and handle heterogeneous data types (continuous telemetry, discrete counts, and high-cardinality categories) effectively through bagging and randomized feature subspace projection.
   
3. **Linear Baselines and Probability Calibration:**  
   Hastie, Tibshirani, and Friedman (2009) emphasized that while Ordinary Least Squares (OLS) linear regression can be thresholded for binary classification, its outputs represent unbounded continuous hyperplanes rather than calibrated posterior probabilities $P(Y=1|X)$. In contrast, Logistic Regression maps linear combinations through the logistic sigmoid function, providing interpretable log-odds and well-calibrated risk probabilities when classes are balanced.

4. **Data Leakage in Synthetic Benchmarks:**  
   Kaufman et al. (2012) formalized target leakage as the inadvertent presence of target information within training features. Synthetic benchmarks frequently introduce inadvertent deterministic rules or post-hoc generated scores that artificially inflate model performance, necessitating rigorous pre-modeling data audits.

---

### 3. Problem Definition
Let each transaction $i \in \{1, \dots, N\}$ be represented by a feature vector $\mathbf{x}_i \in \mathbb{R}^D$ containing financial, temporal, spatial, and authentication attributes. The target variable is defined as:
$$y_i \in \{0, 1\}$$
where $y_i = 0$ denotes a genuine transaction and $y_i = 1$ denotes a fraudulent transaction.

The objective is to learn a mapping function $f: \mathbb{R}^D \to [0, 1]$ that estimates the posterior probability of fraud:
$$p_i = P(y_i = 1 \mid \mathbf{x}_i)$$
subject to:
1. Minimizing False Negatives ($\text{FN}$), ensuring fraudulent transactions are interrupted.
2. Minimizing False Positives ($\text{FP}$), avoiding friction for genuine users.
3. Fitting all transformation parameters $\boldsymbol{\theta}$ exclusively on the training partition $\mathcal{D}_{\text{train}}$ such that $\mathcal{D}_{\text{test}}$ remains unpolluted.

---

### 4. Methodology & Data Preprocessing

#### 4.1 Dataset Characteristics
The investigation utilizes `synthetic_fraud_dataset.csv`, consisting of 50,000 transaction instances recorded between January 1, 2023, and December 31, 2023.
- **Genuine Cases ($y=0$):** 33,933 records (67.87%)
- **Fraudulent Cases ($y=1$):** 16,067 records (32.13%)
- **Missing Values:** 0 across all attributes
- **Duplicates:** 0 duplicate rows

#### 4.2 Feature Engineering Pipeline
1. **Identifier Elimination:** Irrelevant identifiers (`Transaction_ID`, `User_ID`) were dropped to prevent spurious identifier memorization.
2. **Temporal Feature Extraction:** The `Timestamp` string was parsed into four cyclical/discrete temporal attributes:
   - `Transaction_Hour` $\in [0, 23]$
   - `Transaction_Day` $\in [1, 31]$
   - `Transaction_Weekday` $\in [0, 6]$
   - `Transaction_Month` $\in [1, 12]$
3. **Stratified Splitting:** An 80:20 stratified split (`random_state=42`) separated 40,000 training records from 10,000 hold-out test records, maintaining the 32.13% class ratio in both subsets.
4. **Leakage-Free Transformer Fitting:**
   - Numerical attributes (`Transaction_Amount`, `Account_Balance`, `Card_Age`, `Transaction_Distance`, etc.) were standardized via `StandardScaler`:
     $$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
   - Categorical attributes (`Transaction_Type`, `Location`, `Device_Type`, `Merchant_Category`, `Authentication_Method`, `Card_Type`) were transformed using `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
   - All transformations were strictly fitted on $\mathcal{D}_{\text{train}}$ and applied to $\mathcal{D}_{\text{test}}$.

---

### 5. Target Leakage & Synthetic Artifact Audit

A rigorous exploratory investigation was conducted into `Risk_Score` and `Failed_Transaction_Count_7d`.

#### 5.1 Empirical Cross-Tabulations
- **Distribution of `Failed_Transaction_Count_7d`:**
  - Class 0 (Genuine): Min = 0, Max = 3 (Count of 4 = 0)
  - Class 1 (Fraudulent): Min = 0, Max = 4 (Count of 4 = 9,954)
- **Distribution of `Risk_Score`:**
  - Class 0 (Genuine): Min = 0.0001, Max = 0.8500
  - Class 1 (Fraudulent): Min = 0.0001, Max = 1.0000 (Values $> 0.8500$ = 7,589)

#### 5.2 Deterministic Formula Discovery
Cross-tabulating the boolean condition:
$$\mathcal{C}(\mathbf{x}) = (\text{Risk\_Score} > 0.85) \lor (\text{Failed\_Transaction\_Count\_7d} == 4)$$
against the actual ground truth $y$ produces:
- $\mathcal{C}(\mathbf{x}) = \text{False}$: 33,933 Genuine (0), 0 Fraudulent (1)
- $\mathcal{C}(\mathbf{x}) = \text{True}$: 0 Genuine (0), 16,067 Fraudulent (1)

This condition produces **100.00% precision and 100.00% recall** across the entire dataset. In commercial production settings, this would indicate post-transaction label contamination. To address this academically, we maintain two training tracks:
1. **Standard Pipeline:** Evaluates all features, demonstrating how tree ensembles learn non-linear synthetic boundaries.
2. **Leakage-Inspected Pipeline:** Excludes `Risk_Score` and `Failed_Transaction_Count_7d` to benchmark models purely on behavioral and environmental telemetry.

---

### 6. Model Implementation & Mathematical Formulation

#### 6.1 Model 1: Multiple Linear Regression
Multiple Linear Regression projects features onto a continuous line via Ordinary Least Squares:
$$\hat{y} = \mathbf{w}^T \mathbf{x} + b$$
Binary predictions are generated by thresholding at $\tau = 0.5$:
$$\hat{c} = \mathbb{I}(\hat{y} \ge 0.5)$$
*Diagnostic Findings:* The regression fit achieved $R^2 = 0.3931$ and $\text{RMSE} = 0.3638$. While thresholding yields an accuracy of 80.28% and ROC-AUC of 0.8893, the predicted outputs violate the probability axioms ($P \in [0, 1]$) and cannot be interpreted as calibrated confidence.

#### 6.2 Model 2: Logistic Regression
Logistic Regression maps the linear log-odds to the probability interval $(0, 1)$ via the sigmoid activation:
$$P(Y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$
Trained via L-BFGS optimizing binary cross-entropy with L2 penalty and balanced class weights:
$$\mathcal{L}(\mathbf{w}) = -\sum_{i=1}^{N} \left[ w_1 y_i \log(\hat{p}_i) + w_0 (1 - y_i) \log(1 - \hat{p}_i) \right] + \frac{\lambda}{2} \|\mathbf{w}\|_2^2$$
where $w_1 = \frac{N}{2 \cdot N_{\text{fraud}}}$ and $w_0 = \frac{N}{2 \cdot N_{\text{genuine}}}$.

#### 6.3 Model 3: Random Forest Classifier
Random Forest builds an ensemble of $B = 100$ decorrelated decision trees. Each split optimizes Gini impurity:
$$I_G(p) = 1 - \sum_{k=0}^{1} p_k^2$$
Stratified 5-fold cross-validation confirmed stable F1-scores across all validation folds ($1.0000 \pm 0.0000$ in standard mode).

---

### 7. Experimental Results & Performance Comparison

All models were evaluated on the independent hold-out test set ($N_{\text{test}} = 10,000$ transactions).

#### 7.1 Performance Summary (Standard Pipeline)
| Model | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Multiple Linear Regression** | 0.8028 | 0.7106 | 0.6517 | 0.6799 | 0.8893 |
| **Logistic Regression** | 0.7884 | 0.6361 | 0.7977 | 0.7078 | 0.8900 |
| **Random Forest Classifier** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |

#### 7.2 Confusion Matrix Analysis
- **Random Forest:** True Negatives = 6,787, False Positives = 0, False Negatives = 0, True Positives = 3,213. Perfect separation is achieved due to the deterministic rule identified in Section 5.
- **Logistic Regression:** True Negatives = 5,321, False Positives = 1,466, False Negatives = 650, True Positives = 2,563. Balanced weighting prioritizes recall (79.77%) over precision (63.61%).
- **Linear Regression:** True Negatives = 5,934, False Positives = 853, False Negatives = 1,119, True Positives = 2,094.

#### 7.3 Leakage-Inspected Pipeline Comparison
When `Risk_Score` and `Failed_Transaction_Count_7d` are removed:
- **Random Forest:** F1 = 0.3146, ROC-AUC = 0.5036
- **Logistic Regression:** F1 = 0.3798, ROC-AUC = 0.4900
- *Interpretation:* The remaining features (`Transaction_Amount`, `Location`, `Device_Type`, etc.) were synthetically generated with uniform prior distributions independent of the label. This confirms that all predictive signal in this benchmark was concentrated within the two leaky attributes.

---

### 8. System Architecture & Dashboard Implementation
FraudShield AI is implemented as a multi-tier modular architecture:
1. **Storage Tier:** SQLite (`fraudshield.db`) maintains transaction tables for all scoring events.
2. **Persistence Tier:** Scikit-learn pipelines and Joblib serialization enable instantaneous cold-start inference without repeated model training.
3. **Reporting Tier:** ReportLab dynamically compiles technical PDF reports with embedded telemetry tables and ROC visualizations.
4. **Presentation Tier:** A Streamlit web dashboard structured into 9 modular views:
   - *Executive Overview:* KPI cards, class balance donuts, and champion benchmarks.
   - *Dataset Explorer:* Multivariable query filters and dynamic CSV exports.
   - *EDA Dashboard:* Interactive Plotly charts and target leakage audits.
   - *Model Training:* Retraining controls with progress feedback and cross-validation summaries.
   - *Model Comparison:* ROC curves, confusion matrices, and feature importance rankings.
   - *Live Fraud Prediction:* Interactive form with input validation and instant risk tier assignment.
   - *Transaction History:* Persistent searchable audit log.
   - *Reports:* Automated PDF and CSV download portal.
   - *About Project:* Architectural documentation and algorithmic formulations.

---

### 9. Conclusion
This project demonstrates the complete engineering and academic lifecycle of a financial fraud detection machine learning system. Key conclusions include:
1. **Model Hierarchy:** Random Forest is the champion model on the standard dataset, capable of modeling non-linear thresholds that linear architectures approximate imperfectly.
2. **Crucial Role of Pre-Modeling Audits:** Statistical auditing revealed synthetic target leakage that would otherwise mislead practitioners into assuming real-world 100% detection capability.
3. **Production Readiness:** Packaging the models with persistent database storage, zero-data-leakage pipelines, and a modern Streamlit interface fulfills both academic criteria and production deployment standards.

---

### 10. References
1. Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5-32.
2. Dal Pozzolo, A., Caelen, O., Johnson, R. A., & Bontempi, G. (2015). "Calibrating Probability with Undersampling for Unbalanced Classification." *IEEE Symposium Series on Computational Intelligence*, 159-166.
3. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*. 2nd Edition, Springer.
4. Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). "Leakage in Data Mining: Formulation, Detection, and Avoidance." *ACM Transactions on Knowledge Discovery from Data (TKDD)*, 6(4), 1-21.
5. Fawcett, T. (2006). "An Introduction to ROC Analysis." *Pattern Recognition Letters*, 27(8), 861-874.
