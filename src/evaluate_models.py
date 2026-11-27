"""
Model Evaluation Module for FraudShield AI
Calculates genuine performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC, R², RMSE, MAE),
generates confusion matrices, ROC curves, feature importances, and comparison plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)
from typing import Dict, Any, List, Tuple

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def evaluate_classification_model(
    model,
    X_test,
    y_test,
    model_name: str,
    threshold: float = 0.5,
    is_regression: bool = False
) -> Dict[str, Any]:
    """
    Evaluate a classification or regression model on the test set.
    Calculates all required metrics without hardcoding.
    """
    results: Dict[str, Any] = {
        'model_name': model_name,
        'threshold': threshold,
        'is_regression': is_regression
    }

    if is_regression:
        # Multiple Linear Regression continuous output
        y_pred_cont = model.predict(X_test)
        y_pred_binary = (y_pred_cont >= threshold).astype(int)
        
        # Regression specific metrics
        results['r2'] = float(r2_score(y_test, y_pred_cont))
        results['rmse'] = float(np.sqrt(mean_squared_error(y_test, y_pred_cont)))
        results['mae'] = float(mean_absolute_error(y_test, y_pred_cont))
        
        # For ROC AUC, we can use the continuous output as scores
        try:
            results['roc_auc'] = float(roc_auc_score(y_test, y_pred_cont))
            fpr, tpr, roc_thresh = roc_curve(y_test, y_pred_cont)
            results['fpr'] = fpr.tolist()
            results['tpr'] = tpr.tolist()
        except Exception:
            results['roc_auc'] = 0.5
            results['fpr'] = [0, 1]
            results['tpr'] = [0, 1]
            
        y_prob = y_pred_cont
        results['explanation'] = (
            "Linear Regression produces continuous unbounded values (y = Xw + b). "
            "Values are projected onto the real number line and are NOT calibrated probabilities. "
            "A decision boundary threshold of 0.5 was applied for binary classification."
        )
    else:
        # Probabilistic classification models (Logistic Regression, Random Forest)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred_binary = (y_prob >= threshold).astype(int)
        
        results['roc_auc'] = float(roc_auc_score(y_test, y_prob))
        fpr, tpr, roc_thresh = roc_curve(y_test, y_prob)
        results['fpr'] = fpr.tolist()
        results['tpr'] = tpr.tolist()
        results['explanation'] = "Standard probabilistic classification model generating calibrated class posteriors."

    # Standard Classification Metrics
    results['accuracy'] = float(accuracy_score(y_test, y_pred_binary))
    results['precision'] = float(precision_score(y_test, y_pred_binary, zero_division=0))
    results['recall'] = float(recall_score(y_test, y_pred_binary, zero_division=0))
    results['f1'] = float(f1_score(y_test, y_pred_binary, zero_division=0))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_binary)
    results['confusion_matrix'] = cm.tolist()
    results['tn'] = int(cm[0, 0])
    results['fp'] = int(cm[0, 1])
    results['fn'] = int(cm[1, 0])
    results['tp'] = int(cm[1, 1])
    
    # Classification Report
    results['classification_report_dict'] = classification_report(
        y_test, y_pred_binary, target_names=['Genuine (0)', 'Fraud (1)'], output_dict=True, zero_division=0
    )
    results['classification_report_str'] = classification_report(
        y_test, y_pred_binary, target_names=['Genuine (0)', 'Fraud (1)'], zero_division=0
    )

    return results

def plot_confusion_matrix_figure(cm: List[List[int]], model_name: str, save_path: str = None) -> plt.Figure:
    """Plot confusion matrix with heatmap and percentages."""
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Annotations with counts and percentages
    total = np.sum(cm_arr)
    labels = [
        [f"TN: {cm_arr[0,0]:,}\n({cm_arr[0,0]/total*100:.1f}%)", f"FP: {cm_arr[0,1]:,}\n({cm_arr[0,1]/total*100:.1f}%)"],
        [f"FN: {cm_arr[1,0]:,}\n({cm_arr[1,0]/total*100:.1f}%)", f"TP: {cm_arr[1,1]:,}\n({cm_arr[1,1]/total*100:.1f}%)"]
    ]
    
    sns.heatmap(cm_arr, annot=labels, fmt='', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['Pred: Genuine', 'Pred: Fraud'],
                yticklabels=['Actual: Genuine', 'Actual: Fraud'],
                annot_kws={"size": 11, "fontweight": "bold"})
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=12, fontweight='bold', pad=12)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200)
    return fig

def plot_roc_curves_figure(models_results: List[Dict[str, Any]], save_path: str = None) -> plt.Figure:
    """Plot multi-model ROC curves on a single plot."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6']
    
    for i, res in enumerate(models_results):
        c = colors[i % len(colors)]
        fpr = res.get('fpr', [0, 1])
        tpr = res.get('tpr', [0, 1])
        auc = res.get('roc_auc', 0.5)
        name = res.get('model_name', f'Model {i+1}')
        ax.plot(fpr, tpr, color=c, lw=2.2, label=f"{name} (AUC = {auc:.4f})")
        
    ax.plot([0, 1], [0, 1], color='#94A3B8', linestyle='--', lw=1.5, label='Chance (AUC = 0.5000)')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    ax.set_ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11)
    ax.set_title('Receiver Operating Characteristic (ROC) Comparison', fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc='lower right', frameon=True)
    ax.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200)
    return fig

def plot_metrics_comparison_bar(models_results: List[Dict[str, Any]], save_path: str = None) -> plt.Figure:
    """Bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC."""
    data = []
    for res in models_results:
        name = res['model_name']
        data.append({'Model': name, 'Metric': 'Accuracy', 'Score': res['accuracy']})
        data.append({'Model': name, 'Metric': 'Precision', 'Score': res['precision']})
        data.append({'Model': name, 'Metric': 'Recall', 'Score': res['recall']})
        data.append({'Model': name, 'Metric': 'F1-Score', 'Score': res['f1']})
        data.append({'Model': name, 'Metric': 'ROC-AUC', 'Score': res['roc_auc']})
        
    df_comp = pd.DataFrame(data)
    
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=df_comp, x='Metric', y='Score', hue='Model', palette='Blues_r', ax=ax)
    ax.set_ylim([0.0, 1.1])
    ax.set_title('Model Performance Comparison Across Key Metrics', fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel('Score (0.0 - 1.0)', fontsize=11)
    ax.legend(title='Model Architecture', loc='upper right')
    for p in ax.patches:
        height = p.get_height()
        if height > 0.05:
            ax.annotate(f'{height:.2f}', (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=8, xytext=(0, 2), textcoords='offset points')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=200)
    return fig

def plot_feature_importance_figure(feature_importances: Dict[str, float], title: str = 'Top Feature Importances (Random Forest)', save_path: str = None) -> plt.Figure:
    """Plot horizontal bar chart of Random Forest feature importances."""
    s = pd.Series(feature_importances).sort_values(ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    s.plot(kind='barh', color='#3B82F6', ax=ax)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel('Mean Decrease in Impurity (Importance)', fontsize=11)
    ax.grid(axis='x', linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
    plt.close(fig)
    return fig
