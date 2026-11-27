"""
Model Training and Persistence Module for FraudShield AI
Trains Multiple Linear Regression, Logistic Regression, and Random Forest Classifier,
performs cross-validation, saves serialized artifacts using Joblib, and generates comparison plots.
"""

import os
import sys

# Ensure root directory is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import json
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.data_loader import load_raw_data
from src.preprocessing import prepare_train_test_data
from src.evaluate_models import (
    evaluate_classification_model,
    plot_confusion_matrix_figure,
    plot_roc_curves_figure,
    plot_metrics_comparison_bar,
    plot_feature_importance_figure
)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

def train_linear_regression(X_train: np.ndarray, y_train: pd.Series) -> LinearRegression:
    """Train Multiple Linear Regression on continuous target representation."""
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    return lr

def train_logistic_regression(
    X_train: np.ndarray,
    y_train: pd.Series,
    class_weight: str = 'balanced',
    max_iter: int = 1000,
    random_state: int = 42
) -> LogisticRegression:
    """Train Logistic Regression with balanced class weights."""
    log_reg = LogisticRegression(
        class_weight=class_weight,
        max_iter=max_iter,
        random_state=random_state,
        solver='lbfgs'
    )
    log_reg.fit(X_train, y_train)
    return log_reg

def train_random_forest(
    X_train: np.ndarray,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: int = 12,
    class_weight: str = 'balanced',
    random_state: int = 42,
    cv_folds: int = 5
) -> Dict[str, Any]:
    """Train Random Forest Classifier with Stratified Cross-Validation."""
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=-1
    )
    
    cv_scores = []
    if cv_folds > 1:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(rf, X_train, y_train, cv=skf, scoring='f1', n_jobs=-1).tolist()
    
    rf.fit(X_train, y_train)
    return {
        'model': rf,
        'cv_f1_scores': cv_scores,
        'cv_f1_mean': float(np.mean(cv_scores)) if cv_scores else 0.0,
        'cv_f1_std': float(np.std(cv_scores)) if cv_scores else 0.0
    }

def run_training_pipeline(
    exclude_leaky: bool = False,
    progress_callback = None
) -> Dict[str, Any]:
    """
    Complete end-to-end training and evaluation pipeline:
    1. Loads dataset
    2. Preprocesses with 80:20 stratified split
    3. Trains Linear Regression, Logistic Regression, Random Forest
    4. Evaluates all metrics
    5. Saves models, preprocessor, and visual artifacts
    """
    prefix = "leakfree_" if exclude_leaky else "standard_"

    if progress_callback:
        progress_callback(10, "Loading dataset...")
    df = load_raw_data()

    if progress_callback:
        progress_callback(25, "Preprocessing data (80:20 Stratified Split)...")
    data_dict = prepare_train_test_data(df, test_size=0.2, random_state=42, exclude_leaky=exclude_leaky)
    
    X_train = data_dict['X_train']
    X_test = data_dict['X_test']
    y_train = data_dict['y_train']
    y_test = data_dict['y_test']
    feature_names = data_dict['feature_names']
    preprocessor = data_dict['preprocessor']

    # 1. Multiple Linear Regression
    if progress_callback:
        progress_callback(40, "Training Model 1: Multiple Linear Regression...")
    lr_model = train_linear_regression(X_train, y_train)
    lr_eval = evaluate_classification_model(lr_model, X_test, y_test, "Linear Regression", is_regression=True)

    # 2. Logistic Regression
    if progress_callback:
        progress_callback(60, "Training Model 2: Logistic Regression...")
    log_model = train_logistic_regression(X_train, y_train)
    log_eval = evaluate_classification_model(log_model, X_test, y_test, "Logistic Regression", is_regression=False)

    # 3. Random Forest
    if progress_callback:
        progress_callback(80, "Training Model 3: Random Forest Classifier (with CV)...")
    rf_pack = train_random_forest(X_train, y_train, cv_folds=5)
    rf_model = rf_pack['model']
    rf_eval = evaluate_classification_model(rf_model, X_test, y_test, "Random Forest", is_regression=False)
    rf_eval['cv_f1_scores'] = rf_pack['cv_f1_scores']
    rf_eval['cv_f1_mean'] = rf_pack['cv_f1_mean']
    rf_eval['cv_f1_std'] = rf_pack['cv_f1_std']

    # Feature Importance for Random Forest
    rf_importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values(ascending=False)
    rf_eval['feature_importances'] = rf_importances.head(20).to_dict()

    # Determine Best Model based on F1-score & ROC-AUC
    eval_list = [lr_eval, log_eval, rf_eval]
    best_model_info = max(eval_list, key=lambda x: (x['f1'], x['roc_auc']))

    # Save Preprocessor and Models
    if progress_callback:
        progress_callback(90, "Saving trained models and evaluation artifacts...")
        
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, f"{prefix}preprocessor.joblib"))
    joblib.dump(lr_model, os.path.join(MODELS_DIR, f"{prefix}linear_regression.joblib"))
    joblib.dump(log_model, os.path.join(MODELS_DIR, f"{prefix}logistic_regression.joblib"))
    joblib.dump(rf_model, os.path.join(MODELS_DIR, f"{prefix}random_forest.joblib"))

    # Save Confusion Matrix Plots
    plot_confusion_matrix_figure(
        lr_eval['confusion_matrix'], "Linear Regression",
        os.path.join(ARTIFACTS_DIR, f"{prefix}cm_linear_regression.png")
    )
    plot_confusion_matrix_figure(
        log_eval['confusion_matrix'], "Logistic Regression",
        os.path.join(ARTIFACTS_DIR, f"{prefix}cm_logistic_regression.png")
    )
    plot_confusion_matrix_figure(
        rf_eval['confusion_matrix'], "Random Forest",
        os.path.join(ARTIFACTS_DIR, f"{prefix}cm_random_forest.png")
    )

    # Save ROC curves comparison
    plot_roc_curves_figure(
        eval_list,
        os.path.join(ARTIFACTS_DIR, f"{prefix}roc_curves_comparison.png")
    )

    # Save Metric Comparison Bar
    plot_metrics_comparison_bar(
        eval_list,
        os.path.join(ARTIFACTS_DIR, f"{prefix}metrics_comparison.png")
    )

    # Save Feature Importance Plot
    plot_feature_importance_figure(
        rf_eval['feature_importances'],
        title=f"Top Feature Importances ({'Leak-Free' if exclude_leaky else 'Standard'} Random Forest)",
        save_path=os.path.join(ARTIFACTS_DIR, f"{prefix}rf_feature_importance.png")
    )

    # Summary metadata
    summary = {
        'exclude_leaky': exclude_leaky,
        'prefix': prefix,
        'models': {
            'Linear Regression': lr_eval,
            'Logistic Regression': log_eval,
            'Random Forest': rf_eval
        },
        'best_model': best_model_info['model_name'],
        'train_samples': len(y_train),
        'test_samples': len(y_test),
        'feature_count': len(feature_names),
        'feature_names': feature_names
    }

    # Save evaluation summary to JSON
    with open(os.path.join(MODELS_DIR, f"{prefix}training_summary.json"), 'w') as f:
        # Convert non-serializable objects
        json.dump(summary, f, indent=4)

    if progress_callback:
        progress_callback(100, "Training completed successfully!")

    return summary

def train_single_model(
    model_name: str,
    exclude_leaky: bool = False,
    progress_callback = None
) -> Dict[str, Any]:
    """Train and evaluate an individual model architecture."""
    prefix = "leakfree_" if exclude_leaky else "standard_"

    if progress_callback:
        progress_callback(15, f"Loading dataset for {model_name}...")
    df = load_raw_data()

    if progress_callback:
        progress_callback(30, "Splitting and preprocessing training partition (80:20)...")
    data_dict = prepare_train_test_data(df, test_size=0.2, random_state=42, exclude_leaky=exclude_leaky)
    
    X_train = data_dict['X_train']
    X_test = data_dict['X_test']
    y_train = data_dict['y_train']
    y_test = data_dict['y_test']
    feature_names = data_dict['feature_names']
    preprocessor = data_dict['preprocessor']

    # Ensure preprocessor is persisted
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, f"{prefix}preprocessor.joblib"))

    # Load existing summary or create new
    summary_path = os.path.join(MODELS_DIR, f"{prefix}training_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path, 'r') as f:
            summary = json.load(f)
    else:
        summary = {
            'exclude_leaky': exclude_leaky,
            'prefix': prefix,
            'models': {},
            'best_model': model_name,
            'train_samples': len(y_train),
            'test_samples': len(y_test),
            'feature_count': len(feature_names),
            'feature_names': feature_names
        }

    if progress_callback:
        progress_callback(60, f"Training {model_name}...")

    if "Linear Regression" in model_name:
        model = train_linear_regression(X_train, y_train)
        eval_res = evaluate_classification_model(model, X_test, y_test, "Linear Regression", is_regression=True)
        joblib.dump(model, os.path.join(MODELS_DIR, f"{prefix}linear_regression.joblib"))
        plot_confusion_matrix_figure(
            eval_res['confusion_matrix'], "Linear Regression",
            os.path.join(ARTIFACTS_DIR, f"{prefix}cm_linear_regression.png")
        )
        summary['models']['Linear Regression'] = eval_res

    elif "Logistic Regression" in model_name:
        model = train_logistic_regression(X_train, y_train)
        eval_res = evaluate_classification_model(model, X_test, y_test, "Logistic Regression", is_regression=False)
        joblib.dump(model, os.path.join(MODELS_DIR, f"{prefix}logistic_regression.joblib"))
        plot_confusion_matrix_figure(
            eval_res['confusion_matrix'], "Logistic Regression",
            os.path.join(ARTIFACTS_DIR, f"{prefix}cm_logistic_regression.png")
        )
        summary['models']['Logistic Regression'] = eval_res

    else:  # Random Forest
        rf_pack = train_random_forest(X_train, y_train, cv_folds=5)
        model = rf_pack['model']
        eval_res = evaluate_classification_model(model, X_test, y_test, "Random Forest", is_regression=False)
        eval_res['cv_f1_scores'] = rf_pack['cv_f1_scores']
        eval_res['cv_f1_mean'] = rf_pack['cv_f1_mean']
        eval_res['cv_f1_std'] = rf_pack['cv_f1_std']

        rf_importances = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
        eval_res['feature_importances'] = rf_importances.head(20).to_dict()

        joblib.dump(model, os.path.join(MODELS_DIR, f"{prefix}random_forest.joblib"))
        plot_confusion_matrix_figure(
            eval_res['confusion_matrix'], "Random Forest",
            os.path.join(ARTIFACTS_DIR, f"{prefix}cm_random_forest.png")
        )
        summary['models']['Random Forest'] = eval_res

    # Determine Best Model among trained models in summary
    if summary['models']:
        best_model_info = max(summary['models'].values(), key=lambda x: (x.get('f1', 0), x.get('roc_auc', 0)))
        summary['best_model'] = best_model_info['model_name']

    # Update comparison plots if multiple models exist
    if len(summary['models']) > 1:
        plot_roc_curves_figure(
            list(summary['models'].values()),
            os.path.join(ARTIFACTS_DIR, f"{prefix}roc_curves_comparison.png")
        )
        plot_metrics_comparison_bar(
            list(summary['models'].values()),
            os.path.join(ARTIFACTS_DIR, f"{prefix}metrics_comparison.png")
        )

    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=4)

    if progress_callback:
        progress_callback(100, f"{model_name} trained successfully!")

    return summary

if __name__ == '__main__':
    print("--- Executing FraudShield AI Full Model Training Pipeline ---")
    print("1. Training Standard Pipeline (All Features)...")
    res_std = run_training_pipeline(exclude_leaky=False)
    print(f"Standard Pipeline Best Model: {res_std['best_model']}")
    print(f"  Random Forest F1: {res_std['models']['Random Forest']['f1']:.4f}, ROC-AUC: {res_std['models']['Random Forest']['roc_auc']:.4f}")
    print(f"  Logistic Regression F1: {res_std['models']['Logistic Regression']['f1']:.4f}, ROC-AUC: {res_std['models']['Logistic Regression']['roc_auc']:.4f}")
    print(f"  Linear Regression F1: {res_std['models']['Linear Regression']['f1']:.4f}, ROC-AUC: {res_std['models']['Linear Regression']['roc_auc']:.4f}")

    print("\n2. Training Leakage-Inspected Pipeline (Without Leaky Features)...")
    res_leakfree = run_training_pipeline(exclude_leaky=True)
    print(f"Leak-Free Pipeline Best Model: {res_leakfree['best_model']}")
    print(f"  Random Forest F1: {res_leakfree['models']['Random Forest']['f1']:.4f}, ROC-AUC: {res_leakfree['models']['Random Forest']['roc_auc']:.4f}")
