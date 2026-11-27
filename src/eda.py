"""
Exploratory Data Analysis (EDA) Module for FraudShield AI
Generates interactive Plotly visualizations, Matplotlib/Seaborn figures,
and in-depth statistical reports including data leakage audits.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, Any, List

ARTIFACTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

FINTECH_PALETTE = {
    'genuine': '#10B981',       # Emerald Green
    'fraud': '#EF4444',         # Crimson Red
    'primary': '#1E3A8A',       # Deep Navy Blue
    'secondary': '#3B82F6',     # Electric Blue
    'background': '#F8FAFC',    # Light Slate
    'accent': '#6366F1'         # Indigo
}

def get_basic_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate summary statistics for numerical features."""
    num_df = df.select_dtypes(include=[np.number])
    stats_dict = num_df.describe().T.to_dict(orient='index')
    return stats_dict

def get_leakage_audit(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Comprehensive mathematical investigation of data leakage in Risk_Score and
    Failed_Transaction_Count_7d.
    """
    # 1. Failed_Transaction_Count_7d breakdown
    ft_crosstab = pd.crosstab(df['Failed_Transaction_Count_7d'], df['Fraud_Label'])
    
    # 2. Risk_Score threshold breakdown
    rs_high = df['Risk_Score'] > 0.85
    rs_crosstab = pd.crosstab(rs_high, df['Fraud_Label'])
    
    # 3. Combined rule: (Risk_Score > 0.85) | (Failed_Transaction_Count_7d == 4)
    combined_rule = (df['Risk_Score'] > 0.85) | (df['Failed_Transaction_Count_7d'] == 4)
    combined_crosstab = pd.crosstab(combined_rule, df['Fraud_Label'])
    
    # Genuine stats
    gen_mask = df['Fraud_Label'] == 0
    fraud_mask = df['Fraud_Label'] == 1
    
    audit_data = {
        'ft_crosstab': ft_crosstab.to_dict(),
        'rs_crosstab': rs_crosstab.to_dict(),
        'combined_crosstab': combined_crosstab.to_dict(),
        'risk_score_gen_max': float(df.loc[gen_mask, 'Risk_Score'].max()),
        'risk_score_fraud_max': float(df.loc[fraud_mask, 'Risk_Score'].max()),
        'risk_score_fraud_mean': float(df.loc[fraud_mask, 'Risk_Score'].mean()),
        'risk_score_gen_mean': float(df.loc[gen_mask, 'Risk_Score'].mean()),
        'failed_txn_gen_max': int(df.loc[gen_mask, 'Failed_Transaction_Count_7d'].max()),
        'failed_txn_fraud_max': int(df.loc[fraud_mask, 'Failed_Transaction_Count_7d'].max()),
        'leakage_rule_accuracy': 100.0 if (combined_rule == df['Fraud_Label']).all() else 0.0,
        'leakage_rule_detected': bool((combined_rule == df['Fraud_Label']).all())
    }
    return audit_data

# --- PLOTLY INTERACTIVE CHARTS FOR DASHBOARD ---

def plot_fraud_distribution_plotly(df: pd.DataFrame) -> go.Figure:
    """Donut chart showing Genuine vs Fraudulent distribution."""
    counts = df['Fraud_Label'].value_counts().reset_index()
    counts.columns = ['Label', 'Count']
    counts['Label_Name'] = counts['Label'].map({0: 'Genuine (0)', 1: 'Fraudulent (1)'})
    
    fig = go.Figure(data=[go.Pie(
        labels=counts['Label_Name'],
        values=counts['Count'],
        hole=0.55,
        marker=dict(colors=[FINTECH_PALETTE['genuine'], FINTECH_PALETTE['fraud']]),
        textinfo='label+percent+value',
        hoverinfo='label+value+percent'
    )])
    
    fig.update_layout(
        title='Transaction Distribution (Genuine vs Fraudulent)',
        title_font_size=18,
        showlegend=True,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(t=50, b=20, l=20, r=20)
    )
    return fig

def plot_transaction_amount_hist_plotly(df: pd.DataFrame) -> go.Figure:
    """Interactive histogram of transaction amounts by class."""
    fig = px.histogram(
        df,
        x='Transaction_Amount',
        color='Fraud_Label',
        color_discrete_map={0: FINTECH_PALETTE['genuine'], 1: FINTECH_PALETTE['fraud']},
        nbins=60,
        marginal='box',
        barmode='overlay',
        opacity=0.65,
        labels={'Fraud_Label': 'Status', 'Transaction_Amount': 'Transaction Amount ($)'},
        title='Transaction Amount Distribution by Fraud Status'
    )
    fig.for_each_trace(lambda t: t.update(name='Fraud' if t.name == '1' else 'Genuine'))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend_title_text='Status',
        margin=dict(t=50, b=20, l=20, r=20)
    )
    return fig

def plot_correlation_heatmap_plotly(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation matrix heatmap."""
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr().round(3)
    
    fig = px.imshow(
        corr,
        text_auto=True,
        aspect='auto',
        color_continuous_scale='Blues',
        title='Numerical Feature Correlation Matrix'
    )
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(t=50, b=20, l=20, r=20)
    )
    return fig

def plot_risk_score_distribution_plotly(df: pd.DataFrame) -> go.Figure:
    """Violin and box plot of Risk Score across Fraud classes."""
    df_plot = df.copy()
    df_plot['Status'] = df_plot['Fraud_Label'].map({0: 'Genuine', 1: 'Fraudulent'})
    
    fig = px.box(
        df_plot,
        x='Status',
        y='Risk_Score',
        color='Status',
        color_discrete_map={'Genuine': FINTECH_PALETTE['genuine'], 'Fraudulent': FINTECH_PALETTE['fraud']},
        points='outliers',
        title='Risk Score Distribution (Notice Genuine Max = 0.85 vs Fraud Max = 1.0)'
    )
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(t=50, b=20, l=20, r=20)
    )
    return fig

def plot_fraud_by_category_plotly(df: pd.DataFrame, cat_col: str, title: str) -> go.Figure:
    """Bar chart of transaction volume and fraud rate by categorical feature."""
    grouped = df.groupby(cat_col)['Fraud_Label'].agg(
        Total='count',
        Fraud_Count='sum',
        Fraud_Rate=lambda x: (x.sum() / x.count()) * 100
    ).reset_index()
    
    fig = go.Figure()
    
    # Total volume bars
    fig.add_trace(go.Bar(
        x=grouped[cat_col],
        y=grouped['Total'],
        name='Total Transactions',
        marker_color='#CBD5E1'
    ))
    
    # Fraud count bars
    fig.add_trace(go.Bar(
        x=grouped[cat_col],
        y=grouped['Fraud_Count'],
        name='Fraudulent Transactions',
        marker_color=FINTECH_PALETTE['fraud']
    ))
    
    fig.update_layout(
        title=title,
        barmode='overlay',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis_title=cat_col.replace('_', ' '),
        yaxis_title='Number of Transactions',
        margin=dict(t=50, b=20, l=20, r=20)
    )
    return fig

# --- STATIC PLOT GENERATION FOR PDF/REPORTS ---

def generate_and_save_all_eda_plots(df: pd.DataFrame) -> Dict[str, str]:
    """Generate high-resolution PNG plots and save them in artifacts directory."""
    saved_paths = {}

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df['Fraud_Label'].value_counts()
    colors = [FINTECH_PALETTE['genuine'], FINTECH_PALETTE['fraud']]
    ax.pie(counts, labels=['Genuine (0)', 'Fraudulent (1)'], autopct='%1.2f%%', colors=colors, startangle=140, explode=[0, 0.08])
    ax.set_title('Target Distribution: Genuine vs Fraudulent Transactions', fontsize=12, fontweight='bold', pad=15)
    path1 = os.path.join(ARTIFACTS_DIR, 'eda_target_distribution.png')
    plt.tight_layout()
    plt.savefig(path1, dpi=200)
    plt.close()
    saved_paths['target_distribution'] = path1

    # 2. Correlation Matrix
    fig, ax = plt.subplots(figsize=(10, 8))
    num_df = df.select_dtypes(include=[np.number])
    sns.heatmap(num_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', cbar=True, ax=ax, linewidths=0.5)
    ax.set_title('Feature Correlation Heatmap', fontsize=13, fontweight='bold', pad=15)
    path2 = os.path.join(ARTIFACTS_DIR, 'eda_correlation_heatmap.png')
    plt.tight_layout()
    plt.savefig(path2, dpi=200)
    plt.close()
    saved_paths['correlation_heatmap'] = path2

    # 3. Risk Score Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.kdeplot(df[df['Fraud_Label'] == 0]['Risk_Score'], label='Genuine (0)', fill=True, color=FINTECH_PALETTE['genuine'], ax=ax)
    sns.kdeplot(df[df['Fraud_Label'] == 1]['Risk_Score'], label='Fraudulent (1)', fill=True, color=FINTECH_PALETTE['fraud'], ax=ax)
    ax.axvline(0.85, color='black', linestyle='--', label='Leakage Cutoff (0.85)')
    ax.set_title('Risk Score Density by Class (0.85 Cutoff)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Risk Score')
    ax.legend()
    path3 = os.path.join(ARTIFACTS_DIR, 'eda_risk_score_distribution.png')
    plt.tight_layout()
    plt.savefig(path3, dpi=200)
    plt.close()
    saved_paths['risk_score'] = path3

    # 4. Failed Transactions Count
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(x='Failed_Transaction_Count_7d', hue='Fraud_Label', data=df, palette=[FINTECH_PALETTE['genuine'], FINTECH_PALETTE['fraud']], ax=ax)
    ax.set_title('Failed Transaction Count (7 Days) by Class', fontsize=12, fontweight='bold')
    ax.set_xlabel('Failed Transaction Count (7d)')
    ax.set_ylabel('Transaction Count')
    path4 = os.path.join(ARTIFACTS_DIR, 'eda_failed_transactions.png')
    plt.tight_layout()
    plt.savefig(path4, dpi=200)
    plt.close()
    saved_paths['failed_txns'] = path4

    # 5. Transaction Amount Distribution by Class
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x='Transaction_Amount', hue='Fraud_Label', bins=50, kde=True,
                 palette=[FINTECH_PALETTE['genuine'], FINTECH_PALETTE['fraud']], ax=ax, alpha=0.5)
    ax.set_title('Transaction Amount Distribution by Fraud Status', fontsize=12, fontweight='bold')
    ax.set_xlabel('Transaction Amount ($)')
    ax.set_ylabel('Frequency')
    path5 = os.path.join(ARTIFACTS_DIR, 'eda_transaction_amount_distribution.png')
    plt.tight_layout()
    plt.savefig(path5, dpi=200)
    plt.close()
    saved_paths['transaction_amount'] = path5

    # 6. Fraud Patterns by Categorical Features (2x2 Grid)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    cat_specs = [
        ('Transaction_Type', 'Fraud Rate by Transaction Type'),
        ('Location', 'Fraud Rate by Location'),
        ('Device_Type', 'Fraud Rate by Device Type'),
        ('Authentication_Method', 'Fraud Rate by Authentication Method')
    ]
    for ax, (col, title) in zip(axes.flatten(), cat_specs):
        rates = df.groupby(col)['Fraud_Label'].mean().sort_values(ascending=False) * 100
        sns.barplot(x=rates.index, y=rates.values, color=FINTECH_PALETTE['secondary'], ax=ax)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.set_ylabel('Fraud Rate (%)')
        ax.set_xlabel('')
        ax.set_ylim(0, max(45, rates.max() + 5))
        ax.tick_params(axis='x', rotation=15)
        for p in ax.patches:
            ax.annotate(f'{p.get_height():.1f}%', (p.get_x() + p.get_width() / 2., p.get_height()),
                        ha='center', va='bottom', fontsize=8.5, xytext=(0, 3), textcoords='offset points')
    path6 = os.path.join(ARTIFACTS_DIR, 'eda_categorical_fraud_rates.png')
    plt.tight_layout()
    plt.savefig(path6, dpi=200)
    plt.close()
    saved_paths['categorical_fraud_rates'] = path6

    return saved_paths
