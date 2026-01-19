"""
train.py
-----------

This script implements an end‑to‑end pipeline for churn prediction, customer lifetime value (CLV) estimation
and expected value (EV) targeting.  It is designed to run without internet access and depends only on
widely‑available Python packages (pandas, numpy, scikit‑learn and matplotlib).

Execution of this script will:

1. Load and clean the Telco customer churn dataset.
2. Train a logistic regression model to predict churn probabilities.
3. Approximate segment‑specific expected lifetimes using a constant hazard assumption.
4. Compute a proxy CLV for each customer using a user‑supplied margin and discount rate.
5. Calculate expected value (EV) of contacting each customer based on a retention delta and contact cost.
6. Write machine‑readable outputs (CSV and JSON) and generate a multi‑page PDF report and a one‑pager summary.

Example usage:

    python -m src.train --data data/telco_churn.csv --out . \
        --monthly_margin_rate 0.30 --monthly_discount_rate 0.01 \
        --delta 0.10 --cost 12 --capacity 0

Copyright 2026
"""

import argparse
import json
import os
from typing import Dict, Tuple, List

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # use non‑interactive backend for PDF generation
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve
)


def load_and_clean(data_path: str) -> pd.DataFrame:
    """Load the Telco churn dataset and perform basic cleaning.

    Converts numeric columns and drops rows with missing `TotalCharges`.  Creates a binary target
    column `ChurnFlag`.

    Parameters
    ----------
    data_path: str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for modelling.
    """
    df = pd.read_csv(data_path)
    # Ensure numeric conversions
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # Drop rows where TotalCharges could not be converted (very few)
    df = df.dropna(subset=['TotalCharges']).reset_index(drop=True)
    # Binary target
    df['ChurnFlag'] = df['Churn'].map({'Yes': 1, 'No': 0})
    return df


def build_model(numeric_features: List[str], categorical_features: List[str]) -> Pipeline:
    """Create a modelling pipeline with preprocessing and a logistic regression classifier.

    Parameters
    ----------
    numeric_features: list of str
        Names of numeric columns to be scaled.
    categorical_features: list of str
        Names of categorical columns to be one‑hot encoded.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A pipeline performing column transformation and logistic regression.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
        ]
    )
    # Increase max_iter to ensure convergence on full dataset
    model = LogisticRegression(max_iter=1000)
    clf = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    return clf


def compute_hazard_and_clv(
    df: pd.DataFrame,
    margin_rate: float,
    discount_rate: float,
    group_fields: Tuple[str, str]
) -> Tuple[pd.DataFrame, Dict[Tuple[str, int], float]]:
    """Compute a constant hazard and CLV for each customer segment.

    A simple hazard estimate is derived for each combination of contract type and autopay status.  The
    hazard is defined as (number of churn events) divided by (sum of person‑months), where person‑months
    correspond to the `tenure` column.  The expected lifetime is the reciprocal of the hazard.  A proxy
    CLV is then computed for each row using the expected lifetime, margin rate and discount rate.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame containing the churn dataset with predicted probabilities and relevant columns.
    margin_rate: float
        Gross margin rate (e.g. 0.30 for 30 %).
    discount_rate: float
        Monthly discount rate (e.g. 0.01 for 1 %).  If zero, the discounting term reduces to expected lifetime.
    group_fields: tuple of str
        Column names defining the segments (e.g. ('Contract','Autopay')).

    Returns
    -------
    df_with_clv: pd.DataFrame
        DataFrame with additional `CLV` column.
    hazard_dict: dict
        Mapping from segment keys to expected lifetime (months).
    """
    hazard_dict: Dict[Tuple[str, int], float] = {}
    # Compute hazard per segment
    for grp, gdf in df.groupby(list(group_fields)):
        events = gdf['ChurnFlag'].sum()
        person_months = gdf['tenure'].sum()
        if person_months > 0 and events > 0:
            hazard_rate = events / person_months
            hazard_rate = max(hazard_rate, 1e-6)  # avoid division by zero
        else:
            # If no events in the segment, hazard is extremely low but not zero
            hazard_rate = 1e-6
        expected_lifetime = 1.0 / hazard_rate
        hazard_dict[grp] = expected_lifetime
    # Compute CLV for each customer
    clv_values = []
    for _, row in df.iterrows():
        seg = (row[group_fields[0]], row[group_fields[1]])
        expected_life = hazard_dict.get(seg, 1.0 / 1e-6)
        monthly_revenue = row['MonthlyCharges'] * margin_rate
        if discount_rate > 0:
            pv_factor = (1.0 - (1.0 + discount_rate) ** (-expected_life)) / discount_rate
        else:
            pv_factor = expected_life
        clv = monthly_revenue * pv_factor
        clv_values.append(clv)
    df = df.copy()
    df['CLV'] = clv_values
    return df, hazard_dict


def compute_ev(
    df: pd.DataFrame,
    delta: float,
    cost: float
) -> pd.DataFrame:
    """Compute the expected value (EV) of contacting each customer.

    EV = p_churn * CLV * delta - cost.  A row is flagged for contact if EV > 0.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame containing `p_churn` and `CLV` columns.
    delta: float
        Estimated effectiveness of the retention offer (fractional reduction in churn probability).
    cost: float
        Cost of contacting each customer (e.g. cost of call, offer, etc.).

    Returns
    -------
    pd.DataFrame
        DataFrame with additional `EV` and `Contact` columns.
    """
    df = df.copy()
    df['EV'] = df['p_churn'] * df['CLV'] * delta - cost
    df['Contact'] = df['EV'] > 0
    return df


def decile_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a summary table by decile of predicted churn probability.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame containing `p_churn`, `ChurnFlag`, and `EV` columns.

    Returns
    -------
    pd.DataFrame
        Summary DataFrame indexed by decile (0=lowest churn probability).  Contains counts,
        churn rate, average predicted churn, average EV, total EV and count of contacts.
    """
    # Assign deciles (0=lowest churn, 9=highest).  duplicate='drop' avoids errors if fewer than 10 unique values.
    df = df.copy()
    df['Decile'] = pd.qcut(df['p_churn'], 10, labels=False, duplicates='drop')
    summary = (
        df.groupby('Decile')
          .agg(n_customers=('p_churn', 'count'),
               churn_rate=('ChurnFlag', 'mean'),
               avg_p_churn=('p_churn', 'mean'),
               avg_clv=('CLV', 'mean'),
               avg_ev=('EV', 'mean'),
               total_ev=('EV', 'sum'),
               contact_rate=('Contact', 'mean'),
               n_contacts=('Contact', 'sum'))
          .sort_index()
    )
    return summary


def segment_summary(df: pd.DataFrame, group_fields: Tuple[str, str]) -> pd.DataFrame:
    """Create a summary table by customer segment.

    Parameters
    ----------
    df: pd.DataFrame
        DataFrame containing `CLV`, `p_churn`, `ChurnFlag`, and `EV` columns.
    group_fields: tuple of str
        Segment keys (e.g. ('Contract', 'Autopay')).

    Returns
    -------
    pd.DataFrame
        Summary with mean CLV, churn rate, predicted churn, EV and contact rate per segment.
    """
    summary = (
        df.groupby(list(group_fields))
          .agg(mean_clv=('CLV', 'mean'),
               churn_rate=('ChurnFlag', 'mean'),
               avg_p_churn=('p_churn', 'mean'),
               avg_ev=('EV', 'mean'),
               contact_rate=('Contact', 'mean'),
               n_customers=('p_churn', 'count'))
          .sort_values('churn_rate', ascending=False)
    )
    return summary


def generate_reports(
    metrics: Dict[str, float],
    dec_summary: pd.DataFrame,
    seg_summary: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    pdf_path: str,
    onepager_path: str
) -> None:
    """Generate a multi‑page PDF report and a one‑pager summary.

    Parameters
    ----------
    metrics: dict
        Dictionary containing overall model metrics and hyperparameters.
    dec_summary: pd.DataFrame
        Decile summary table.
    seg_summary: pd.DataFrame
        Segment summary table.
    y_test: array
        Hold‑out set true labels.
    y_pred: array
        Hold‑out set predicted probabilities.
    pdf_path: str
        Path to save the full report.
    onepager_path: str
        Path to save the one‑page summary.
    """
    # Derive curves for charts
    fpr, tpr, _ = roc_curve(y_test, y_pred)
    precision, recall, _ = precision_recall_curve(y_test, y_pred)
    # Cumulative EV by decile (sorted descending) for chart
    dec_summary_plot = dec_summary.copy().sort_index(ascending=False)
    dec_summary_plot['cum_total_ev'] = dec_summary_plot['total_ev'].cumsum()
    # A4 dimensions in inches (approx): 8.27 x 11.69
    with PdfPages(pdf_path) as pdf:
        # Page 1: Overview and metrics
        fig1 = plt.figure(figsize=(8.27, 11.69))
        fig1.suptitle('Customer/CRM Churn & CLV/EV Playbook', fontsize=16, weight='bold')
        text_lines = []
        text_lines.append(f"ROC AUC: {metrics['roc_auc']:.3f}")
        text_lines.append(f"PR AUC: {metrics['pr_auc']:.3f}")
        text_lines.append(f"Brier Score: {metrics['brier']:.3f}")
        text_lines.append(f"Number of customers: {int(metrics['num_customers'])}")
        text_lines.append(f"Churn rate (overall): {metrics['churn_rate']:.3f}")
        text_lines.append(f"Margin rate: {metrics['margin_rate']:.2f}")
        text_lines.append(f"Discount rate: {metrics['discount_rate']:.2f}")
        text_lines.append(f"Delta (offer effectiveness): {metrics['delta']:.2f}")
        text_lines.append(f"Contact cost: {metrics['cost']:.2f}")
        text_lines.append('Policy: Contact customers only if EV > 0 (or top‑N if capacity constrained).')
        y_pos = 0.90
        for line in text_lines:
            fig1.text(0.05, y_pos, line, fontsize=11)
            y_pos -= 0.035
        # Add top 5 segments table
        top_segments = seg_summary.head(5)
        table_data = top_segments.reset_index().values.tolist()
        col_labels = ['Contract', 'Autopay', 'Mean CLV', 'Churn Rate', 'Avg p_churn', 'Avg EV', 'Contact Rate', 'N Customers']
        table = plt.table(cellText=table_data, colLabels=col_labels, cellLoc='center', loc='bottom', bbox=[0.0, 0.05, 1.0, 0.3])
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        pdf.savefig(fig1)
        plt.close(fig1)

        # Page 2: ROC and PR curves
        fig2, axes = plt.subplots(1, 2, figsize=(11.69, 8.27))
        axes[0].plot(fpr, tpr, color='blue', label=f"ROC AUC = {metrics['roc_auc']:.3f}")
        axes[0].plot([0, 1], [0, 1], linestyle='--', color='grey')
        axes[0].set_xlabel('False Positive Rate')
        axes[0].set_ylabel('True Positive Rate')
        axes[0].set_title('ROC Curve')
        axes[0].legend(loc='lower right')
        # PR curve
        axes[1].plot(recall, precision, color='green', label=f"PR AUC = {metrics['pr_auc']:.3f}")
        axes[1].set_xlabel('Recall')
        axes[1].set_ylabel('Precision')
        axes[1].set_title('Precision‑Recall Curve')
        axes[1].legend(loc='upper right')
        pdf.savefig(fig2)
        plt.close(fig2)

        # Page 3: Decile EV bar chart
        fig3, ax3 = plt.subplots(figsize=(8.27, 8.27))
        ax3.bar(dec_summary_plot.index.astype(str), dec_summary_plot['total_ev'], color='orange')
        ax3.set_xlabel('Decile (0 = lowest churn)', fontsize=10)
        ax3.set_ylabel('Total Expected Value', fontsize=10)
        ax3.set_title('Total EV by Decile (Sorted)', fontsize=12)
        for idx, val in enumerate(dec_summary_plot['total_ev']):
            ax3.text(idx, val, f"{val:,.0f}", ha='center', va='bottom', fontsize=8, rotation=90)
        pdf.savefig(fig3)
        plt.close(fig3)

        # Page 4: Cumulative EV line
        fig4, ax4 = plt.subplots(figsize=(8.27, 8.27))
        ax4.plot(dec_summary_plot.index.astype(str), dec_summary_plot['cum_total_ev'], marker='o')
        ax4.set_xlabel('Decile (Descending)', fontsize=10)
        ax4.set_ylabel('Cumulative Expected Value', fontsize=10)
        ax4.set_title('Cumulative EV Across Top Deciles', fontsize=12)
        for idx, val in enumerate(dec_summary_plot['cum_total_ev']):
            ax4.text(idx, val, f"{val:,.0f}", ha='center', va='bottom', fontsize=8, rotation=90)
        pdf.savefig(fig4)
        plt.close(fig4)

        # Page 5: Segment summary heatmap (optional table view)
        fig5 = plt.figure(figsize=(8.27, 11.69))
        fig5.suptitle('Segment Summary (Top 10)', fontsize=14)
        top10 = seg_summary.head(10).reset_index()
        seg_table = plt.table(cellText=top10.values.tolist(), colLabels=top10.columns.tolist(), cellLoc='center', loc='center')
        seg_table.auto_set_font_size(False)
        seg_table.set_fontsize(8)
        seg_table.scale(1, 1.2)
        plt.axis('off')
        pdf.savefig(fig5)
        plt.close(fig5)

    # One‑pager summary: reuse the first page but more concise
    fig_one = plt.figure(figsize=(8.27, 11.69))
    fig_one.suptitle('Customer/CRM Churn & CLV/EV Summary', fontsize=16, weight='bold')
    # Summarise top metrics and policy
    lines = [
        f"ROC AUC: {metrics['roc_auc']:.3f}",
        f"PR AUC: {metrics['pr_auc']:.3f}",
        f"Brier Score: {metrics['brier']:.3f}",
        f"Churn rate: {metrics['churn_rate']:.3f}",
        f"Contact only if EV > 0 (or top‑N)",
    ]
    ypos = 0.90
    for ln in lines:
        fig_one.text(0.05, ypos, ln, fontsize=12)
        ypos -= 0.04
    # add decile bar chart summarised
    ax_one = fig_one.add_axes([0.05, 0.4, 0.9, 0.4])
    ax_one.bar(dec_summary_plot.index.astype(str), dec_summary_plot['total_ev'], color='orange')
    ax_one.set_xlabel('Decile (Descending)', fontsize=9)
    ax_one.set_ylabel('Total EV', fontsize=9)
    ax_one.set_title('Total EV by Decile', fontsize=10)
    fig_one.savefig(onepager_path)
    plt.close(fig_one)


def main(args: argparse.Namespace) -> None:
    # Ensure output directories exist
    os.makedirs(os.path.join(args.out, 'outputs'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'reports'), exist_ok=True)
    os.makedirs(os.path.join(args.out, 'models'), exist_ok=True)

    # Step 1: Load and clean data
    df = load_and_clean(args.data)

    # Step 2: Prepare features and split data
    X = df.drop(columns=['customerID', 'Churn', 'ChurnFlag'])
    y = df['ChurnFlag']

    numeric_features = ['SeniorCitizen', 'tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [c for c in X.columns if c not in numeric_features]

    # Build model
    clf = build_model(numeric_features, categorical_features)

    # Train/test split (stratify for class balance)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Fit model
    clf.fit(X_train, y_train)

    # Save model
    model_path = os.path.join(args.out, 'models', 'churn_model.joblib')
    joblib.dump(clf, model_path)

    # Predict on test set for evaluation
    y_pred_test = clf.predict_proba(X_test)[:, 1]

    # Evaluate metrics
    roc_auc = roc_auc_score(y_test, y_pred_test)
    pr_auc = average_precision_score(y_test, y_pred_test)
    brier = brier_score_loss(y_test, y_pred_test)
    churn_rate = y.mean()

    # Predict on full dataset
    full_probs = clf.predict_proba(X)[:, 1]
    df_full = df.copy()
    df_full['p_churn'] = full_probs

    # Derive autopay indicator (1 if PaymentMethod contains 'automatic')
    df_full['Autopay'] = df_full['PaymentMethod'].str.lower().str.contains('automatic').astype(int)

    # Compute hazard and CLV
    group_fields = ('Contract', 'Autopay')
    df_full, hazard_dict = compute_hazard_and_clv(
        df_full,
        margin_rate=args.monthly_margin_rate,
        discount_rate=args.monthly_discount_rate,
        group_fields=group_fields
    )

    # Compute EV and contact decision
    df_full = compute_ev(
        df_full,
        delta=args.delta,
        cost=args.cost
    )

    # Save full scored dataset
    scored_path = os.path.join(args.out, 'outputs', 'scored_customers_with_ev.csv')
    df_full.to_csv(scored_path, index=False)

    # Build decile summary
    dec_summary = decile_summary(df_full)
    dec_summary_path = os.path.join(args.out, 'outputs', 'ev_decile_summary.csv')
    dec_summary.to_csv(dec_summary_path)

    # Build segment summary
    seg_summary = segment_summary(df_full, group_fields)
    seg_summary_path = os.path.join(args.out, 'outputs', 'segment_summary.csv')
    seg_summary.to_csv(seg_summary_path)

    # Prepare metrics summary
    metrics = {
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'brier': brier,
        'num_customers': float(len(df_full)),
        'num_churners': float(df_full['ChurnFlag'].sum()),
        'churn_rate': churn_rate,
        'margin_rate': args.monthly_margin_rate,
        'discount_rate': args.monthly_discount_rate,
        'delta': args.delta,
        'cost': args.cost,
    }
    metrics_path = os.path.join(args.out, 'outputs', 'metrics_and_ev_summary.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    # Generate reports
    pdf_path = os.path.join(args.out, 'reports', 'Customer_CRM_Churn_CLV_EV_Playbook.pdf')
    onepager_path = os.path.join(args.out, 'reports', 'OnePager_CRM_Churn_CLV_EV.pdf')
    generate_reports(
        metrics=metrics,
        dec_summary=dec_summary,
        seg_summary=seg_summary,
        y_test=y_test,
        y_pred=y_pred_test,
        pdf_path=pdf_path,
        onepager_path=onepager_path
    )

    print("Training and reporting complete. Outputs saved to", args.out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train churn model and generate CLV/EV targeting outputs.')
    parser.add_argument('--data', type=str, required=True, help='Path to CSV input file.')
    parser.add_argument('--out', type=str, required=True, help='Output directory (will be created if missing).')
    parser.add_argument('--monthly_margin_rate', type=float, default=0.30, help='Margin rate (e.g. 0.30 for 30%%).')
    parser.add_argument('--monthly_discount_rate', type=float, default=0.01, help='Monthly discount rate (e.g. 0.01 for 1%%).')
    parser.add_argument('--delta', type=float, default=0.10, help='Effectiveness of retention offer (fraction).')
    parser.add_argument('--cost', type=float, default=12.0, help='Cost of contacting each customer.')
    parser.add_argument('--capacity', type=int, default=0, help='Optional: maximum number of customers to contact (0 for unlimited).')
    args = parser.parse_args()
    main(args)