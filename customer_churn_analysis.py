# -*- coding: utf-8 -*-
"""
Customer Churn Prediction — Full Pipeline with Visualizations & Report
Based on customer_churn.py, extended with:
  - Hyperparameter tuning (GridSearchCV)
  - Visualizations saved to churn_outputs/
  - Model persistence (joblib)
  - Formatted model comparison table
  - Business report (markdown) with retention recommendations
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve, confusion_matrix,
    precision_recall_curve, f1_score, precision_score, recall_score, accuracy_score
)

OUT_DIR = 'churn_outputs'
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 110

# =============================================================================
# STEP 1 — LOAD DATA
# =============================================================================
print("="*70)
print("STEP 1: LOADING DATA")
print("="*70)

df = pd.read_csv('churn_dataset.csv')
print(f"Shape   : {df.shape}")
print(f"Columns : {df.columns.tolist()}")

# =============================================================================
# STEP 2 — EXPLORATORY DATA ANALYSIS
# =============================================================================
print("\n" + "="*70)
print("STEP 2: EXPLORATORY DATA ANALYSIS")
print("="*70)

print(f"\nMissing values:\n{df.isnull().sum()}")
churn_rate_raw = df['Churn'].mean() * 100
print(f"\nChurn rate: {churn_rate_raw:.1f}%")
print(f"'missing' string in MonthlyCharges: {(df['MonthlyCharges']=='missing').sum()}")
print(f"Negative TotalCharges: {(df['TotalCharges']<0).sum()}")

churn_by_group = {}
for col in ['ContractType', 'InternetService', 'TechSupport', 'PaymentMethod', 'Gender']:
    churn_by_group[col] = df.groupby(col)['Churn'].mean().round(3).to_dict()
    print(f"\nChurn rate by {col}:")
    print(df.groupby(col)['Churn'].mean().round(3).to_string())

# =============================================================================
# STEP 3 — DATA CLEANING
# =============================================================================
print("\n" + "="*70)
print("STEP 3: DATA CLEANING")
print("="*70)

df_clean = df.copy()
df_clean['Age'] = pd.to_numeric(df_clean['Age'], errors='coerce')
df_clean['MonthlyCharges'] = df_clean['MonthlyCharges'].replace('missing', np.nan)
df_clean['MonthlyCharges'] = pd.to_numeric(df_clean['MonthlyCharges'], errors='coerce')
df_clean.loc[df_clean['TotalCharges'] < 0, 'TotalCharges'] = np.nan

impute_log = {}
for col in ['Age', 'MonthlyCharges', 'TotalCharges']:
    median_val = df_clean[col].median()
    n_filled = df_clean[col].isnull().sum()
    df_clean[col] = df_clean[col].fillna(median_val)
    impute_log[col] = {'method': 'median', 'value': round(float(median_val), 2), 'n_filled': int(n_filled)}
    print(f"  [{col}] {n_filled} nulls filled with median={median_val:.2f}")

mode_val = df_clean['TechSupport'].mode()[0]
n_filled = df_clean['TechSupport'].isnull().sum()
df_clean['TechSupport'] = df_clean['TechSupport'].fillna(mode_val)
impute_log['TechSupport'] = {'method': 'mode', 'value': mode_val, 'n_filled': int(n_filled)}
print(f"  [TechSupport] {n_filled} nulls filled with mode='{mode_val}'")

print(f"\nRemaining nulls: {df_clean.isnull().sum().sum()}")

# =============================================================================
# STEP 4 — FEATURE ENGINEERING
# =============================================================================
print("\n" + "="*70)
print("STEP 4: FEATURE ENGINEERING")
print("="*70)

df_feat = df_clean.copy()
df_feat['ChargeRatio'] = (df_feat['TotalCharges'] / (df_feat['Tenure'] + 1)).round(2)
df_feat['HighValue'] = (df_feat['MonthlyCharges'] > df_feat['MonthlyCharges'].quantile(0.75)).astype(int)
df_feat['AgeGroup'] = pd.cut(df_feat['Age'], bins=[0, 25, 40, 55, 100],
                              labels=['Young', 'Mid', 'Senior', 'Elderly'])
print("  Created: ChargeRatio, HighValue, AgeGroup")

cat_cols = ['Gender', 'ContractType', 'InternetService', 'TechSupport', 'PaymentMethod', 'AgeGroup']
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df_feat[col + '_enc'] = le.fit_transform(df_feat[col].astype(str))
    encoders[col] = le
    print(f"  Encoded {col} -> {col}_enc")

# =============================================================================
# STEP 5 — PREPARE FEATURES & SPLIT
# =============================================================================
print("\n" + "="*70)
print("STEP 5: PREPARE FEATURES & SPLIT")
print("="*70)

feature_cols = [
    'Age', 'Tenure', 'MonthlyCharges', 'TotalCharges',
    'ChargeRatio', 'HighValue',
    'Gender_enc', 'ContractType_enc', 'InternetService_enc',
    'TechSupport_enc', 'PaymentMethod_enc', 'AgeGroup_enc'
]

X = df_feat[feature_cols].copy().fillna(0)
y = df_feat['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"  Train: {X_train.shape}  Churn rate: {y_train.mean()*100:.1f}%")
print(f"  Test : {X_test.shape}  Churn rate: {y_test.mean()*100:.1f}%")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# =============================================================================
# STEP 6 — MODEL TRAINING + HYPERPARAMETER TUNING
# =============================================================================
print("\n" + "="*70)
print("STEP 6: MODEL TRAINING WITH GRIDSEARCHCV")
print("="*70)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grids = {
    'Logistic Regression': {
        'estimator': LogisticRegression(class_weight='balanced', max_iter=500, random_state=42),
        'use_scaled': True,
        'params': {'C': [0.01, 0.1, 1, 10]}
    },
    'Random Forest': {
        'estimator': RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        'use_scaled': False,
        'params': {
            'n_estimators': [150, 250],
            'max_depth': [6, 8, 12],
            'min_samples_leaf': [1, 4]
        }
    },
    'Gradient Boosting': {
        'estimator': GradientBoostingClassifier(random_state=42),
        'use_scaled': False,
        'params': {
            'n_estimators': [150, 250],
            'learning_rate': [0.03, 0.05, 0.1],
            'max_depth': [3, 4]
        }
    }
}

results = {}
for name, cfg in param_grids.items():
    Xtr = X_train_sc if cfg['use_scaled'] else X_train.values
    Xte = X_test_sc if cfg['use_scaled'] else X_test.values

    grid = GridSearchCV(cfg['estimator'], cfg['params'], scoring='roc_auc', cv=cv, n_jobs=-1)
    grid.fit(Xtr, y_train)
    best_model = grid.best_estimator_

    y_proba = best_model.predict_proba(Xte)[:, 1]
    y_pred = best_model.predict(Xte)

    results[name] = dict(
        model=best_model,
        y_proba=y_proba,
        y_pred=y_pred,
        cv_auc=grid.best_score_,
        test_auc=roc_auc_score(y_test, y_proba),
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred),
        recall=recall_score(y_test, y_pred),
        f1=f1_score(y_test, y_pred),
        best_params=grid.best_params_,
        use_scaled=cfg['use_scaled']
    )
    print(f"\n  {name}")
    print(f"    Best params : {grid.best_params_}")
    print(f"    CV AUC      : {grid.best_score_:.4f}")
    print(f"    Test AUC    : {results[name]['test_auc']:.4f}")

# =============================================================================
# STEP 7 — MODEL COMPARISON TABLE
# =============================================================================
print("\n" + "="*70)
print("STEP 7: MODEL COMPARISON")
print("="*70)

comparison_rows = []
for name, r in results.items():
    comparison_rows.append({
        'Model': name,
        'CV AUC': round(r['cv_auc'], 4),
        'Test AUC': round(r['test_auc'], 4),
        'Accuracy': round(r['accuracy'], 4),
        'Precision': round(r['precision'], 4),
        'Recall': round(r['recall'], 4),
        'F1': round(r['f1'], 4),
    })
comparison_df = pd.DataFrame(comparison_rows).sort_values('Test AUC', ascending=False).reset_index(drop=True)
print("\n" + comparison_df.to_string(index=False))
comparison_df.to_csv(os.path.join(OUT_DIR, 'model_comparison.csv'), index=False)

best_name = comparison_df.iloc[0]['Model']
best = results[best_name]
y_pred_best = best['y_pred']
print(f"\n>>> Best model: {best_name} (Test AUC = {best['test_auc']:.4f})")

print(f"\nClassification Report ({best_name}):\n{classification_report(y_test, y_pred_best)}")
cm = confusion_matrix(y_test, y_pred_best)
print(f"Confusion Matrix:\n{cm}")

# =============================================================================
# STEP 8 — FEATURE IMPORTANCE
# =============================================================================
print("\n" + "="*70)
print("STEP 8: FEATURE IMPORTANCE")
print("="*70)

feature_importance = {}
for name in ['Random Forest', 'Gradient Boosting']:
    fi = pd.Series(results[name]['model'].feature_importances_, index=feature_cols).sort_values(ascending=False)
    feature_importance[name] = fi
    print(f"\n{name}:")
    for feat, val in fi.items():
        bar = '#' * int(val * 200)
        print(f"  {feat:<25} {val:.4f}  {bar}")

# Logistic Regression coefficients (as a proxy for importance/direction)
lr_coefs = pd.Series(results['Logistic Regression']['model'].coef_[0], index=feature_cols).sort_values(key=abs, ascending=False)

# =============================================================================
# STEP 9 — VISUALIZATIONS
# =============================================================================
print("\n" + "="*70)
print("STEP 9: GENERATING VISUALIZATIONS")
print("="*70)

PALETTE = {'stay': '#2E86AB', 'churn': '#E63946'}

# --- 9.1 Churn distribution ---
fig, ax = plt.subplots(figsize=(6, 5))
counts = df['Churn'].value_counts().sort_index()
labels = ['Stayed', 'Churned']
colors = [PALETTE['stay'], PALETTE['churn']]
ax.bar(labels, counts.values, color=colors)
for i, v in enumerate(counts.values):
    ax.text(i, v + 30, f"{v}\n({v/len(df)*100:.1f}%)", ha='center', fontweight='bold')
ax.set_title('Customer Churn Distribution', fontsize=14, fontweight='bold')
ax.set_ylabel('Number of Customers')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '01_churn_distribution.png'))
plt.close()
print("  Saved: 01_churn_distribution.png")

# --- 9.2 Churn rate by categorical drivers ---
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
cat_plot_cols = ['ContractType', 'TechSupport', 'PaymentMethod', 'InternetService']
for ax, col in zip(axes.flat, cat_plot_cols):
    rates = df.groupby(col)['Churn'].mean().sort_values(ascending=False) * 100
    bars = ax.bar(rates.index.astype(str), rates.values, color=PALETTE['churn'], alpha=0.8)
    ax.set_title(f'Churn Rate by {col}', fontweight='bold')
    ax.set_ylabel('Churn Rate (%)')
    ax.tick_params(axis='x', rotation=25)
    for b, v in zip(bars, rates.values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, f"{v:.1f}%", ha='center', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '02_churn_by_category.png'))
plt.close()
print("  Saved: 02_churn_by_category.png")

# --- 9.3 Numeric feature distributions by churn ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
num_plot_cols = ['MonthlyCharges', 'Tenure', 'Age']
for ax, col in zip(axes, num_plot_cols):
    sns.kdeplot(data=df_clean[df_clean['Churn']==0], x=col, ax=ax, color=PALETTE['stay'], label='Stayed', fill=True, alpha=0.4)
    sns.kdeplot(data=df_clean[df_clean['Churn']==1], x=col, ax=ax, color=PALETTE['churn'], label='Churned', fill=True, alpha=0.4)
    ax.set_title(f'{col} Distribution by Churn', fontweight='bold')
    ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '03_numeric_distributions.png'))
plt.close()
print("  Saved: 03_numeric_distributions.png")

# --- 9.4 Model comparison bar chart ---
fig, ax = plt.subplots(figsize=(9, 5.5))
x = np.arange(len(comparison_df))
width = 0.18
metrics_to_plot = ['Test AUC', 'Accuracy', 'Precision', 'Recall']
colors_metrics = ['#2E86AB', '#6BAA75', '#F4A259', '#9D4EDD']
for i, m in enumerate(metrics_to_plot):
    ax.bar(x + i*width, comparison_df[m], width, label=m, color=colors_metrics[i])
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels(comparison_df['Model'])
ax.set_ylim(0, 1.05)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '04_model_comparison.png'))
plt.close()
print("  Saved: 04_model_comparison.png")

# --- 9.5 ROC curves ---
fig, ax = plt.subplots(figsize=(7, 6))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r['y_proba'])
    ax.plot(fpr, tpr, label=f"{name} (AUC={r['test_auc']:.3f})", linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, label='Random')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves — All Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '05_roc_curves.png'))
plt.close()
print("  Saved: 05_roc_curves.png")

# --- 9.6 Confusion matrix (best model) ---
fig, ax = plt.subplots(figsize=(6, 5.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
            xticklabels=['Predicted Stay', 'Predicted Churn'],
            yticklabels=['Actual Stay', 'Actual Churn'])
ax.set_title(f'Confusion Matrix — {best_name}', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '06_confusion_matrix.png'))
plt.close()
print("  Saved: 06_confusion_matrix.png")

# --- 9.7 Feature importance (best tree model) ---
tree_model_for_fi = 'Random Forest' if best_name != 'Gradient Boosting' else 'Gradient Boosting'
fi_to_plot = feature_importance[tree_model_for_fi] if tree_model_for_fi in feature_importance else feature_importance['Random Forest']
fig, ax = plt.subplots(figsize=(9, 6))
fi_sorted = fi_to_plot.sort_values()
ax.barh(fi_sorted.index, fi_sorted.values, color='#2E86AB')
ax.set_title(f'Feature Importance — {tree_model_for_fi}', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '07_feature_importance.png'))
plt.close()
print("  Saved: 07_feature_importance.png")

# --- 9.8 Precision-Recall curve (best model) ---
fig, ax = plt.subplots(figsize=(7, 6))
precisions, recalls, _ = precision_recall_curve(y_test, best['y_proba'])
ax.plot(recalls, precisions, color=PALETTE['churn'], linewidth=2)
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title(f'Precision-Recall Curve — {best_name}', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, '08_precision_recall.png'))
plt.close()
print("  Saved: 08_precision_recall.png")

# =============================================================================
# STEP 10 — MODEL PERSISTENCE
# =============================================================================
print("\n" + "="*70)
print("STEP 10: SAVING MODEL ARTIFACTS")
print("="*70)

joblib.dump(best['model'], os.path.join(OUT_DIR, 'best_model.pkl'))
joblib.dump(scaler, os.path.join(OUT_DIR, 'scaler.pkl'))
joblib.dump(encoders, os.path.join(OUT_DIR, 'label_encoders.pkl'))
with open(os.path.join(OUT_DIR, 'feature_columns.json'), 'w') as f:
    json.dump(feature_cols, f, indent=2)
print(f"  Saved: best_model.pkl ({best_name})")
print("  Saved: scaler.pkl, label_encoders.pkl, feature_columns.json")

# =============================================================================
# STEP 11 — SAVE SUMMARY DATA FOR REPORT
# =============================================================================
summary = {
    'n_customers': len(df),
    'churn_rate_pct': round(churn_rate_raw, 2),
    'data_quality_issues': {
        'missing_monthly_charges': int((df['MonthlyCharges']=='missing').sum()),
        'negative_total_charges': int((df['TotalCharges']<0).sum()),
        'age_non_numeric': int(pd.to_numeric(df['Age'], errors='coerce').isnull().sum()),
    },
    'impute_log': impute_log,
    'churn_by_group': churn_by_group,
    'best_model': best_name,
    'best_model_params': best['best_params'],
    'model_comparison': comparison_df.to_dict('records'),
    'classification_report': classification_report(y_test, y_pred_best, output_dict=True),
    'confusion_matrix': cm.tolist(),
    'top_features_rf': feature_importance['Random Forest'].head(5).round(4).to_dict(),
    'top_features_gb': feature_importance['Gradient Boosting'].head(5).round(4).to_dict(),
}
with open(os.path.join(OUT_DIR, 'summary.json'), 'w') as f:
    json.dump(summary, f, indent=2, default=str)

print("\n" + "="*70)
print("PIPELINE COMPLETE")
print("="*70)
print(f"All outputs saved to: {OUT_DIR}/")
