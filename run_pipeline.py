"""
run_pipeline.py — Master Pipeline: Banking Customer Churn & Credit Risk Scoring
Run: python run_pipeline.py
"""
import sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from pathlib import Path
ROOT = Path(__file__).parent

def step(msg):
    print(f"\n{'='*60}")
    print(f"  {msg}")
    print(f"{'='*60}")

# ── STEP 1: Generate synthetic banking data ──────────────────
step("STEP 1/5 — Generating synthetic banking data (10,000 clients)")
import src.generate_data as gen
df_raw = gen.generate_banking_data(n=10000, seed=42)
out_raw = ROOT / 'data' / 'raw'
out_raw.mkdir(parents=True, exist_ok=True)
df_raw.to_csv(out_raw / 'banking_customers.csv', index=False)
print(f"  Rows generated : {len(df_raw):,}")
print(f"  Churn rate     : {df_raw['exited'].mean():.1%}")
print(f"  Risk High/Med/Low: {(df_raw['credit_risk_label']=='High').sum()} / "
      f"{(df_raw['credit_risk_label']=='Medium').sum()} / "
      f"{(df_raw['credit_risk_label']=='Low').sum()}")

# ── STEP 2: Data Quality Report ──────────────────────────────
step("STEP 2/5 — Data Quality Checks")
import pandas as pd
df = pd.read_csv(out_raw / 'banking_customers.csv')
nulls = df.isnull().sum()
print(f"  Nulls: {nulls[nulls > 0].to_dict() or 'None'}")
print(f"  Shape: {df.shape}")
print(f"  Balance zeros: {(df['balance'] == 0).sum()} ({(df['balance']==0).mean():.1%})")
print(f"  Duplicates: {df.duplicated().sum()}")

report_path = ROOT / 'DATA_QUALITY_REPORT.md'
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(f"""# Data Quality Report — Banking Churn & Credit Risk

## Dataset Overview
- **Source:** Synthetic data (realistic distributions)
- **Rows:** {len(df):,}
- **Features:** {df.shape[1]}
- **Churn rate:** {df['exited'].mean():.1%} (class imbalance handled via scale_pos_weight)

## Missing Values
{nulls[nulls > 0].to_string() if nulls[nulls > 0].any() else 'No missing values detected.'}

## Outlier Analysis
- Balance: min={df['balance'].min():.0f}, max={df['balance'].max():.0f}, {(df['balance']==0).mean():.1%} zero-balance accounts
- Credit Score: min={df['credit_score'].min()}, max={df['credit_score'].max()}, mean={df['credit_score'].mean():.0f}
- Age: min={df['age'].min()}, max={df['age'].max()}, mean={df['age'].mean():.1f}
- Salary: min={df['estimated_salary'].min():.0f}, max={df['estimated_salary'].max():.0f}

## Class Distribution
- Exited (Churn): {df['exited'].sum():,} ({df['exited'].mean():.1%})
- Retained: {(df['exited']==0).sum():,} ({(df['exited']==0).mean():.1%})
- **Strategy:** XGBoost `scale_pos_weight` = {(df['exited']==0).sum()}/{df['exited'].sum()} ≈ {(df['exited']==0).sum()/df['exited'].sum():.1f}

## Geography Distribution
{df['geography'].value_counts().to_string()}

## Credit Risk Distribution
{df['credit_risk_label'].value_counts().to_string()}

## Decisions
- Zero-balance accounts kept (legitimate banking behavior)
- No imputation needed (no nulls)
- Duplicates: none
- Encoding: LabelEncoder for geography/gender (tree-based model, no need for one-hot)
""")
print(f"  DATA_QUALITY_REPORT.md written.")

# ── STEP 3: Train XGBoost + SHAP ────────────────────────────
step("STEP 3/5 — XGBoost Churn Model + SHAP Explainability")
import src.churn_model as cm
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap

images_dir = ROOT / 'images'
images_dir.mkdir(exist_ok=True)
powerbi_dir = ROOT / 'data' / 'powerbi_exports'

X, y, features = cm.preprocess(df)
model, scores = cm.train_xgboost(X, y)
y_pred_proba = model.predict_proba(X)[:, 1]
final_auc = roc_auc_score(y, y_pred_proba)
print(f"  Final ROC-AUC (full data): {final_auc:.4f}")

shap_vals = cm.compute_shap(model, X, features, images_dir)
df_scored = cm.add_risk_tier(df, model, X)
df_scored = cm.save_powerbi_exports(df_scored, features, scores, powerbi_dir)

cleaned_dir = ROOT / 'data' / 'cleaned'
cleaned_dir.mkdir(parents=True, exist_ok=True)
df_scored.to_csv(cleaned_dir / 'banking_customers_scored.csv', index=False)
print(f"  Scored dataset saved: {len(df_scored):,} rows")

# ── STEP 4: Generate static charts ──────────────────────────
step("STEP 4/5 — Generating Executive Charts")

# Chart 1: Churn rate by geography + products
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Banking Customer Intelligence — Executive Overview', fontsize=14, fontweight='bold')

geo_churn = df_scored.groupby('geography')['exited'].mean().sort_values(ascending=False)
axes[0].bar(geo_churn.index, geo_churn.values * 100,
            color=['#ea4335','#fbbc04','#1a73e8'], edgecolor='white', linewidth=1.5)
axes[0].set_title('Churn Rate by Geography (%)', fontweight='bold')
axes[0].set_ylabel('Churn Rate (%)')
for i, v in enumerate(geo_churn.values):
    axes[0].text(i, v * 100 + 0.3, f'{v:.1%}', ha='center', fontweight='bold')
axes[0].set_ylim(0, geo_churn.max() * 120)

prod_churn = df_scored.groupby('num_products')['exited'].mean()
axes[1].plot(prod_churn.index, prod_churn.values * 100, 'o-',
             color='#1a73e8', linewidth=2.5, markersize=10, markerfacecolor='white', markeredgewidth=2.5)
axes[1].set_title('Churn Rate by Number of Products (%)', fontweight='bold')
axes[1].set_xlabel('Number of Products')
axes[1].set_ylabel('Churn Rate (%)')
axes[1].fill_between(prod_churn.index, prod_churn.values * 100, alpha=0.1, color='#1a73e8')
plt.tight_layout()
plt.savefig(images_dir / 'executive_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved executive_overview.png")

# Chart 2: Risk distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Credit Risk & Churn Probability Distribution', fontsize=14, fontweight='bold')

risk_counts = df_scored['risk_tier'].value_counts()
colors_risk = {'High Risk': '#ea4335', 'Medium Risk': '#fbbc04', 'Low Risk': '#34a853'}
axes[0].pie(risk_counts.values, labels=risk_counts.index,
            colors=[colors_risk.get(k, '#888') for k in risk_counts.index],
            autopct='%1.1f%%', startangle=90, pctdistance=0.85)
axes[0].set_title('Risk Tier Distribution', fontweight='bold')

axes[1].hist(df_scored[df_scored['exited']==0]['churn_pred_proba'], bins=40,
             alpha=0.7, color='#1a73e8', label='Retained')
axes[1].hist(df_scored[df_scored['exited']==1]['churn_pred_proba'], bins=40,
             alpha=0.7, color='#ea4335', label='Churned')
axes[1].set_title('Churn Probability Distribution', fontweight='bold')
axes[1].set_xlabel('Predicted Churn Probability')
axes[1].set_ylabel('Count')
axes[1].legend()
plt.tight_layout()
plt.savefig(images_dir / 'risk_churn_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved risk_churn_distribution.png")

# Chart 3: Age cohort
fig, ax = plt.subplots(figsize=(10, 5))
df_scored['age_cohort'] = pd.cut(df_scored['age'], bins=[17,25,35,45,55,75],
                                   labels=['18-25','26-35','36-45','46-55','56+'])
age_churn = df_scored.groupby('age_cohort')['exited'].mean() * 100
bars = ax.bar(age_churn.index, age_churn.values,
              color=['#1a73e8','#34a853','#fbbc04','#ea4335','#9c27b0'],
              edgecolor='white', linewidth=1.5)
ax.set_title('Churn Rate by Age Cohort (%)', fontsize=14, fontweight='bold')
ax.set_xlabel('Age Cohort')
ax.set_ylabel('Churn Rate (%)')
for bar, val in zip(bars, age_churn.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig(images_dir / 'churn_by_age_cohort.png', dpi=150, bbox_inches='tight')
plt.close()
print("  Saved churn_by_age_cohort.png")

# ── STEP 5: Build Plotly Dashboard ──────────────────────────
step("STEP 5/5 — Building Plotly HTML Dashboard")
import src.build_dashboard as bd
df_dash, metrics = bd.load_data()
dash_path = bd.build_dashboard(df_dash, metrics)

# ── SUMMARY ─────────────────────────────────────────────────
step("PIPELINE COMPLETE")
import json
with open(powerbi_dir / 'model_metrics.json', encoding='utf-8') as f:
    m = json.load(f)
print(f"""
  Model     : {m['model']}
  ROC-AUC   : {m['cv_roc_auc_mean']:.4f} ± {m['cv_roc_auc_std']:.4f}
  Clients   : {m['total_clients']:,}
  Churned   : {m['churned_clients']:,} ({m['churn_rate']:.1%})
  
  Outputs:
    data/raw/            banking_customers.csv
    data/cleaned/        banking_customers_scored.csv
    data/powerbi_exports/ 4 CSVs + model_metrics.json
    images/              3 charts + 2 SHAP plots
    dashboard/           banking_risk_dashboard.html
    DATA_QUALITY_REPORT.md
""")
