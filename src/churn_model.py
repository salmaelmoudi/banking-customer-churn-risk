"""
churn_model.py — XGBoost Churn Model + SHAP Explainability + Credit Risk Scoring
"""
import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).parent.parent

def load_data():
    df = pd.read_csv(ROOT / 'data' / 'raw' / 'banking_customers.csv')
    return df

def preprocess(df):
    df = df.copy()
    le_geo = LabelEncoder()
    le_gen = LabelEncoder()
    df['geography_enc'] = le_geo.fit_transform(df['geography'])
    df['gender_enc'] = le_gen.fit_transform(df['gender'])
    features = ['credit_score', 'age', 'tenure', 'balance', 'num_products',
                'has_cr_card', 'is_active_member', 'estimated_salary',
                'geography_enc', 'gender_enc']
    X = df[features]
    y = df['exited']
    return X, y, features

def train_xgboost(X, y):
    # scale_pos_weight for class imbalance
    neg, pos = (y == 0).sum(), (y == 1).sum()
    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=neg/pos,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        verbosity=0
    )
    # 5-fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
    print(f"5-Fold CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")
    model.fit(X, y)
    return model, scores

def compute_shap(model, X, features, images_dir):
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # SHAP bar plot (mean absolute)
    fig, ax = plt.subplots(figsize=(8, 5))
    shap.summary_plot(shap_values, X, feature_names=features, plot_type='bar',
                      show=False, max_display=10)
    plt.title('SHAP Feature Importance — Churn Model', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(images_dir / 'shap_feature_importance.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved shap_feature_importance.png")

    # SHAP beeswarm
    fig, ax = plt.subplots(figsize=(9, 5))
    shap.summary_plot(shap_values, X, feature_names=features, show=False, max_display=10)
    plt.title('SHAP Beeswarm — Churn Impact', fontsize=13, fontweight='bold', pad=12)
    plt.tight_layout()
    plt.savefig(images_dir / 'shap_beeswarm.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("  Saved shap_beeswarm.png")
    return shap_values

def add_risk_tier(df, model, X):
    df = df.copy()
    df['churn_pred_proba'] = model.predict_proba(X)[:, 1]
    df['churn_pred'] = (df['churn_pred_proba'] >= 0.5).astype(int)
    # Risk tier: combination of credit_risk_score and churn probability
    df['risk_composite'] = 0.6 * df['credit_risk_score'] / 1000 + 0.4 * (1 - df['churn_pred_proba'])
    df['risk_tier'] = pd.cut(
        df['risk_composite'],
        bins=[0, 0.33, 0.66, 1.01],
        labels=['High Risk', 'Medium Risk', 'Low Risk']
    )
    return df

def save_powerbi_exports(df, features, scores, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fact table
    fact_cols = ['customer_id', 'age', 'geography', 'gender', 'credit_score', 'tenure',
                 'balance', 'num_products', 'has_cr_card', 'is_active_member',
                 'estimated_salary', 'exited', 'churn_pred_proba', 'churn_pred',
                 'credit_risk_score', 'credit_risk_label', 'risk_tier']
    df[fact_cols].to_csv(out_dir / 'fact_customers.csv', index=False)

    # Churn by segment
    agg1 = df.groupby(['geography', 'credit_risk_label']).agg(
        total_clients=('customer_id', 'count'),
        churned=('exited', 'sum'),
        avg_balance=('balance', 'mean'),
        avg_credit_score=('credit_score', 'mean')
    ).reset_index()
    agg1['churn_rate'] = (agg1['churned'] / agg1['total_clients']).round(4)
    agg1.to_csv(out_dir / 'agg_churn_by_segment.csv', index=False)

    # Risk distribution
    agg2 = df.groupby(['risk_tier', 'geography']).agg(
        clients=('customer_id', 'count'),
        avg_churn_proba=('churn_pred_proba', 'mean'),
        avg_credit_risk=('credit_risk_score', 'mean')
    ).reset_index()
    agg2.to_csv(out_dir / 'agg_risk_distribution.csv', index=False)

    # Age cohort churn
    df['age_cohort'] = pd.cut(df['age'], bins=[17,25,35,45,55,75],
                               labels=['18-25','26-35','36-45','46-55','56+'])
    agg3 = df.groupby('age_cohort').agg(
        clients=('customer_id', 'count'),
        churned=('exited', 'sum'),
        avg_balance=('balance', 'mean')
    ).reset_index()
    agg3['churn_rate'] = (agg3['churned'] / agg3['clients']).round(4)
    agg3.to_csv(out_dir / 'agg_churn_by_age_cohort.csv', index=False)

    # Model metrics
    metrics = {
        'model': 'XGBoost',
        'cv_roc_auc_mean': round(float(scores.mean()), 4),
        'cv_roc_auc_std': round(float(scores.std()), 4),
        'n_estimators': 300,
        'features': features,
        'total_clients': int(len(df)),
        'churned_clients': int(df['exited'].sum()),
        'churn_rate': round(float(df['exited'].mean()), 4)
    }
    with open(out_dir / 'model_metrics.json', 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"Power BI exports saved to {out_dir}")
    return df


if __name__ == '__main__':
    images_dir = ROOT / 'images'
    images_dir.mkdir(exist_ok=True)
    powerbi_dir = ROOT / 'data' / 'powerbi_exports'

    df = load_data()
    X, y, features = preprocess(df)
    model, scores = train_xgboost(X, y)

    # Final metrics
    y_pred_proba = model.predict_proba(X)[:, 1]
    final_auc = roc_auc_score(y, y_pred_proba)
    print(f"Full-data ROC-AUC: {final_auc:.4f}")

    shap_vals = compute_shap(model, X, features, images_dir)
    df_full = add_risk_tier(df, model, X)
    df_full = save_powerbi_exports(df_full, features, scores, powerbi_dir)

    # Save cleaned data
    cleaned_dir = ROOT / 'data' / 'cleaned'
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    df_full.to_csv(cleaned_dir / 'banking_customers_scored.csv', index=False)
    print("Done. Cleaned + scored data saved.")
