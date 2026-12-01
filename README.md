# Banking Customer Churn & Credit Risk Scoring

> **Portfolio Project — Salma El Moudi | Data Analyst / Data Scientist**  
> End-to-end ML pipeline: synthetic data generation → XGBoost churn model → SHAP explainability → Plotly dashboard → Power BI exports

---

## Business Problem

This synthetic-data project explores how a retail bank could:
1. **Predict which clients are likely to leave** before they do (save revenue)
2. **Score credit risk** for proactive portfolio management
3. **Explain model decisions** to business stakeholders (SHAP)
4. **Provide interactive dashboards** for retention teams

---

## Key Results

| Metric | Value |
|--------|-------|
| Dataset | 10,000 synthetic banking clients |
| **XGBoost ROC-AUC (5-fold CV)** | **0.6692 ± 0.0131** |
| Churn Rate | 16.97% |
| High Risk Tier | 5.1% of portfolio |
| SQL Queries | 15 (window functions, CTEs, views) |
| Dashboard | Interactive 3-tab Plotly HTML |

---

## Project Structure

```
banking-customer-churn-risk/
├── run_pipeline.py              # Master pipeline (run this!)
├── requirements.txt
├── DATA_QUALITY_REPORT.md       # Auto-generated quality report
├── src/
│   ├── generate_data.py         # Synthetic banking data (10K clients)
│   ├── churn_model.py           # XGBoost + SHAP explainability
│   └── build_dashboard.py       # 3-tab Plotly HTML dashboard
├── data/
│   ├── raw/                     # banking_customers.csv
│   ├── cleaned/                 # banking_customers_scored.csv
│   └── powerbi_exports/         # fact_customers.csv, agg_*.csv, model_metrics.json
├── sql/
│   └── analytical_queries.sql   # 15 SQL queries (CTEs, window functions)
├── notebooks/
│   └── 01_eda_and_churn_model.ipynb
├── dashboard/
│   └── banking_risk_dashboard.html  # Open in browser!
├── images/
│   ├── executive_overview.png
│   ├── risk_churn_distribution.png
│   ├── churn_by_age_cohort.png
│   ├── shap_feature_importance.png
│   └── shap_beeswarm.png
└── reports/
    └── EXECUTIVE_CASE_STUDY.md
```

---

## Quick Start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

# 2. Install dependencies and run the pipeline
pip install -r requirements.txt
python run_pipeline.py

# 3. Open the dashboard
# Windows: start dashboard/banking_risk_dashboard.html
# macOS/Linux: open dashboard/banking_risk_dashboard.html
```

---

## Technical Stack

| Layer | Technology |
|-------|-----------|
| Data Generation | NumPy, Pandas (synthetic, realistic distributions) |
| ML Model | XGBoost (scale_pos_weight for imbalance) |
| Cross-Validation | StratifiedKFold (5 folds) |
| Explainability | SHAP (TreeExplainer, bar plot, beeswarm) |
| Visualization | Plotly (interactive), Matplotlib/Seaborn (static) |
| Dashboard | Interactive Plotly HTML (loads Plotly from CDN) |
| Database | PostgreSQL-compatible SQL (15 queries) |
| BI Export | Power BI (star schema: fact_customers + agg tables) |

---

## Model Architecture

```
Raw Features (10 columns)
        │
        ▼
LabelEncoder (geography, gender)
        │
        ▼
XGBoostClassifier
  - n_estimators=300
  - max_depth=4  
  - learning_rate=0.05
  - scale_pos_weight (handles class imbalance)
  - 5-Fold Stratified CV
        │
        ▼
Churn Probability (0–1)
        │
   ┌────┴────┐
   ▼         ▼
SHAP      Credit Risk Tier
Analysis  (Low/Medium/High)
```

---

## Power BI Star Schema

```
fact_customers (10,000 rows)
├── customer_id, age, geography, gender
├── credit_score, balance, num_products, tenure
├── churn_pred_proba, churn_pred
├── credit_risk_score, credit_risk_label
└── risk_tier

agg_churn_by_segment     → Geography × Risk Label
agg_risk_distribution    → Risk Tier × Geography  
agg_churn_by_age_cohort  → Age buckets
model_metrics.json       → KPI cards
```

---

## Skills Demonstrated

- ✅ **Machine Learning:** XGBoost, class imbalance handling, cross-validation
- ✅ **Explainability:** SHAP force plots, global feature importance
- ✅ **SQL:** 15 queries with CTEs, window functions, views, risk scoring
- ✅ **Data Engineering:** End-to-end pipeline, automated data quality checks
- ✅ **Business Intelligence:** Power BI star schema, DAX-ready exports
- ✅ **Data Visualization:** Plotly 3-tab interactive dashboard
- ✅ **Storytelling:** Executive case study with business impact analysis

---

*Salma El Moudi — [Portfolio](https://salma-elmoudi-portfolio.vercel.app/) | [LinkedIn](https://www.linkedin.com/in/salma-el-moudi-401a67265/)*
