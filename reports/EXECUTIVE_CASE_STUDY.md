# Executive Case Study — Banking Customer Churn & Credit Risk

> **Author:** Salma El Moudi | Data Analyst / Data Scientist  
> **Domain:** Retail Banking | Customer Retention | Credit Risk Management

---

## Executive Summary

This project demonstrates an end-to-end machine learning workflow on **synthetic banking data**. The results are illustrative and do not describe a real bank or quantify actual financial impact. Using XGBoost and SHAP explainability, the project:

- **Scores churn risk** for 10,000 synthetic clients (5-fold CV ROC-AUC 0.6692 ± 0.0131)
- **Scores credit risk** for 10,000 clients into Low/Medium/High tiers
- **Explains every prediction** to business stakeholders using SHAP
- **Provides interactive dashboards** for retention teams and risk managers

---

## Business Context

| KPI | Value |
|-----|-------|
| Portfolio Size | 10,000 clients |
| Churn Rate in Synthetic Dataset | 16.97% |
| Churn Model ROC-AUC (5-fold CV) | 0.6692 ± 0.0131 |
| Credit Risk Tier — High | 5.1% |
| Credit Risk Tier — Medium | 71.6% |
| Credit Risk Tier — Low | 23.3% |

---

## Key Findings

### 1. Geography is the strongest churn predictor
- **Germany:** 25.8% churn rate (highest in this synthetic sample)
- **France:** 13.9% churn rate
- **Spain:** 13.7% churn rate
- **Analysis:** Geography is associated with different churn rates in this synthetic sample; this is not evidence of causation.

### 2. Products held = loyalty anchor
- Churn varies by number of products in this synthetic sample; refer to the dashboard for the plotted rates.
- These observational patterns are descriptive and should not be treated as causal recommendations.

### 3. Active membership is an important model feature
- SHAP analysis highlights active-member status among the churn model's strongest features.
- The relationship is descriptive; it does not establish that changing membership status would reduce churn.

### 4. Churn varies across age cohorts
- The 56+ cohort has the highest observed churn rate (23.1%); the 46-55 cohort is 16.9%.
- These are descriptive rates from synthetic data, not predictions of real customer behavior.

### 5. Credit Score has non-linear impact
- Below 500: extreme churn risk
- 500-700: moderate, manageable
- Above 700: loyal, low risk

---

## Model Performance

| Metric | Value |
|--------|-------|
| Algorithm | XGBoost Classifier |
| Cross-Validation | 5-Fold Stratified |
| **ROC-AUC (CV)** | **0.6692 ± 0.0131** |
| Class Imbalance Strategy | scale_pos_weight ≈ 4.0 |
| Features | 10 (demographics + financial behavior) |
| Top 3 SHAP Features | Age, Num Products, Geography |

### Why XGBoost?
- Handles mixed feature types natively
- Robust to class imbalance with `scale_pos_weight`
- Fast to train, interpretable with SHAP
- Production-ready with low latency inference

---

## Credit Risk Scoring Framework

```
Credit Risk Score (0–1000):
  = 40% × (credit_score / 850)          → Creditworthiness
  + 30% × (balance / 250,000)           → Financial health
  + 15% × is_active_member              → Engagement
  + 10% × (1 - churn_probability)       → Stability
  + 5%  × noise                         → Diversification

Risk Tiers (observed in the generated sample):
  High Risk   :  5.1%
  Medium Risk : 71.6%
  Low Risk    : 23.3%
```

---

## Retention Strategy Recommendations

### Tier 1: Review high-risk profiles
- **Who:** Clients assigned to the high-risk tier by the illustrative model
- **What:** Review model explanations and validate any proposed intervention with real-world data

### Tier 2: Evaluate retention strategies
- **Who:** Clients assigned to the medium-risk tier
- **What:** Test engagement strategies in a controlled setting before deployment

### Tier 3: Monitor model quality
- **Who:** Clients assigned to the low-risk tier
- **What:** Track data quality, calibration, and performance drift before operational use

---

## Dashboard Features

| Tab | Content |
|-----|---------|
| Executive KPIs | Total clients, churn rate, avg balance, high-risk count |
| Churn Analysis | Age distribution, geography heatmap, balance vs churn scatter |
| Credit Risk & Model | Risk tier pie, credit score box plots, ROC-AUC gauge |

---

## Technical Deliverables

| Deliverable | Description |
|-------------|-------------|
| `run_pipeline.py` | One-command full pipeline execution |
| `data/powerbi_exports/` | Star schema CSVs for Power BI |
| `dashboard/banking_risk_dashboard.html` | Standalone 3-tab Plotly dashboard |
| `sql/analytical_queries.sql` | 15 SQL queries with CTEs, windows, views |
| `images/shap_*.png` | SHAP explainability charts for stakeholders |

---

*This project is part of Salma El Moudi's Data Analyst/Scientist portfolio.*  
*All data is synthetic and generated for demonstration purposes.*
