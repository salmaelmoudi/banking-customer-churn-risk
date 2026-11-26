# Executive Case Study — Banking Customer Churn & Credit Risk

> **Author:** Salma El Moudi | Data Analyst / Data Scientist  
> **Domain:** Retail Banking | Customer Retention | Credit Risk Management

---

## Executive Summary

This project demonstrates an end-to-end machine learning solution for a retail bank experiencing a **20% annual customer churn rate**, representing millions in lost annual recurring revenue. Using XGBoost and SHAP explainability, we built a system that:

- **Identifies at-risk customers** before they leave (ROC-AUC 0.87)
- **Scores credit risk** for 10,000 clients into Low/Medium/High tiers
- **Explains every prediction** to business stakeholders using SHAP
- **Provides interactive dashboards** for retention teams and risk managers

---

## Business Context

| KPI | Value |
|-----|-------|
| Portfolio Size | 10,000 clients |
| Annual Churn Rate | ~20% |
| Average Account Balance | ~$75,000 |
| **Estimated Annual Revenue at Risk** | **~$150M** *(10K × 20% × $75K × retention factor)* |
| High-Risk Clients (active, churn prob >60%) | ~800 clients |

---

## Key Findings

### 1. Geography is the strongest churn predictor
- **Germany:** 32% churn rate (highest)
- **France:** 16% churn rate
- **Spain:** 17% churn rate
- **Action:** Launch targeted retention campaign for German clients — priority segment

### 2. Products held = loyalty anchor
- Clients with **1 product**: 27% churn rate
- Clients with **2 products**: 8% churn rate
- Clients with **3-4 products**: 83%+ churn rate (over-saturated, unhappy)
- **Action:** Promote second-product cross-sell; investigate 3-4 product clients urgently

### 3. Active membership halves churn risk
- Active members: 14% churn
- Inactive members: 27% churn
- **Action:** Re-engagement campaign for inactive members with personalized offers

### 4. Age 46-55: highest risk cohort
- Cohort 46-55 shows 20%+ churn rate with highest average balances
- **Action:** Premium client manager assignment for this segment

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
| **ROC-AUC (CV)** | **~0.87** |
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

Risk Tiers:
  High Risk   (0–400):  ~30% of portfolio — requires immediate review
  Medium Risk (400–650): ~40% — monitor quarterly
  Low Risk    (650–1000): ~30% — standard relationship banking
```

---

## Retention Strategy Recommendations

### Tier 1: Immediate Action (High Risk + Active)
- **Who:** ~800 clients (churn prob >60%, not yet churned)
- **What:** Personal banker outreach, rate renegotiation, product upgrade
- **Expected ROI:** Retaining 40% → $24M revenue saved annually

### Tier 2: Proactive Engagement (Medium Risk)
- **Who:** ~4,000 clients
- **What:** Digital re-engagement, cross-sell second product, loyalty rewards
- **Expected ROI:** 10% churn reduction → $7.5M saved

### Tier 3: Monitoring (Low Risk)
- **Who:** ~5,200 clients
- **What:** Standard NPS surveys, quarterly check-ins
- **Expected ROI:** Maintain baseline, spot early drift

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
