# Data Quality Report — Banking Churn & Credit Risk

## Dataset Overview
- **Source:** Synthetic data (realistic distributions)
- **Rows:** 10,000
- **Features:** 15
- **Churn rate:** 17.0% (class imbalance handled via scale_pos_weight)

## Missing Values
No missing values detected.

## Outlier Analysis
- Balance: min=0, max=250000, 28.9% zero-balance accounts
- Credit Score: min=300, max=850, mean=650
- Age: min=18, max=75, mean=46.3
- Salary: min=15000, max=200000

## Class Distribution
- Exited (Churn): 1,697 (17.0%)
- Retained: 8,303 (83.0%)
- **Strategy:** XGBoost `scale_pos_weight` = 8303/1697 ≈ 4.9

## Geography Distribution
geography
France     4948
Germany    2609
Spain      2443

## Credit Risk Distribution
credit_risk_label
Medium    7061
Low       1624
High      1315

## Decisions
- Zero-balance accounts kept (legitimate banking behavior)
- No imputation needed (no nulls)
- Duplicates: none
- Encoding: LabelEncoder for geography/gender (tree-based model, no need for one-hot)
