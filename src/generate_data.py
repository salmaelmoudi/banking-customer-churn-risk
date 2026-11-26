"""
generate_data.py — Synthetic Banking Dataset Generator
Generates 10,000 realistic banking clients with churn label & credit risk score.
"""
import numpy as np
import pandas as pd
from pathlib import Path

def generate_banking_data(n=10000, seed=42):
    rng = np.random.default_rng(seed)

    # Demographics
    age = rng.integers(18, 76, n)
    geography = rng.choice(['France', 'Germany', 'Spain'], n, p=[0.50, 0.25, 0.25])
    gender = rng.choice(['Male', 'Female'], n, p=[0.54, 0.46])

    # Financial features
    credit_score = np.clip(rng.normal(650, 100, n).astype(int), 300, 850)
    balance = np.where(
        rng.random(n) < 0.29,  # 29% have zero balance
        0.0,
        np.clip(rng.lognormal(10.5, 1.0, n), 0, 250000)
    )
    estimated_salary = np.clip(rng.normal(100000, 40000, n), 15000, 200000)
    num_products = rng.choice([1, 2, 3, 4], n, p=[0.50, 0.46, 0.028, 0.012])
    has_cr_card = rng.choice([0, 1], n, p=[0.29, 0.71])
    is_active_member = rng.choice([0, 1], n, p=[0.49, 0.51])
    tenure = rng.integers(0, 11, n)

    # Churn label — correlated with key features
    churn_logit = (
        -1.5                                              # intercept → ~20% base rate
        + 0.9  * (geography == 'Germany').astype(float)
        - 0.7  * is_active_member
        + 1.2  * (num_products > 2).astype(float)
        - 0.004 * (credit_score - 650)
        + 0.025 * (age - 40)
        - 0.4  * has_cr_card
        - 0.5  * (balance > 50000).astype(float)
        + rng.normal(0, 0.4, n)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    exited = (rng.random(n) < churn_prob).astype(int)

    # Credit risk score (0–1000, lower = riskier)
    risk_raw = (
        0.4 * (credit_score / 850)
        + 0.3 * np.clip(balance / 250000, 0, 1)
        + 0.15 * is_active_member
        + 0.1 * (1 - exited)
        + 0.05 * rng.random(n)
    )
    credit_risk_score = np.clip((risk_raw * 1000).astype(int), 0, 1000)
    credit_risk_label = pd.cut(
        credit_risk_score,
        bins=[0, 400, 650, 1000],
        labels=['High', 'Medium', 'Low']
    )

    df = pd.DataFrame({
        'customer_id': [f'C{i:05d}' for i in range(1, n + 1)],
        'age': age,
        'geography': geography,
        'gender': gender,
        'credit_score': credit_score,
        'tenure': tenure,
        'balance': balance.round(2),
        'num_products': num_products,
        'has_cr_card': has_cr_card,
        'is_active_member': is_active_member,
        'estimated_salary': estimated_salary.round(2),
        'exited': exited,
        'churn_probability': churn_prob.round(4),
        'credit_risk_score': credit_risk_score,
        'credit_risk_label': credit_risk_label,
    })
    return df


if __name__ == '__main__':
    out = Path(__file__).parent.parent / 'data' / 'raw'
    out.mkdir(parents=True, exist_ok=True)
    df = generate_banking_data()
    df.to_csv(out / 'banking_customers.csv', index=False)
    print(f"Generated {len(df):,} rows → data/raw/banking_customers.csv")
    print(f"Churn rate: {df['exited'].mean():.1%}")
    print(f"Risk distribution:\n{df['credit_risk_label'].value_counts()}")
