"""Generate a synthetic, deliberately messy customer-churn dataset (reproducible)."""
import numpy as np, pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
n = 1000
cities = ["Mumbai", "Delhi", "Bengaluru", "Chennai", "Kolkata", "Pune"]
age = rng.integers(18, 70, n).astype(float)
income = np.round(rng.normal(55000, 18000, n).clip(15000, None), 0)
tenure = rng.integers(1, 72, n).astype(float)
monthly = np.round(20 + 0.0004 * income + rng.normal(0, 8, n), 2)
spend = np.round(monthly * tenure * rng.uniform(0.8, 1.2, n), 2)
tickets = rng.poisson(2, n).astype(float)
df = pd.DataFrame({
    "customer_id": np.arange(1001, 1001 + n),
    "age": age,
    "gender": rng.choice(["Male", "Female"], n),
    "city": rng.choice(cities, n),
    "annual_income": income,
    "tenure_months": tenure,
    "monthly_charges": monthly,
    "total_spend": spend,
    "support_tickets": tickets,
    "contract_type": rng.choice(["Month-to-month", "One year", "Two year"], n, p=[.55, .25, .2]),
    "payment_method": rng.choice(["Credit Card", "Debit Card", "UPI", "Net Banking"], n),
    "internet_service": rng.choice(["DSL", "Fiber", "None"], n, p=[.35, .45, .2]),
    "constant_col": "ACTIVE",                      # zero-variance feature
})
# churn depends on features
p = 1 / (1 + np.exp(-(0.8 - 0.04 * tenure + 0.25 * tickets - 0.6 * (df.contract_type != "Month-to-month"))))
df["churn"] = np.where(rng.random(n) < p, "Yes", "No")
df["random_noise_id"] = rng.integers(0, 10**6, n)  # irrelevant feature

# ---- inject mess ----
for col, frac in [("age", .06), ("annual_income", .08), ("tenure_months", .03),
                  ("support_tickets", .05), ("gender", .04), ("city", .05), ("internet_service", .04)]:
    df.loc[rng.choice(n, int(n * frac), replace=False), col] = np.nan
df.loc[rng.choice(n, 12, replace=False), "annual_income"] = rng.choice([400000, 650000, 900000], 12)  # outliers
df.loc[rng.choice(n, 5, replace=False), "age"] = [150, 0, -5, 120, 999]                                # invalid ages
df.loc[rng.choice(n, 40, replace=False), "city"] = "  mumbai "                                         # inconsistent text
df.loc[rng.choice(n, 30, replace=False), "gender"] = "male"
df.loc[rng.choice(n, 25, replace=False), "contract_type"] = "MONTH-TO-MONTH"
df["total_spend"] = df["total_spend"].astype(object)
df.loc[rng.choice(n, 20, replace=False), "total_spend"] = "N/A"                                         # wrong dtype
df = pd.concat([df, df.sample(25, random_state=1)], ignore_index=True)                                  # duplicates
df = df.sample(frac=1, random_state=7).reset_index(drop=True)
out = Path(__file__).resolve().parents[1] / "data/raw/customer_churn_raw.csv"
df.to_csv(out, index=False)
print("saved", out, df.shape)
