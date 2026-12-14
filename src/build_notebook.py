import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Week 1 – Python for Machine Learning & Data Preprocessing
**Dataset:** Synthetic customer-churn data (`data/raw/customer_churn_raw.csv`, 1,025 rows × 15 columns), deliberately seeded with real-world problems: missing values, duplicates, outliers, invalid values, inconsistent text, wrong data types, and useless features.

**Goal:** Clean and preprocess the dataset so it is ready for a machine-learning model, documenting every step (what was found → what was done → why).

| Step | Topic |
|---|---|
| 0 | Python / NumPy / ML fundamentals |
| 1 | Data loading |
| 2 | Initial inspection |
| 3 | Data cleaning (duplicates, text, types, invalid values) |
| 4 | Missing-value handling |
| 5 | Outlier handling |
| 6 | Exploratory data analysis |
| 7 | Feature selection |
| 8 | Encoding categorical variables |
| 9 | Train/test split & normalization |
| 10 | Sanity-check model & export |
""")

md("""
## Step 0 – Fundamentals: Machine Learning, Python, NumPy, Pandas
**Machine learning** = learning a function *f(features) → target* from data. In this project:
- **Features (X):** age, income, tenure, charges, contract type, …
- **Target (y):** `churn` (Yes/No) → a **supervised classification** problem.
- Models only understand **clean, numeric, comparably-scaled** input, so ~80% of real ML work is preprocessing — this week's topic.

Quick NumPy/Pandas warm-up (vectorised operations instead of Python loops):
""")
code("""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from IPython.display import display
import warnings; warnings.filterwarnings("ignore")

sns.set_theme(style="whitegrid")
FIG = Path("../figures"); FIG.mkdir(exist_ok=True)
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG / name, dpi=130); plt.show()

# --- NumPy basics ---
a = np.array([10, 20, 30, 40])
print("array:", a, "| mean:", a.mean(), "| std:", a.std().round(2))
print("vectorised a*2 + 1 :", a * 2 + 1)
print("boolean mask a>15  :", a[a > 15])
m = np.arange(6).reshape(2, 3)
print("2x3 matrix:\\n", m, "\\nshape:", m.shape, "| column sums:", m.sum(axis=0))

# --- Pandas basics ---
toy = pd.DataFrame({"name": ["A", "B", "C"], "score": [70, np.nan, 90]})
print("\\nmissing per column:\\n", toy.isna().sum())
print("fill NaN with mean:", toy["score"].fillna(toy["score"].mean()).tolist())
""")

md("""
## Step 1 – Data Loading
Load the CSV with `pd.read_csv`. **Gotcha:** by default pandas converts the text `"None"` to NaN – but here `internet_service = "None"` is a valid category, so default NA parsing is switched off. Keep an untouched copy of the raw data (`raw`) and do all work on `df`, so the original is never modified.
""")
code("""
# NOTE: the category "None" (= no internet service) is a REAL value, but pandas treats the
# string "None" as missing by default. keep_default_na=False + explicit na_values avoids that trap.
raw = pd.read_csv("../data/raw/customer_churn_raw.csv", keep_default_na=False,
                  na_values=["", "NaN", "nan", "NULL"])
df = raw.copy()
print("Shape:", df.shape)
display(df.head())
""")

md("""
## Step 2 – Initial Inspection
Before changing anything, understand the data: types, summary statistics, missing counts, duplicates, and category values.
""")
code("""
df.info()
print("\\nDuplicate rows:", df.duplicated().sum())
print("Duplicate customer_ids:", df["customer_id"].duplicated().sum())
display(df.describe().T.round(2))
""")
code("""
for c in ["gender", "city", "contract_type", "payment_method", "internet_service", "churn", "constant_col"]:
    print(f"--- {c} ---"); print(df[c].value_counts(dropna=False).to_dict())
""")
md("""
**Problems identified**

| # | Issue | Evidence |
|---|---|---|
| 1 | Duplicate rows | 25 exact duplicates |
| 2 | Wrong dtype | `total_spend` is `object` because of `"N/A"` strings |
| 3 | Inconsistent text | `"  mumbai "`, `"male"`, `"MONTH-TO-MONTH"` |
| 4 | Invalid values | `age` min is negative / max is 999 |
| 5 | Missing values | age, income, tenure, tickets, gender, city, internet_service |
| 6 | Outliers | `annual_income` up to 900,000 |
| 7 | Useless features | `constant_col` (one value), `random_noise_id`, `customer_id` |
""")

md("""
## Step 3 – Data Cleaning
### 3.1 Remove duplicate rows
Duplicates over-weight some customers and can leak between train and test sets.
""")
code("""
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Rows: {before} -> {len(df)}  (removed {before - len(df)} duplicates)")
""")
md("### 3.2 Standardise text values\nStrip whitespace and unify case so `'  mumbai '`, `'Mumbai'` become one category (otherwise they would be encoded as separate columns).")
code("""
text_cols = ["gender", "city", "contract_type", "payment_method", "internet_service"]
for c in text_cols:
    df[c] = df[c].str.strip()
df["city"] = df["city"].str.title()
df["gender"] = df["gender"].str.title()
df["contract_type"] = df["contract_type"].str.capitalize()   # 'MONTH-TO-MONTH' -> 'Month-to-month'
for c in ["gender", "city", "contract_type"]:
    print(c, "->", df[c].value_counts(dropna=False).to_dict())
""")
md("### 3.3 Fix data types\n`total_spend` contains `'N/A'` strings. `pd.to_numeric(errors='coerce')` converts them to real `NaN` so they can be handled with the other missing values.")
code("""
df["total_spend"] = pd.to_numeric(df["total_spend"], errors="coerce")
print(df["total_spend"].dtype, "| new NaNs:", df["total_spend"].isna().sum())
""")
md("### 3.4 Invalid values\nA customer age must be realistic (18–100). Impossible values are sensor/entry errors, not outliers, so they are set to `NaN` and imputed in the next step.")
code("""
invalid = ~df["age"].between(18, 100) & df["age"].notna()
print("Invalid ages found:", df.loc[invalid, "age"].tolist())
df.loc[invalid, "age"] = np.nan
print("Age range now:", df["age"].min(), "-", df["age"].max())
""")

md("""
## Step 4 – Handling Missing Values
First *measure and visualise* the missingness, then choose a strategy per column type:

| Column type | Strategy | Why |
|---|---|---|
| Numeric, skewed / with outliers | **Median** | Robust to extreme values |
| Categorical | **Mode** (most frequent) | Preserves the distribution; no new fake category |
| Target `churn` | never imputed | (no missing – verified) |
""")
code("""
miss = df.isna().sum()
miss = miss[miss > 0].sort_values(ascending=False)
miss_pct = (miss / len(df) * 100).round(2)
display(pd.DataFrame({"missing": miss, "percent": miss_pct}))

plt.figure(figsize=(8, 4))
sns.barplot(x=miss_pct.values, y=miss_pct.index, color="#4C72B0")
plt.xlabel("% missing"); plt.title("Missing values by column (before imputation)")
savefig("01_missing_values.png")
""")
code("""
num_missing = ["age", "annual_income", "tenure_months", "support_tickets", "total_spend"]
cat_missing = ["gender", "city", "internet_service"]

for c in num_missing:
    df[c] = df[c].fillna(df[c].median())
for c in cat_missing:
    df[c] = df[c].fillna(df[c].mode()[0])

print("Remaining missing values:", int(df.isna().sum().sum()))
""")
md("*Note:* in a production pipeline imputation statistics would be learned on the training set only. For this teaching dataset the fractions missing are small, so the difference is negligible.")

md("""
## Step 5 – Outlier Handling (IQR method)
Values outside **[Q1 − 1.5·IQR, Q3 + 1.5·IQR]** are flagged. Incomes of 400k–900k are far outside the normal range; rather than deleting rows (losing data) we **cap (winsorise)** to the fences.
""")
code("""
def iqr_bounds(s):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

num_cols = ["age", "annual_income", "tenure_months", "monthly_charges", "total_spend", "support_tickets"]
rows = []
for c in num_cols:
    lo, hi = iqr_bounds(df[c])
    rows.append([c, round(lo, 1), round(hi, 1), int(((df[c] < lo) | (df[c] > hi)).sum())])
display(pd.DataFrame(rows, columns=["column", "lower_fence", "upper_fence", "n_outliers"]))
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
sns.boxplot(x=df["annual_income"], ax=ax[0], color="#DD8452"); ax[0].set_title("annual_income BEFORE capping")

for c in ["annual_income", "total_spend", "monthly_charges"]:
    lo, hi = iqr_bounds(df[c])
    df[c] = df[c].clip(lo, hi)

sns.boxplot(x=df["annual_income"], ax=ax[1], color="#55A868"); ax[1].set_title("annual_income AFTER capping")
savefig("02_outliers_income.png")
print("annual_income max after capping:", df["annual_income"].max().round(0))
""")

md("## Step 6 – Exploratory Data Analysis (EDA)\nUnderstand distributions, class balance, and relationships with the target.")
code("""
print("Churn balance:"); print(df["churn"].value_counts(normalize=True).round(3))
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, c in zip(ax.ravel(), num_cols):
    sns.histplot(df[c], kde=True, ax=a, color="#4C72B0"); a.set_title(c)
savefig("03_numeric_distributions.png")
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c in zip(ax, ["contract_type", "internet_service", "city"]):
    sns.countplot(data=df, x=c, hue="churn", ax=a); a.set_title(f"Churn by {c}"); a.tick_params(axis="x", rotation=30)
savefig("04_churn_by_category.png")

print(df.groupby("churn")[["tenure_months", "support_tickets", "monthly_charges", "annual_income"]].mean().round(2))
""")
code("""
df["churn_flag"] = (df["churn"] == "Yes").astype(int)
corr = df.select_dtypes("number").drop(columns=["customer_id", "random_noise_id"]).corr()
plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation matrix (numeric features)")
savefig("05_correlation_heatmap.png")
""")
md("""
**EDA findings**
- Churn is moderately imbalanced – accuracy alone would be misleading; stratified splitting is used later.
- Churn is higher for **short tenure**, **many support tickets** and **month-to-month** contracts – these are the signals a model should pick up.
- `total_spend` is strongly correlated with `tenure_months` (it is roughly tenure × monthly charge). Redundancy is checked formally in Step 7.
""")

md("""
## Step 7 – Feature Selection
Drop columns that carry no useful information or that create problems:

| Feature | Decision | Reason |
|---|---|---|
| `customer_id` | drop | unique identifier, no predictive meaning |
| `random_noise_id` | drop | random number, uncorrelated with anything |
| `constant_col` | drop | zero variance (single value) |
| any numeric pair with |r| > 0.85 | drop one of the pair | multicollinearity (automated check; none exceeded the threshold, so `total_spend` is kept) |
| `churn` | keep as target only | |
""")
code("""
print("Unique values per column:"); print(df.nunique().sort_values().to_dict())
zero_var = [c for c in df.columns if df[c].nunique() == 1]
print("\\nZero-variance columns:", zero_var)

num_only = df[num_cols]
c = num_only.corr().abs()
high = [(a, b, round(c.loc[a, b], 2)) for i, a in enumerate(c.columns) for b in c.columns[i+1:] if c.loc[a, b] > 0.85]
print("Highly correlated pairs (>0.85):", high)
""")
code("""
drop_cols = ["customer_id", "random_noise_id"] + zero_var
# drop one feature from each highly correlated pair
drop_cols += list({b for a, b, _ in high})
drop_cols = sorted(set(drop_cols))
df_fs = df.drop(columns=drop_cols + ["churn_flag"])
print("Dropped:", drop_cols)
print("Remaining columns:", list(df_fs.columns))
""")

md("""
## Step 8 – Encoding Categorical Variables
ML models need numbers. Method depends on the variable type:

| Column | Type | Encoding | Reason |
|---|---|---|---|
| `contract_type` | **Ordinal** (Month-to-month < One year < Two year) | Ordinal / label mapping 0,1,2 | Order carries information |
| `gender` | Binary | 0/1 mapping | Only two values |
| `churn` (target) | Binary | Yes→1, No→0 | |
| `city`, `payment_method`, `internet_service` | **Nominal** | One-hot (`drop_first=True`) | No order; drop_first avoids the dummy-variable trap |
""")
code("""
enc = df_fs.copy()
enc["contract_type"] = enc["contract_type"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})
enc["gender"] = enc["gender"].map({"Male": 0, "Female": 1})
enc["churn"] = enc["churn"].map({"No": 0, "Yes": 1})
enc = pd.get_dummies(enc, columns=["city", "payment_method", "internet_service"], drop_first=True, dtype=int)
print("Shape after encoding:", enc.shape)
display(enc.head())
assert enc.select_dtypes("object").shape[1] == 0, "non-numeric columns remain"
""")

md("""
## Step 9 – Train/Test Split and Normalization
- **Split first (80/20, stratified)** so test data stays unseen.
- **Scale using statistics from the training set only** (avoids *data leakage*), then apply the same transform to the test set.
- **StandardScaler** (z-score: (x−μ)/σ) is used for the continuous columns. Binary/one-hot columns are left as 0/1.
- I also show **Min-Max scaling** (0–1) for comparison.
""")
code("""
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler

X = enc.drop(columns="churn"); y = enc["churn"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("Train:", X_train.shape, "Test:", X_test.shape, "| churn rate train/test:", y_train.mean().round(3), y_test.mean().round(3))

cont = ["age", "annual_income", "tenure_months", "monthly_charges", "support_tickets"]
cont = [c for c in cont if c in X.columns]

scaler = StandardScaler().fit(X_train[cont])
X_train_s, X_test_s = X_train.copy(), X_test.copy()
X_train_s[cont] = scaler.transform(X_train[cont])
X_test_s[cont]  = scaler.transform(X_test[cont])

print("\\nTrain mean (should be ~0):", X_train_s[cont].mean().round(3).to_dict())
print("Train std  (should be ~1):", X_train_s[cont].std().round(3).to_dict())

mm = MinMaxScaler().fit(X_train[cont]); mm_train = pd.DataFrame(mm.transform(X_train[cont]), columns=cont)
print("\\nMin-Max range:", mm_train.min().min(), "to", mm_train.max().max())
""")
code("""
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
X_train[cont].boxplot(ax=ax[0], rot=30); ax[0].set_title("Before scaling (different ranges)"); ax[0].set_yscale("log")
X_train_s[cont].boxplot(ax=ax[1], rot=30); ax[1].set_title("After StandardScaler (comparable)")
savefig("06_scaling_before_after.png")
""")

md("""
## Step 10 – Sanity-Check Model & Export
A quick logistic regression confirms the data is model-ready (no NaNs, all numeric) and that the preprocessing kept predictive signal. This is a *check*, not a tuned model.
""")
code("""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
assert X_train_s.isna().sum().sum() == 0 and X_test_s.isna().sum().sum() == 0

clf = LogisticRegression(max_iter=1000).fit(X_train_s, y_train)
pred = clf.predict(X_test_s)
print("Baseline (always predict majority):", round(max(y_test.mean(), 1 - y_test.mean()), 3))
print("Logistic regression accuracy      :", round(accuracy_score(y_test, pred), 3))
print(classification_report(y_test, pred, target_names=["No churn", "Churn"]))
""")
code("""
out = Path("../data/processed"); out.mkdir(exist_ok=True)
clean_readable = df_fs.copy()                                   # cleaned, human-readable (not encoded)
clean_readable.to_csv(out / "customer_churn_cleaned.csv", index=False)
enc.to_csv(out / "customer_churn_encoded.csv", index=False)     # numeric, unscaled
pd.concat([X_train_s, y_train], axis=1).to_csv(out / "train_scaled.csv", index=False)
pd.concat([X_test_s,  y_test],  axis=1).to_csv(out / "test_scaled.csv",  index=False)

summary = pd.DataFrame({
    "Stage": ["Raw", "After de-duplication", "After feature selection", "After encoding"],
    "Rows": [len(raw), len(df), len(df_fs), len(enc)],
    "Columns": [raw.shape[1], df.shape[1] - 1, df_fs.shape[1], enc.shape[1]],
    "Missing cells": [int(raw.isna().sum().sum()), 0, 0, 0],
})
display(summary)
print("Saved:", sorted(p.name for p in out.iterdir()))
""")
md("""
## Summary of Preprocessing Steps
1. **Loaded** the raw CSV and kept an untouched copy.
2. **Inspected** shape, dtypes, statistics, duplicates, category values.
3. **Cleaned** – removed 25 duplicates, unified text case/whitespace, converted `total_spend` to numeric, nulled impossible ages.
4. **Missing values** – median for numeric, mode for categorical.
5. **Outliers** – IQR capping (winsorising) instead of deleting rows.
6. **EDA** – distributions, class balance, churn vs. categories, correlation heatmap.
7. **Feature selection** – dropped ID, noise, constant and redundant columns.
8. **Encoding** – ordinal for contract, binary mapping for gender/target, one-hot for nominal columns.
9. **Split + scale** – stratified 80/20 split; StandardScaler fit on train only.
10. **Validated** with a baseline logistic regression and exported the processed files.
""")
nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/Week1_Data_Preprocessing.ipynb")
