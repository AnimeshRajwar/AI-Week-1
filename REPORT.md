# Week 1 Report – Data Preprocessing for Machine Learning

## 1. Objective
Understand the ML workflow in Python and prepare a raw dataset for modelling using NumPy and Pandas: loading, cleaning, missing values, outliers, EDA, feature selection, encoding and normalization.

## 2. Dataset
Synthetic **customer churn** data (1,025 rows × 15 columns). Target: `churn` (Yes/No) → supervised binary classification. The data was generated with realistic defects (see `src/generate_dataset.py`) so every preprocessing technique has something genuine to fix.

Features: `age, gender, city, annual_income, tenure_months, monthly_charges, total_spend, support_tickets, contract_type, payment_method, internet_service` plus identifiers/noise (`customer_id, constant_col, random_noise_id`).

## 3. Machine-learning background
- **Features (X)** are inputs; the **target (y)** is what we predict. Here the model predicts whether a customer leaves.
- Models need numeric, complete, comparably-scaled input; preprocessing makes raw data meet these needs.
- NumPy gives fast vectorised arrays; Pandas gives labelled tables (`DataFrame`) for loading, filtering, grouping and cleaning.

## 4. Preprocessing steps (problem → action → reason)

| # | Step | Problem found | Action | Why |
|---|---|---|---|---|
| 1 | Loading | Text `"None"` is parsed as NaN by pandas by default | `read_csv(keep_default_na=False, na_values=[...])` | `internet_service="None"` is a real category; default parsing would have wrongly imputed ~22% of rows |
| 2 | Inspection | – | `info()`, `describe()`, `value_counts()`, `duplicated()` | Know the data before changing it |
| 3a | Duplicates | 25 duplicate rows | `drop_duplicates()` → 1,000 rows | Prevent over-weighting / train-test leakage |
| 3b | Text consistency | `"  mumbai "`, `"male"`, `"MONTH-TO-MONTH"` | `str.strip()`, `str.title()/capitalize()` | Variants of one value would become separate categories |
| 3c | Data types | `total_spend` was `object` (20 `"N/A"` strings) | `pd.to_numeric(errors="coerce")` | Make it numeric; N/A becomes a proper NaN |
| 3d | Invalid values | Ages 150, 0, −5, 120, 999 | Outside 18–100 → set to NaN | Impossible values are errors, not outliers |
| 4 | Missing values | 8 columns with 2%–8.0% missing | Numeric → **median**; categorical → **mode** | Median is robust to outliers; mode keeps category distribution |
| 5 | Outliers | Incomes of 400k–900k; 15 income outliers by IQR | **IQR capping** (winsorising) of income, charges, spend | Keeps all rows while limiting extreme influence |
| 6 | EDA | – | Histograms, count plots, group means, correlation heatmap | Understand distributions and drivers of churn |
| 7 | Feature selection | ID, constant and random columns | Dropped `customer_id`, `constant_col`, `random_noise_id`; automated check for pairs with \|r\|>0.85 | No predictive value / redundancy |
| 8 | Encoding | Text categories | `contract_type` ordinal (0/1/2); `gender`, `churn` binary; `city`, `payment_method`, `internet_service` one-hot (`drop_first`) | Models need numbers; ordinal keeps order, one-hot avoids fake order |
| 9 | Split & scaling | Features on different scales | Stratified 80/20 split, then `StandardScaler` fit on **train only** | Avoids data leakage; puts features on comparable scale |
| 10 | Validation | – | Baseline logistic regression | Confirms data is model-ready |

## 5. Key results
- Raw: 1,025 × 15 with 360 missing cells → Clean encoded: 1,000 × 19 (18 features + target in the encoded file), **0 missing values**.
- Churn rate ≈ 41% (moderately imbalanced) → stratified split keeps it equal in train/test.
- Churn is associated with **short tenure** (churners avg ≈ 27 vs ≈ 42 months), **more support tickets** and **month-to-month contracts**.
- `tenure_months` and `total_spend` correlate at ≈ 0.85 (just under the 0.85 cut-off, so both were kept; dropping `total_spend` would be a reasonable alternative).
- After scaling, training features have mean ≈ 0 and std ≈ 1.
- Sanity model: logistic regression accuracy **0.675** vs 0.59 majority-class baseline. This is a data-readiness check, not a tuned model.

## 6. Figures
`figures/01_missing_values.png`, `02_outliers_income.png`, `03_numeric_distributions.png`, `04_churn_by_category.png`, `05_correlation_heatmap.png`, `06_scaling_before_after.png`

## 7. Limitations / notes
- Imputation and outlier fences were computed on the full cleaned dataset before the split (small, documented simplification); scaling is correctly fit on the training set only.
- Data is synthetic; accuracy is not representative of real churn data.

## 8. Conclusion
The raw dataset was converted into a clean, fully numeric, scaled, leakage-aware dataset ready for model training, with each step justified and reproducible via the notebook.
