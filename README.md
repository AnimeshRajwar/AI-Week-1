# Week 1 – Python for Machine Learning & Data Preprocessing

Deliverable: clean and preprocess a sample dataset and document each step.

## Contents
| Path | Description |
|---|---|
| `REPORT.md` | **Written documentation of every preprocessing step** (read this first) |
| `notebooks/Week1_Data_Preprocessing.ipynb` | Executed notebook with code, outputs, plots and explanations |
| `notebooks/Week1_Data_Preprocessing.html` | Same notebook as a standalone HTML page (no Python needed to view) |
| `src/generate_dataset.py` | Creates the messy synthetic dataset (seed 42, reproducible) |
| `src/preprocessing_pipeline.py` | Notebook exported as a plain Python script |
| `data/raw/customer_churn_raw.csv` | Raw dataset (1,025 rows × 15 columns) |
| `data/processed/` | `customer_churn_cleaned.csv`, `customer_churn_encoded.csv`, `train_scaled.csv`, `test_scaled.csv` |
| `figures/` | 6 plots used in the report |

## How to run
```bash
pip install -r requirements.txt
python src/generate_dataset.py                 # optional: regenerate raw data
cd notebooks && jupyter notebook Week1_Data_Preprocessing.ipynb   # Run All
# or: cd notebooks && python ../src/preprocessing_pipeline.py
```
Run the notebook/script from inside `notebooks/` (paths are relative to it).
