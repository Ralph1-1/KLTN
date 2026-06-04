"""
Phase 1: Data Cleaning & Validation
Vietnamese Bank Credit Risk Model
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── Load ──────────────────────────────────────────────────────────────────────
print("=" * 60)
print("PHASE 1: DATA CLEANING")
print("=" * 60)

df = pd.read_excel(r"C:\KLTN\credit_risk_model\data\Data base.xlsx")
print(f"Loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ── Rename columns (strip whitespace) ─────────────────────────────────────────
df.columns = [c.strip() for c in df.columns]
col_rename = {
    "Loan Loss Provisions": "Loan_Loss_Provisions",
    "Non-performing Loans": "Non_Performing_Loans",
    "Total Shareholder's Equity": "Total_Shareholders_Equity",
}
df.rename(columns={c: col_rename.get(c, c.replace(" ", "_").replace("-", "_")) for c in df.columns}, inplace=True)
print("\n[OK] Column names standardized")

# ── Drop high-missing columns (>30%) ──────────────────────────────────────────
missing_pct = df.isnull().mean() * 100
high_missing = missing_pct[missing_pct > 30].index.tolist()
print(f"\n[DROP] Columns >30% missing: {high_missing}")
df.drop(columns=high_missing, inplace=True)

# ── Missing value report ───────────────────────────────────────────────────────
print("\n[MISSING] Remaining missing values:")
mv = df.isnull().sum()
mv = mv[mv > 0]
print(mv.to_string())

# ── Forward-fill within each bank (time-series logic) ─────────────────────────
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
numeric_cols = [c for c in numeric_cols if c not in ["Bank_Code", "Year"]]

df_sorted = df.sort_values(["Bank_Code", "Year"]).copy()
df_sorted[numeric_cols] = (
    df_sorted.groupby("Bank_Code")[numeric_cols]
    .apply(lambda g: g.interpolate(method='linear').ffill().bfill())
    .reset_index(drop=True)
)
# Fallback: fill remaining NaN with column median
for col in numeric_cols:
    if df_sorted[col].isnull().any():
        df_sorted[col].fillna(df_sorted[col].median(), inplace=True)

print("\n[OK] Missing values imputed (forward-fill per bank -> median fallback)")

# ── Sanity check: Assets ≈ Liabilities + Equity ────────────────────────────────
# Liabilities ≈ Total_Assets - Total_Shareholders_Equity
df_sorted["Implied_Liabilities"] = df_sorted["Total_Assets"] - df_sorted["Total_Shareholders_Equity"]
check_issues = (df_sorted["Implied_Liabilities"] < 0).sum()
print(f"\n[SANITY] Rows with Equity > Total_Assets (possible error): {check_issues}")
df_sorted.drop(columns=["Implied_Liabilities"], inplace=True)

# ── Outlier detection (IQR) — log only, do NOT remove ─────────────────────────
outlier_log = {}
key_cols = ["Returns_Over_Assets", "Returns_Over_Equity", "Non_Performing_Loans_Ratio",
            "Net_Interest_Margin", "Cost_Income_Ratios"]
key_cols = [c for c in key_cols if c in df_sorted.columns]

for col in key_cols:
    Q1, Q3 = df_sorted[col].quantile(0.25), df_sorted[col].quantile(0.75)
    IQR = Q3 - Q1
    out_count = ((df_sorted[col] < Q1 - 1.5 * IQR) | (df_sorted[col] > Q3 + 1.5 * IQR)).sum()
    outlier_log[col] = out_count

print("\n[OUTLIERS] Detected (NOT removed per SKILL constraints):")
for k, v in outlier_log.items():
    print(f"  {k}: {v} outliers")

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = r"C:\KLTN\credit_risk_model\data\master_financial_dataset_clean.xlsx"
df_sorted.to_excel(out_path, index=False)
print(f"\n[SAVED] {out_path}")
print(f"Final shape: {df_sorted.shape}")
print("\nPhase 1 COMPLETE ✓")
