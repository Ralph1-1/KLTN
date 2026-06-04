"""
Phase 3: Feature Engineering
Derives new financial ratios and encodes categoricals
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("PHASE 3: FEATURE ENGINEERING")
print("=" * 60)

df = pd.read_excel(r"C:\KLTN\credit_risk_model\data\labeled_dataset.xlsx")
print(f"Loaded: {df.shape}")

# ── Force numeric types on all financial columns ───────────────────────────────
skip_cols = ["Bank_Code", "Classification"]
for col in df.columns:
    if col not in skip_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
print("[OK] Numeric types enforced")

# ── Derived Financial Ratios ───────────────────────────────────────────────────
# Loan-to-Deposit Ratio
if "Total_Loans" in df.columns and "Total_Deposits" in df.columns:
    df["LDR"] = df["Total_Loans"] / df["Total_Deposits"].replace(0, np.nan) * 100
    print("[NEW] LDR (Loan-to-Deposit Ratio)")

# Provision Coverage Ratio
npl_col = [c for c in df.columns if "Non_Performing_Loans" in c and "Ratio" not in c]
llp_col = [c for c in df.columns if "Loan_Loss_Provisions" in c and "Ratio" not in c]
if npl_col and llp_col:
    df["Provision_Coverage"] = df[llp_col[0]] / df[npl_col[0]].replace(0, np.nan) * 100
    print("[NEW] Provision_Coverage Ratio")

# Debt Ratio (Total Liabilities / Total Assets)
if "Total_Shareholders_Equity" in df.columns and "Total_Assets" in df.columns:
    df["Debt_Ratio"] = (df["Total_Assets"] - df["Total_Shareholders_Equity"]) / df["Total_Assets"].replace(0, np.nan) * 100
    print("[NEW] Debt_Ratio")

# Year trend (numeric)
df["Year_Trend"] = df["Year"] - df["Year"].min()
print("[NEW] Year_Trend")

# Log-transform skewed balance sheet items
for col in ["Total_Assets", "Total_Loans", "Total_Deposits", "Total_Shareholders_Equity"]:
    if col in df.columns:
        df[f"Log_{col}"] = np.log1p(df[col].clip(lower=0))
        print(f"[NEW] Log_{col}")

# ── Encode Categoricals ───────────────────────────────────────────────────────
# Bank type: one-hot
df = pd.get_dummies(df, columns=["Classification"], prefix="Type", drop_first=False)
print("[ENCODED] Classification → one-hot (Type_JSCB, Type_SOCB, Type_FOCB)")

# Bank code: label encode (keep for grouping reference, not a model feature)
bank_codes = df["Bank_Code"].unique().tolist()
bank_map = {b: i for i, b in enumerate(sorted(bank_codes))}
df["Bank_Code_ID"] = df["Bank_Code"].map(bank_map)
print(f"[ENCODED] Bank_Code → Bank_Code_ID ({len(bank_map)} banks)")

# ── Clean up infinities ────────────────────────────────────────────────────────
df.replace([np.inf, -np.inf], np.nan, inplace=True)
for col in df.select_dtypes(include=np.number).columns:
    if df[col].isnull().any():
        df[col].fillna(df[col].median(), inplace=True)
print("[OK] Inf/NaN cleaned after feature engineering")

# ── Final feature list ─────────────────────────────────────────────────────────
exclude = ["Bank_Code", "Year", "Credit_Risk"]
feature_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in exclude]
print(f"\n[FEATURES] Total features for modeling: {len(feature_cols)}")
for f in feature_cols:
    print(f"  • {f}")

# Save feature list
with open(r"C:\KLTN\credit_risk_model\feature_list.txt", "w") as fp:
    fp.write("\n".join(feature_cols))

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = r"C:\KLTN\credit_risk_model\data\features_dataset.xlsx"
df.to_excel(out_path, index=False)
print(f"\n[SAVED] {out_path}")
print(f"Final shape: {df.shape}")
print("\nPhase 3 COMPLETE ✓")
