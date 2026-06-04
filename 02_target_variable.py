"""
Phase 2: Target Variable Construction
Label: Credit_Risk = 1 (HIGH RISK) / 0 (LOW RISK)
Rules (SBV-aligned thresholds):
  - NPL Ratio > 3%
  - ROA < 0.5%
  - Equity / Total Assets < 4%
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("PHASE 2: TARGET VARIABLE CONSTRUCTION")
print("=" * 60)

df = pd.read_excel(r"C:\KLTN\credit_risk_model\data\master_financial_dataset_clean.xlsx")
print(f"Loaded: {df.shape}")
print("Columns:", list(df.columns))

# ── Identify exact column names after cleaning ────────────────────────────────
# Check available columns
npl_col = [c for c in df.columns if "Non_Performing_Loans_Ratio" in c or "Nonperforming" in c.replace("-","")]
roa_col  = [c for c in df.columns if "Returns_Over_Assets" in c]
eq_col   = [c for c in df.columns if "Equity_Over_Total_Assets" in c]

print(f"\nNPL column found: {npl_col}")
print(f"ROA column found: {roa_col}")
print(f"Equity ratio column found: {eq_col}")

npl_col = npl_col[0] if npl_col else None
roa_col = roa_col[0] if roa_col else None
eq_col  = eq_col[0]  if eq_col  else None

# ── Build target variable ─────────────────────────────────────────────────────
conditions = []
labels_used = []

if npl_col:
    npl_flag = df[npl_col] > 3.0
    conditions.append(npl_flag)
    labels_used.append(f"NPL Ratio > 3% ({npl_flag.sum()} rows)")

if roa_col:
    roa_flag = df[roa_col] < 0.5
    conditions.append(roa_flag)
    labels_used.append(f"ROA < 0.5% ({roa_flag.sum()} rows)")

if eq_col:
    eq_flag = df[eq_col] < 4.0
    conditions.append(eq_flag)
    labels_used.append(f"Equity/Assets < 4% ({eq_flag.sum()} rows)")

print("\n[RULES APPLIED]:")
for l in labels_used:
    print(f"  • {l}")

# High risk if ANY condition is True
if conditions:
    df["Credit_Risk"] = np.where(
        pd.concat(conditions, axis=1).any(axis=1), 1, 0
    )
else:
    raise ValueError("No valid risk columns found!")

# ── Class distribution ────────────────────────────────────────────────────────
dist = df["Credit_Risk"].value_counts()
pct  = df["Credit_Risk"].value_counts(normalize=True) * 100
print(f"\n[CLASS DISTRIBUTION]:")
print(f"  LOW RISK  (0): {dist.get(0,0):>4} rows ({pct.get(0,0):.1f}%)")
print(f"  HIGH RISK (1): {dist.get(1,0):>4} rows ({pct.get(1,0):.1f}%)")

# ── Distribution by bank type ─────────────────────────────────────────────────
print("\n[RISK BY BANK TYPE]:")
print(df.groupby("Classification")["Credit_Risk"].value_counts().unstack(fill_value=0).to_string())

# ── Save ──────────────────────────────────────────────────────────────────────
out_path = r"C:\KLTN\credit_risk_model\data\labeled_dataset.xlsx"
df.to_excel(out_path, index=False)
print(f"\n[SAVED] {out_path}")
print("\nPhase 2 COMPLETE ✓")
