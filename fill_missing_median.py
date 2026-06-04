"""
Preprocessing script: Fill all missing values in 'Data base.xlsx'
using column-wise Median imputation.

Output: 'Data base_filled.xlsx' (same directory, same structure)
"""

import pandas as pd
import warnings

warnings.filterwarnings("ignore")

INPUT_PATH  = r"c:\KLTN\credit_risk_model\data\Data base.xlsx"
OUTPUT_PATH = r"c:\KLTN\credit_risk_model\data\Data base_filled.xlsx"

# -- 1. Load -------------------------------------------------------------------
print("Loading data ...")
df = pd.read_excel(INPUT_PATH, sheet_name="Sheet1")
print("  Shape: {}".format(df.shape))

# -- 2. Snapshot of missing values before imputation ---------------------------
missing_before = df.isnull().sum()
missing_cols   = missing_before[missing_before > 0]
print("\n  Columns with missing values BEFORE imputation ({}):".format(len(missing_cols)))
for col, cnt in missing_cols.items():
    pct = cnt / len(df) * 100
    print("    {:<45s} {:>4d}  ({:.1f}%)".format(col, cnt, pct))

# -- 3. Identify numeric columns only (skip text / ID columns) -----------------
non_numeric_cols = ["Bank Code", "Year", "Classification"]
numeric_cols     = [c for c in df.columns if c not in non_numeric_cols]

# -- 4. Compute medians and fill -----------------------------------------------
print("\nApplying Median imputation ...")
medians_used = {}
for col in numeric_cols:
    n_missing = int(df[col].isnull().sum())
    if n_missing > 0:
        median_val = df[col].median()
        df[col]    = df[col].fillna(median_val)
        medians_used[col] = median_val
        print("  [OK] {:<45s}  filled {:>4d} NaN(s)  ->  median = {:.6g}".format(col, n_missing, median_val))

# -- 5. Verify no blanks remain ------------------------------------------------
remaining = int(df[numeric_cols].isnull().sum().sum())
print("\n  Total remaining NaN in numeric columns: {}".format(remaining))
if remaining == 0:
    print("  [SUCCESS] All blanks successfully filled!")
else:
    print("  [WARNING] Some NaN values still remain -- check the columns above.")

# -- 6. Save result ------------------------------------------------------------
print("\nSaving cleaned file to:\n  {}".format(OUTPUT_PATH))
with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
    df.to_excel(writer, sheet_name="Sheet1", index=False)

print("\nDone!")
print("\nSummary:")
print("  Rows            : {}".format(len(df)))
print("  Columns         : {}".format(len(df.columns)))
print("  Columns imputed : {}".format(len(medians_used)))
