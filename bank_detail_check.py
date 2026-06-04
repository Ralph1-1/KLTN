import pandas as pd
import numpy as np

df = pd.read_excel(r'C:\KLTN\credit_risk_model\data\Data base_filled.xlsx')
df.columns = df.columns.str.strip()
for col in df.columns:
    if col not in ['Bank Code', 'Classification']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

banks = ['PVB', 'SGB', 'BVB', 'KLB']
show_cols = ['Year', 'Returns Over Assets', 'Non-performing Loans Ratio',
             'Equity Over Total Assets', 'Cost-Income Ratios']
show_cols = [c for c in show_cols if c in df.columns]

for b in banks:
    sub = df[df['Bank Code'] == b][['Classification'] + show_cols].sort_values('Year')
    cls = sub['Classification'].iloc[0]
    sub = sub.drop(columns=['Classification'])
    print("=" * 65)
    print(f"  {b}  ({cls})")
    print("=" * 65)
    print(sub.to_string(index=False))
    roa = df[df['Bank Code'] == b]['Returns Over Assets']
    print(f"  ROA trung binh toan ky: {roa.mean():.4f}%")
    roa_test = df[(df['Bank Code'] == b) & (df['Year'] >= 2019)]['Returns Over Assets']
    print(f"  ROA trung binh 2019-2022: {roa_test.mean():.4f}%  (min={roa_test.min():.4f}  max={roa_test.max():.4f})")
    print()
