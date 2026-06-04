"""
analyze_poor_performance.py
Phân tích chi tiết lý do MAPE cao của từng ngân hàng
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

DATA = r'C:\KLTN\credit_risk_model\data'
TARGET = 'Returns Over Assets'

# Load data
df = pd.read_excel(f'{DATA}\\Data base_filled.xlsx')
df.columns = df.columns.str.strip()

for col in df.columns:
    if col not in ['Bank Code', 'Classification']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.sort_values(['Bank Code', 'Year']).reset_index(drop=True)

# Load CatBoost results
results_df = pd.read_excel(f'{DATA}\\catboost_results.xlsx')
poor_banks = results_df[results_df['MAPE_Test'] > 25].sort_values('MAPE_Test', ascending=False)

print("="*120)
print("ANALYSIS: WHY ARE THESE BANKS PERFORMING POORLY?")
print("="*120)

for idx, (_, row) in enumerate(poor_banks.iterrows(), 1):
    bank = row['Bank']
    mape = row['MAPE_Test']
    r2 = row['R2_Test']
    mae = row['MAE_Test']

    # Get bank data
    bank_data = df[df['Bank Code'] == bank].sort_values('Year').copy()
    train_data = bank_data[bank_data['Year'] <= 2018]
    test_data = bank_data[bank_data['Year'] >= 2019]

    # Analyze ROA characteristics
    roa_all = bank_data[TARGET].dropna()
    roa_train = train_data[TARGET].dropna()
    roa_test = test_data[TARGET].dropna()

    print(f"\n{idx}. {bank:5s} - MAPE: {mape:7.2f}% | R2: {r2:8.4f} | MAE: {mae:7.4f}")
    print("-" * 120)

    # Issue 1: Training data size
    print(f"  [DATA SIZE]")
    print(f"    - Train samples: {len(train_data):2d} years | Test samples: {len(test_data):2d} years")
    if len(train_data) < 10:
        print(f"    [!] Issue: Training data VERY SMALL (< 10 years)")

    # Issue 2: ROA statistics
    print(f"\n  [ROA STATISTICS]")
    print(f"    - Train ROA:  mean={roa_train.mean():7.3f}%, std={roa_train.std():7.3f}%, min={roa_train.min():7.3f}%, max={roa_train.max():7.3f}%")
    print(f"    - Test ROA:   mean={roa_test.mean():7.3f}%, std={roa_test.std():7.3f}%, min={roa_test.min():7.3f}%, max={roa_test.max():7.3f}%")

    # Check for outliers
    roa_mean = roa_train.mean()
    roa_std = roa_train.std()
    outliers_train = (np.abs(roa_train - roa_mean) > 2 * roa_std).sum()
    outliers_test = (np.abs(roa_test - roa_mean) > 2 * roa_std).sum()

    if abs(roa_train.mean()) < 0.5:
        print(f"    [!] Issue: ROA near ZERO (mean={roa_train.mean():.3f}%) - hard to predict")

    if roa_train.std() < 0.3:
        print(f"    [!] Issue: ROA VERY LOW VARIANCE (std={roa_train.std():.3f}%) - little signal")

    if roa_test.std() > roa_train.std() * 2:
        print(f"    [!] Issue: Test set has MUCH HIGHER VARIANCE than training ({roa_test.std():.3f} vs {roa_train.std():.3f})")

    if outliers_train > 0:
        print(f"    [!] Issue: Train set has {outliers_train} outliers (> 2 std)")

    if outliers_test > 0:
        print(f"    [!] Issue: Test set has {outliers_test} outliers (> 2 std)")

    # Issue 3: Feature availability
    print(f"\n  [FEATURE AVAILABILITY]")
    features = ['Cost-Income Ratios', 'Net Interest Margin', 'Liquid Assets',
                'Personnel Expenses', 'Equity Over Total Assets']
    available_features = [f for f in features if f in train_data.columns]
    missing_train = train_data[available_features].isnull().sum()
    missing_test = test_data[available_features].isnull().sum()

    if missing_train.sum() > 0:
        print(f"    [!] Missing values in training: {missing_train.sum()} across features")
        for feat, cnt in missing_train[missing_train > 0].items():
            print(f"      - {feat}: {cnt} years missing")

    if missing_test.sum() > 0:
        print(f"    [!] Missing values in test: {missing_test.sum()} across features")

    # Issue 4: ROA distribution shift
    print(f"\n  [DISTRIBUTION SHIFT]")
    print(f"    - Train ROA range: [{roa_train.min():.3f}, {roa_train.max():.3f}]%")
    print(f"    - Test ROA range:  [{roa_test.min():.3f}, {roa_test.max():.3f}]%")

    test_outside_train = ((roa_test < roa_train.min()) | (roa_test > roa_train.max())).sum()
    if test_outside_train > 0:
        print(f"    [!] Issue: {test_outside_train}/{len(roa_test)} test points OUTSIDE training range (covariate shift)")

    # Issue 5: Year-over-year changes
    print(f"\n  [ROA VOLATILITY]")
    roa_changes = bank_data[TARGET].diff().dropna()
    if len(roa_changes) > 0:
        print(f"    - Avg year-to-year change: {roa_changes.mean():.3f}%")
        print(f"    - Max year-to-year change: {roa_changes.max():.3f}%")
        print(f"    - Min year-to-year change: {roa_changes.min():.3f}%")
        if roa_changes.std() > 1.0:
            print(f"    [!] Issue: VERY HIGH VOLATILITY (std={roa_changes.std():.3f}%)")

    # Display actual vs predicted
    print(f"\n  [ACTUAL vs PREDICTED (2019-2022)]")
    test_sorted = test_data.sort_values('Year')
    for year in test_sorted['Year']:
        actual = test_sorted[test_sorted['Year'] == year][TARGET].values
        if len(actual) > 0:
            actual = actual[0]
            print(f"    {year}: {actual:7.3f}% (actual)")

    print()

# Summary recommendations
print("\n" + "="*120)
print("REMEDIATION STRATEGIES")
print("="*120)

print("""
1. FOR BANKS WITH LOW/ZERO ROA (PVB, BVB, SGB, KLB):
   - ISSUE: Predicting near-zero or negative ROA is fundamentally harder
   - REMEDY:
     a) Use regression-to-mean approach (baseline: historical average)
     b) Add robust loss functions (Huber loss, quantile regression)
     c) Treat as classification: ROA > 0 vs <= 0
     d) Remove from aggregate forecasts (report separately)

2. FOR BANKS WITH SMALL TRAINING DATA (< 12 years):
   - ISSUE: Insufficient data to learn patterns
   - REMEDY:
     a) Transfer learning from similar banks (SOCB group, etc.)
     b) Use simpler models (e.g., ARIMA, exponential smoothing)
     c) Increase regularization (higher L2 penalty)
     d) Use Bayesian methods with informative priors

3. FOR BANKS WITH HIGH VOLATILITY:
   - ISSUE: ROA changes drastically, model can't capture extremes
   - REMEDY:
     a) Use ensemble methods combining multiple models
     b) Add volatility-aware features (rolling std, coefficient of variation)
     c) Use adaptive learning rates (higher for stable, lower for volatile)
     d) Consider heteroscedastic regression

4. FOR COVARIATE SHIFT (test outside train range):
   - ISSUE: Test data has patterns not seen in training
   - REMEDY:
     a) Use time-series cross-validation (not random split)
     b) Add regularization to prevent overfitting to training distribution
     c) Use domain adaptation techniques
     d) Extrapolate cautiously - flag predictions outside training range

5. GENERAL IMPROVEMENTS:
   a) Feature engineering: Add macroeconomic indicators (GDP growth, interest rates)
   b) Segment banks: Separate models for JSCB vs SOCB vs FOCB
   c) Ensemble: Combine CatBoost + XGBoost + ARIMA
   d) Uncertainty quantification: Report prediction intervals, not point estimates
   e) Data quality: Verify financial data accuracy with source systems
""")

print("="*120)
