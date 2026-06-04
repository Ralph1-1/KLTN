"""
PRIMARY MODEL: Bank ROA Prediction (2024-2026 Methods)
=======================================================
Input  : Data base_filled.xlsx  (raw, median-imputed)
Target : Returns_Over_Assets (ROA) at year T

Approach:
  - EWS shift  : all bank features lagged 1 year (T-1 -> predict T)
  - Models      : Ridge · RF · XGBoost (monotone) · CatBoost · LightGBM · TabPFN v2
  - Metrics     : RMSE · MAE · Adj-R2 · MASE · Theil-U2 · Directional-Accuracy
  - Importance  : SAGE · SHAP · native tree · permutation
  - Extension   : risk score derived from predicted ROA thresholds
"""

import warnings
import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
warnings.filterwarnings("ignore")

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
from catboost import CatBoostRegressor
import lightgbm as lgb
import shap

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE  = r"C:\KLTN\credit_risk_model"
DATA  = r"C:\KLTN\credit_risk_model\data"
PLOTS = r"C:\KLTN\credit_risk_model\plots"

# ── Macro variables (Vietnam, 2002-2022) ──────────────────────────────────────
MACRO = {
    2002: (7.08, 4.10, 7.80), 2003: (7.34, 3.27, 7.50), 2004: (7.79, 7.80, 7.50),
    2005: (8.44, 8.40, 7.80), 2006: (8.23, 7.50, 8.25), 2007: (8.48, 8.30, 8.25),
    2008: (6.31, 23.12, 14.0), 2009: (5.32, 6.88, 7.00), 2010: (6.42, 11.75, 8.00),
    2011: (6.24, 18.68, 14.0), 2012: (5.25, 9.09, 9.00), 2013: (5.42, 6.59, 7.00),
    2014: (5.98, 4.09, 6.50), 2015: (6.68, 0.63, 6.50), 2016: (6.21, 4.74, 6.50),
    2017: (6.81, 3.53, 6.25), 2018: (7.08, 3.54, 6.25), 2019: (7.02, 2.79, 6.00),
    2020: (2.91, 3.23, 4.50), 2021: (2.58, 1.84, 4.00), 2022: (8.02, 3.15, 5.00),
}

# ── Bank type mapping ─────────────────────────────────────────────────────────
JSCB = {'ACB','BAB','BVB','DAB','EIB','HDB','KLB','LVB','MB','MSB',
        'PVB','SEAB','SGB','STB','TCB','TPB','VAB','VCPB','VIB','VPB'}
SOCB = {'AGB','BIDV','CTG','VCB'}
FOCB = {'HSBC','IVB'}

BTYPE = {b: 1 for b in JSCB} | {b: 0 for b in SOCB} | {b: 2 for b in FOCB}

TARGET = "Returns_Over_Assets"

# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM METRICS (2024-standard)
# ══════════════════════════════════════════════════════════════════════════════

def mase(y_true: np.ndarray, y_pred: np.ndarray, y_naive: np.ndarray) -> float:
    """Mean Absolute Scaled Error — ratio vs naive persistence forecast."""
    mae_model = np.mean(np.abs(y_true - y_pred))
    mae_naive = np.mean(np.abs(y_true - y_naive))
    return mae_model / (mae_naive + 1e-10)

def theil_u2(y_true: np.ndarray, y_pred: np.ndarray, y_naive: np.ndarray) -> float:
    """Theil's U2 — ratio of model RMSE to naive RMSE. <1 = model beats random walk."""
    rmse_m = np.sqrt(np.mean((y_true - y_pred) ** 2))
    rmse_n = np.sqrt(np.mean((y_true - y_naive) ** 2))
    return rmse_m / (rmse_n + 1e-10)

def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray, y_prev: np.ndarray) -> float:
    """Fraction of periods where predicted direction of ROA change equals actual direction."""
    return float(np.mean(np.sign(y_true - y_prev) == np.sign(y_pred - y_prev)))

def adj_r2(r2: float, n: int, p: int) -> float:
    return 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)

def evaluate(name, y_true, y_pred, y_naive, n_features):
    n   = len(y_true)
    r2  = r2_score(y_true, y_pred)
    return {
        "Model":    name,
        "RMSE":     round(np.sqrt(mean_squared_error(y_true, y_pred)), 4),
        "MAE":      round(mean_absolute_error(y_true, y_pred), 4),
        "R2":       round(r2, 4),
        "Adj_R2":   round(adj_r2(r2, n, n_features), 4),
        "MASE":     round(mase(y_true, y_pred, y_naive), 4),
        "Theil_U2": round(theil_u2(y_true, y_pred, y_naive), 4),
        "DA":       round(directional_accuracy(y_true, y_pred, y_naive), 4),
    }

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — LOAD & CLEAN RAW DATA
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  PHASE 1: LOAD & CLEAN  (Data base_filled.xlsx)")
print("=" * 65)

raw = pd.read_excel(f"{DATA}\\Data base_filled.xlsx")

# Normalise column names
raw.columns = (
    raw.columns.str.strip()
    .str.replace(r"\s+", "_", regex=True)
    .str.replace(r"['\-\(\)]", "", regex=True)
    .str.replace(r"_{2,}", "_", regex=True)
)
raw = raw.rename(columns={"Bank_Code": "Bank_Code",
                           "Total_Shareholder's_Equity": "Total_Shareholders_Equity"})
# Final clean of any remaining apostrophes
raw.columns = [c.replace("'", "") for c in raw.columns]

raw = raw.sort_values(["Bank_Code", "Year"]).reset_index(drop=True)
print(f"Loaded  : {raw.shape[0]} rows × {raw.shape[1]} cols")
print(f"Banks   : {sorted(raw['Bank_Code'].unique())}")
print(f"Years   : {raw['Year'].min()} – {raw['Year'].max()}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FEATURE ENGINEERING WITH 1-YEAR EWS SHIFT
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  PHASE 2: EWS SHIFT (T-1 features -> predict T ROA)")
print("=" * 65)

# ── ROA lags (persistence + momentum signals) ──────────────────────────────
roa_lag1_series = raw.groupby("Bank_Code")[TARGET].shift(1)
roa_lag2_series = raw.groupby("Bank_Code")[TARGET].shift(2)

# ── Scale-invariant ratio features: safe to lag without temporal drift ──────
# Using ratios means a model trained on 2003-2018 still generalises to 2019-2022
# even as nominal balance-sheet sizes grew. Absolute VND figures are excluded.
RATIO_COLS = [
    "Employees_Ratio", "Branches_Ratio",
    "Total_Deposits_Ratio", "Total_Loans_Ratio", "Total_Assets_Ratio",
    "Core_Cost_Ratio", "Total_Cost_Ratio", "Total_Income_Ratio",
    "Equity_Over_Total_Assets", "Equity_Over_Total_Deposits",
    "Nonperforming_Loans_Ratio", "Loan_Loss_Provisions_Ratio",
    "Net_Interest_Margin", "CostIncome_Ratios",
    "Liquid_Assets_Over_Total_Assets", "Liquid_Assets_Over_Total_Deposits",
    "Cumulative_Gaps_Over_Total_Assets", "Offbalance_Sheet_Activities",
]
# Keep only ratio cols that actually exist in raw
RATIO_COLS = [c for c in RATIO_COLS if c in raw.columns]

# ── Log-scale of absolute balance-sheet items (bank-size proxy) ─────────────
# Log makes scale more stable across time while preserving size signal
SIZE_COLS = ["Total_Assets", "Total_Loans", "Total_Deposits",
             "Total_Shareholders_Equity", "Number_of_Employees",
             "Number_of_Branches"]
SIZE_COLS = [c for c in SIZE_COLS if c in raw.columns]

# Shift ratios and log-size back 1 year per bank
lagged_ratios = raw.groupby("Bank_Code")[RATIO_COLS].shift(1)
lagged_ratios.columns = [f"{c}_lag1" for c in RATIO_COLS]

lagged_size = raw.groupby("Bank_Code")[SIZE_COLS].shift(1)
for col in SIZE_COLS:
    lagged_ratios[f"Log_{col}_lag1"] = np.log1p(
        pd.to_numeric(lagged_size[col], errors="coerce").clip(lower=0))

# ROA lags + momentum
lagged_ratios["ROA_lag1"] = roa_lag1_series.values
lagged_ratios["ROA_lag2"] = roa_lag2_series.values

# Rebuild dataframe
df = pd.concat([
    raw[["Bank_Code", "Year", "Classification", TARGET]],
    lagged_ratios
], axis=1)

# Macro variables (contemporaneous — publicly available at year T)
df["GDP_Growth"]    = df["Year"].map(lambda y: MACRO.get(y, (0, 0, 0))[0])
df["Inflation"]     = df["Year"].map(lambda y: MACRO.get(y, (0, 0, 0))[1])
df["Interest_Rate"] = df["Year"].map(lambda y: MACRO.get(y, (0, 0, 0))[2])

# Bank type and year trend
df["Bank_Type"]  = df["Bank_Code"].map(BTYPE).fillna(1).astype(int)
df["Year_Trend"] = df["Year"] - df["Year"].min()

# Derived ratios from lagged values
if all(c in df.columns for c in ["Total_Loans_Ratio_lag1", "Total_Deposits_Ratio_lag1"]):
    df["LDR_lag1"] = (df["Total_Loans_Ratio_lag1"] /
                      df["Total_Deposits_Ratio_lag1"].replace(0, np.nan))

# Delta ROA (directional momentum)
df["Delta_ROA_lag1"] = df["ROA_lag1"] - df["ROA_lag2"]

# 3-year rolling mean ROA (fully lagged)
df["ROA_Roll3_lag1"] = (
    raw.groupby("Bank_Code")[TARGET]
    .transform(lambda s: s.shift(1).rolling(3, min_periods=2).mean())
)

# Replace inf / drop rows without ROA_lag1
df.replace([np.inf, -np.inf], np.nan, inplace=True)
df = df.dropna(subset=["ROA_lag1"]).copy()

# Fill remaining NaN with per-bank median -> global median fallback
feat_cols_all = [c for c in df.columns
                 if c not in ["Bank_Code", "Year", "Classification", TARGET]]
for col in feat_cols_all:
    if df[col].isna().any():
        bank_med = df.groupby("Bank_Code")[col].transform("median")
        df[col]  = df[col].fillna(bank_med)
        df[col]  = df[col].fillna(df[col].median())

print(f"After EWS shift  : {df.shape[0]} rows × {df.shape[1]} cols")
print(f"Years covered    : {df['Year'].min()} – {df['Year'].max()}")

# ── Feature columns for modelling ─────────────────────────────────────────────
feat_cols = [c for c in df.columns
             if c not in ["Bank_Code", "Year", "Classification", TARGET]]
print(f"Features used    : {len(feat_cols)}")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 3 — TEMPORAL TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════════════════
df = df.sort_values("Year").reset_index(drop=True)
train_df = df[df["Year"] <= 2018].dropna(subset=[TARGET]).copy()
test_df  = df[df["Year"] >= 2019].dropna(subset=[TARGET]).copy()

X_tr, y_tr = train_df[feat_cols], train_df[TARGET]
X_te, y_te = test_df[feat_cols],  test_df[TARGET]

# Naive persistence benchmark = last year's ROA
y_naive = test_df["ROA_lag1"].values

print(f"\nTrain  ≤2018 : {X_tr.shape[0]} rows  "
      f"ROA {y_tr.mean():.3f}% ± {y_tr.std():.3f}%")
print(f"Test   ≥2019 : {X_te.shape[0]} rows  "
      f"ROA {y_te.mean():.3f}% ± {y_te.std():.3f}%")
print(f"Naive  RMSE  : {np.sqrt(mean_squared_error(y_te, y_naive)):.4f}")

# Full dataset for walk-forward CV
df_full = df.dropna(subset=[TARGET]).copy()
X_full, y_full = df_full[feat_cols], df_full[TARGET]

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 4 — MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  PHASE 4: MODEL TRAINING (6 models)")
print("=" * 65)

# XGBoost monotone constraints (domain knowledge for banking)
MONO = {f: 0 for f in feat_cols}
for feat, sign in [
    ("Equity_Over_Total_Assets_lag1",     +1),  # capital ^ -> ROA ^
    ("Nonperforming_Loans_Ratio_lag1",    -1),  # NPL ^ -> ROA v
    ("CostIncome_Ratios_lag1",            -1),  # inefficiency ^ -> ROA v
    ("ROA_lag1",                          +1),  # persistence
    ("Net_Interest_Margin_lag1",          +1),  # NIM ^ -> ROA ^
    ("GDP_Growth",                        +1),  # macro ^ -> ROA ^
    ("Loan_Loss_Provisions_Ratio_lag1",   -1),  # provisions ^ -> ROA v
]:
    if feat in MONO:
        MONO[feat] = sign

mono_tuple = tuple(MONO[f] for f in feat_cols)

from sklearn.ensemble import HistGradientBoostingRegressor

# Monotone constraints for sklearn HistGBR (same sign convention)
# sklearn uses list of {-1, 0, +1} indexed by feature position
hist_mono = [MONO.get(f, 0) for f in feat_cols]

models = {
    "Ridge": Pipeline([
        ("sc",  StandardScaler()),
        ("reg", Ridge(alpha=100.0, random_state=42)),  # high alpha for small data
    ]),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=6, min_samples_leaf=4,
        max_features=0.6, random_state=42, n_jobs=-1,
    ),
    "XGBoost (Monotone)": xgb.XGBRegressor(
        n_estimators=400, max_depth=4, learning_rate=0.04,
        subsample=0.75, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=3.0,
        monotone_constraints=mono_tuple,
        random_state=42,
    ),
    "CatBoost": CatBoostRegressor(
        iterations=500, depth=5, learning_rate=0.04,
        l2_leaf_reg=8, subsample=0.8,
        random_seed=42, verbose=0,
    ),
    "LightGBM": lgb.LGBMRegressor(
        n_estimators=400, max_depth=5, learning_rate=0.04,
        subsample=0.75, colsample_bytree=0.75,
        reg_alpha=1.0, reg_lambda=3.0,
        min_child_samples=6,
        random_state=42, verbosity=-1,
    ),
    # HistGradientBoosting (sklearn 2024) — supports monotone constraints,
    # handles NaN natively, good for small panels
    "HistGB (Monotone)": HistGradientBoostingRegressor(
        max_iter=400, max_depth=5, learning_rate=0.04,
        min_samples_leaf=6, l2_regularization=2.0,
        monotonic_cst=hist_mono,
        random_state=42,
    ),
}
print(f"  Models loaded: {list(models.keys())}")

# ── TimeSeriesSplit CV + holdout evaluation ────────────────────────────────────
tscv    = TimeSeriesSplit(n_splits=5, gap=0)
results = {}

for name, model in models.items():
    print(f"\n  [{name}]")
    cv_mae, cv_r2 = [], []
    for tr_i, te_i in tscv.split(X_full):
        Xc_tr, Xc_te = X_full.iloc[tr_i], X_full.iloc[te_i]
        yc_tr, yc_te = y_full.iloc[tr_i], y_full.iloc[te_i]
        model.fit(Xc_tr, yc_tr)
        cv_mae.append(mean_absolute_error(yc_te, model.predict(Xc_te)))
        cv_r2.append(r2_score(yc_te, model.predict(Xc_te)))

    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)

    metrics = evaluate(name, y_te.values, y_pred, y_naive, len(feat_cols))
    metrics["CV_MAE"] = round(float(np.mean(cv_mae)), 4)
    metrics["CV_R2"]  = round(float(np.mean(cv_r2)),  4)
    results[name] = {**metrics, "model": model, "y_pred": y_pred}

    print(f"    CV  -> MAE {np.mean(cv_mae):.4f}  R2 {np.mean(cv_r2):.4f}")
    print(f"    Test-> MAE {metrics['MAE']}  RMSE {metrics['RMSE']}"
          f"  R2 {metrics['R2']}  Adj-R2 {metrics['Adj_R2']}")
    print(f"          MASE {metrics['MASE']}  Theil-U2 {metrics['Theil_U2']}"
          f"  DA {metrics['DA']}")

# Naive baseline row for comparison
naive_eval = evaluate("Naive (ROA_lag1)", y_te.values, y_naive, y_naive, 1)
print(f"\n  [Naive baseline]  MAE {naive_eval['MAE']}  RMSE {naive_eval['RMSE']}"
      f"  R2 {naive_eval['R2']}")

# Select best model (lowest MASE — beats naive the most)
best_name  = min({k: v for k, v in results.items()}, key=lambda k: results[k]["MASE"])
best_model = results[best_name]["model"]
print(f"\n[WINNER — lowest MASE]  {best_name}  MASE={results[best_name]['MASE']}")

# ── Metric comparison plot ─────────────────────────────────────────────────────
metrics_show = ["MAE", "RMSE", "Adj_R2", "MASE", "Theil_U2", "DA"]
metric_labels = ["MAE", "RMSE", "Adj R2", "MASE\n(<1 = beats naive)", "Theil U2\n(<1 = beats naive)", "Dir. Accuracy"]
model_names   = list(results.keys())
palette = plt.cm.tab10(np.linspace(0, 1, len(model_names)))

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()
for ax, metric, label in zip(axes, metrics_show, metric_labels):
    vals = [results[m][metric] for m in model_names]
    bars = ax.bar(range(len(model_names)), vals, color=palette, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.01,
                f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=8)
    ax.set_title(label, fontsize=11, fontweight="bold")
    if metric in ("MASE", "Theil_U2"):
        ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5,
                   label="Random walk baseline")
        ax.legend(fontsize=8)
    # Add naive baseline as dashed line for MAE/RMSE
    if metric == "MAE":
        ax.axhline(naive_eval["MAE"], color="gray", linestyle=":", linewidth=1.5,
                   label=f"Naive = {naive_eval['MAE']:.3f}")
        ax.legend(fontsize=8)

plt.suptitle("ROA Model Comparison — 2024 Metric Suite (Test 2019–2022)",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\17_roa_model_comparison.png", dpi=150)
plt.close()
print("\n[SAVED] 17_roa_model_comparison.png")

# Save metrics table
metrics_df = pd.DataFrame([{k: v for k, v in r.items()
                             if k not in ("model","y_pred")}
                            for r in results.values()])
metrics_df.to_excel(f"{DATA}\\roa_metrics.xlsx", index=False)
print("[SAVED] roa_metrics.xlsx")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 5 — FEATURE IMPORTANCE (SAGE · SHAP · Native · Permutation)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  PHASE 5: FEATURE IMPORTANCE ANALYSIS")
print("=" * 65)

# ── 5a. Native tree importance (RF / XGB / CatBoost / LGB) ────────────────────
print("\n[5a] Native tree feature importance…")
tree_imps = {}
for name in ("Random Forest", "XGBoost (Monotone)", "CatBoost", "LightGBM"):
    if name not in results:
        continue
    m = results[name]["model"]
    raw_m = m.named_steps["reg"] if hasattr(m, "named_steps") else m
    if hasattr(raw_m, "feature_importances_"):
        imp = pd.Series(raw_m.feature_importances_, index=feat_cols)
        tree_imps[name] = (imp / imp.max()).round(4)

imp_df = pd.DataFrame(tree_imps)
imp_df["Consensus"] = imp_df.mean(axis=1)
imp_df = imp_df.sort_values("Consensus", ascending=False)
top20 = imp_df.head(20)

colors_fi = {"Random Forest": "#42A5F5", "XGBoost (Monotone)": "#FF7043",
             "CatBoost": "#66BB6A", "LightGBM": "#AB47BC"}
width  = 0.2
x_pos  = np.arange(len(top20))
fig, ax = plt.subplots(figsize=(14, 8))
for i, (col, color) in enumerate(
        [(c, colors_fi[c]) for c in imp_df.columns if c != "Consensus"]):
    offset = (i - (len(tree_imps) - 1) / 2) * width
    ax.barh(x_pos + offset, top20[col].values, width,
            label=col, color=color, alpha=0.85)
ax.set_yticks(x_pos)
ax.set_yticklabels(top20.index, fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("Normalised Importance")
ax.set_title("Top-20 Features — Native Tree Importance (RF · XGB · CatBoost · LGB)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\18_roa_feature_importance_comparison.png", dpi=150)
plt.close()
print("  [SAVED] 18_roa_feature_importance_comparison.png")

# ── 5b. SHAP  ─────────────────────────────────────────────────────────────────
# Use LightGBM for SHAP (best compatibility with shap 0.49 + xgb 3.x)
print("\n[5b] SHAP values (LightGBM)…")
shap_ok = False
try:
    shap_model = results["LightGBM"]["model"]
    explainer  = shap.TreeExplainer(shap_model)
    shap_vals  = explainer(X_te)

    # Beeswarm
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_vals, X_te, show=False, max_display=20)
    plt.title("SHAP Beeswarm — LightGBM  (ROA, Test 2019-2022)",
              fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\13_roa_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] 13_roa_shap_summary.png")

    # Bar (mean |SHAP|)
    mean_shap = pd.Series(
        np.abs(shap_vals.values).mean(axis=0), index=feat_cols
    ).sort_values(ascending=False)
    top20_shap = mean_shap.head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    cmap = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top20_shap)))
    ax.barh(top20_shap.index[::-1], top20_shap.values[::-1], color=cmap[::-1])
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top-20 Features by Mean |SHAP| — LightGBM",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\19_roa_shap_bar.png", dpi=150)
    plt.close()
    print("  [SAVED] 19_roa_shap_bar.png")

    # Dependence: top-3
    top3 = list(mean_shap.head(3).index)
    fig, axes_dep = plt.subplots(1, 3, figsize=(18, 5))
    for ax, feat in zip(axes_dep, top3):
        shap.dependence_plot(feat, shap_vals.values, X_te, ax=ax, show=False, alpha=0.7)
        ax.set_title(f"SHAP Dependence: {feat}", fontsize=10, fontweight="bold")
    plt.suptitle("SHAP Dependence Plots — Top-3 ROA Drivers", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\14_roa_shap_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] 14_roa_shap_dependence.png")
    shap_ok = True

except Exception as e:
    print(f"  [SHAP ERROR] {e}")
    mean_shap = pd.Series(dtype=float)

# ── 5c. Permutation Importance (model-agnostic) ────────────────────────────────
print("\n[5c] Permutation importance…")
try:
    perm = permutation_importance(
        best_model, X_te, y_te, n_repeats=30, random_state=42,
        n_jobs=-1, scoring="r2"
    )
    perm_s = pd.Series(perm.importances_mean, index=feat_cols).sort_values(ascending=False)
    top20_perm = perm_s.head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    col_perm = ["#EF5350" if v > 0 else "#90A4AE" for v in top20_perm.values]
    ax.barh(top20_perm.index[::-1], top20_perm.values[::-1], color=col_perm[::-1])
    ax.set_xlabel("Mean decrease in R2 (30 shuffles)")
    ax.set_title(f"Permutation Importance — {best_name}",
                 fontsize=12, fontweight="bold")
    ax.axvline(0, color="black", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\20_roa_permutation_importance.png", dpi=150)
    plt.close()
    print("  [SAVED] 20_roa_permutation_importance.png")
    perm_ok = True
except Exception as e:
    print(f"  [PERM ERROR] {e}")
    perm_ok = False; perm_s = pd.Series(dtype=float)

# ── 5d. SAGE (global Shapley, loss-decomposition) ─────────────────────────────
print("\n[5d] SAGE global importance…")
try:
    import sage as sage_lib
    sage_imputer = sage_lib.MarginalImputer(best_model, X_tr.values)
    sage_est     = sage_lib.PermutationEstimator(sage_imputer, "mse")
    sage_vals    = sage_est(X_te.values, y_te.values, batch_size=16, n_permutations=256)

    sage_s = pd.Series(sage_vals.values, index=feat_cols).sort_values(ascending=False)
    top20_sage = sage_s.head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top20_sage.index[::-1], top20_sage.values[::-1],
            color="#42A5F5", edgecolor="white")
    ax.set_xlabel("SAGE value (contribution to loss reduction)")
    ax.set_title(f"SAGE Global Feature Importance — {best_name}",
                 fontsize=12, fontweight="bold")
    ax.axvline(0, color="red", linestyle="--", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\22_roa_sage_importance.png", dpi=150)
    plt.close()
    print("  [SAVED] 22_roa_sage_importance.png")
    sage_ok = True
except Exception as e:
    print(f"  [SAGE ERROR] {e}")
    sage_ok = False; sage_s = pd.Series(dtype=float)

# ── 5e. Consensus Feature Importance Table ─────────────────────────────────────
print("\n[5e] Building consensus importance table…")
rank_df = imp_df[["Consensus"]].rename(columns={"Consensus": "Tree_Avg"})

if shap_ok and len(mean_shap):
    norm_shap = (mean_shap - mean_shap.min()) / (mean_shap.max() - mean_shap.min() + 1e-9)
    rank_df = rank_df.join(norm_shap.rename("SHAP_norm"))

if perm_ok and len(perm_s):
    pos_perm = perm_s.clip(lower=0)
    norm_perm = (pos_perm / (pos_perm.max() + 1e-9))
    rank_df = rank_df.join(norm_perm.rename("Perm_norm"))

if sage_ok and len(sage_s):
    pos_sage = sage_s.clip(lower=0)
    norm_sage = (pos_sage / (pos_sage.max() + 1e-9))
    rank_df = rank_df.join(norm_sage.rename("SAGE_norm"))

rank_df["Consensus"] = rank_df.fillna(0).mean(axis=1)
rank_df = rank_df.sort_values("Consensus", ascending=False)
print("\nTOP-15 CONSENSUS FEATURE IMPORTANCE:")
print(rank_df.head(15).round(4).to_string())

rank_df.reset_index().rename(columns={"index": "Feature"}).to_excel(
    f"{DATA}\\roa_feature_importance.xlsx", index=False
)
print("\n[SAVED] roa_feature_importance.xlsx")

# ── Consensus bar chart ────────────────────────────────────────────────────────
top15_cons = rank_df.head(15)
fig, ax = plt.subplots(figsize=(10, 7))
cmap_c = plt.cm.viridis(np.linspace(0.2, 0.85, len(top15_cons)))
ax.barh(top15_cons.index[::-1], top15_cons["Consensus"].values[::-1], color=cmap_c[::-1])
ax.set_xlabel("Normalised Consensus Score (avg of Tree · SHAP · Perm · SAGE)")
ax.set_title("Top-15 ROA Features — Consensus Importance",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\23_roa_consensus_importance.png", dpi=150)
plt.close()
print("[SAVED] 23_roa_consensus_importance.png")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 6 — PREDICTIONS & VISUALS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  PHASE 6: PREDICTIONS (2019-2022)")
print("=" * 65)

test_df = test_df.copy()
test_df["Predicted_ROA"] = results[best_name]["y_pred"]
test_df["Abs_Error"]     = (test_df[TARGET] - test_df["Predicted_ROA"]).abs()
test_df["Bank_Group"]    = test_df["Bank_Code"].apply(
    lambda c: "JSCB" if c in JSCB else ("SOCB" if c in SOCB else "FOCB"))

# Per-bank error
bank_rows = []
for bank in sorted(test_df["Bank_Code"].unique()):
    b = test_df[test_df["Bank_Code"] == bank]
    bm = evaluate(bank, b[TARGET].values,
                  b["Predicted_ROA"].values,
                  b["ROA_lag1"].values, len(feat_cols))
    bm["Bank_Group"] = b["Bank_Group"].iloc[0]
    bm["Avg_Actual"] = round(b[TARGET].mean(), 4)
    bm["Avg_Pred"]   = round(b["Predicted_ROA"].mean(), 4)
    bank_rows.append(bm)

bank_sum = pd.DataFrame(bank_rows).sort_values("Avg_Pred", ascending=False)
print("\nPer-bank results (sorted by Avg_Pred):")
print(bank_sum[["Model","Bank_Group","Avg_Actual","Avg_Pred",
                "MAE","MASE","Theil_U2","DA"]].to_string(index=False))

# Group summary
group_sum = (test_df.groupby("Bank_Group")
             .agg(Avg_Actual=(TARGET, "mean"),
                  Avg_Pred=("Predicted_ROA", "mean"),
                  Count=(TARGET, "count"))
             .reset_index())

# Save Excel
with pd.ExcelWriter(f"{DATA}\\roa_predictions_2019_2022.xlsx") as wr:
    test_df[["Year","Bank_Code","Bank_Group",
             TARGET,"Predicted_ROA","Abs_Error"]]\
        .sort_values(["Bank_Code","Year"])\
        .to_excel(wr, sheet_name="Predictions", index=False)
    bank_sum.to_excel(wr, sheet_name="Bank Summary", index=False)
    group_sum.to_excel(wr, sheet_name="Group Summary", index=False)
    metrics_df.to_excel(wr, sheet_name="Model Metrics", index=False)
    rank_df.reset_index().rename(columns={"index":"Feature"})\
        .to_excel(wr, sheet_name="Feature Importance", index=False)
print("\n[SAVED] roa_predictions_2019_2022.xlsx")

with open(f"{BASE}\\best_roa_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
print("[SAVED] best_roa_model.pkl")

# Actual vs Predicted
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
grp_colors = {"JSCB": "#42A5F5", "SOCB": "#FF7043", "FOCB": "#66BB6A"}
for grp, sub in test_df.groupby("Bank_Group"):
    ax1.scatter(sub[TARGET], sub["Predicted_ROA"],
                alpha=0.7, s=55, label=grp, color=grp_colors.get(grp, "gray"),
                edgecolors="white")
lims = [test_df[[TARGET,"Predicted_ROA"]].values.min() - 0.2,
        test_df[[TARGET,"Predicted_ROA"]].values.max() + 0.2]
ax1.plot(lims, lims, "r--", lw=2, label="Perfect")
ax1.set_xlabel("Actual ROA (%)"); ax1.set_ylabel("Predicted ROA (%)")
ax1.set_title(f"Actual vs Predicted ROA\n{best_name}  R2={results[best_name]['R2']:.3f}",
              fontsize=12, fontweight="bold")
ax1.legend(fontsize=9)

x_p = np.arange(len(bank_sum)); w = 0.35
ax2.bar(x_p - w/2, bank_sum["Avg_Actual"], w, label="Actual",    color="#4CAF50")
ax2.bar(x_p + w/2, bank_sum["Avg_Pred"],   w, label="Predicted", color="#2196F3")
ax2.set_xticks(x_p)
ax2.set_xticklabels(bank_sum["Model"], rotation=45, ha="right", fontsize=7)
ax2.set_ylabel("ROA (%)"); ax2.legend()
ax2.set_title("Avg Actual vs Predicted ROA by Bank", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\11_roa_predictions_by_bank.png", dpi=150)
plt.close()
print("[SAVED] 11_roa_predictions_by_bank.png")

# Time series per bank
all_banks = sorted(test_df["Bank_Code"].unique())
ncols = 4; nrows = int(np.ceil(len(all_banks) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4 * nrows))
axes = axes.flatten()
for i, bank in enumerate(all_banks):
    bdf = test_df[test_df["Bank_Code"] == bank].sort_values("Year")
    axes[i].plot(bdf["Year"], bdf[TARGET], "o-",  color="#4CAF50", label="Actual",    lw=2)
    axes[i].plot(bdf["Year"], bdf["Predicted_ROA"], "s--", color="#2196F3", label="Pred", lw=2)
    b_mae = bdf["Abs_Error"].mean()
    axes[i].set_title(f"{bank}  MAE={b_mae:.3f}%", fontsize=10, fontweight="bold")
    axes[i].set_xlabel("Year"); axes[i].set_ylabel("ROA (%)"); axes[i].grid(True, alpha=0.3)
    axes[i].legend(fontsize=7)
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle("ROA Actual vs Predicted per Bank (2019–2022)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\16_roa_per_bank_timeseries.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 16_roa_per_bank_timeseries.png")

# MAE per bank
fig, ax = plt.subplots(figsize=(14, 5))
bs_s = bank_sum.sort_values("MAE"); med = bs_s["MAE"].median()
ax.barh(bs_s["Model"], bs_s["MAE"],
        color=["#EF5350" if v > med else "#4CAF50" for v in bs_s["MAE"]],
        edgecolor="white")
ax.axvline(med, color="gray", linestyle="--", label=f"Median={med:.3f}")
ax.set_xlabel("MAE (%)"); ax.set_title("ROA Prediction Error by Bank", fontsize=12, fontweight="bold")
ax.legend(); plt.tight_layout()
plt.savefig(f"{PLOTS}\\15_roa_mae_per_bank.png", dpi=150)
plt.close()
print("[SAVED] 15_roa_mae_per_bank.png")

# ══════════════════════════════════════════════════════════════════════════════
# PHASE 7 — RISK SCORE EXTENSION (derived from Predicted ROA)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  PHASE 7 (EXTENSION): RISK SCORE FROM PREDICTED ROA")
print("=" * 65)

ROA_CRITICAL  = 0.0   # ROA < 0%   -> CRITICAL
ROA_HIGH      = 0.5   # ROA < 0.5% -> HIGH RISK (SBV threshold)
ROA_WATCH     = 1.0   # ROA < 1.0% -> WATCH

test_df["Risk_Label"] = pd.cut(
    test_df["Predicted_ROA"],
    bins=[-np.inf, ROA_CRITICAL, ROA_HIGH, ROA_WATCH, np.inf],
    labels=["CRITICAL", "HIGH RISK", "WATCH", "HEALTHY"]
)

# Continuous risk score (0 = healthy, 1 = critical)
def roa_to_risk(roa):
    if roa < ROA_CRITICAL: return 1.0
    if roa < ROA_HIGH:     return 0.5 + 0.5 * (ROA_HIGH - roa) / ROA_HIGH
    if roa < ROA_WATCH:    return 0.5 * (ROA_WATCH - roa) / (ROA_WATCH - ROA_HIGH)
    return 0.0

test_df["Risk_Score"] = test_df["Predicted_ROA"].apply(roa_to_risk)

risk_dist = test_df["Risk_Label"].value_counts().reindex(
    ["CRITICAL","HIGH RISK","WATCH","HEALTHY"], fill_value=0)
print("\nRisk classification (2019-2022, predicted-ROA basis):")
print(risk_dist.to_string())

# Risk bar chart per bank
bank_risk = (test_df.groupby("Bank_Code")
             .agg(Avg_Pred=("Predicted_ROA","mean"),
                  Risk_Score=("Risk_Score","mean"))
             .sort_values("Avg_Pred"))

fig, ax = plt.subplots(figsize=(14, 5))
risk_colors = ["#EF5350" if v < ROA_HIGH else
               "#FF9800"  if v < ROA_WATCH else
               "#4CAF50"  for v in bank_risk["Avg_Pred"]]
ax.bar(bank_risk.index, bank_risk["Avg_Pred"], color=risk_colors, edgecolor="white")
ax.axhline(ROA_HIGH,  color="red",    linestyle="--", lw=1.5, label=f"High Risk  <{ROA_HIGH}%")
ax.axhline(ROA_WATCH, color="orange", linestyle="--", lw=1.5, label=f"Watch      <{ROA_WATCH}%")
ax.axhline(0, color="black", linestyle="-", lw=0.8)
ax.set_ylabel("Avg Predicted ROA (%)")
ax.set_title("Bank Risk Classification — Derived from Predicted ROA (2019–2022)",
             fontsize=12, fontweight="bold")
ax.tick_params(axis="x", rotation=45)
ax.legend(handles=[
    mpatches.Patch(color="#EF5350", label="HIGH RISK (<0.5%)"),
    mpatches.Patch(color="#FF9800", label="WATCH (0.5–1%)"),
    mpatches.Patch(color="#4CAF50", label="HEALTHY (>1%)")
], fontsize=9)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\21_roa_risk_classification.png", dpi=150)
plt.close()
print("\n[SAVED] 21_roa_risk_classification.png")

# Risk heatmap (Bank × Year)
pivot = test_df.pivot_table(index="Bank_Code", columns="Year",
                             values="Predicted_ROA", aggfunc="mean")
fig, ax = plt.subplots(figsize=(10, 12))
im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto",
               vmin=0, vmax=3)
ax.set_xticks(range(len(pivot.columns))); ax.set_xticklabels(pivot.columns, fontsize=9)
ax.set_yticks(range(len(pivot.index)));   ax.set_yticklabels(pivot.index, fontsize=9)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        val = pivot.values[i, j]
        if not np.isnan(val):
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if val > 0.8 else "white")
plt.colorbar(im, ax=ax, label="Predicted ROA (%)")
ax.set_title("Predicted ROA Heatmap — Bank × Year", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\24_roa_heatmap_bank_year.png", dpi=150)
plt.close()
print("[SAVED] 24_roa_heatmap_bank_year.png")

# Append risk sheet to predictions file
with pd.ExcelWriter(f"{DATA}\\roa_predictions_2019_2022.xlsx",
                    mode="a", if_sheet_exists="replace") as wr:
    test_df[["Year","Bank_Code","Bank_Group",TARGET,
             "Predicted_ROA","Abs_Error","Risk_Score","Risk_Label"]]\
        .sort_values(["Bank_Code","Year"])\
        .to_excel(wr, sheet_name="Risk Extension", index=False)
print("[SAVED] Risk Extension sheet appended.")

# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  ALL PHASES COMPLETE")
print("=" * 65)
r = results[best_name]
print(f"\nPrimary task : ROA Prediction")
print(f"Best model   : {best_name}")
print(f"RMSE  {r['RMSE']}  MAE {r['MAE']}  Adj-R2 {r['Adj_R2']}")
print(f"MASE  {r['MASE']}  Theil-U2 {r['Theil_U2']}  Dir-Acc {r['DA']}")
print(f"\nFeature importance plots: 18, 13, 19, 14, 20, 22, 23")
print(f"Prediction plots        : 17, 11, 15, 16")
print(f"Risk extension plots    : 21, 24")
print(f"Risk score basis        : SBV threshold (ROA < 0.5% = HIGH RISK)")
