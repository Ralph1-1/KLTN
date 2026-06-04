"""
PER-BANK ROA PREDICTION — Rolling Walk-Forward
===============================================
Input  : Data base_filled.xlsx
Method : For each bank, predict ROA year-by-year using ALL prior years as
         training data (expanding window). No look-ahead bias.
         Alpha selected via LOO-CV per fold (appropriate for small N).
Models : Ridge (primary) + ElasticNet + shallow Random Forest ensemble
Metrics: RMSE · MAE · Adj-R2 · MASE · Theil-U2 · Directional Accuracy
Output : per_bank_roa_results.xlsx · plots per bank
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

from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE  = r"C:\KLTN\credit_risk_model"
DATA  = r"C:\KLTN\credit_risk_model\data"
PLOTS = r"C:\KLTN\credit_risk_model\plots"

# ── Macro (Vietnam 2002-2022) ──────────────────────────────────────────────────
MACRO = {
    2002: (7.08,4.10,7.80), 2003: (7.34,3.27,7.50), 2004: (7.79,7.80,7.50),
    2005: (8.44,8.40,7.80), 2006: (8.23,7.50,8.25), 2007: (8.48,8.30,8.25),
    2008: (6.31,23.12,14.0), 2009: (5.32,6.88,7.00), 2010: (6.42,11.75,8.00),
    2011: (6.24,18.68,14.0), 2012: (5.25,9.09,9.00), 2013: (5.42,6.59,7.00),
    2014: (5.98,4.09,6.50), 2015: (6.68,0.63,6.50), 2016: (6.21,4.74,6.50),
    2017: (6.81,3.53,6.25), 2018: (7.08,3.54,6.25), 2019: (7.02,2.79,6.00),
    2020: (2.91,3.23,4.50), 2021: (2.58,1.84,4.00), 2022: (8.02,3.15,5.00),
}
JSCB = {'ACB','BAB','BVB','DAB','EIB','HDB','KLB','LVB','MB','MSB',
        'PVB','SEAB','SGB','STB','TCB','TPB','VAB','VCPB','VIB','VPB'}
SOCB = {'AGB','BIDV','CTG','VCB'}
FOCB = {'HSBC','IVB'}
BTYPE = {b:1 for b in JSCB}|{b:0 for b in SOCB}|{b:2 for b in FOCB}

TARGET = "Returns_Over_Assets"
TEST_YEARS = [2019, 2020, 2021, 2022]

# Curated feature set (from global consensus importance, scale-invariant ratios)
# Ordered by consensus importance — fewer features used for data-sparse banks
ALL_FEATURES = [
    "ROA_lag1",                              # persistence
    "CostIncome_Ratios_lag1",                # efficiency
    "Net_Interest_Margin_lag1",              # core margin
    "Equity_Over_Total_Assets_lag1",         # capital adequacy
    "Nonperforming_Loans_Ratio_lag1",        # asset quality
    "Liquid_Assets_Over_Total_Assets_lag1",  # liquidity
    "Delta_ROA_lag1",                        # momentum
    "GDP_Growth",                            # macro
    "Interest_Rate",                         # macro
    "Total_Assets_Ratio_lag1",               # relative size
]

# ── Metrics ────────────────────────────────────────────────────────────────────
def mase(y_true, y_pred, y_naive):
    d = np.mean(np.abs(y_true - y_naive))
    return np.mean(np.abs(y_true - y_pred)) / (d + 1e-10)

def theil_u2(y_true, y_pred, y_naive):
    return (np.sqrt(np.mean((y_true-y_pred)**2)) /
            (np.sqrt(np.mean((y_true-y_naive)**2)) + 1e-10))

def da(y_true, y_pred, y_naive):
    return float(np.mean(np.sign(y_true-y_naive) == np.sign(y_pred-y_naive)))

def adj_r2(r2, n, p):
    if n <= p + 1:
        return np.nan
    return 1.0 - (1.0 - r2) * (n-1) / (n-p-1)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD & EWS FEATURE ENGINEERING (same as 07_roa_primary.py)
# ══════════════════════════════════════════════════════════════════════════════
print("=" * 65)
print("  LOADING & EWS FEATURE ENGINEERING")
print("=" * 65)

raw = pd.read_excel(f"{DATA}\\Data base_filled.xlsx")
raw.columns = (raw.columns.str.strip()
               .str.replace(r"\s+","_",regex=True)
               .str.replace(r"['\-\(\)]","",regex=True)
               .str.replace(r"_{2,}","_",regex=True))
raw.columns = [c.replace("'","") for c in raw.columns]
raw = raw.sort_values(["Bank_Code","Year"]).reset_index(drop=True)

RATIO_COLS = [c for c in [
    "Employees_Ratio","Branches_Ratio",
    "Total_Deposits_Ratio","Total_Loans_Ratio","Total_Assets_Ratio",
    "Core_Cost_Ratio","Total_Cost_Ratio","Total_Income_Ratio",
    "Equity_Over_Total_Assets","Equity_Over_Total_Deposits",
    "Nonperforming_Loans_Ratio","Loan_Loss_Provisions_Ratio",
    "Net_Interest_Margin","CostIncome_Ratios",
    "Liquid_Assets_Over_Total_Assets","Liquid_Assets_Over_Total_Deposits",
    "Cumulative_Gaps_Over_Total_Assets","Offbalance_Sheet_Activities",
] if c in raw.columns]

SIZE_COLS = [c for c in ["Total_Assets","Total_Loans","Total_Deposits",
             "Total_Shareholders_Equity","Number_of_Employees",
             "Number_of_Branches"] if c in raw.columns]

roa_lag1 = raw.groupby("Bank_Code")[TARGET].shift(1)
roa_lag2 = raw.groupby("Bank_Code")[TARGET].shift(2)

lagged = raw.groupby("Bank_Code")[RATIO_COLS].shift(1)
lagged.columns = [f"{c}_lag1" for c in RATIO_COLS]

lsize = raw.groupby("Bank_Code")[SIZE_COLS].shift(1)
for c in SIZE_COLS:
    lagged[f"Log_{c}_lag1"] = np.log1p(pd.to_numeric(lsize[c],errors="coerce").clip(lower=0))

lagged["ROA_lag1"]  = roa_lag1.values
lagged["ROA_lag2"]  = roa_lag2.values

df = pd.concat([raw[["Bank_Code","Year",TARGET]], lagged], axis=1)
df["GDP_Growth"]    = df["Year"].map(lambda y: MACRO.get(y,(0,0,0))[0])
df["Inflation"]     = df["Year"].map(lambda y: MACRO.get(y,(0,0,0))[1])
df["Interest_Rate"] = df["Year"].map(lambda y: MACRO.get(y,(0,0,0))[2])
df["Bank_Type"]     = df["Bank_Code"].map(BTYPE).fillna(1).astype(int)

df["Delta_ROA_lag1"]  = df["ROA_lag1"] - df["ROA_lag2"]
df["ROA_Roll3_lag1"]  = (raw.groupby("Bank_Code")[TARGET]
                         .transform(lambda s: s.shift(1).rolling(3,min_periods=2).mean()))

if all(c in df.columns for c in ["Total_Loans_Ratio_lag1","Total_Deposits_Ratio_lag1"]):
    df["LDR_lag1"] = (df["Total_Loans_Ratio_lag1"] /
                      df["Total_Deposits_Ratio_lag1"].replace(0,np.nan))

df.replace([np.inf,-np.inf], np.nan, inplace=True)
df = df.dropna(subset=["ROA_lag1"]).copy()

# fill per-bank median -> global median
for col in [c for c in df.columns if c not in ["Bank_Code","Year",TARGET]]:
    if df[col].isna().any():
        bm = df.groupby("Bank_Code")[col].transform("median")
        df[col] = df[col].fillna(bm).fillna(df[col].median())

print(f"Dataset ready: {df.shape[0]} rows | {df['Bank_Code'].nunique()} banks | "
      f"Years {df['Year'].min()}-{df['Year'].max()}")

# Verify all features exist
ALL_FEATURES = [f for f in ALL_FEATURES if f in df.columns]
print(f"Curated features ({len(ALL_FEATURES)}): {ALL_FEATURES}")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — HELPER: LOO-CV ALPHA SELECTION FOR RIDGE
# ══════════════════════════════════════════════════════════════════════════════
ALPHA_GRID = [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000]

def _loo_mae(X: pd.DataFrame, y: pd.Series, alpha: float) -> float:
    """Leave-one-out MAE for Ridge on small datasets."""
    errs = []
    for i in range(len(X)):
        idx = list(range(len(X)))
        idx.pop(i)
        Xtr = X.iloc[idx]; ytr = y.iloc[idx]
        Xvl = X.iloc[[i]]; yvl = float(y.iloc[i])
        pipe = Pipeline([("sc", StandardScaler()),
                         ("reg", Ridge(alpha=alpha, random_state=42))])
        pipe.fit(Xtr, ytr)
        errs.append(abs(pipe.predict(Xvl)[0] - yvl))
    return float(np.mean(errs))

def best_ridge_alpha(X: pd.DataFrame, y: pd.Series) -> float:
    if len(X) < 4:
        return 100.0
    scores = {a: _loo_mae(X, y, a) for a in ALPHA_GRID}
    return min(scores, key=scores.get)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — ROLLING WALK-FORWARD PREDICTION PER BANK
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  ROLLING WALK-FORWARD PREDICTION (per bank, expanding window)")
print("=" * 65)

all_preds   = []   # one row per (bank, year)
all_metrics = []   # one row per bank
coef_store  = {}   # bank -> {feature: avg_coef}

banks_with_test = sorted([b for b in df["Bank_Code"].unique()
                           if len(df[(df["Bank_Code"]==b) &
                                     (df["Year"].isin(TEST_YEARS))]) > 0])

for bank in banks_with_test:
    bdf = df[df["Bank_Code"] == bank].sort_values("Year").reset_index(drop=True)
    bank_type = ("FOCB" if bank in FOCB else "SOCB" if bank in SOCB else "JSCB")

    # Decide feature count based on longest possible training window
    max_train = len(bdf[bdf["Year"] < min(TEST_YEARS)])
    n_feats   = min(len(ALL_FEATURES),
                    max(3, max_train // 3))   # at most N_train/3 features
    feats = ALL_FEATURES[:n_feats]

    bank_preds   = []
    bank_coefs   = {f: [] for f in feats}

    for test_yr in TEST_YEARS:
        train = bdf[bdf["Year"] < test_yr].dropna(subset=[TARGET] + feats)
        test  = bdf[bdf["Year"] == test_yr].dropna(subset=[TARGET] + feats)

        if len(train) < 3 or len(test) == 0:
            continue

        X_tr = train[feats]; y_tr = train[TARGET]
        X_te = test[feats];  y_te = float(test[TARGET].values[0])
        naive = float(test["ROA_lag1"].values[0])  # persistence

        # ── Ridge (LOO-CV alpha) ────────────────────────────────────────────
        alpha_r = best_ridge_alpha(X_tr, y_tr)
        ridge   = Pipeline([("sc", StandardScaler()),
                             ("reg", Ridge(alpha=alpha_r, random_state=42))])
        ridge.fit(X_tr, y_tr)
        pred_ridge = float(ridge.predict(X_te)[0])

        # ── ElasticNet ──────────────────────────────────────────────────────
        en = Pipeline([("sc", StandardScaler()),
                       ("reg", ElasticNet(alpha=alpha_r, l1_ratio=0.5,
                                          max_iter=5000, random_state=42))])
        en.fit(X_tr, y_tr)
        pred_en = float(en.predict(X_te)[0])

        # ── Shallow Random Forest (only when enough data) ───────────────────
        if len(X_tr) >= 8:
            rf = RandomForestRegressor(n_estimators=200, max_depth=3,
                                       min_samples_leaf=2, random_state=42)
            rf.fit(X_tr, y_tr)
            pred_rf = float(rf.predict(X_te)[0])
            pred_final = (pred_ridge * 0.5 + pred_en * 0.25 + pred_rf * 0.25)
            model_used = "Ridge+EN+RF"
        else:
            pred_final = (pred_ridge * 0.6 + pred_en * 0.4)
            model_used = "Ridge+EN"

        # Clip to sane ROA range observed in Vietnamese banks
        pred_final = float(np.clip(pred_final, -2.0, 8.0))

        # Coefficients are already in standardised space (after StandardScaler)
        coef = ridge.named_steps["reg"].coef_
        for f, c in zip(feats, coef):
            bank_coefs[f].append(float(c))

        bank_preds.append({
            "Bank_Code": bank, "Bank_Type": bank_type,
            "Year": test_yr,
            "Actual_ROA": round(y_te, 4),
            "Predicted_ROA": round(pred_final, 4),
            "Naive_ROA": round(naive, 4),
            "Abs_Error": round(abs(y_te - pred_final), 4),
            "Alpha_used": alpha_r,
            "Model": model_used,
            "N_train": len(train),
            "N_features": n_feats,
        })

    if not bank_preds:
        print(f"  {bank:<6} — no usable test data, skipped")
        continue

    all_preds.extend(bank_preds)

    # ── Per-bank aggregate metrics ─────────────────────────────────────────
    bp       = pd.DataFrame(bank_preds)
    y_true_b = bp["Actual_ROA"].values
    y_pred_b = bp["Predicted_ROA"].values
    y_nav_b  = bp["Naive_ROA"].values
    n_test   = len(bp)
    n_tr_avg = int(bp["N_train"].mean())

    r2  = r2_score(y_true_b, y_pred_b)  if n_test > 1 else np.nan
    ar2 = adj_r2(r2, n_test, n_feats)   if n_test > 1 else np.nan

    all_metrics.append({
        "Bank":     bank,
        "Type":     bank_type,
        "N_test":   n_test,
        "N_train_avg": n_tr_avg,
        "N_feats":  n_feats,
        "MAE":      round(mean_absolute_error(y_true_b, y_pred_b), 4),
        "RMSE":     round(np.sqrt(mean_squared_error(y_true_b, y_pred_b)), 4),
        "R2":       round(float(r2), 4) if not np.isnan(r2) else np.nan,
        "Adj_R2":   round(float(ar2), 4) if not np.isnan(ar2) else np.nan,
        "MASE":     round(mase(y_true_b, y_pred_b, y_nav_b), 4),
        "Theil_U2": round(theil_u2(y_true_b, y_pred_b, y_nav_b), 4),
        "DA":       round(da(y_true_b, y_pred_b, y_nav_b), 4),
        "Avg_Actual": round(float(y_true_b.mean()), 4),
        "Avg_Pred":   round(float(y_pred_b.mean()), 4),
    })

    # Store mean coefficient per feature for this bank
    coef_store[bank] = {f: round(float(np.mean(v)), 5)
                        for f, v in bank_coefs.items() if v}

    mase_val = all_metrics[-1]["MASE"]
    flag = " <beats naive>" if mase_val < 1.0 else ""
    print(f"  {bank:<6} [{bank_type}]  "
          f"MAE={all_metrics[-1]['MAE']:.3f}  "
          f"MASE={mase_val:.3f}{flag}  "
          f"DA={all_metrics[-1]['DA']:.2f}  "
          f"(N_train={n_tr_avg}, feats={n_feats})")

pred_df    = pd.DataFrame(all_preds)
metrics_df = pd.DataFrame(all_metrics).sort_values("MASE")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — FEATURE IMPORTANCE (avg standardised Ridge coefficients per bank)
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  FEATURE IMPORTANCE PER BANK (standardised Ridge coefficients)")
print("=" * 65)

coef_df = pd.DataFrame(coef_store).T.fillna(0)
# sort columns by mean absolute coefficient across banks
col_order = coef_df.abs().mean().sort_values(ascending=False).index.tolist()
coef_df = coef_df[col_order]
print(coef_df.round(3).to_string())

# ── Heatmap of coefficients (bank × feature) ─────────────────────────────────
fig, ax = plt.subplots(figsize=(max(14, len(col_order)*1.2),
                                max(8,  len(coef_df)*0.5)))
cmap = plt.cm.RdBu_r
vmax = coef_df.abs().values.max()
im   = ax.imshow(coef_df.values, cmap=cmap, aspect="auto",
                 vmin=-vmax, vmax=vmax)
ax.set_xticks(range(len(col_order)))
ax.set_xticklabels(col_order, rotation=40, ha="right", fontsize=8)
ax.set_yticks(range(len(coef_df)))
ax.set_yticklabels(coef_df.index, fontsize=9)
for i in range(len(coef_df)):
    for j in range(len(col_order)):
        v = coef_df.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                fontsize=7, color="white" if abs(v) > vmax*0.5 else "black")
plt.colorbar(im, ax=ax, label="Std. Ridge Coefficient")
ax.set_title("Feature Importance per Bank — Standardised Ridge Coefficients\n"
             "(red = positive driver, blue = negative driver of ROA)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\25_per_bank_coef_heatmap.png", dpi=150)
plt.close()
print("[SAVED] 25_per_bank_coef_heatmap.png")

# ── Mean absolute importance across all banks ─────────────────────────────────
mean_abs = coef_df.abs().mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
colors_imp = plt.cm.viridis(np.linspace(0.2, 0.85, len(mean_abs)))
ax.bar(mean_abs.index, mean_abs.values, color=colors_imp, edgecolor="white")
ax.set_ylabel("Mean |Coefficient| across banks")
ax.set_title("Average Feature Importance across All Banks",
             fontsize=12, fontweight="bold")
ax.tick_params(axis="x", rotation=40)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\26_per_bank_avg_importance.png", dpi=150)
plt.close()
print("[SAVED] 26_per_bank_avg_importance.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  GENERATING PER-BANK PLOTS")
print("=" * 65)

# ── Plot A: Time-series actual vs predicted for all banks (grid) ──────────────
banks_plot = sorted(pred_df["Bank_Code"].unique())
ncols = 4; nrows = int(np.ceil(len(banks_plot)/ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4.5*nrows))
axes = axes.flatten()

for i, bank in enumerate(banks_plot):
    bdf_p = pred_df[pred_df["Bank_Code"]==bank].sort_values("Year")
    ax = axes[i]
    ax.plot(bdf_p["Year"], bdf_p["Actual_ROA"],    "o-",  color="#2ECC71",
            lw=2, ms=7, label="Actual")
    ax.plot(bdf_p["Year"], bdf_p["Predicted_ROA"], "s--", color="#3498DB",
            lw=2, ms=7, label="Predicted")
    ax.plot(bdf_p["Year"], bdf_p["Naive_ROA"],     "^:", color="#E74C3C",
            lw=1.2, ms=5, alpha=0.7, label="Naive")

    # colour band: residuals
    ax.fill_between(bdf_p["Year"], bdf_p["Actual_ROA"], bdf_p["Predicted_ROA"],
                    alpha=0.12, color="#3498DB")

    # SBV threshold
    ax.axhline(0.5, color="red", linestyle="--", lw=0.8, alpha=0.5)

    row = metrics_df[metrics_df["Bank"]==bank]
    if len(row):
        mae_v  = row["MAE"].values[0]
        mase_v = row["MASE"].values[0]
        color  = "#27AE60" if mase_v < 1.0 else "#E74C3C"
        ax.set_title(f"{bank}  [{row['Type'].values[0]}]\n"
                     f"MAE={mae_v:.3f}  MASE={mase_v:.3f}",
                     fontsize=10, fontweight="bold", color=color)
    ax.set_xlabel("Year", fontsize=8); ax.set_ylabel("ROA (%)", fontsize=8)
    ax.legend(fontsize=7); ax.grid(True, alpha=0.25)

for j in range(i+1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Per-Bank ROA: Actual vs Predicted vs Naive (2019-2022)\n"
             "Green title = beats naive persistence (MASE < 1)  |  "
             "Red dashed line = SBV 0.5% threshold",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\27_per_bank_roa_timeseries.png", dpi=150,
            bbox_inches="tight")
plt.close()
print("[SAVED] 27_per_bank_roa_timeseries.png")

# ── Plot B: MASE comparison bar (sorted, with colour) ────────────────────────
mdf = metrics_df.copy().reset_index(drop=True)
fig, axes = plt.subplots(1, 2, figsize=(18, 6))

# MASE bar
colors_mase = ["#27AE60" if v < 1.0 else "#E74C3C" for v in mdf["MASE"]]
bars = axes[0].bar(mdf["Bank"], mdf["MASE"], color=colors_mase, edgecolor="white")
axes[0].axhline(1.0, color="black", linestyle="--", lw=1.5, label="Naive baseline (1.0)")
for bar, v in zip(bars, mdf["MASE"]):
    axes[0].text(bar.get_x()+bar.get_width()/2,
                 bar.get_height()+0.05, f"{v:.2f}",
                 ha="center", fontsize=7, fontweight="bold")
axes[0].set_ylabel("MASE (< 1.0 = beats naive persistence)")
axes[0].set_title("MASE by Bank — Does ML beat naive?", fontsize=12, fontweight="bold")
axes[0].tick_params(axis="x", rotation=45); axes[0].legend()
grn = mpatches.Patch(color="#27AE60", label="Beats naive (MASE<1)")
red = mpatches.Patch(color="#E74C3C", label="Worse than naive")
axes[0].legend(handles=[grn, red])

# MAE bar (sorted by bank group then MAE)
mdf2 = mdf.sort_values(["Type","MAE"]).reset_index(drop=True)
grp_colors = {"JSCB":"#3498DB", "SOCB":"#E74C3C", "FOCB":"#2ECC71"}
c_mae = [grp_colors.get(t,"gray") for t in mdf2["Type"]]
axes[1].bar(mdf2["Bank"], mdf2["MAE"], color=c_mae, edgecolor="white")
for bar, v, actual, pred in zip(axes[1].patches,
                                 mdf2["MAE"],
                                 mdf2["Avg_Actual"],
                                 mdf2["Avg_Pred"]):
    axes[1].text(bar.get_x()+bar.get_width()/2,
                 bar.get_height()+0.005,
                 f"{v:.3f}", ha="center", fontsize=7)
axes[1].set_ylabel("MAE (%)")
axes[1].set_title("MAE by Bank (coloured by bank type)", fontsize=12, fontweight="bold")
axes[1].tick_params(axis="x", rotation=45)
jscb_p = mpatches.Patch(color="#3498DB", label="JSCB")
socb_p = mpatches.Patch(color="#E74C3C", label="SOCB")
focb_p = mpatches.Patch(color="#2ECC71", label="FOCB")
axes[1].legend(handles=[jscb_p, socb_p, focb_p])

plt.suptitle("Per-Bank Prediction Quality Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\28_per_bank_metrics_comparison.png", dpi=150)
plt.close()
print("[SAVED] 28_per_bank_metrics_comparison.png")

# ── Plot C: Actual vs Predicted scatter (colour = bank type) ─────────────────
fig, ax = plt.subplots(figsize=(9, 7))
for grp, sub in pred_df.merge(mdf[["Bank","Type"]].rename(columns={"Bank":"Bank_Code"}), on="Bank_Code").groupby("Type"):
    ax.scatter(sub["Actual_ROA"], sub["Predicted_ROA"],
               label=grp, s=70, alpha=0.75,
               color=grp_colors.get(grp,"gray"), edgecolors="white")
    # annotate outliers (error > 0.8)
    for _, r in sub[sub["Abs_Error"] > 0.8].iterrows():
        ax.annotate(f"{r['Bank_Code']} {r['Year']}",
                    (r["Actual_ROA"], r["Predicted_ROA"]),
                    fontsize=7, alpha=0.7)

lims = [pred_df[["Actual_ROA","Predicted_ROA"]].values.min()-0.2,
        pred_df[["Actual_ROA","Predicted_ROA"]].values.max()+0.2]
ax.plot(lims, lims, "k--", lw=1.5, label="Perfect prediction")
ax.axhline(0.5, color="red", linestyle=":", lw=1, alpha=0.5, label="SBV 0.5% threshold")
ax.set_xlabel("Actual ROA (%)", fontsize=11); ax.set_ylabel("Predicted ROA (%)", fontsize=11)
ax.set_title("Per-Bank Walk-Forward: Actual vs Predicted ROA (2019-2022)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\29_per_bank_scatter.png", dpi=150)
plt.close()
print("[SAVED] 29_per_bank_scatter.png")

# ── Plot D: Risk heatmap (predicted ROA, bank x year) ─────────────────────────
pivot = pred_df.pivot(index="Bank_Code", columns="Year", values="Predicted_ROA")
pivot = pivot.sort_values(2022, ascending=False)

fig, ax = plt.subplots(figsize=(8, 12))
im = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=3)
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels(pivot.columns.astype(int), fontsize=10)
ax.set_yticks(range(len(pivot.index)))
ax.set_yticklabels(pivot.index, fontsize=10)
for i in range(len(pivot.index)):
    for j in range(len(pivot.columns)):
        v = pivot.values[i, j]
        if not np.isnan(v):
            txt = f"{v:.2f}"
            color = "white" if v < 0.6 or v > 2.4 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=color)
plt.colorbar(im, ax=ax, label="Predicted ROA (%)")
ax.set_title("Predicted ROA Heatmap — Per-Bank Model\n(sorted by 2022 ROA)",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\30_per_bank_roa_heatmap.png", dpi=150)
plt.close()
print("[SAVED] 30_per_bank_roa_heatmap.png")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — RISK SCORE EXTENSION
# ══════════════════════════════════════════════════════════════════════════════
pred_df["Risk_Label"] = pd.cut(
    pred_df["Predicted_ROA"],
    bins=[-np.inf, 0, 0.5, 1.0, np.inf],
    labels=["CRITICAL","HIGH RISK","WATCH","HEALTHY"]
)
pred_df["Risk_Score"] = pred_df["Predicted_ROA"].apply(
    lambda r: max(0.0, min(1.0, 1.0 - r/0.5)) if r < 0.5 else 0.0
)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — SAVE RESULTS
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  SAVING RESULTS")
print("=" * 65)

with pd.ExcelWriter(f"{DATA}\\per_bank_roa_predictions.xlsx") as wr:
    pred_df.sort_values(["Bank_Code","Year"])\
        .to_excel(wr, sheet_name="Predictions", index=False)
    metrics_df.to_excel(wr, sheet_name="Bank Metrics", index=False)
    coef_df.reset_index().rename(columns={"index":"Bank"})\
        .to_excel(wr, sheet_name="Feature Importance", index=False)

print("[SAVED] per_bank_roa_predictions.xlsx")

with open(f"{BASE}\\per_bank_roa_models_info.pkl","wb") as f:
    pickle.dump({"coef_store": coef_store, "metrics": all_metrics}, f)
print("[SAVED] per_bank_roa_models_info.pkl")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 — FINAL SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  FINAL SUMMARY — PER-BANK ROA PREDICTION")
print("=" * 65)

beats_naive = (metrics_df["MASE"] < 1.0).sum()
total_banks = len(metrics_df)
avg_mase    = metrics_df["MASE"].mean()
avg_mae     = metrics_df["MAE"].mean()
avg_da      = metrics_df["DA"].mean()

print(f"\nBanks predicted : {total_banks}")
print(f"Beats naive (MASE<1): {beats_naive}/{total_banks} banks "
      f"({100*beats_naive/total_banks:.0f}%)")
print(f"Avg MASE : {avg_mase:.4f}")
print(f"Avg MAE  : {avg_mae:.4f}%")
print(f"Avg DA   : {avg_da:.4f}")

print(f"\n{'Bank':<7}{'Type':<6}{'Actual':>8}{'Predicted':>10}"
      f"{'MAE':>7}{'MASE':>7}{'U2':>7}{'DA':>6}  Model")
print("-" * 65)
for _, r in metrics_df.iterrows():
    flag = " *" if r["MASE"] < 1.0 else ""
    print(f"{r['Bank']:<7}{r['Type']:<6}{r['Avg_Actual']:>8.3f}"
          f"{r['Avg_Pred']:>10.3f}{r['MAE']:>7.4f}"
          f"{r['MASE']:>7.4f}{r['Theil_U2']:>7.4f}"
          f"{r['DA']:>6.2f}{flag}")
print("  * = beats naive persistence forecast")

print(f"\nRisk distribution (predicted ROA, 2019-2022):")
print(pred_df["Risk_Label"].value_counts()
      .reindex(["CRITICAL","HIGH RISK","WATCH","HEALTHY"], fill_value=0)
      .to_string())

print("\nOutputs:")
print(f"  data/per_bank_roa_predictions.xlsx")
print(f"  plots/25_per_bank_coef_heatmap.png")
print(f"  plots/26_per_bank_avg_importance.png")
print(f"  plots/27_per_bank_roa_timeseries.png")
print(f"  plots/28_per_bank_metrics_comparison.png")
print(f"  plots/29_per_bank_scatter.png")
print(f"  plots/30_per_bank_roa_heatmap.png")
