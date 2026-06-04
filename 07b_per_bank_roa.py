"""
07b_per_bank_roa.py
Level 2: Individual Bank ROA Prediction (IMPROVED)
====================================================
Improvements vs original:
  1. Lag features: ROA_lag1, ROA_lag2, ROA_rolling2_mean
  2. Log-transform target to reduce MAPE on low-ROA banks
  3. Clip predictions to historical range per bank
- Train a separate Ridge Regression model for each bank
- Alpha tuned via walk-forward TimeSeriesSplit within each bank
- Feature importance via standardized Ridge coefficients (abs)
- Outputs: per-bank predictions, error metrics, feature importance heatmap
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import pickle
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

BASE  = r"C:\KLTN\credit_risk_model"
DATA  = f"{BASE}\\data"
PLOTS = f"{BASE}\\plots"

os.makedirs(PLOTS, exist_ok=True)

print("=" * 65)
print("LEVEL 2: PER-BANK ROA PREDICTION (Individual Bank Models - IMPROVED)")
print("=" * 65)

# -- Bank Groups ---------------------------------------------------------------
JSCB = ['ACB','BAB','BVB','DAB','EIB','HDB','KLB','LVB','MB','MSB',
        'PVB','SEAB','SGB','STB','TCB','TPB','VAB','VCPB','VIB','VPB']
SOCB = ['AGB','BIDV','CTG','VCB']
FOCB = ['HSBC','IVB']

def get_bank_group(code):
    if code in JSCB: return "JSCB"
    if code in SOCB: return "SOCB"
    if code in FOCB: return "FOCB"
    return "Other"

# -- Load Data -----------------------------------------------------------------
df = pd.read_excel(f"{DATA}\\features_dataset.xlsx")
df = df.sort_values(["Bank_Code", "Year"]).reset_index(drop=True)
print(f"Loaded features_dataset: {df.shape}")

TARGET = "Returns_Over_Assets"

EXCLUDE = {
    TARGET,
    "Returns_Over_Equity",
    "Profits_Before_Tax",
    "Profits_After_Tax",
    "Credit_Risk",
    "Bank_Code_ID",
    "Year",
    "Bank_Code",
    "Classification",
    "Predicted_Risk",
}

feature_cols = [
    c for c in df.select_dtypes(include=np.number).columns
    if c not in EXCLUDE
]
print(f"Base features: {len(feature_cols)}")

df["Bank_Group"] = df["Bank_Code"].apply(get_bank_group)
df = df.dropna(subset=[TARGET])

# Global median for filling feature NaN
global_medians = df[feature_cols].median()
df[feature_cols] = df[feature_cols].fillna(global_medians)

# -- Cai tien 1: Lag features theo tung ngan hang ------------------------------
df["ROA_lag1"]          = df.groupby("Bank_Code")[TARGET].shift(1)
df["ROA_lag2"]          = df.groupby("Bank_Code")[TARGET].shift(2)
df["ROA_rolling2_mean"] = df.groupby("Bank_Code")[TARGET].transform(
                              lambda x: x.shift(1).rolling(2).mean())
lag_features = ["ROA_lag1", "ROA_lag2", "ROA_rolling2_mean"]
feature_cols = feature_cols + lag_features
print(f"Features with lags: {len(feature_cols)}")

# -- Hyperparameter Grid -------------------------------------------------------
ALPHAS = [0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0]
MIN_TRAIN_YEARS = 8

# -- Per-Bank Training Loop ----------------------------------------------------
print("\n" + "-" * 65)
print(f"{'Bank':6s}  {'Group':5s}  {'n_train':>7s}  {'n_test':>6s}  "
      f"{'Alpha':>6s}  {'MAE':>6s}  {'RMSE':>6s}  {'R2':>6s}")
print("-" * 65)

bank_results    = []
bank_preds      = []
bank_coefs      = {}
per_bank_models = {}

all_banks = sorted(df["Bank_Code"].unique())

for bank_code in all_banks:
    bdf   = df[df["Bank_Code"] == bank_code].sort_values("Year")
    train = bdf[bdf["Year"] <= 2018]
    test  = bdf[bdf["Year"] >= 2019]

    if len(train) < MIN_TRAIN_YEARS or len(test) == 0:
        print(f"[SKIP] {bank_code}: train={len(train)}, test={len(test)}")
        continue

    # Fill lag NaN bang median cua chinh ngan hang do (train only)
    all_cols = feature_cols
    train_filled = train[all_cols].copy()
    test_filled  = test[all_cols].copy()
    bank_medians = train_filled.median()
    train_filled = train_filled.fillna(bank_medians)
    test_filled  = test_filled.fillna(bank_medians)

    X_train = train_filled.values
    y_train = train[TARGET].values
    X_test  = test_filled.values
    y_test  = test[TARGET].values

    # -- Cai tien 2: Log-transform target --------------------------------------
    # Dam bao ROA > 0 truoc khi log (clip o muc rat nho)
    y_train_safe = np.clip(y_train, 1e-4, None)
    y_train_log  = np.log(y_train_safe)

    # -- Alpha selection via walk-forward CV (tren log-scale) ------------------
    if len(train) >= 12:
        n_splits = min(3, len(train) - 5)
        tscv = TimeSeriesSplit(n_splits=n_splits)
        best_alpha, best_val_mae = ALPHAS[-1], np.inf
        for alpha in ALPHAS:
            fold_maes = []
            for tr_idx, val_idx in tscv.split(X_train):
                sc = StandardScaler()
                Xtr  = sc.fit_transform(X_train[tr_idx])
                Xval = sc.transform(X_train[val_idx])
                y_log_fold = np.log(np.clip(y_train[tr_idx], 1e-4, None))
                m = Ridge(alpha=alpha)
                m.fit(Xtr, y_log_fold)
                pred_back = np.exp(m.predict(Xval))
                fold_maes.append(mean_absolute_error(y_train[val_idx], pred_back))
            avg = np.mean(fold_maes)
            if avg < best_val_mae:
                best_val_mae = avg
                best_alpha   = alpha
    else:
        best_alpha = 500.0

    # -- Final model fit -------------------------------------------------------
    scaler     = StandardScaler()
    Xtr_sc     = scaler.fit_transform(X_train)
    Xte_sc     = scaler.transform(X_test)

    model = Ridge(alpha=best_alpha)
    model.fit(Xtr_sc, y_train_log)

    preds_log = model.predict(Xte_sc)
    preds     = np.exp(preds_log)

    # -- Cai tien 3: Clip predictions theo lich su tung ngan hang --------------
    hist_min = float(train[TARGET].min()) * 0.5
    hist_max = float(train[TARGET].max()) * 2.0
    preds    = np.clip(preds, max(hist_min, 1e-4), hist_max)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds) if len(y_test) > 1 else np.nan

    r2_str = f"{r2:>6.4f}" if not np.isnan(r2) else "   N/A"
    print(f"{bank_code:6s}  {get_bank_group(bank_code):5s}  "
          f"{len(train):>7d}  {len(test):>6d}  {best_alpha:>6.0f}  "
          f"{mae:>6.4f}  {rmse:>6.4f}  {r2_str}")

    bank_coefs[bank_code] = {
        feat: abs(coef)
        for feat, coef in zip(feature_cols, model.coef_)
    }

    per_bank_models[bank_code] = {"scaler": scaler, "model": model,
                                  "alpha": best_alpha,
                                  "hist_min": hist_min, "hist_max": hist_max}

    bank_results.append({
        "Bank_Code":  bank_code,
        "Bank_Group": get_bank_group(bank_code),
        "N_Train":    len(train),
        "N_Test":     len(test),
        "Best_Alpha": best_alpha,
        "MAE":        round(mae, 4),
        "RMSE":       round(rmse, 4),
        "R2":         round(r2, 4) if not np.isnan(r2) else np.nan,
    })

    for i, row in enumerate(test.itertuples()):
        bank_preds.append({
            "Bank_Code":     bank_code,
            "Bank_Group":    get_bank_group(bank_code),
            "Year":          int(row.Year),
            "Actual_ROA":    round(float(y_test[i]), 4),
            "Predicted_ROA": round(float(preds[i]),  4),
            "Abs_Error":     round(abs(float(y_test[i]) - float(preds[i])), 4),
        })

results_df = pd.DataFrame(bank_results).sort_values("MAE").reset_index(drop=True)
pred_df    = pd.DataFrame(bank_preds)

print("-" * 65)
print(f"\nModeled: {len(bank_results)} banks  |  "
      f"Avg MAE: {results_df['MAE'].mean():.4f}  |  "
      f"Avg R2: {results_df['R2'].dropna().mean():.4f}")

# -- MAPE Summary --------------------------------------------------------------
pred_valid = pred_df[pred_df["Actual_ROA"] != 0].copy()
pred_valid["APE"] = (abs(pred_valid["Actual_ROA"] - pred_valid["Predicted_ROA"])
                     / abs(pred_valid["Actual_ROA"]) * 100)
mape  = pred_valid["APE"].mean()
mdape = pred_valid["APE"].median()
u10   = (pred_valid["APE"] < 10).mean() * 100
u20   = (pred_valid["APE"] < 20).mean() * 100
u30   = (pred_valid["APE"] < 30).mean() * 100

print("\n" + "=" * 65)
print("MAPE SUMMARY (Improved Per-Bank Model)")
print("=" * 65)
print(f"  MAPE  (trung binh): {mape:.2f}%")
print(f"  MdAPE (trung vi):   {mdape:.2f}%")
print(f"  Sai < 10%: {u10:.1f}%  |  Sai < 20%: {u20:.1f}%  |  Sai < 30%: {u30:.1f}%")

# -- Feature Importance --------------------------------------------------------
print("\n" + "=" * 65)
print("FEATURE IMPORTANCE (Standardized Ridge Coefficients)")
print("=" * 65)

coef_df = pd.DataFrame(bank_coefs).T
coef_df.index.name = "Bank_Code"

agg_importance = coef_df.mean().sort_values(ascending=False)
top15_features = agg_importance.head(15).index.tolist()

print("\n[TOP 15 FEATURES - averaged across all banks]")
for rank, (feat, val) in enumerate(agg_importance.head(15).items(), 1):
    print(f"  {rank:2d}. {feat:<40s}  {val:.4f}")

# -- PLOT 1: Aggregate Feature Importance --------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))
top20 = agg_importance.head(20)
colors_bar = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(top20)))
ax.barh(top20.index[::-1], top20.values[::-1], color=colors_bar[::-1], edgecolor="white")
ax.set_xlabel("Mean Absolute Standardized Coefficient", fontsize=11)
ax.set_title("Top 20 Features Driving ROA - Averaged Across All Banks\n"
             "(Level 2 Improved: Lag + Log-transform + Clip)", fontsize=13, fontweight="bold")
ax.axvline(top20.values.mean(), color="gray", linestyle="--", linewidth=1.2,
           label=f"Mean = {top20.values.mean():.3f}")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\17_aggregate_feature_importance.png", dpi=150)
plt.close()
print("\n[SAVED] 17_aggregate_feature_importance.png")

# -- PLOT 2: Feature Importance Heatmap ----------------------------------------
group_colors = {"JSCB": "#2196F3", "SOCB": "#4CAF50", "FOCB": "#FF9800", "Other": "#9E9E9E"}

imp_top  = coef_df[top15_features].copy()
imp_norm = imp_top.apply(
    lambda row: (row - row.min()) / (row.max() - row.min() + 1e-10), axis=1
)
imp_norm["_group"] = imp_norm.index.map(get_bank_group)
imp_norm = imp_norm.sort_values("_group").drop(columns="_group")
y_colors = [group_colors.get(get_bank_group(b), "#9E9E9E") for b in imp_norm.index]

fig, ax = plt.subplots(figsize=(18, max(8, len(imp_norm) * 0.45)))
sns.heatmap(imp_norm, annot=False, cmap="YlOrRd", linewidths=0.4,
            linecolor="white", ax=ax,
            cbar_kws={"label": "Relative Importance (row-normalized 0-1)", "shrink": 0.7})
ax.set_title("Feature Importance Heatmap - Top 15 Features per Bank\n"
             "Row-normalized: red = most important for that bank",
             fontsize=13, fontweight="bold", pad=15)
ax.set_xlabel("Feature", fontsize=11)
ax.set_ylabel("Bank", fontsize=11)
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=8)
for tick, color in zip(ax.get_yticklabels(), y_colors):
    tick.set_color(color)
from matplotlib.patches import Patch
legend_patches = [Patch(color=c, label=g) for g, c in group_colors.items() if g != "Other"]
ax.legend(handles=legend_patches, title="Bank Group", loc="upper right",
          bbox_to_anchor=(1.13, 1), fontsize=9)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\18_feature_importance_heatmap_per_bank.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 18_feature_importance_heatmap_per_bank.png")

# -- PLOT 3: Per-Bank ROA Time Series ------------------------------------------
modeled_banks = sorted(pred_df["Bank_Code"].unique())
ncols = 4
nrows = int(np.ceil(len(modeled_banks) / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4.5 * nrows))
axes = axes.flatten()

for i, bank in enumerate(modeled_banks):
    bdf     = pred_df[pred_df["Bank_Code"] == bank].sort_values("Year")
    res     = results_df[results_df["Bank_Code"] == bank]
    mae_val = res["MAE"].values[0] if len(res) else "N/A"
    r2_val  = res["R2"].values[0]  if len(res) else "N/A"

    ax = axes[i]
    ax.plot(bdf["Year"], bdf["Actual_ROA"],    "o-",  color="#4CAF50",
            label="Actual",    linewidth=2, markersize=6)
    ax.plot(bdf["Year"], bdf["Predicted_ROA"], "s--", color="#E91E63",
            label="Predicted", linewidth=2, markersize=6)
    ax.fill_between(bdf["Year"], bdf["Actual_ROA"], bdf["Predicted_ROA"],
                    alpha=0.12, color="#9C27B0")
    group     = get_bank_group(bank)
    group_col = group_colors.get(group, "#9E9E9E")
    ax.set_title(f"{bank}  [{group}]\nMAE={mae_val}  R2={r2_val}",
                 fontsize=9, fontweight="bold", color=group_col)
    ax.set_xlabel("Year", fontsize=8)
    ax.set_ylabel("ROA (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Per-Bank ROA: Actual vs Predicted (2019-2022)\n"
             "Level 2 Improved - Log-transform + Lag Features + Clip",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\19_per_bank_roa_timeseries_level2.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 19_per_bank_roa_timeseries_level2.png")

# -- PLOT 4: MAE Bar Chart per Bank --------------------------------------------
fig, ax = plt.subplots(figsize=(16, 7))
sorted_res  = results_df.sort_values("MAE", ascending=True)
median_mae  = float(sorted_res["MAE"].median())
bar_colors  = [group_colors.get(get_bank_group(b), "#9E9E9E") for b in sorted_res["Bank_Code"]]
bars = ax.barh(sorted_res["Bank_Code"], sorted_res["MAE"].astype(float),
               color=bar_colors, edgecolor="white", height=0.7)
for bar, val in zip(bars, sorted_res["MAE"].astype(float)):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=7.5)
ax.axvline(median_mae, color="black", linestyle="--", linewidth=1.5,
           label=f"Median MAE = {median_mae:.4f}")
ax.set_xlabel("MAE - Mean Absolute Error (%)", fontsize=11)
ax.set_title("Prediction Error (MAE) by Individual Bank\nLevel 2 Improved",
             fontsize=13, fontweight="bold")
ax.legend(handles=[
    *[Patch(color=c, label=g) for g, c in group_colors.items() if g != "Other"],
    plt.Line2D([0], [0], color="black", linestyle="--", label=f"Median MAE = {median_mae:.4f}")
], fontsize=9, loc="lower right")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\20_per_bank_mae_level2.png", dpi=150)
plt.close()
print("[SAVED] 20_per_bank_mae_level2.png")

# -- PLOT 5: Group-Level Summary -----------------------------------------------
group_summary = pred_df.groupby("Bank_Group").agg(
    Avg_Actual=("Actual_ROA",     "mean"),
    Avg_Predicted=("Predicted_ROA", "mean"),
    Count=("Bank_Code", "count")
).reset_index()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
x = np.arange(len(group_summary))
w = 0.35
ax = axes[0]
ax.bar(x - w/2, group_summary["Avg_Actual"],    w, label="Actual",    color="#4CAF50")
ax.bar(x + w/2, group_summary["Avg_Predicted"], w, label="Predicted", color="#E91E63")
ax.set_xticks(x)
ax.set_xticklabels(group_summary["Bank_Group"])
ax.set_ylabel("Average ROA (%)")
ax.set_title("Average ROA by Bank Group (2019-2022)", fontweight="bold")
ax.legend()

ax2 = axes[1]
for group, gc in group_colors.items():
    gdf = pred_df[pred_df["Bank_Group"] == group]
    if not gdf.empty:
        ax2.scatter(gdf["Actual_ROA"], gdf["Predicted_ROA"],
                    color=gc, alpha=0.7, label=group, s=50, edgecolors="white")
mn = min(pred_df["Actual_ROA"].min(), pred_df["Predicted_ROA"].min())
mx = max(pred_df["Actual_ROA"].max(), pred_df["Predicted_ROA"].max())
ax2.plot([mn, mx], [mn, mx], "k--", lw=1.5, label="Perfect prediction")
ax2.set_xlabel("Actual ROA (%)"); ax2.set_ylabel("Predicted ROA (%)")
ax2.set_title("Actual vs Predicted ROA - All Banks & Years", fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\21_group_summary_level2.png", dpi=150)
plt.close()
print("[SAVED] 21_group_summary_level2.png")

# -- Save Excel Output ---------------------------------------------------------
out_path = f"{DATA}\\roa_per_bank_level2.xlsx"
with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
    pred_df.to_excel(writer,       sheet_name="Predictions",       index=False)
    results_df.to_excel(writer,    sheet_name="Error Metrics",     index=False)
    group_summary.to_excel(writer, sheet_name="Group Summary",     index=False)
    coef_df[top15_features].round(6).to_excel(writer, sheet_name="Feature Importance (Top15)")
    agg_importance.reset_index().rename(columns={"index": "Feature", 0: "Avg_Importance"}) \
        .to_excel(writer, sheet_name="Aggregate Importance", index=False)
print(f"\n[SAVED] {out_path}")

# -- Save Models ---------------------------------------------------------------
models_path = f"{BASE}\\per_bank_roa_models.pkl"
with open(models_path, "wb") as f:
    pickle.dump(per_bank_models, f)
print(f"[SAVED] {models_path}")

# -- Final Summary -------------------------------------------------------------
print("\n" + "=" * 65)
print("LEVEL 2 COMPLETE (IMPROVED)")
print("=" * 65)
print(f"  Banks modeled : {len(bank_results)}/{len(all_banks)}")
print(f"  Overall MAE   : {results_df['MAE'].mean():.4f}  (median: {results_df['MAE'].median():.4f})")
print(f"  Overall RMSE  : {results_df['RMSE'].mean():.4f}")
print(f"  Overall R2    : {results_df['R2'].dropna().mean():.4f}")
print(f"  MAPE          : {mape:.2f}%  |  MdAPE: {mdape:.2f}%")

print("\n  Best performing banks (lowest MAE):")
for _, row in results_df.head(5).iterrows():
    print(f"    {row['Bank_Code']:6s}  MAE={row['MAE']:.4f}  R2={row['R2']}")

print("\n  Hardest-to-predict banks (highest MAE):")
for _, row in results_df.tail(5).iterrows():
    print(f"    {row['Bank_Code']:6s}  MAE={row['MAE']:.4f}  R2={row['R2']}")

print(f"\n  Top 5 globally important features:")
for rank, (feat, val) in enumerate(agg_importance.head(5).items(), 1):
    print(f"    {rank}. {feat}  ({val:.4f})")
