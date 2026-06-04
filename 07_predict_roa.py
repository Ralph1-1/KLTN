"""
Phase 7: ROA Prediction — PRIMARY MODEL
Predict Returns_Over_Assets using regression models.
Feature importance via SHAP + native tree importance + permutation importance.
Risk score is a derived extension from predicted ROA.
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb
import shap

BASE   = r"C:\KLTN\credit_risk_model"
PLOTS  = r"C:\KLTN\credit_risk_model\plots"
DATA   = r"C:\KLTN\credit_risk_model\data"

# ── Bank Group Mapping ─────────────────────────────────────────────────────────
JSCB = ['ACB','BAB','BVB','DAB','EIB','HDB','KLB','LVB','MB','MSB',
        'PVB','SEAB','SGB','STB','TCB','TPB','VAB','VCPB','VIB','VPB']
SOCB = ['AGB','BIDV','CTG','VCB']
FOCB = ['HSBC','IVB']

def bank_group(code):
    if code in JSCB: return "JSCB"
    if code in SOCB: return "SOCB"
    if code in FOCB: return "FOCB"
    return "Other"

def sep(title=""):
    print("\n" + "=" * 65)
    if title:
        print(f"  {title}")
        print("=" * 65)

sep("PHASE 7 (PRIMARY): ROA PREDICTION & FEATURE IMPORTANCE")

# ── Load Data ──────────────────────────────────────────────────────────────────
df = pd.read_excel(f"{DATA}\\features_dataset.xlsx")
df["Bank_Group"] = df["Bank_Code"].apply(bank_group)
print(f"Loaded: {df.shape}")

TARGET = "Returns_Over_Assets"

# Features excluded from ROA prediction:
#   - TARGET itself
#   - Returns_Over_Equity: same numerator (Net Income), contemporaneous proxy → leaky
#   - Credit_Risk: binary label derived directly from ROA threshold
#   - Identifiers: Bank_Code (string), Year, Bank_Code_ID
#   - Classifier outputs: Predicted_Risk, Risk_Label, Risk_Probability
#   - Classification: raw string label if present
EXCLUDE = {
    TARGET, "Returns_Over_Equity", "Credit_Risk",
    "Bank_Code", "Year", "Bank_Group", "Bank_Code_ID",
    "Predicted_Risk", "Risk_Label", "Risk_Probability",
    "Classification", "Type_JSCB", "Type_SOCB", "Type_FOCB",
}

feat_cols = [c for c in df.select_dtypes(include=np.number).columns
             if c not in EXCLUDE]
print(f"Features used: {len(feat_cols)}")
print(f"  {feat_cols}")

# ── Temporal Split ─────────────────────────────────────────────────────────────
df = df.sort_values("Year").reset_index(drop=True)
train_df = df[df["Year"] <= 2018].dropna(subset=[TARGET]).copy()
test_df  = df[df["Year"] >= 2019].dropna(subset=[TARGET]).copy()

X_tr = train_df[feat_cols]; y_tr = train_df[TARGET]
X_te = test_df[feat_cols];  y_te = test_df[TARGET]

# For CV (all data)
df_full = df.dropna(subset=[TARGET]).copy()
X_full  = df_full[feat_cols]; y_full = df_full[TARGET]

print(f"\nTrain (≤2018): {X_tr.shape}   Test (2019-2022): {X_te.shape}")

# ── Define Models ──────────────────────────────────────────────────────────────
models = {
    "Ridge":        Pipeline([("sc", StandardScaler()),
                               ("reg", Ridge(alpha=10.0, random_state=42))]),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=8, min_samples_leaf=3,
        random_state=42, n_jobs=-1),
    "XGBoost":      xgb.XGBRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42),
    "LightGBM":     lgb.LGBMRegressor(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=-1),
}

# ── Train & Evaluate (TimeSeriesSplit CV + holdout test) ───────────────────────
sep("MODEL TRAINING & EVALUATION")

tscv = TimeSeriesSplit(n_splits=5)
results = {}

for name, model in models.items():
    # Walk-forward CV on full data
    cv_maes, cv_r2s = [], []
    for tr_idx, te_idx in tscv.split(X_full):
        Xc_tr, Xc_te = X_full.iloc[tr_idx], X_full.iloc[te_idx]
        yc_tr, yc_te = y_full.iloc[tr_idx], y_full.iloc[te_idx]
        model.fit(Xc_tr, yc_tr)
        cv_maes.append(mean_absolute_error(yc_te, model.predict(Xc_te)))
        cv_r2s.append(r2_score(yc_te, model.predict(Xc_te)))

    # Final train on ≤2018, test on ≥2019
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    rmse = np.sqrt(mean_squared_error(y_te, y_pred))
    mae  = mean_absolute_error(y_te, y_pred)
    r2   = r2_score(y_te, y_pred)

    results[name] = {
        "CV_MAE": round(np.mean(cv_maes), 4),
        "CV_R2":  round(np.mean(cv_r2s),  4),
        "RMSE":   round(rmse, 4),
        "MAE":    round(mae,  4),
        "R2":     round(r2,   4),
        "model":  model,
        "y_pred": y_pred,
    }
    print(f"\n[{name}]")
    print(f"  CV  → MAE: {np.mean(cv_maes):.4f}  R²: {np.mean(cv_r2s):.4f}")
    print(f"  Test→ MAE: {mae:.4f}  RMSE: {rmse:.4f}  R²: {r2:.4f}")

# Select best model (highest test R²)
best_name  = max(results, key=lambda k: results[k]["R2"])
best_model = results[best_name]["model"]
print(f"\n[WINNER] {best_name}  R²={results[best_name]['R2']:.4f}")

# ── Model Comparison Plot ──────────────────────────────────────────────────────
metrics = ["MAE", "RMSE", "R2"]
colors  = ["#FF7043", "#42A5F5", "#66BB6A"]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, metric, color in zip(axes, metrics, colors):
    vals   = [results[m][metric] for m in results]
    names  = list(results.keys())
    bars   = ax.bar(names, vals, color=color, edgecolor="white", width=0.5)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.01,
                f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_title(metric, fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, max(vals) * 1.2)
    best_val = min(vals) if metric != "R2" else max(vals)
    ax.axhline(best_val, color="red", linestyle="--", linewidth=1, alpha=0.6)
plt.suptitle("ROA Model Comparison (Test Set 2019–2022)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}\\17_roa_model_comparison.png", dpi=150)
plt.close()
print("\n[SAVED] 17_roa_model_comparison.png")

# ══════════════════════════════════════════════════════════════════════════════
# FEATURE IMPORTANCE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
sep("FEATURE IMPORTANCE ANALYSIS")

tree_models = {k: v["model"] for k, v in results.items()
               if k in ("Random Forest", "XGBoost", "LightGBM")}

# ── 1. Native Tree-Based Importance (all three models) ────────────────────────
print("\n[1] Native tree feature importance...")

imp_data = {}
for name, model in tree_models.items():
    raw_model = model.named_steps["reg"] if hasattr(model, "named_steps") else model
    imp = pd.Series(raw_model.feature_importances_, index=feat_cols)
    imp_data[name] = imp / imp.max()   # normalise to [0, 1] for comparability

imp_df = pd.DataFrame(imp_data)
imp_df["Mean"] = imp_df.mean(axis=1)
imp_df = imp_df.sort_values("Mean", ascending=False)

# Top-20 consensus importance
top20 = imp_df.head(20)
fig, ax = plt.subplots(figsize=(12, 8))
x = np.arange(len(top20))
width = 0.25
colors_fi = ["#42A5F5", "#FF7043", "#66BB6A"]
for i, (col, color) in enumerate(zip(["Random Forest", "XGBoost", "LightGBM"], colors_fi)):
    ax.barh(x - (i - 1) * width, top20[col].values, width,
            label=col, color=color, alpha=0.85)
ax.set_yticks(x)
ax.set_yticklabels(top20.index, fontsize=10)
ax.invert_yaxis()
ax.set_xlabel("Normalised Importance", fontsize=11)
ax.set_title("Top-20 Feature Importance (RF / XGBoost / LightGBM)", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.axvline(0, color="black", linewidth=0.5)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\18_roa_feature_importance_comparison.png", dpi=150)
plt.close()
print("  [SAVED] 18_roa_feature_importance_comparison.png")

# ── 2. SHAP Explainability on Best Model ──────────────────────────────────────
print("\n[2] SHAP values on best model...")
try:
    raw_best = (best_model.named_steps["reg"]
                if hasattr(best_model, "named_steps") else best_model)
    explainer   = shap.TreeExplainer(raw_best)
    shap_values = explainer(X_te)

    # 2a. SHAP Beeswarm summary
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_te, show=False, max_display=20)
    plt.title(f"SHAP Summary — {best_name}\n(ROA Prediction, Test 2019–2022)",
              fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\13_roa_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] 13_roa_shap_summary.png")

    # 2b. SHAP mean |value| bar (top 20)
    mean_shap = pd.Series(
        np.abs(shap_values.values).mean(axis=0), index=feat_cols
    ).sort_values(ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    palette = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(mean_shap)))
    ax.barh(mean_shap.index[::-1], mean_shap.values[::-1], color=palette[::-1])
    ax.set_xlabel("Mean |SHAP value|", fontsize=11)
    ax.set_title(f"Top-20 Features by Mean |SHAP| — {best_name}", fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\19_roa_shap_bar.png", dpi=150)
    plt.close()
    print("  [SAVED] 19_roa_shap_bar.png")

    # 2c. SHAP dependence plots for top-3 features
    top3 = list(mean_shap.head(3).index)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, feat in zip(axes, top3):
        shap.dependence_plot(feat, shap_values.values, X_te,
                             ax=ax, show=False, alpha=0.7)
        ax.set_title(f"SHAP Dependence: {feat}", fontsize=11, fontweight="bold")
    plt.suptitle("SHAP Dependence Plots — Top-3 ROA Drivers", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\14_roa_shap_dependence.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  [SAVED] 14_roa_shap_dependence.png")

    shap_ok = True
except Exception as e:
    print(f"  [SHAP ERROR] {e}")
    mean_shap = pd.Series(dtype=float)
    top3      = []
    shap_ok   = False

# ── 3. Permutation Importance (model-agnostic, on test set) ───────────────────
print("\n[3] Permutation importance (test set)...")
try:
    perm = permutation_importance(
        best_model, X_te, y_te,
        n_repeats=20, random_state=42, n_jobs=-1,
        scoring="r2"
    )
    perm_series = pd.Series(perm.importances_mean, index=feat_cols)\
                    .sort_values(ascending=False)
    top20_perm = perm_series.head(20)

    fig, ax = plt.subplots(figsize=(10, 7))
    palette_p = ["#EF5350" if v > 0 else "#90A4AE" for v in top20_perm.values]
    ax.barh(top20_perm.index[::-1], top20_perm.values[::-1], color=palette_p[::-1])
    ax.set_xlabel("Mean decrease in R² (20 shuffles)", fontsize=11)
    ax.set_title(f"Permutation Feature Importance — {best_name}", fontsize=13, fontweight="bold")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    plt.tight_layout()
    plt.savefig(f"{PLOTS}\\20_roa_permutation_importance.png", dpi=150)
    plt.close()
    print("  [SAVED] 20_roa_permutation_importance.png")
    perm_ok = True
except Exception as e:
    print(f"  [PERM ERROR] {e}")
    perm_ok = False

# ── 4. Feature Importance Consensus Table ─────────────────────────────────────
print("\n[4] Consensus importance table (top 15)...")
rank_df = imp_df[["Mean"]].rename(columns={"Mean": "Tree_Importance"})
if shap_ok and len(mean_shap):
    rank_df = rank_df.join(mean_shap.rename("SHAP_Importance"))
if perm_ok:
    norm_perm = (perm_series - perm_series.min()) / (perm_series.max() - perm_series.min() + 1e-9)
    rank_df = rank_df.join(norm_perm.rename("Perm_Importance"))
rank_df["Consensus"] = rank_df.fillna(0).mean(axis=1)
rank_df = rank_df.sort_values("Consensus", ascending=False)

print(rank_df.head(15).to_string())

# ── Export importance table to Excel ──────────────────────────────────────────
rank_df.reset_index().rename(columns={"index": "Feature"}).to_excel(
    f"{DATA}\\roa_feature_importance.xlsx", index=False
)
print("\n[SAVED] roa_feature_importance.xlsx")

# ══════════════════════════════════════════════════════════════════════════════
# PREDICTIONS OUTPUT
# ══════════════════════════════════════════════════════════════════════════════
sep("ROA PREDICTIONS (2019-2022)")

test_df = test_df.copy()
test_df["Predicted_ROA"] = best_model.predict(X_te)
test_df["Abs_Error"]     = (test_df[TARGET] - test_df["Predicted_ROA"]).abs()

# Per-bank summary
bank_rows = []
for bank in sorted(test_df["Bank_Code"].unique()):
    b = test_df[test_df["Bank_Code"] == bank]
    mae_b  = mean_absolute_error(b[TARGET], b["Predicted_ROA"])
    rmse_b = np.sqrt(mean_squared_error(b[TARGET], b["Predicted_ROA"]))
    r2_b   = r2_score(b[TARGET], b["Predicted_ROA"]) if len(b) > 1 else np.nan
    bank_rows.append({
        "Bank_Code":         bank,
        "Bank_Group":        b["Bank_Group"].iloc[0],
        "Avg_Actual_ROA":    round(b[TARGET].mean(), 4),
        "Avg_Predicted_ROA": round(b["Predicted_ROA"].mean(), 4),
        "MAE":               round(mae_b,  4),
        "RMSE":              round(rmse_b, 4),
        "R2":                round(r2_b, 4) if not np.isnan(r2_b) else np.nan,
    })
bank_summary = pd.DataFrame(bank_rows).sort_values("Avg_Predicted_ROA", ascending=False)

print(bank_summary.to_string(index=False))

# Group summary
group_summary = (test_df.groupby("Bank_Group")
                 .agg(Avg_Actual_ROA=(TARGET, "mean"),
                      Avg_Predicted_ROA=("Predicted_ROA", "mean"),
                      Count=(TARGET, "count"))
                 .reset_index())
print("\n[GROUP SUMMARY]")
print(group_summary.to_string(index=False))

# Save predictions
with pd.ExcelWriter(f"{DATA}\\roa_predictions_2019_2022.xlsx") as writer:
    test_df[["Year", "Bank_Code", "Bank_Group", TARGET, "Predicted_ROA", "Abs_Error"]]\
        .sort_values(["Bank_Code", "Year"])\
        .to_excel(writer, sheet_name="Raw Predictions", index=False)
    bank_summary.to_excel(writer, sheet_name="Bank Summary", index=False)
    group_summary.to_excel(writer, sheet_name="Group Summary", index=False)
    rank_df.reset_index().rename(columns={"index": "Feature"})\
        .to_excel(writer, sheet_name="Feature Importance", index=False)
print("[SAVED] roa_predictions_2019_2022.xlsx")

# Save best model
with open(f"{BASE}\\best_roa_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
print("[SAVED] best_roa_model.pkl")

# ── Actual vs Predicted scatter ────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

ax1.scatter(test_df[TARGET], test_df["Predicted_ROA"],
            alpha=0.6, color="#9C27B0", edgecolors="white", s=60)
lims = [min(test_df[TARGET].min(), test_df["Predicted_ROA"].min()) - 0.1,
        max(test_df[TARGET].max(), test_df["Predicted_ROA"].max()) + 0.1]
ax1.plot(lims, lims, "r--", lw=2, label="Perfect prediction")
ax1.set_xlabel("Actual ROA (%)", fontsize=11)
ax1.set_ylabel("Predicted ROA (%)", fontsize=11)
ax1.set_title(f"Actual vs Predicted ROA\n{best_name} — R²={results[best_name]['R2']:.4f}",
              fontsize=12, fontweight="bold")
ax1.legend()

x_pos = np.arange(len(bank_summary))
width = 0.35
ax2.bar(x_pos - width/2, bank_summary["Avg_Actual_ROA"],    width,
        label="Actual ROA",    color="#4CAF50")
ax2.bar(x_pos + width/2, bank_summary["Avg_Predicted_ROA"], width,
        label="Predicted ROA", color="#2196F3")
ax2.set_ylabel("ROA (%)")
ax2.set_title("Avg Actual vs Predicted ROA by Bank\n(2019–2022)",
              fontsize=12, fontweight="bold")
ax2.set_xticks(x_pos)
ax2.set_xticklabels(bank_summary["Bank_Code"], rotation=45, ha="right", fontsize=8)
ax2.legend()
plt.tight_layout()
plt.savefig(f"{PLOTS}\\11_roa_predictions_by_bank.png", dpi=150)
plt.close()
print("[SAVED] 11_roa_predictions_by_bank.png")

# MAE per bank
fig, ax = plt.subplots(figsize=(14, 5))
bs_s = bank_summary.sort_values("MAE")
med  = bs_s["MAE"].median()
col  = ["#EF5350" if v > med else "#4CAF50" for v in bs_s["MAE"]]
ax.barh(bs_s["Bank_Code"], bs_s["MAE"], color=col, edgecolor="white")
ax.axvline(med, color="gray", linestyle="--", label=f"Median MAE = {med:.4f}")
ax.set_xlabel("Mean Absolute Error (%)")
ax.set_title("ROA Prediction Error (MAE) by Bank", fontsize=13, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig(f"{PLOTS}\\15_roa_mae_per_bank.png", dpi=150)
plt.close()
print("[SAVED] 15_roa_mae_per_bank.png")

# Per-bank time series
all_banks = sorted(test_df["Bank_Code"].unique())
ncols     = 4
nrows     = int(np.ceil(len(all_banks) / ncols))
fig, axes = plt.subplots(nrows, ncols, figsize=(20, 4 * nrows))
axes      = axes.flatten()
for i, bank in enumerate(all_banks):
    bdf = test_df[test_df["Bank_Code"] == bank].sort_values("Year")
    axes[i].plot(bdf["Year"], bdf[TARGET],         "o-", color="#4CAF50", label="Actual",    lw=2)
    axes[i].plot(bdf["Year"], bdf["Predicted_ROA"], "s--", color="#2196F3", label="Predicted", lw=2)
    axes[i].set_title(bank, fontsize=11, fontweight="bold")
    axes[i].set_xlabel("Year"); axes[i].set_ylabel("ROA (%)")
    axes[i].legend(fontsize=8); axes[i].grid(True, alpha=0.3)
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle("ROA: Actual vs Predicted by Bank (2019–2022)",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\16_roa_per_bank_timeseries.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 16_roa_per_bank_timeseries.png")

# ══════════════════════════════════════════════════════════════════════════════
# RISK SCORE  ─ EXTENSION (derived from Predicted ROA)
# ══════════════════════════════════════════════════════════════════════════════
sep("RISK SCORE EXTENSION (derived from Predicted ROA)")

# SBV-aligned thresholds
ROA_HIGH_RISK  = 0.5   # ROA < 0.5%  → HIGH RISK
ROA_WATCH_RISK = 1.0   # ROA < 1.0%  → WATCH

test_df["Risk_Score"] = np.where(
    test_df["Predicted_ROA"] < ROA_HIGH_RISK,
    1 - (test_df["Predicted_ROA"] / ROA_HIGH_RISK),   # >1 → very high risk
    0.0
).clip(0, 2) / 2                                       # normalise 0-1

test_df["Risk_Label"] = pd.cut(
    test_df["Predicted_ROA"],
    bins=[-np.inf, 0, ROA_HIGH_RISK, ROA_WATCH_RISK, np.inf],
    labels=["CRITICAL", "HIGH RISK", "WATCH", "HEALTHY"]
)

risk_dist = test_df["Risk_Label"].value_counts().reindex(
    ["CRITICAL", "HIGH RISK", "WATCH", "HEALTHY"], fill_value=0
)
print("\n[Risk Distribution — Predicted ROA basis]")
print(risk_dist.to_string())

# Risk score plot per bank
bank_risk = (test_df.groupby("Bank_Code")
             .agg(Avg_Predicted_ROA=("Predicted_ROA", "mean"),
                  Risk_Score=("Risk_Score", "mean"))
             .sort_values("Avg_Predicted_ROA"))

fig, ax = plt.subplots(figsize=(14, 5))
colors_r = ["#EF5350" if v < ROA_HIGH_RISK else
            "#FF9800"  if v < ROA_WATCH_RISK else
            "#4CAF50"
            for v in bank_risk["Avg_Predicted_ROA"]]
ax.bar(bank_risk.index, bank_risk["Avg_Predicted_ROA"],
       color=colors_r, edgecolor="white")
ax.axhline(ROA_HIGH_RISK,  color="red",    linestyle="--", lw=1.5,
           label=f"High Risk threshold ({ROA_HIGH_RISK}%)")
ax.axhline(ROA_WATCH_RISK, color="orange", linestyle="--", lw=1.5,
           label=f"Watch threshold ({ROA_WATCH_RISK}%)")
ax.set_ylabel("Avg Predicted ROA (%)", fontsize=11)
ax.set_title("Bank Risk Classification (Predicted ROA basis, 2019–2022)",
             fontsize=13, fontweight="bold")
ax.tick_params(axis="x", rotation=45)
red_p  = mpatches.Patch(color="#EF5350", label="HIGH RISK  (<0.5%)")
org_p  = mpatches.Patch(color="#FF9800", label="WATCH       (0.5–1%)")
grn_p  = mpatches.Patch(color="#4CAF50", label="HEALTHY    (>1%)")
ax.legend(handles=[red_p, org_p, grn_p], fontsize=9)
plt.tight_layout()
plt.savefig(f"{PLOTS}\\21_roa_risk_classification.png", dpi=150)
plt.close()
print("\n[SAVED] 21_roa_risk_classification.png")

# Append risk labels to predictions file
with pd.ExcelWriter(f"{DATA}\\roa_predictions_2019_2022.xlsx", mode="a",
                    if_sheet_exists="replace") as writer:
    test_df[["Year", "Bank_Code", "Bank_Group",
             TARGET, "Predicted_ROA", "Abs_Error",
             "Risk_Score", "Risk_Label"]]\
        .sort_values(["Bank_Code", "Year"])\
        .to_excel(writer, sheet_name="Risk Extension", index=False)
print("[SAVED] Risk Extension sheet → roa_predictions_2019_2022.xlsx")

# ══════════════════════════════════════════════════════════════════════════════
sep("PHASE 7 COMPLETE")
print(f"\nPrimary Task  : ROA Prediction")
print(f"Best Model    : {best_name}")
print(f"Test R²       : {results[best_name]['R2']:.4f}")
print(f"Test MAE      : {results[best_name]['MAE']:.4f}")
print(f"Test RMSE     : {results[best_name]['RMSE']:.4f}")
print(f"\nFeature Importance Outputs:")
print(f"  18_roa_feature_importance_comparison.png  (RF / XGB / LGB native)")
print(f"  13_roa_shap_summary.png                   (SHAP beeswarm)")
print(f"  19_roa_shap_bar.png                       (Mean |SHAP| bar)")
print(f"  14_roa_shap_dependence.png                (Top-3 dependence plots)")
print(f"  20_roa_permutation_importance.png         (Permutation, model-agnostic)")
print(f"  roa_feature_importance.xlsx               (Consensus table)")
print(f"\nRisk Score    : Derived extension — based on Predicted ROA thresholds")
print(f"  21_roa_risk_classification.png")
