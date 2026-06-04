"""
07_panel_comparison.py
So sanh Global model (Phase 7 goc) vs Panel Fixed Effects model
Panel model them: Bank_Code_ID (bank fixed effect) + bank type dummies
                  + bank historical stats (mean/std ROA tu training)
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit
import xgboost as xgb
import lightgbm as lgb

DATA = r"C:\KLTN\credit_risk_model\data"
TARGET = "Returns_Over_Assets"

print("=" * 70)
print("SO SANH: GLOBAL MODEL vs PANEL FIXED EFFECTS MODEL")
print("=" * 70)

# -- Load & sort ---------------------------------------------------------------
df = pd.read_excel(f"{DATA}\\features_dataset.xlsx")
df = df.sort_values(["Bank_Code", "Year"]).reset_index(drop=True)

# -- Features base (giong Phase 7 goc) ----------------------------------------
BASE_EXCLUDE = {
    TARGET, "Returns_Over_Equity", "Credit_Risk",
    "Bank_Code", "Year", "Bank_Group", "Bank_Code_ID",
    "Predicted_Risk", "Risk_Label", "Risk_Probability",
    "Classification", "Type_JSCB", "Type_SOCB", "Type_FOCB",
}
base_feat = [c for c in df.select_dtypes(include=np.number).columns
             if c not in BASE_EXCLUDE]

# -- Temporal split ------------------------------------------------------------
train_df = df[df["Year"] <= 2018].dropna(subset=[TARGET]).copy()
test_df  = df[df["Year"] >= 2019].dropna(subset=[TARGET]).copy()

# -- Them features cho Panel model --------------------------------------------
# 1. Bank type dummies (tu Classification)
type_dummies = pd.get_dummies(df["Classification"], prefix="Type").astype(float)
df = pd.concat([df, type_dummies], axis=1)
type_cols = [c for c in df.columns if c.startswith("Type_")]

# 2. Bank historical stats (tinh tu TRAINING set de tranh data leakage)
bank_hist = (train_df.groupby("Bank_Code")[TARGET]
             .agg(Bank_hist_mean="mean", Bank_hist_std="std")
             .reset_index())
bank_hist["Bank_hist_std"] = bank_hist["Bank_hist_std"].fillna(0)
df = df.merge(bank_hist, on="Bank_Code", how="left")

# 3. Bank_Code_ID (bank fixed effect)
panel_extra = type_cols + ["Bank_Code_ID", "Bank_hist_mean", "Bank_hist_std"]
panel_feat  = base_feat + panel_extra

# Re-split sau khi them features
train_df = df[df["Year"] <= 2018].dropna(subset=[TARGET]).copy()
test_df  = df[df["Year"] >= 2019].dropna(subset=[TARGET]).copy()

# Fill NaN
for col in panel_feat:
    if col in df.columns:
        med = train_df[col].median() if col in train_df.columns else 0
        train_df[col] = train_df[col].fillna(med)
        test_df[col]  = test_df[col].fillna(med)

for col in base_feat:
    if col in train_df.columns:
        med = train_df[col].median()
        train_df[col] = train_df[col].fillna(med)
        test_df[col]  = test_df[col].fillna(med)

X_tr_base  = train_df[base_feat].values
X_te_base  = test_df[base_feat].values
X_tr_panel = train_df[panel_feat].values
X_te_panel = test_df[panel_feat].values
y_tr       = train_df[TARGET].values
y_te       = test_df[TARGET].values

print(f"\nTrain: {len(train_df)} obs  |  Test: {len(test_df)} obs")
print(f"Base features:  {len(base_feat)}")
print(f"Panel features: {len(panel_feat)}  (+{len(panel_extra)}: {panel_extra})")

# -- Helper: train & evaluate --------------------------------------------------
def evaluate(name, X_tr, X_te, y_tr, y_te, cat_feat=None):
    models = {
        "Ridge": Pipeline([("sc", StandardScaler()),
                           ("reg", Ridge(alpha=10.0, random_state=42))]),
        "XGBoost": xgb.XGBRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=-1),
    }

    rows = []
    best_r2, best_pred = -np.inf, None
    for mname, model in models.items():
        fit_kwargs = {}
        if mname == "LightGBM" and cat_feat:
            # Tim vi tri cua categorical features trong feature list
            feat_list = list(panel_feat) if cat_feat else list(base_feat)
            cat_idx = [feat_list.index(c) for c in cat_feat if c in feat_list]
            fit_kwargs = {"categorical_feature": cat_idx}

        model.fit(X_tr, y_tr, **fit_kwargs)
        y_pred = model.predict(X_te)

        mae  = mean_absolute_error(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        r2   = r2_score(y_te, y_pred)

        # MAPE
        valid = y_te != 0
        mape  = (np.abs(y_te[valid] - y_pred[valid]) / np.abs(y_te[valid])).mean() * 100
        mdape = np.median(np.abs(y_te[valid] - y_pred[valid]) / np.abs(y_te[valid])) * 100

        rows.append({
            "Setup": name, "Model": mname,
            "MAE": round(mae, 4), "RMSE": round(rmse, 4),
            "R2": round(r2, 4), "MAPE": round(mape, 2), "MdAPE": round(mdape, 2),
        })
        if r2 > best_r2:
            best_r2   = r2
            best_pred = y_pred

    return pd.DataFrame(rows), best_pred

# -- Chay ca 2 setup -----------------------------------------------------------
print("\n[1/2] Training Global model (base features)...")
res_base, pred_base = evaluate("Global (goc)", X_tr_base, X_te_base, y_tr, y_te)

print("[2/2] Training Panel model (+ bank fixed effects)...")
res_panel, pred_panel = evaluate("Panel (moi)", X_tr_panel, X_te_panel, y_tr, y_te,
                                  cat_feat=["Bank_Code_ID"])

# -- In ket qua ----------------------------------------------------------------
all_res = pd.concat([res_base, res_panel], ignore_index=True)

print("\n" + "=" * 70)
print("KET QUA SO SANH CHI TIET")
print("=" * 70)
print(all_res.to_string(index=False))

# -- Bang tom tat: best model moi setup ----------------------------------------
print("\n" + "=" * 70)
print("TOM TAT: BEST MODEL MO HINH TIEP THEO")
print("=" * 70)
for setup in ["Global (goc)", "Panel (moi)"]:
    best = all_res[all_res["Setup"] == setup].sort_values("R2", ascending=False).iloc[0]
    print(f"\n{setup}  ->  Best: {best['Model']}")
    print(f"  MAE={best['MAE']}  RMSE={best['RMSE']}  R2={best['R2']}")
    print(f"  MAPE={best['MAPE']}%  MdAPE={best['MdAPE']}%")

# -- Cai thien tuyet doi -------------------------------------------------------
print("\n" + "=" * 70)
print("CAI THIEN KHI THEM BANK FIXED EFFECTS")
print("=" * 70)
for mname in ["Ridge", "XGBoost", "LightGBM"]:
    g = all_res[(all_res["Setup"] == "Global (goc)") & (all_res["Model"] == mname)].iloc[0]
    p = all_res[(all_res["Setup"] == "Panel (moi)")  & (all_res["Model"] == mname)].iloc[0]
    delta_r2   = p["R2"]    - g["R2"]
    delta_mae  = g["MAE"]   - p["MAE"]
    delta_mape = g["MAPE"]  - p["MAPE"]
    print(f"\n{mname}:")
    print(f"  R2:   {g['R2']:.4f} -> {p['R2']:.4f}  (delta={delta_r2:+.4f})")
    print(f"  MAE:  {g['MAE']:.4f} -> {p['MAE']:.4f}  (giam {delta_mae:.4f})")
    print(f"  MAPE: {g['MAPE']:.2f}% -> {p['MAPE']:.2f}%  (giam {delta_mape:.2f}pp)")

# -- MAPE phan tich theo ngan hang (best panel model) --------------------------
print("\n" + "=" * 70)
print("MAPE THEO NGAN HANG (Panel LightGBM)")
print("=" * 70)
lgb_panel = lgb.LGBMRegressor(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=-1)
feat_list = list(panel_feat)
cat_idx   = [feat_list.index("Bank_Code_ID")] if "Bank_Code_ID" in feat_list else []
lgb_panel.fit(X_tr_panel, y_tr, categorical_feature=cat_idx)
y_pred_lgb = lgb_panel.predict(X_te_panel)

result_df = test_df[["Bank_Code", "Year", TARGET]].copy()
result_df["Predicted_ROA"] = y_pred_lgb
result_df["APE"] = (abs(result_df[TARGET] - result_df["Predicted_ROA"])
                    / abs(result_df[TARGET]).clip(lower=1e-6) * 100)

bank_mape = (result_df.groupby("Bank_Code")
             .agg(Actual_mean=(TARGET, "mean"),
                  Pred_mean=("Predicted_ROA", "mean"),
                  MAPE=("APE", "mean"),
                  MAE=("Predicted_ROA", lambda x: mean_absolute_error(
                      result_df.loc[x.index, TARGET], x)))
             .round(4)
             .sort_values("MAPE"))
print(bank_mape.to_string())

print("\n" + "=" * 70)
print("HOAN THANH SO SANH")
print("=" * 70)
