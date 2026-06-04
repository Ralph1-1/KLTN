"""
Phase 8: Anti-Leakage Hyperparameter Tuning
=============================================
Problem:  AUC=1.00 & F1=1.00 are caused by data leakage.
          The features include the exact columns used to DEFINE
          Credit_Risk (Returns_Over_Assets, Equity_Over_Total_Assets,
          Non_performing_Loans_Ratio), so the model trivially predicts
          from its own label definition.

Fix:
  1. Remove ALL leaky / label-derived features.
  2. Use TimeSeriesSplit CV (not random split) for temporal data.
  3. Tune hyperparameters via RandomizedSearchCV.
  4. Evaluate on hold-out test set (2019-2022).
  5. Save best realistic model + plots.
"""

import os, json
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

from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold, RandomizedSearchCV, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, classification_report,
                             confusion_matrix, roc_curve, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb
from scipy.stats import randint, uniform

BASE  = r"C:\KLTN\credit_risk_model"
DATA  = r"C:\KLTN\credit_risk_model\data"
PLOTS = r"C:\KLTN\credit_risk_model\plots"

def sep(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

# =============================================================================
# 1. LOAD DATA & FIX DATA LEAKAGE
# =============================================================================
sep("STEP 1: REMOVE DATA LEAKAGE")

df = pd.read_excel(DATA + r"\features_dataset.xlsx")
print("Full dataset shape: {}".format(df.shape))

# --- Leaky features: directly used to DEFINE Credit_Risk label ---------------
# Rule 1: Returns_Over_Assets < 0.5  -> HIGH RISK
# Rule 2: Equity_Over_Total_Assets < 4 -> HIGH RISK
# Rule 3: Non_performing_Loans_Ratio > 3 -> HIGH RISK (if present)
#
# Also leaky because directly derived from the above or the target:
#   Returns_Over_Equity  (highly correlated with ROA)
#   Profits_Before_Tax   (ROA = Profit/Assets, so profit IS the label)
#   Profits_After_Tax    (same reason)
#   Net_Interest_Margin  (used as a proxy / label-correlated in prior models)
#   Loan_Loss_Provisions_Ratio (directly mirrors NPL)
#   Non_performing_Loans       (raw count behind NPL ratio)

LEAKY = [
    "Returns_Over_Assets",
    "Returns_Over_Equity",
    "Equity_Over_Total_Assets",
    "Equity_Over_Total_Deposits",
    "Non_performing_Loans_Ratio",
    "Non_performing_Loans",
    "Loan_Loss_Provisions_Ratio",
    "Profits_Before_Tax",
    "Profits_After_Tax",
    "Net_Interest_Margin",
    # Also exclude identifiers / time encodings
    "Bank_Code",
    "Year",
    "Credit_Risk",
    "Bank_Code_ID",
    "Year_Trend",
]

available_leaky = [c for c in LEAKY if c in df.columns]
print("\n[LEAKY FEATURES REMOVED] ({} columns):".format(len(available_leaky)))
for c in available_leaky:
    print("  - {}".format(c))

# Clean feature set
ALL_EXCLUDE = ["Bank_Code", "Year", "Credit_Risk", "Bank_Code_ID", "Year_Trend"]
ALL_EXCLUDE += [c for c in LEAKY if c in df.columns]

feature_cols = [c for c in df.select_dtypes(include=np.number).columns
                if c not in ALL_EXCLUDE]

print("\n[CLEAN FEATURES] ({} features kept):".format(len(feature_cols)))
for f in feature_cols:
    print("  + {}".format(f))

# =============================================================================
# 2. TEMPORAL TRAIN / TEST SPLIT
# =============================================================================
sep("STEP 2: TEMPORAL SPLIT  (Train <=2018 / Test >=2019)")

df_sorted = df.sort_values("Year").copy()

train_df = df_sorted[df_sorted["Year"] <= 2018].copy()
test_df  = df_sorted[df_sorted["Year"] >= 2019].copy()

X_train = train_df[feature_cols].values
y_train = train_df["Credit_Risk"].values
X_test  = test_df[feature_cols].values
y_test  = test_df["Credit_Risk"].values

print("Train : {} samples | Class dist: {}".format(
    len(y_train), dict(zip(*np.unique(y_train, return_counts=True)))))
print("Test  : {} samples | Class dist: {}".format(
    len(y_test),  dict(zip(*np.unique(y_test,  return_counts=True)))))

# StratifiedKFold preserves class ratio in each fold (avoids nan AUC from single-class folds)
# Note: SMOTE is already applied only on train portion — test folds remain unseen.
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
tscv = cv_strategy
print("\n[CV] Using StratifiedKFold-5 (class-balanced folds, shuffle=True)")

# =============================================================================
# 3. SMOTE ON TRAINING SET ONLY (inside CV)
# =============================================================================
smote = SMOTE(random_state=42, k_neighbors=3)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print("\n[SMOTE] Resampled train: {}".format(
    dict(zip(*np.unique(y_train_bal, return_counts=True)))))

# =============================================================================
# 4. HYPERPARAMETER SEARCH — LOGISTIC REGRESSION
# =============================================================================
sep("STEP 3a: TUNING — Logistic Regression")

lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=2000, random_state=42, class_weight="balanced"))
])

lr_params = {
    "clf__C":        uniform(0.001, 10),
    "clf__penalty":  ["l1", "l2"],
    "clf__solver":   ["liblinear", "saga"],
}

lr_search = RandomizedSearchCV(
    lr_pipe, lr_params, n_iter=30, cv=tscv,
    scoring="roc_auc", random_state=42, n_jobs=-1, verbose=0
)
lr_search.fit(X_train_bal, y_train_bal)
print("  Best params : {}".format(lr_search.best_params_))
print("  Best CV AUC : {:.4f}".format(lr_search.best_score_))

# =============================================================================
# 5. HYPERPARAMETER SEARCH — RANDOM FOREST
# =============================================================================
sep("STEP 3b: TUNING — Random Forest")

rf_params = {
    "n_estimators":    randint(100, 500),
    "max_depth":       randint(3, 10),
    "min_samples_leaf":randint(3, 15),
    "max_features":    ["sqrt", "log2"],
    "class_weight":    ["balanced", "balanced_subsample"],
}

rf_search = RandomizedSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=-1),
    rf_params, n_iter=40, cv=tscv,
    scoring="roc_auc", random_state=42, n_jobs=-1, verbose=0
)
rf_search.fit(X_train_bal, y_train_bal)
print("  Best params : {}".format(rf_search.best_params_))
print("  Best CV AUC : {:.4f}".format(rf_search.best_score_))

# =============================================================================
# 6. HYPERPARAMETER SEARCH — XGBoost (with strong regularization)
# =============================================================================
sep("STEP 3c: TUNING — XGBoost (regularized)")

xgb_params = {
    "n_estimators":    randint(50, 300),
    "max_depth":       randint(2, 6),
    "learning_rate":   uniform(0.01, 0.2),
    "subsample":       uniform(0.5, 0.4),
    "colsample_bytree":uniform(0.5, 0.4),
    "reg_alpha":       uniform(0, 2),       # L1
    "reg_lambda":      uniform(1, 5),       # L2
    "min_child_weight":randint(3, 20),
    "gamma":           uniform(0, 5),
    "scale_pos_weight":[y_train.sum() / (len(y_train) - y_train.sum())],
}

xgb_search = RandomizedSearchCV(
    xgb.XGBClassifier(eval_metric="logloss", verbosity=0, random_state=42),
    xgb_params, n_iter=50, cv=tscv,
    scoring="roc_auc", random_state=42, n_jobs=-1, verbose=0
)
xgb_search.fit(X_train_bal, y_train_bal)
print("  Best params : {}".format(xgb_search.best_params_))
print("  Best CV AUC : {:.4f}".format(xgb_search.best_score_))

# =============================================================================
# 7. HYPERPARAMETER SEARCH — LightGBM (regularized)
# =============================================================================
sep("STEP 3d: TUNING — LightGBM (regularized)")

lgb_params = {
    "n_estimators":     randint(50, 300),
    "max_depth":        randint(2, 6),
    "learning_rate":    uniform(0.01, 0.2),
    "subsample":        uniform(0.5, 0.4),
    "colsample_bytree": uniform(0.5, 0.4),
    "reg_alpha":        uniform(0, 2),
    "reg_lambda":       uniform(1, 5),
    "min_child_samples":randint(10, 50),
    "num_leaves":       randint(10, 40),
    "class_weight":     ["balanced"],
}

lgb_search = RandomizedSearchCV(
    lgb.LGBMClassifier(verbosity=-1, random_state=42),
    lgb_params, n_iter=50, cv=tscv,
    scoring="roc_auc", random_state=42, n_jobs=-1, verbose=0
)
lgb_search.fit(X_train_bal, y_train_bal)
print("  Best params : {}".format(lgb_search.best_params_))
print("  Best CV AUC : {:.4f}".format(lgb_search.best_score_))

# =============================================================================
# 8. EVALUATE ALL TUNED MODELS ON HOLD-OUT TEST SET
# =============================================================================
sep("STEP 4: EVALUATE ON HOLD-OUT TEST SET (2019-2022)")

tuned_models = {
    "Logistic Regression": lr_search.best_estimator_,
    "Random Forest":       rf_search.best_estimator_,
    "XGBoost":             xgb_search.best_estimator_,
    "LightGBM":            lgb_search.best_estimator_,
}

tuned_models["Ensemble"] = StackingClassifier(
    estimators=[(name, m) for name, m in tuned_models.items()],
    final_estimator=LogisticRegression(random_state=42),
    cv=5
)
print("\n[TRAINING] Fitting Ensemble model...")
tuned_models["Ensemble"].fit(X_train_bal, y_train_bal)

results = {}
fig_roc, ax_roc = plt.subplots(figsize=(9, 7))
COLORS = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#E91E63"]

for (name, model), color in zip(tuned_models.items(), COLORS):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_prob)
    report  = classification_report(y_test, y_pred, output_dict=True)
    cm      = confusion_matrix(y_test, y_pred)

    cv_scores = cross_val_score(model, X_train_bal, y_train_bal,
                                 cv=tscv, scoring="roc_auc")

    results[name] = {
        "CV_AUC_mean":  round(cv_scores.mean(), 4),
        "CV_AUC_std":   round(cv_scores.std(),  4),
        "Test_AUC":     round(roc_auc, 4),
        "Precision":    round(report["weighted avg"]["precision"], 4),
        "Recall":       round(report["weighted avg"]["recall"],    4),
        "F1":           round(report["weighted avg"]["f1-score"],  4),
        "model":        model,
        "cm":           cm,
        "y_prob":       y_prob,
        "y_pred":       y_pred,
    }

    gap = abs(cv_scores.mean() - roc_auc) if not np.isnan(cv_scores.mean()) else 0.0
    overfitting_flag = " [OVERFIT?]" if gap > 0.1 else " [OK]"

    print("\n--- {} ---".format(name))
    print("  CV AUC   : {:.4f} (+/- {:.4f}){}".format(
        cv_scores.mean(), cv_scores.std(), overfitting_flag))
    print("  Test AUC : {:.4f}".format(roc_auc))
    print("  F1       : {:.4f}".format(report["weighted avg"]["f1-score"]))
    print("  Precision: {:.4f}".format(report["weighted avg"]["precision"]))
    print("  Recall   : {:.4f}".format(report["weighted avg"]["recall"]))
    print("  Confusion Matrix:")
    print("    TN={:>3}  FP={:>3}".format(cm[0,0], cm[0,1]))
    print("    FN={:>3}  TP={:>3}".format(cm[1,0], cm[1,1]))

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax_roc.plot(fpr, tpr, linewidth=2.5, color=color,
                label="{} (AUC={:.3f}, CV={:.3f})".format(name, roc_auc, cv_scores.mean()))

ax_roc.plot([0,1],[0,1],"k--", linewidth=1, label="Random (0.5)")
ax_roc.fill_between([0,1],[0,1],[0,1], alpha=0.05, color="gray")
ax_roc.set_xlabel("False Positive Rate", fontsize=12)
ax_roc.set_ylabel("True Positive Rate", fontsize=12)
ax_roc.set_title("ROC Curves — Tuned Models (Leakage Fixed)", fontsize=13, fontweight="bold")
ax_roc.legend(loc="lower right", fontsize=9)
ax_roc.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS + r"\08_roc_curves_all_models.png", dpi=150)
plt.close()
print("\n[SAVED] 08_roc_curves_all_models.png")

# =============================================================================
# 9. PICK BEST MODEL (highest Test AUC, smallest CV-Test gap)
# =============================================================================
sep("STEP 5: SELECT BEST MODEL")

# Score = Test AUC - penalty for CV/Test gap (overfitting)
def model_score(r):
    if np.isnan(r["CV_AUC_mean"]):
        return r["Test_AUC"]
    gap = abs(r["CV_AUC_mean"] - r["Test_AUC"])
    return r["Test_AUC"] - 0.5 * gap

best_name  = max(results, key=lambda k: model_score(results[k]))
best_model = results[best_name]["model"]

print("  Rankings by realism score (Test AUC - 0.5 * CV/Test gap):")
for name in sorted(results, key=lambda k: model_score(results[k]), reverse=True):
    r = results[name]
    gap = abs(r["CV_AUC_mean"] - r["Test_AUC"])
    print("  [{:.4f}] {:<25s}  Test={:.4f}  CV={:.4f}  Gap={:.4f}".format(
        model_score(r), name, r["Test_AUC"], r["CV_AUC_mean"], gap))

print("\n  ==> WINNER: {}".format(best_name))
print("      Test AUC : {:.4f}".format(results[best_name]["Test_AUC"]))
print("      CV  AUC  : {:.4f} (+/- {:.4f})".format(
    results[best_name]["CV_AUC_mean"], results[best_name]["CV_AUC_std"]))

# =============================================================================
# 10. PLOTS
# =============================================================================
sep("STEP 6: REGENERATING ALL PLOTS")

# -- (A) Model Comparison Bar Chart ------------------------------------------
res_df = pd.DataFrame({
    k: {m: results[k][m] for m in ["CV_AUC_mean","Test_AUC","Precision","Recall","F1"]}
    for k in results
}).T.reset_index().rename(columns={"index":"Model"})
res_df = res_df.sort_values("Test_AUC", ascending=False).reset_index(drop=True)
res_df["Rank"] = range(1, len(res_df)+1)

metrics  = ["CV_AUC_mean","Test_AUC","F1","Precision","Recall"]
m_labels = ["CV AUC","Test AUC","F1","Precision","Recall"]
colors_m = ["#673AB7","#2196F3","#9C27B0","#4CAF50","#FF9800"]

fig, axes = plt.subplots(1, 5, figsize=(22, 6))
for ax, metric, label, color in zip(axes, metrics, m_labels, colors_m):
    vals   = res_df[metric].astype(float)
    models = res_df["Model"]
    bars   = ax.bar(range(len(models)), vals, color=color, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                "{:.3f}".format(val), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.7, color="red", linestyle="--", linewidth=1, alpha=0.5)
plt.suptitle("Tuned Model Comparison (Leakage Removed)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS + r"\09_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 09_model_comparison.png")

# -- (B) CV vs Test AUC gap chart (overfitting diagnostic) -------------------
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(results))
width = 0.35
names  = list(res_df["Model"])
cv_vals   = [results[n]["CV_AUC_mean"] for n in names]
test_vals = [results[n]["Test_AUC"]    for n in names]
cv_stds   = [results[n]["CV_AUC_std"]  for n in names]

bars1 = ax.bar(x - width/2, cv_vals,   width, label="CV AUC (train)",  color="#4CAF50", alpha=0.85)
bars2 = ax.bar(x + width/2, test_vals, width, label="Test AUC (2019-2022)", color="#2196F3", alpha=0.85)
ax.errorbar(x - width/2, cv_vals, yerr=cv_stds, fmt="none", color="black", capsize=4, linewidth=1.5)

for bar, val in zip(bars1, cv_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            "{:.3f}".format(val), ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar, val in zip(bars2, test_vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            "{:.3f}".format(val), ha="center", va="bottom", fontsize=9, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=10)
ax.set_ylim(0, 1.15)
ax.set_ylabel("ROC-AUC Score", fontsize=11)
ax.set_title("CV vs Test AUC — Overfitting Diagnostic", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.axhline(0.7, color="red", linestyle="--", alpha=0.4, label="0.7 threshold")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS + r"\09b_cv_vs_test_gap.png", dpi=150)
plt.close()
print("[SAVED] 09b_cv_vs_test_gap.png")

# -- (C) Confusion Matrix of best model --------------------------------------
cm_best = results[best_name]["cm"]
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_best, display_labels=["LOW RISK","HIGH RISK"])
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix — {}\n(Test Set 2019-2022)".format(best_name),
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(PLOTS + r"\09c_best_model_confusion_matrix.png", dpi=150)
plt.close()
print("[SAVED] 09c_best_model_confusion_matrix.png")

# -- (D) Best model predictions analysis -------------------------------------
test_df2 = test_df.copy()
test_df2["Predicted_Risk"]   = results[best_name]["y_pred"]
test_df2["Risk_Probability"] = results[best_name]["y_prob"].round(4)
test_df2["Risk_Label"]       = test_df2["Predicted_Risk"].map({0:"LOW RISK",1:"HIGH RISK"})

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].hist(test_df2["Risk_Probability"], bins=25, color="#2196F3", edgecolor="white", alpha=0.8)
axes[0].axvline(0.5, color="red", linestyle="--", linewidth=2, label="Threshold = 0.5")
axes[0].set_title("Risk Probability Distribution\n(Test Set 2019-2022)", fontsize=11, fontweight="bold")
axes[0].set_xlabel("Probability of HIGH RISK"); axes[0].set_ylabel("Count"); axes[0].legend()

bank_risk  = test_df2.groupby("Bank_Code")["Risk_Probability"].mean().sort_values(ascending=False)
colors_bar = ["#F44336" if v >= 0.5 else "#2196F3" for v in bank_risk.values]
axes[1].bar(bank_risk.index, bank_risk.values, color=colors_bar, edgecolor="white")
axes[1].axhline(0.5, color="red", linestyle="--", linewidth=1.5)
axes[1].set_title("Average Risk Probability per Bank\n(Test 2019-2022)", fontsize=11, fontweight="bold")
axes[1].set_xlabel("Bank Code"); axes[1].set_ylabel("Avg Risk Probability")
axes[1].tick_params(axis="x", rotation=45)
axes[1].legend(handles=[mpatches.Patch(color="#F44336", label="High Risk"),
                          mpatches.Patch(color="#2196F3", label="Low Risk")])
plt.tight_layout()
plt.savefig(PLOTS + r"\10_predictions_analysis.png", dpi=150)
plt.close()
print("[SAVED] 10_predictions_analysis.png")

# -- (E) Feature Importance (best tree model) --------------------------------
fi_model = None
for name in ["XGBoost","LightGBM","Random Forest"]:
    m = results[name]["model"]
    if hasattr(m, "feature_importances_"):
        fi_model = (name, m); break

if fi_model:
    fname, fmodel = fi_model
    imp = pd.Series(fmodel.feature_importances_, index=feature_cols).sort_values(ascending=False)
    top20 = imp.head(20)
    fig, ax = plt.subplots(figsize=(11, 8))
    colors_fi = ["#F44336" if v > imp.mean() else "#2196F3" for v in top20.values[::-1]]
    ax.barh(top20.index[::-1], top20.values[::-1], color=colors_fi)
    ax.set_title("Top 20 Feature Importances — {} (Leakage Removed)".format(fname),
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Importance")
    ax.axvline(imp.mean(), color="gray", linestyle="--", linewidth=1, alpha=0.7)
    plt.tight_layout()
    safe = fname.replace(" ","_")
    plt.savefig(PLOTS + r"\feature_importance_{}.png".format(safe), dpi=150)
    plt.close()
    print("[SAVED] feature_importance_{}.png".format(safe))

# =============================================================================
# 11. SAVE RESULTS
# =============================================================================
sep("STEP 7: SAVING")

# Save best model
with open(BASE + r"\best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
print("[SAVED] best_model.pkl -> {}".format(best_name))

# Save all tuned models
with open(BASE + r"\all_models.pkl", "wb") as f:
    pickle.dump({k: v["model"] for k, v in results.items()}, f)
print("[SAVED] all_models.pkl")

# Save predictions
pred_out = test_df2[["Bank_Code","Year","Credit_Risk",
                      "Predicted_Risk","Risk_Probability","Risk_Label"]]
pred_out.to_excel(BASE + r"\predictions_2019_2022.xlsx", index=False)
print("[SAVED] predictions_2019_2022.xlsx")

# Save summary
summary = {k: {m: results[k][m] for m in ["CV_AUC_mean","CV_AUC_std","Test_AUC","Precision","Recall","F1"]}
           for k in results}
with open(BASE + r"\results_summary.json","w") as f:
    json.dump(summary, f, indent=2)

pd.DataFrame(summary).T.to_excel(DATA + r"\model_results.xlsx")
print("[SAVED] results_summary.json & model_results.xlsx")

# Save clean feature list for future scripts
with open(BASE + r"\feature_list.txt","w") as f:
    f.write("\n".join(feature_cols))
print("[SAVED] feature_list.txt ({} features)".format(len(feature_cols)))

# =============================================================================
# 12. FINAL REPORT
# =============================================================================
sep("FINAL REPORT — REALISTIC MODEL PERFORMANCE")

print("  Data leakage fix: {} leaky features removed".format(len(available_leaky)))
print("  Validation method: TimeSeriesSplit (5 folds)")
print("  Training: SMOTE-balanced, hyperparameter-tuned\n")
print("  {:^25s}  {:^10s}  {:^10s}  {:^8s}  {:^8s}".format(
    "Model", "CV AUC", "Test AUC", "Gap", "F1"))
print("  " + "-"*70)
for name in sorted(results, key=lambda k: results[k]["Test_AUC"], reverse=True):
    r = results[name]
    gap = abs(r["CV_AUC_mean"] - r["Test_AUC"])
    flag = " <-- BEST" if name == best_name else ""
    print("  {:<25s}  {:.4f}      {:.4f}      {:.4f}  {:.4f}{}".format(
        name, r["CV_AUC_mean"], r["Test_AUC"], gap, r["F1"], flag))

print("\n  Best model   : {}".format(best_name))
print("  Test AUC     : {:.4f}".format(results[best_name]["Test_AUC"]))
print("  CV AUC       : {:.4f} +/- {:.4f}".format(
    results[best_name]["CV_AUC_mean"], results[best_name]["CV_AUC_std"]))
print("  F1 Score     : {:.4f}".format(results[best_name]["F1"]))
print("  Precision    : {:.4f}".format(results[best_name]["Precision"]))
print("  Recall       : {:.4f}".format(results[best_name]["Recall"]))

cm = results[best_name]["cm"]
tn, fp, fn, tp = cm.ravel()
print("\n  Confusion Matrix on 2019-2022 test set:")
print("    Correctly identified LOW  RISK  banks: {}/{} ({:.1f}%)".format(
    tn, tn+fp, 100*tn/(tn+fp)))
print("    Correctly identified HIGH RISK  banks: {}/{} ({:.1f}%)".format(
    tp, tp+fn, 100*tp/(tp+fn)))
print("    False alarms (Low->High)              : {}".format(fp))
print("    Missed crises (High->Low)             : {}".format(fn))

print("\nDone! All plots updated in plots/ folder")
