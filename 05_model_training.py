"""
Phase 5: Model Training & Evaluation
Models: Logistic Regression, Random Forest, XGBoost, LightGBM
Split: Temporal — Train 2002-2018, Test 2019-2022
"""

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (roc_auc_score, classification_report,
                             confusion_matrix, roc_curve, auc)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import lightgbm as lgb

PLOTS  = r"C:\KLTN\credit_risk_model\plots"
MODELS = r"C:\KLTN\credit_risk_model"

print("=" * 60)
print("PHASE 5: MODEL TRAINING")
print("=" * 60)

# ── Load Data ─────────────────────────────────────────────────────────────────
df = pd.read_excel(r"C:\KLTN\credit_risk_model\data\features_dataset.xlsx")
print(f"Loaded: {df.shape}")

with open(r"C:\KLTN\credit_risk_model\feature_list.txt") as f:
    feature_cols = [line.strip() for line in f if line.strip()]

feature_cols = [c for c in feature_cols if c in df.columns]

# --- FIX DATA LEAKAGE ---
LEAKY = [
    "Returns_Over_Assets", "Returns_Over_Equity", "Equity_Over_Total_Assets",
    "Equity_Over_Total_Deposits", "Non_performing_Loans_Ratio", "Non_performing_Loans",
    "Loan_Loss_Provisions_Ratio", "Profits_Before_Tax", "Profits_After_Tax",
    "Net_Interest_Margin", "Bank_Code_ID", "Year_Trend", "Classification"
]
feature_cols = [c for c in feature_cols if c not in LEAKY]
print(f"Features used (after leakage removal): {len(feature_cols)}")

# ── Temporal Split ────────────────────────────────────────────────────────────
train_df = df[df["Year"] <= 2018].copy()
test_df  = df[df["Year"] >= 2019].copy()

X_train = train_df[feature_cols].values
y_train = train_df["Credit_Risk"].values
X_test  = test_df[feature_cols].values
y_test  = test_df["Credit_Risk"].values

print(f"\nTrain: {X_train.shape} | Class dist: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"Test:  {X_test.shape}  | Class dist: {dict(zip(*np.unique(y_test, return_counts=True)))}")

# ── SMOTE to balance training set ────────────────────────────────────────────
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
print(f"\n[SMOTE] Balanced train set: {dict(zip(*np.unique(y_train_bal, return_counts=True)))}")

# ── Define Models ─────────────────────────────────────────────────────────────
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced"))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=3,
        random_state=42, class_weight="balanced", n_jobs=-1
    ),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=1,
        random_state=42, use_label_encoder=False, eval_metric="logloss", verbosity=0
    ),
    "LightGBM": lgb.LGBMClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, class_weight="balanced", verbosity=-1
    ),
}

models["Ensemble"] = StackingClassifier(
    estimators=[(name, m) for name, m in models.items()],
    final_estimator=LogisticRegression(random_state=42),
    cv=5
)

# ── Train & Evaluate ──────────────────────────────────────────────────────────
results = {}
fig_roc, ax_roc = plt.subplots(figsize=(9, 7))

for name, model in models.items():
    print(f"\n{'─'*40}\n[TRAINING] {name}")
    model.fit(X_train_bal, y_train_bal)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_prob)
    report  = classification_report(y_test, y_pred, output_dict=True)
    cm      = confusion_matrix(y_test, y_pred)

    results[name] = {
        "ROC_AUC":   round(roc_auc, 4),
        "Precision": round(report["weighted avg"]["precision"], 4),
        "Recall":    round(report["weighted avg"]["recall"], 4),
        "F1":        round(report["weighted avg"]["f1-score"], 4),
        "model":     model,
        "y_prob":    y_prob,
    }

    print(f"  ROC-AUC:   {roc_auc:.4f}")
    print(f"  F1 (wtd):  {report['weighted avg']['f1-score']:.4f}")
    print(f"  Precision: {report['weighted avg']['precision']:.4f}")
    print(f"  Recall:    {report['weighted avg']['recall']:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={roc_auc:.3f})")

    # Feature importance (tree-based only)
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
        top15 = imp.head(15)
        fig_fi, ax_fi = plt.subplots(figsize=(10, 7))
        ax_fi.barh(top15.index[::-1], top15.values[::-1], color="#2196F3")
        ax_fi.set_title(f"Feature Importances — {name}", fontsize=13, fontweight="bold")
        ax_fi.set_xlabel("Importance")
        plt.tight_layout()
        safe_name = name.replace(" ", "_")
        plt.savefig(f"{PLOTS}/feature_importance_{safe_name}.png", dpi=150)
        plt.close()
        print(f"  [SAVED] Feature importance plot")

# ── Final ROC Curve ───────────────────────────────────────────────────────────
ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.5)")
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
ax_roc.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{PLOTS}/08_roc_curves_all_models.png", dpi=150)
plt.close()
print("\n[SAVED] 08_roc_curves_all_models.png")

# ── Save all models & results ──────────────────────────────────────────────────
with open(f"{MODELS}/all_models.pkl", "wb") as f:
    pickle.dump({k: v["model"] for k, v in results.items()}, f)

# Save results summary (without model objects)
summary = {k: {m: v[m] for m in ["ROC_AUC","Precision","Recall","F1"]} for k, v in results.items()}
pd.DataFrame(summary).T.to_excel(f"{MODELS}/data/model_results.xlsx")
print(f"\n[SAVED] all_models.pkl & model_results.xlsx")

# Pass results to next phase
import json
with open(f"{MODELS}/results_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\nPhase 5 COMPLETE ✓")
