"""
Phase 6: Model Comparison & Final Export
Selects best model, saves predictions, generates final report
"""

import pandas as pd
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

MODELS = r"C:\KLTN\credit_risk_model"
PLOTS  = r"C:\KLTN\credit_risk_model\plots"

print("=" * 60)
print("PHASE 6: MODEL COMPARISON & FINAL OUTPUT")
print("=" * 60)

# ── Load results ──────────────────────────────────────────────────────────────
with open(f"{MODELS}/results_summary.json") as f:
    summary = json.load(f)

results_df = pd.DataFrame(summary).T.reset_index().rename(columns={"index": "Model"})
results_df = results_df.sort_values("ROC_AUC", ascending=False).reset_index(drop=True)
results_df["Rank"] = range(1, len(results_df) + 1)

print("\n[MODEL COMPARISON TABLE]")
print(results_df[["Rank","Model","ROC_AUC","Precision","Recall","F1"]].to_string(index=False))

# ── Best model ────────────────────────────────────────────────────────────────
best_name = results_df.iloc[0]["Model"]
best_auc  = results_df.iloc[0]["ROC_AUC"]
print(f"\n[WINNER] Best model: {best_name} (ROC-AUC = {best_auc:.4f})")

# ── Load best model & generate predictions ────────────────────────────────────
with open(f"{MODELS}/all_models.pkl", "rb") as f:
    all_models = pickle.load(f)

best_model = all_models[best_name]

with open(f"{MODELS}/feature_list.txt") as f:
    feature_cols = [line.strip() for line in f if line.strip()]

df = pd.read_excel(f"{MODELS}/data/features_dataset.xlsx")
feature_cols = [c for c in feature_cols if c in df.columns]

test_df = df[df["Year"] >= 2019].copy()
X_test  = test_df[feature_cols].values

test_df["Predicted_Risk"]      = best_model.predict(X_test)
test_df["Risk_Probability"]    = best_model.predict_proba(X_test)[:, 1].round(4)
test_df["Risk_Label"]          = test_df["Predicted_Risk"].map({0: "LOW RISK", 1: "HIGH RISK"})

# Save predictions
out_pred = f"{MODELS}/predictions_2019_2022.xlsx"
test_df[["Bank_Code", "Year", "Credit_Risk", "Predicted_Risk", "Risk_Probability", "Risk_Label"]].to_excel(
    out_pred, index=False)
print(f"\n[SAVED] {out_pred}")

# ── Save best model ───────────────────────────────────────────────────────────
with open(f"{MODELS}/best_model.pkl", "wb") as f:
    pickle.dump(best_model, f)
print(f"[SAVED] best_model.pkl ({best_name})")

# ── Comparison Chart ─────────────────────────────────────────────────────────
metrics = ["ROC_AUC", "Precision", "Recall", "F1"]
colors  = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]
fig, axes = plt.subplots(1, 4, figsize=(18, 6))
for ax, metric, color in zip(axes, metrics, colors):
    vals   = results_df[metric].astype(float)
    models = results_df["Model"]
    bars   = ax.bar(range(len(models)), vals, color=color, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=20, ha="right", fontsize=9)
    ax.set_title(metric, fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.7, color="red", linestyle="--", linewidth=1, alpha=0.5)
plt.suptitle("Model Performance Comparison — All Metrics", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}/09_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 09_model_comparison.png")

# ── Risk distribution in predictions ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Probability histogram
axes[0].hist(test_df["Risk_Probability"], bins=30, color="#2196F3", edgecolor="white", alpha=0.8)
axes[0].axvline(0.5, color="red", linestyle="--", linewidth=2, label="Decision threshold = 0.5")
axes[0].set_title("Predicted Risk Probability Distribution\n(Test Set 2019–2022)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Probability of HIGH RISK")
axes[0].set_ylabel("Count")
axes[0].legend()

# By bank
bank_risk = test_df.groupby("Bank_Code")["Risk_Probability"].mean().sort_values(ascending=False)
colors_bar = ["#F44336" if v >= 0.5 else "#2196F3" for v in bank_risk.values]
axes[1].bar(bank_risk.index, bank_risk.values, color=colors_bar, edgecolor="white")
axes[1].axhline(0.5, color="red", linestyle="--", linewidth=1.5)
axes[1].set_title("Average Risk Probability per Bank\n(Test Set 2019–2022)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Bank Code")
axes[1].set_ylabel("Avg Risk Probability")
axes[1].tick_params(axis="x", rotation=45)
red_patch   = mpatches.Patch(color="#F44336", label="High Risk (≥0.5)")
blue_patch  = mpatches.Patch(color="#2196F3", label="Low Risk (<0.5)")
axes[1].legend(handles=[red_patch, blue_patch])

plt.tight_layout()
plt.savefig(f"{PLOTS}/10_predictions_analysis.png", dpi=150)
plt.close()
print("[SAVED] 10_predictions_analysis.png")

# ── Final summary report ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("FINAL SUMMARY REPORT")
print("=" * 60)
print(f"\nBest Model:     {best_name}")
print(f"ROC-AUC Score:  {best_auc:.4f}")
print(f"\nTest Set (2019–2022):")
print(f"  Total observations: {len(test_df)}")
print(f"  Predicted HIGH RISK: {(test_df['Predicted_Risk']==1).sum()} ({(test_df['Predicted_Risk']==1).mean()*100:.1f}%)")
print(f"  Predicted LOW RISK:  {(test_df['Predicted_Risk']==0).sum()} ({(test_df['Predicted_Risk']==0).mean()*100:.1f}%)")
print(f"\nOutput Files:")
print(f"  📊 predictions_2019_2022.xlsx")
print(f"  🤖 best_model.pkl")
print(f"  📈 data/model_results.xlsx")
print(f"  🖼  plots/ (10 charts)")
print("\nPhase 6 COMPLETE ✓")
print("\n" + "=" * 60)
print("🎉 ALL PHASES COMPLETE — Credit Risk Model Ready!")
print("=" * 60)
