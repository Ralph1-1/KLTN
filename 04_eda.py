"""
Phase 4: Exploratory Data Analysis (EDA)
Generates charts and saves to plots/ folder
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

PLOTS = r"C:\KLTN\credit_risk_model\plots"
plt.style.use("seaborn-v0_8-darkgrid")
PALETTE = ["#2196F3", "#F44336"]  # blue = low risk, red = high risk

print("=" * 60)
print("PHASE 4: EXPLORATORY DATA ANALYSIS")
print("=" * 60)

df = pd.read_excel(r"C:\KLTN\credit_risk_model\data\features_dataset.xlsx")
print(f"Loaded: {df.shape}")

# ── 1. Class Distribution ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
counts = df["Credit_Risk"].value_counts()
bars = ax.bar(["LOW RISK (0)", "HIGH RISK (1)"], counts.values, color=PALETTE, edgecolor="white", linewidth=1.5, width=0.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3, f"{val}\n({val/len(df)*100:.1f}%)",
            ha="center", va="bottom", fontsize=12, fontweight="bold")
ax.set_title("Credit Risk Class Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Bank-Year Observations")
ax.set_ylim(0, counts.max() * 1.2)
plt.tight_layout()
plt.savefig(f"{PLOTS}/01_class_distribution.png", dpi=150)
plt.close()
print("[SAVED] 01_class_distribution.png")

# ── 2. Key Ratio Distributions by Risk Class ──────────────────────────────────
ratio_cols = ["Returns_Over_Assets", "Returns_Over_Equity", "Net_Interest_Margin",
              "Non_Performing_Loans_Ratio", "Cost_Income_Ratios", "Equity_Over_Total_Assets"]
ratio_cols = [c for c in ratio_cols if c in df.columns]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
for i, col in enumerate(ratio_cols[:6]):
    ax = axes[i]
    for risk_val, color, label in zip([0, 1], PALETTE, ["Low Risk", "High Risk"]):
        subset = df[df["Credit_Risk"] == risk_val][col].dropna()
        ax.hist(subset, bins=30, alpha=0.6, color=color, label=label, density=True, edgecolor="none")
    ax.set_title(col.replace("_", " "), fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlabel("Value")
    ax.set_ylabel("Density")
plt.suptitle("Key Financial Ratios: Low Risk vs High Risk", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(f"{PLOTS}/02_ratio_distributions.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 02_ratio_distributions.png")

# ── 3. Correlation Heatmap ────────────────────────────────────────────────────
numeric_df = df.select_dtypes(include=np.number).drop(columns=["Year", "Bank_Code_ID", "Year_Trend"], errors="ignore")
corr = numeric_df.corr()
fig, ax = plt.subplots(figsize=(18, 14))
mask = np.triu(np.ones_like(corr, dtype=bool))
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, center=0, vmin=-1, vmax=1,
            annot=False, linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}/03_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 03_correlation_heatmap.png")

# ── Recover BankType from one-hot columns ────────────────────────────────────
type_cols = [c for c in df.columns if c.startswith("Type_")]
if type_cols:
    df["BankType"] = df[type_cols].idxmax(axis=1).str.replace("Type_", "", regex=False)
else:
    df["BankType"] = "UNKNOWN"
colors_bank = {"JSCB": "#2196F3", "SOCB": "#FF9800", "FOCB": "#4CAF50"}

# ── 4. NPL Ratio Over Time by Bank Type ───────────────────────────────────────
npl_col = [c for c in df.columns if "Non_Performing_Loans_Ratio" in c]
if npl_col:
    npl_col = npl_col[0]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    for btype in ["JSCB", "SOCB", "FOCB"]:
        subset = df[df["BankType"] == btype].groupby("Year")[npl_col].mean()
        ax.plot(subset.index, subset.values, marker="o", linewidth=2,
                label=btype, color=colors_bank.get(btype, "gray"))
    ax.axhline(y=3.0, color="#F44336", linestyle="--", linewidth=1.5, label="SBV 3% threshold")
    ax.set_title("Average NPL Ratio Over Time by Bank Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("NPL Ratio (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/04_npl_over_time.png", dpi=150)
    plt.close()
    print("[SAVED] 04_npl_over_time.png")

# ── 5. ROA Over Time ──────────────────────────────────────────────────────────
roa_col = [c for c in df.columns if "Returns_Over_Assets" in c]
if roa_col:
    roa_col = roa_col[0]
    fig, ax = plt.subplots(figsize=(14, 6))
    for btype in ["JSCB", "SOCB", "FOCB"]:
        subset = df[df["BankType"] == btype].groupby("Year")[roa_col].mean()
        ax.plot(subset.index, subset.values, marker="s", linewidth=2,
                label=btype, color=colors_bank.get(btype, "gray"))
    ax.axhline(y=0.5, color="#F44336", linestyle="--", linewidth=1.5, label="ROA 0.5% threshold")
    ax.set_title("Average ROA Over Time by Bank Type", fontsize=13, fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("ROA (%)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/05_roa_over_time.png", dpi=150)
    plt.close()
    print("[SAVED] 05_roa_over_time.png")

# ── 6. Box Plots: Risk vs Key Ratios ─────────────────────────────────────────
box_cols = ["Returns_Over_Assets", "Net_Interest_Margin", "Non_Performing_Loans_Ratio", "Cost_Income_Ratios"]
box_cols = [c for c in box_cols if c in df.columns]
fig, axes = plt.subplots(1, len(box_cols), figsize=(16, 6))
for ax, col in zip(axes, box_cols):
    data_plot = [df[df["Credit_Risk"]==0][col].dropna(), df[df["Credit_Risk"]==1][col].dropna()]
    bp = ax.boxplot(data_plot, patch_artist=True, widths=0.5,
                    medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(["Low Risk", "High Risk"])
    ax.set_title(col.replace("_", "\n"), fontsize=10, fontweight="bold")
plt.suptitle("Risk Group Comparison — Key Financial Ratios", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}/06_boxplots_risk_comparison.png", dpi=150)
plt.close()
print("[SAVED] 06_boxplots_risk_comparison.png")

# ── 7. Risk heatmap by bank × year ───────────────────────────────────────────
pivot = df.pivot_table(index="Bank_Code", columns="Year", values="Credit_Risk", aggfunc="mean")
fig, ax = plt.subplots(figsize=(18, 9))
sns.heatmap(pivot, cmap="RdYlGn_r", center=0.5, vmin=0, vmax=1, linewidths=0.5,
            linecolor="white", ax=ax, cbar_kws={"label": "Risk Score (0=Low, 1=High)"})
ax.set_title("Credit Risk Heatmap — Bank × Year", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}/07_risk_heatmap_bank_year.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] 07_risk_heatmap_bank_year.png")

print("\nPhase 4 COMPLETE ✓ — All plots saved to plots/")
