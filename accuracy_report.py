import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

pred    = pd.read_excel("data/roa_per_bank_level2.xlsx", sheet_name="Predictions")
metrics = pd.read_excel("data/roa_per_bank_level2.xlsx", sheet_name="Error Metrics")

PLOTS = "plots"
GROUP_COLOR = {"SOCB": "#4CAF50", "JSCB": "#2196F3", "FOCB": "#FF9800"}

# ── Compute full accuracy metrics per bank ─────────────────────────────────────
rows = []
for _, m in metrics.iterrows():
    bank = m["Bank_Code"]
    bdf  = pred[pred["Bank_Code"] == bank].sort_values("Year")
    y_actual = bdf["Actual_ROA"].values
    y_pred   = bdf["Predicted_ROA"].values

    mae  = mean_absolute_error(y_actual, y_pred)
    rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
    r2   = r2_score(y_actual, y_pred) if len(y_actual) > 1 else np.nan

    # MAPE — skip years where actual ~ 0 to avoid inf
    mask = np.abs(y_actual) > 0.05
    mape = np.mean(np.abs((y_actual[mask] - y_pred[mask]) / y_actual[mask])) * 100 if mask.sum() > 0 else np.nan
    accuracy_pct = max(0, 100 - mape) if not np.isnan(mape) else np.nan

    # Direction accuracy: did prediction move in same direction as actual?
    if len(y_actual) > 1:
        actual_dir = np.diff(y_actual) > 0
        pred_dir   = np.diff(y_pred)   > 0
        dir_acc    = np.mean(actual_dir == pred_dir) * 100
    else:
        dir_acc = np.nan

    rows.append({
        "Bank":          bank,
        "Group":         m["Bank_Group"],
        "N_Test":        len(bdf),
        "MAE":           round(mae,  4),
        "RMSE":          round(rmse, 4),
        "R2":            round(r2,   4) if not np.isnan(r2) else np.nan,
        "MAPE (%)":      round(mape, 2) if not np.isnan(mape) else np.nan,
        "Accuracy (%)":  round(accuracy_pct, 2) if not np.isnan(accuracy_pct) else np.nan,
        "Dir_Acc (%)":   round(dir_acc, 1) if not np.isnan(dir_acc) else np.nan,
    })

acc_df = pd.DataFrame(rows)

# Sort by Accuracy desc within group
group_order = {"SOCB": 0, "JSCB": 1, "FOCB": 2}
acc_df["_go"] = acc_df["Group"].map(group_order)
acc_df = acc_df.sort_values(["_go", "Accuracy (%)"], ascending=[True, False]).drop(columns="_go").reset_index(drop=True)

# ── Console print ──────────────────────────────────────────────────────────────
SEP = "=" * 95
print(SEP)
print("  PREDICTION ACCURACY — EACH BANK (2019-2022 Test Period)")
print(SEP)
print(f"  {'Bank':<6}  {'Group':<5}  {'MAE':>6}  {'RMSE':>6}  {'R2':>7}  "
      f"{'MAPE (%)':>9}  {'Accuracy (%)':>13}  {'Dir Acc (%)':>12}")
print("-" * 95)

prev_group = None
for _, r in acc_df.iterrows():
    if r["Group"] != prev_group:
        print(f"\n  [{r['Group']}]")
        prev_group = r["Group"]

    acc = f"{r['Accuracy (%)']:>12.2f}%" if not np.isnan(r["Accuracy (%)"]) else "         N/A"
    mpe = f"{r['MAPE (%)']:>8.2f}%" if not np.isnan(r["MAPE (%)"]) else "      N/A"
    r2v = f"{r['R2']:>7.4f}" if not np.isnan(r["R2"]) else "    N/A"
    da  = f"{r['Dir_Acc (%)']:>10.1f}%" if not np.isnan(r["Dir_Acc (%)"]) else "       N/A"
    print(f"  {r['Bank']:<6}  {r['Group']:<5}  {r['MAE']:>6.4f}  {r['RMSE']:>6.4f}  "
          f"{r2v}  {mpe}  {acc}  {da}")

print("\n" + SEP)

# ── Group-level summary ────────────────────────────────────────────────────────
print("\n  ACCURACY SUMMARY BY GROUP")
print("-" * 60)
for grp in ["SOCB", "JSCB", "FOCB"]:
    gdf = acc_df[acc_df["Group"] == grp]
    if gdf.empty: continue
    avg_acc  = gdf["Accuracy (%)"].mean()
    avg_mape = gdf["MAPE (%)"].mean()
    avg_mae  = gdf["MAE"].mean()
    print(f"\n  {grp}:")
    print(f"    Avg Accuracy : {avg_acc:.2f}%")
    print(f"    Avg MAPE     : {avg_mape:.2f}%")
    print(f"    Avg MAE      : {avg_mae:.4f}")
    best  = gdf.loc[gdf["Accuracy (%)"].idxmax()]
    worst = gdf.loc[gdf["Accuracy (%)"].idxmin()]
    print(f"    Best         : {best['Bank']}  ({best['Accuracy (%)']:.2f}%)")
    print(f"    Worst        : {worst['Bank']}  ({worst['Accuracy (%)']:.2f}%)")

overall_acc = acc_df["Accuracy (%)"].mean()
print(f"\n  OVERALL AVG ACCURACY: {overall_acc:.2f}%")
print(SEP)

# ── Save to Excel ──────────────────────────────────────────────────────────────
out = "data/roa_accuracy_report.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as writer:
    acc_df.to_excel(writer, sheet_name="Accuracy per Bank", index=False)

    from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.formatting.rule import ColorScaleRule

    ws = writer.sheets["Accuracy per Bank"]

    # Header
    header_fill = PatternFill("solid", fgColor="1565C0")
    header_font = Font(bold=True, color="FFFFFF", size=10)
    center = Alignment(horizontal="center")
    thin = Side(style="thin", color="BDBDBD")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)

    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = center
        cell.border = border

    # Color scale on Accuracy column (col index = position of "Accuracy (%)")
    cols = list(acc_df.columns)
    acc_col_idx = cols.index("Accuracy (%)") + 1
    acc_col_letter = get_column_letter(acc_col_idx)
    n_rows = len(acc_df) + 1
    ws.conditional_formatting.add(
        f"{acc_col_letter}2:{acc_col_letter}{n_rows}",
        ColorScaleRule(
            start_type="min", start_color="FFCDD2",
            mid_type="percentile", mid_value=50, mid_color="FFF9C4",
            end_type="max", end_color="C8E6C9"
        )
    )
    # Color scale on MAPE column
    mape_col_idx = cols.index("MAPE (%)") + 1
    mape_col_letter = get_column_letter(mape_col_idx)
    ws.conditional_formatting.add(
        f"{mape_col_letter}2:{mape_col_letter}{n_rows}",
        ColorScaleRule(
            start_type="min", start_color="C8E6C9",
            mid_type="percentile", mid_value=50, mid_color="FFF9C4",
            end_type="max", end_color="FFCDD2"
        )
    )

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for cell in row:
            cell.alignment = center
            cell.border = border

    for i, w in enumerate([8,7,7,7,7,8,10,14,13], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "C2"

print(f"[SAVED] {out}")

# ── Figure ─────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

sorted_acc = acc_df.sort_values("Accuracy (%)", ascending=True)
bar_colors = [GROUP_COLOR.get(g, "#9E9E9E") for g in sorted_acc["Group"]]

# ── Panel A: Accuracy % bar chart ─────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :])
bars = ax1.barh(sorted_acc["Bank"], sorted_acc["Accuracy (%)"],
                color=bar_colors, edgecolor="white", height=0.7)

for bar, (_, row) in zip(bars, sorted_acc.iterrows()):
    ax1.text(bar.get_width() + 0.3,
             bar.get_y() + bar.get_height() / 2,
             f"{row['Accuracy (%)']:.1f}%",
             va="center", fontsize=8.5, color="#222222")

ax1.axvline(overall_acc, color="black", linestyle="--", lw=1.5,
            label=f"Avg Accuracy = {overall_acc:.1f}%")
ax1.set_xlabel("Accuracy  (100% - MAPE)", fontsize=11)
ax1.set_title("Prediction Accuracy per Bank (2019-2022)\n"
              "Level 2: Individual Ridge Models   |   Higher is Better",
              fontsize=13, fontweight="bold")
ax1.set_xlim(0, 115)
ax1.grid(axis="x", alpha=0.3)

from matplotlib.patches import Patch
legend_els = [Patch(color=c, label=g) for g, c in GROUP_COLOR.items()]
legend_els += [plt.Line2D([0],[0], color="black", linestyle="--",
                           label=f"Avg = {overall_acc:.1f}%")]
ax1.legend(handles=legend_els, fontsize=9, loc="lower right")

# ── Panel B: MAPE per bank ─────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 0])
sorted_mape = acc_df.sort_values("MAPE (%)", ascending=False)
mape_colors = [GROUP_COLOR.get(g, "#9E9E9E") for g in sorted_mape["Group"]]
ax2.barh(sorted_mape["Bank"], sorted_mape["MAPE (%)"],
         color=mape_colors, edgecolor="white", height=0.7)
avg_mape = acc_df["MAPE (%)"].mean()
ax2.axvline(avg_mape, color="black", linestyle="--", lw=1.5,
            label=f"Avg MAPE = {avg_mape:.1f}%")
ax2.set_xlabel("MAPE — Mean Absolute Percentage Error (%)", fontsize=10)
ax2.set_title("MAPE per Bank\n(Lower is Better)", fontweight="bold")
ax2.legend(fontsize=9)
ax2.grid(axis="x", alpha=0.3)

# ── Panel C: MAE vs Accuracy scatter ──────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
for grp, gc in GROUP_COLOR.items():
    gdf = acc_df[acc_df["Group"] == grp]
    ax3.scatter(gdf["MAE"], gdf["Accuracy (%)"],
                color=gc, s=80, label=grp, edgecolors="white", zorder=3)
    for _, row in gdf.iterrows():
        ax3.annotate(row["Bank"],
                     (row["MAE"], row["Accuracy (%)"]),
                     textcoords="offset points", xytext=(5, 3), fontsize=7.5)

ax3.set_xlabel("MAE (%)", fontsize=10)
ax3.set_ylabel("Accuracy (%)", fontsize=10)
ax3.set_title("MAE vs Accuracy per Bank\n(Top-right = best)", fontweight="bold")
ax3.legend(fontsize=9)
ax3.grid(alpha=0.3)

fig.suptitle("ROA Prediction Accuracy Report — Level 2: Individual Bank Models",
             fontsize=14, fontweight="bold", y=1.01)
plt.savefig(f"{PLOTS}/23_accuracy_report.png", dpi=150, bbox_inches="tight")
plt.close()
print(f"[SAVED] plots/23_accuracy_report.png")
