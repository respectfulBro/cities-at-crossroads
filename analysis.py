import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

# ── Load data ────────────────────────────────────────────────────────────────
annual = pd.read_csv("Mumbai_LST_Annual_2003_2024.csv")
penalty = pd.read_csv("Mumbai_LST_HeatPenalty_2003_2024.csv")

annual["year"] = annual["year"].astype(int)
penalty["year"] = penalty["year"].astype(int)

slum   = annual[annual["zone"] == "Slum zones"].set_index("year")["LST_C"]
formal = annual[annual["zone"] == "Formal housing"].set_index("year")["LST_C"]
years  = slum.index.values

# ── Statistical tests ─────────────────────────────────────────────────────────
diff = slum.values - formal.values

t_stat, p_val = stats.ttest_rel(slum.values, formal.values)
w_stat, p_wil = stats.wilcoxon(slum.values, formal.values)

slope_s, int_s, r_s, _, se_s = stats.linregress(years, slum.values)
slope_f, int_f, r_f, _, se_f = stats.linregress(years, formal.values)
slope_d, int_d, r_d, p_d, _  = stats.linregress(years, diff)

print("=" * 58)
print("  Mumbai LST: Slum vs Formal  |  2003–2024")
print("=" * 58)
print(f"\n  Mean LST (slum)  :  {slum.mean():.2f} °C")
print(f"  Mean LST (formal):  {formal.mean():.2f} °C")
print(f"  Mean difference  :  {diff.mean():.2f} °C  (slum warmer)")
print(f"\n  Paired t-test    :  t = {t_stat:.3f},  p = {p_val:.4f}")
print(f"  Wilcoxon test    :  W = {w_stat:.0f},   p = {p_wil:.4f}")
print(f"\n  Trend – slum     :  {slope_s:+.4f} °C/yr  (R²={r_s**2:.3f})")
print(f"  Trend – formal   :  {slope_f:+.4f} °C/yr  (R²={r_f**2:.3f})")
print(f"  Trend – gap      :  {slope_d:+.4f} °C/yr  (p={p_d:.4f})")
sig = "widening" if slope_d > 0 and p_d < 0.05 else \
      "narrowing" if slope_d < 0 and p_d < 0.05 else "no significant change"
print(f"  → Heat gap is {sig} over time")
print("=" * 58)

# ── Style ─────────────────────────────────────────────────────────────────────
plt.style.use("default")
BG    = "#ffffff"
PANEL = "#f8f9fa"
SLUM  = "#e05c1a"
FORM  = "#1d6fc4"
DIFF  = "#c2185b"
GRID  = "#e0e0e0"
TEXT  = "#1a1a2e"

fig = plt.figure(figsize=(14, 10), facecolor=BG)
fig.suptitle("Mumbai Land Surface Temperature · Slum vs Formal Housing · 2003–2024",
             fontsize=13, fontweight="bold", color=TEXT, y=0.98)

gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.32,
                      left=0.07, right=0.97, top=0.93, bottom=0.07)

ax1 = fig.add_subplot(gs[0, :])   # main LST comparison (full width)
ax2 = fig.add_subplot(gs[1, 0])   # heat gap
ax3 = fig.add_subplot(gs[1, 1])   # heat penalty from second CSV

for ax in [ax1, ax2, ax3]:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)
    for sp in ax.spines.values():
        sp.set_edgecolor("#cccccc")
    ax.grid(color=GRID, linewidth=0.6, linestyle="--", alpha=0.9)
    ax.set_xlim(years[0] - 0.5, years[-1] + 0.5)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(4))

# ── Panel 1: raw LST + trend lines ───────────────────────────────────────────
trend_x = np.linspace(years[0], years[-1], 200)

ax1.plot(years, slum.values,   "o-", color=SLUM,  lw=1.8, ms=5,
         label="Slum zones", zorder=3)
ax1.plot(years, formal.values, "s-", color=FORM,  lw=1.8, ms=5,
         label="Formal housing", zorder=3)

ax1.plot(trend_x, slope_s * trend_x + int_s, "--", color=SLUM,  lw=1.2, alpha=0.6)
ax1.plot(trend_x, slope_f * trend_x + int_f, "--", color=FORM,  lw=1.2, alpha=0.6)

ax1.fill_between(years, slum.values, formal.values,
                 alpha=0.12, color=DIFF, label="Heat gap")

ax1.set_title("Annual Mean LST with Linear Trend", color=TEXT,
              fontsize=10, pad=8)
ax1.set_ylabel("LST (°C)", fontsize=9)

sig_label = f"p = {p_val:.4f}  {'✓ significant' if p_val < 0.05 else '✗ not significant'}"
ax1.text(0.02, 0.95, sig_label, transform=ax1.transAxes,
         fontsize=8.5, color=TEXT,
         bbox=dict(facecolor="#eeeeee", edgecolor="#cccccc", boxstyle="round,pad=0.4"),
         va="top")

legend = ax1.legend(fontsize=9, framealpha=0.85,
                    labelcolor=TEXT, edgecolor="#cccccc")

# ── Panel 2: heat gap (slum − formal) + trend ────────────────────────────────
ax2.bar(years, diff, color=DIFF, alpha=0.6, width=0.7, zorder=3)
ax2.plot(trend_x, slope_d * trend_x + int_d, "--",
         color="#880e4f", lw=1.6, label=f"Trend: {slope_d:+.4f} °C/yr")
ax2.axhline(diff.mean(), color="#880e4f", lw=0.9, linestyle=":",
            label=f"Mean: {diff.mean():.2f} °C")
ax2.set_title("Slum Heat Penalty (Slum − Formal)", color=TEXT,
              fontsize=10, pad=8)
ax2.set_ylabel("ΔT (°C)", fontsize=9)

trend_label = f"Trend {'widening ↑' if slope_d > 0 else 'narrowing ↓'}  p={p_d:.3f}"
ax2.text(0.04, 0.95, trend_label, transform=ax2.transAxes,
         fontsize=8, color=TEXT,
         bbox=dict(facecolor="#eeeeee", edgecolor="#cccccc", boxstyle="round,pad=0.4"),
         va="top")
ax2.legend(fontsize=8, framealpha=0.85, labelcolor=TEXT, edgecolor="#cccccc")

# ── Panel 3: heat penalty from second CSV ────────────────────────────────────
pen_years = penalty["year"].values
pen_vals  = penalty["LST_diff_C"].values
sl_p, in_p, r_p, p_p, _ = stats.linregress(pen_years, pen_vals)

ax3.plot(pen_years, pen_vals, "o-", color="#6d28d9", lw=1.8, ms=5,
         label="Heat penalty", zorder=3)
ax3.plot(trend_x, sl_p * trend_x + in_p, "--",
         color="#4c1d95", lw=1.4, alpha=0.8,
         label=f"Trend: {sl_p:+.4f} °C/yr")
ax3.fill_between(pen_years, pen_vals, pen_vals.min(),
                 alpha=0.12, color="#6d28d9")
ax3.set_title("Recorded Heat Penalty (GEE Export)", color=TEXT,
              fontsize=10, pad=8)
ax3.set_ylabel("LST Difference (°C)", fontsize=9)
ax3.legend(fontsize=8, framealpha=0.85, labelcolor=TEXT, edgecolor="#cccccc")

plt.savefig("LST_analysis.png", dpi=160, bbox_inches="tight", facecolor=BG)
print("\n  Figure saved → LST_analysis.png")
plt.show()
