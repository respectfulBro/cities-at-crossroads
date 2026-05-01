import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

DIR = "/Users/amansingh/Desktop/cities-at-crossroads/msw-projections/"

# ── Load ──────────────────────────────────────────────────────────────────────
waste_raw = pd.read_csv(DIR + "What_a_Waste_3.0_CITY_Dataset_&_Codebook - City dataset.csv",
                        low_memory=False)
pop_raw   = pd.read_csv(DIR + "Annual Population growth cities - Data.csv",
                        low_memory=False)

PROJ_YEARS = list(range(2025, 2051))
RATE_COLS  = [str(y) for y in range(1975, 2051)]

# ── Clean waste dataset ───────────────────────────────────────────────────────
waste = waste_raw[[
    "iso3c", "city_name",
    "population_number_of_people",
    "msw_total_msw_generated_tons_per_year",
    "msw_total_msw_generation_year",
    "income_id_2022"
]].copy()

waste.columns = ["iso3", "city", "pop_base", "msw_tons", "msw_year", "income"]
waste["city"]    = waste["city"].str.strip().str.lower()
waste["iso3"]    = waste["iso3"].str.strip().str.upper()
waste["pop_base"]= pd.to_numeric(waste["pop_base"], errors="coerce")
waste["msw_tons"]= pd.to_numeric(waste["msw_tons"], errors="coerce")
waste["msw_year"]= pd.to_numeric(waste["msw_year"], errors="coerce").fillna(2020).astype(int)
waste = waste.dropna(subset=["pop_base", "msw_tons"])
waste = waste[waste["msw_tons"] > 0]

# ── Clean pop dataset ─────────────────────────────────────────────────────────
pop = pop_raw.copy()
pop["city_key"] = pop["City_Name"].str.strip().str.lower()
pop["iso3"]     = pop["ISO3_Code"].str.strip().str.upper()

# Convert rate columns to numeric
for col in RATE_COLS:
    if col in pop.columns:
        pop[col] = pd.to_numeric(pop[col], errors="coerce")

# ── Match cities ──────────────────────────────────────────────────────────────
merged = waste.merge(
    pop[["city_key", "iso3"] + [c for c in RATE_COLS if c in pop.columns]],
    left_on=["city", "iso3"],
    right_on=["city_key", "iso3"],
    how="inner"
).drop(columns=["city_key"])

print(f"Cities in waste dataset : {len(waste)}")
print(f"Cities in pop dataset   : {len(pop)}")
print(f"Matched cities          : {len(merged)}")

# ── Project population to 2050 using compound growth rates ───────────────────
def project_population(row, target_years):
    pop_t = float(row["pop_base"])
    base_yr = int(row["msw_year"])
    result = {}
    current_pop = pop_t
    current_yr  = base_yr

    all_years = list(range(base_yr, 2051))
    for yr in all_years:
        rate_col = str(yr)
        if rate_col in row.index:
            rate = row[rate_col]
            if pd.notna(rate):
                current_pop *= (1 + rate / 100)
            # else keep flat if rate missing
        if yr in target_years:
            result[yr] = current_pop
        current_yr = yr
    return pd.Series(result)

proj_pops = merged.apply(lambda r: project_population(r, PROJ_YEARS), axis=1)
proj_pops.columns = [f"pop_{y}" for y in PROJ_YEARS]
merged = pd.concat([merged.reset_index(drop=True), proj_pops], axis=1)

# ── Cross-sectional regression: log(MSW) ~ log(population) ───────────────────
log_pop = np.log(merged["pop_base"])
log_msw = np.log(merged["msw_tons"])

slope, intercept, r, p_val, se = stats.linregress(log_pop, log_msw)
r2 = r ** 2

print(f"\nRegression (log-log):  log(MSW) = {intercept:.3f} + {slope:.3f} * log(pop)")
print(f"  R² = {r2:.3f}   p = {p_val:.4e}   SE = {se:.4f}")
print(f"  Elasticity: 1% population growth → {slope:.2f}% MSW growth")

# Also run linear for comparison
slope_lin, int_lin, r_lin, p_lin, _ = stats.linregress(
    merged["pop_base"], merged["msw_tons"]
)
print(f"\nRegression (linear):   MSW = {int_lin:.0f} + {slope_lin:.4f} * pop")
print(f"  R² = {r_lin**2:.3f}   p = {p_lin:.4e}")

# Use log-log model for projections (better fit for wide pop range)
def predict_msw(pop_val):
    return np.exp(intercept + slope * np.log(pop_val))

# ── Build projection table ────────────────────────────────────────────────────
proj_rows = []
for _, row in merged.iterrows():
    base = {"city": row["city"].title(), "iso3": row["iso3"],
            "income": row["income"],
            "pop_base": row["pop_base"], "msw_base": row["msw_tons"],
            "msw_year": int(row["msw_year"])}
    for yr in PROJ_YEARS:
        base[f"msw_{yr}"] = predict_msw(row[f"pop_{yr}"])
    proj_rows.append(base)

proj_df = pd.DataFrame(proj_rows)

# ── Aggregate totals ──────────────────────────────────────────────────────────
agg_base = proj_df["msw_base"].sum()
agg_proj = {yr: proj_df[f"msw_{yr}"].sum() for yr in PROJ_YEARS}
print(f"\nAggregate MSW (matched cities):")
print(f"  Baseline (survey year) : {agg_base/1e6:.2f} M tonnes/yr")
print(f"  Projected 2025         : {agg_proj[2025]/1e6:.2f} M tonnes/yr")
print(f"  Projected 2035         : {agg_proj[2035]/1e6:.2f} M tonnes/yr")
print(f"  Projected 2050         : {agg_proj[2050]/1e6:.2f} M tonnes/yr")
print(f"  Growth 2025→2050       : {(agg_proj[2050]/agg_proj[2025]-1)*100:.1f}%")

# Top 10 cities by projected 2050 MSW
top10 = proj_df.nlargest(10, "msw_2050")[["city","iso3","msw_base","msw_2025","msw_2050"]]
print(f"\nTop 10 cities by projected 2050 MSW (tonnes/yr):")
print(top10.to_string(index=False))

# ── Plot ──────────────────────────────────────────────────────────────────────
plt.style.use("default")
BG    = "#ffffff"
PANEL = "#f8f9fa"
TEXT  = "#1a1a2e"
GRID  = "#e0e0e0"
C1    = "#1d6fc4"   # blue  – regression / aggregate
C2    = "#e05c1a"   # orange – top cities
C3    = "#2a9d5c"   # green
C4    = "#c2185b"   # pink

fig = plt.figure(figsize=(16, 12), facecolor=BG)
fig.suptitle("Municipal Solid Waste Projections to 2050\nCross-city regression on matched population data",
             fontsize=13, fontweight="bold", color=TEXT, y=0.98)

gs = fig.add_gridspec(2, 2, hspace=0.44, wspace=0.32,
                      left=0.07, right=0.97, top=0.93, bottom=0.07)

ax1 = fig.add_subplot(gs[0, 0])   # scatter regression
ax2 = fig.add_subplot(gs[0, 1])   # aggregate projection
ax3 = fig.add_subplot(gs[1, 0])   # top-10 city projections
ax4 = fig.add_subplot(gs[1, 1])   # income-group breakdown

for ax in [ax1, ax2, ax3, ax4]:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_edgecolor("#cccccc")
    ax.grid(color=GRID, linewidth=0.6, linestyle="--", alpha=0.9)

# ── Panel 1: regression scatter ───────────────────────────────────────────────
ax1.scatter(merged["pop_base"] / 1e6, merged["msw_tons"] / 1e6,
            s=28, alpha=0.65, color=C1, edgecolors="white", linewidth=0.4, zorder=3)

pop_range = np.logspace(
    np.log10(merged["pop_base"].min()),
    np.log10(merged["pop_base"].max()), 200
)
ax1.plot(pop_range / 1e6,
         np.array([predict_msw(p) for p in pop_range]) / 1e6,
         color=C2, lw=1.8, zorder=4,
         label=f"Log-log fit  R²={r2:.2f}")

# Label a few notable cities
notable = ["Lagos", "Mumbai", "Beijing", "Cairo", "Jakarta", "Dhaka", "Istanbul"]
for _, row in merged[merged["city"].str.title().isin(notable)].iterrows():
    ax1.annotate(row["city"].title(),
                 xy=(row["pop_base"]/1e6, row["msw_tons"]/1e6),
                 xytext=(5, 3), textcoords="offset points",
                 fontsize=6.5, color=TEXT, alpha=0.85)

ax1.set_xscale("log"); ax1.set_yscale("log")
ax1.set_xlabel("Population (millions, log scale)", fontsize=9, color=TEXT)
ax1.set_ylabel("MSW generated (Mt/yr, log scale)", fontsize=9, color=TEXT)
ax1.set_title("Population vs MSW — Cross-City Regression", color=TEXT, fontsize=10, pad=8)
ax1.legend(fontsize=8, framealpha=0.85, labelcolor=TEXT, edgecolor="#cccccc")

stat_txt = f"y = e^{intercept:.2f} · x^{slope:.2f}\nn = {len(merged)}  R² = {r2:.3f}  p < 0.001"
ax1.text(0.97, 0.05, stat_txt, transform=ax1.transAxes, fontsize=7.5,
         color=TEXT, ha="right", va="bottom",
         bbox=dict(facecolor="#eeeeee", edgecolor="#cccccc", boxstyle="round,pad=0.4"))

# ── Panel 2: aggregate MSW projection ────────────────────────────────────────
proj_totals = [agg_proj[y] / 1e6 for y in PROJ_YEARS]
ax2.fill_between(PROJ_YEARS, proj_totals, alpha=0.18, color=C1)
ax2.plot(PROJ_YEARS, proj_totals, color=C1, lw=2, label="Projected total (matched cities)")
ax2.axhline(agg_base / 1e6, color=C2, lw=1.3, linestyle="--",
            label=f"Survey baseline: {agg_base/1e6:.1f} Mt")

ax2.set_xlabel("Year", fontsize=9, color=TEXT)
ax2.set_ylabel("Total MSW (Mt/yr)", fontsize=9, color=TEXT)
ax2.set_title("Aggregate MSW Projection 2025–2050", color=TEXT, fontsize=10, pad=8)
ax2.xaxis.set_major_locator(ticker.MultipleLocator(5))
ax2.legend(fontsize=8, framealpha=0.85, labelcolor=TEXT, edgecolor="#cccccc")

growth_pct = (agg_proj[2050] / agg_proj[2025] - 1) * 100
ax2.text(0.97, 0.05,
         f"+{growth_pct:.1f}% by 2050\nvs 2025",
         transform=ax2.transAxes, fontsize=8, color=TEXT, ha="right", va="bottom",
         bbox=dict(facecolor="#eeeeee", edgecolor="#cccccc", boxstyle="round,pad=0.4"))

# ── Panel 3: top-10 cities ────────────────────────────────────────────────────
colors_cycle = [C1, C2, C3, C4, "#7c3aed", "#0891b2", "#d97706",
                "#059669", "#dc2626", "#6d28d9"]

top10_sorted = proj_df.nlargest(10, "msw_2050").reset_index(drop=True)
for i, (_, row) in enumerate(top10_sorted.iterrows()):
    y_vals = [row[f"msw_{yr}"] / 1e6 for yr in PROJ_YEARS]
    ax3.plot(PROJ_YEARS, y_vals, lw=1.5, color=colors_cycle[i],
             label=row["city"].title())
    ax3.scatter([2050], [row["msw_2050"] / 1e6], s=30,
                color=colors_cycle[i], zorder=4)

ax3.set_xlabel("Year", fontsize=9, color=TEXT)
ax3.set_ylabel("MSW (Mt/yr)", fontsize=9, color=TEXT)
ax3.set_title("Top 10 Cities — Projected MSW to 2050", color=TEXT, fontsize=10, pad=8)
ax3.xaxis.set_major_locator(ticker.MultipleLocator(5))
ax3.legend(fontsize=7, framealpha=0.85, labelcolor=TEXT,
           edgecolor="#cccccc", ncol=2)

# ── Panel 4: income-group breakdown ──────────────────────────────────────────
income_order = ["LIC", "LMIC", "UMIC", "HIC"]
income_labels = {"LIC": "Low income", "LMIC": "Lower-middle",
                 "UMIC": "Upper-middle", "HIC": "High income"}
inc_colors    = [C4, C2, C3, C1]

for inc, col in zip(income_order, inc_colors):
    grp = proj_df[proj_df["income"] == inc]
    if grp.empty:
        continue
    totals = [grp[f"msw_{yr}"].sum() / 1e6 for yr in PROJ_YEARS]
    ax4.plot(PROJ_YEARS, totals, lw=1.8, color=col,
             label=f"{income_labels.get(inc, inc)} (n={len(grp)})")
    ax4.fill_between(PROJ_YEARS, totals, alpha=0.08, color=col)

ax4.set_xlabel("Year", fontsize=9, color=TEXT)
ax4.set_ylabel("Total MSW (Mt/yr)", fontsize=9, color=TEXT)
ax4.set_title("MSW by Income Group", color=TEXT, fontsize=10, pad=8)
ax4.xaxis.set_major_locator(ticker.MultipleLocator(5))
ax4.legend(fontsize=8, framealpha=0.85, labelcolor=TEXT, edgecolor="#cccccc")

plt.savefig(DIR + "MSW_projections.png", dpi=160, bbox_inches="tight", facecolor=BG)
print(f"\nFigure saved → MSW_projections.png")

# Save projection table
proj_df.to_csv(DIR + "MSW_projections_table.csv", index=False)
print("Table  saved → MSW_projections_table.csv")

plt.show()
