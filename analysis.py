"""
Bern climate: how much warmer has it gotten since 1864?

Data: MeteoSwiss, homogeneous climate series (Swiss NBCN),
station Bern/Zollikofen (BER). Source: MeteoSwiss
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

DATA_FILE = Path("data/ogd-nbcn_ber_y.csv")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

# 1. Load the data
df = pd.read_csv(DATA_FILE, sep=";", encoding="latin-1")
df["year"] = pd.to_datetime(df["reference_timestamp"], format="%d.%m.%Y %H:%M").dt.year
df = df.rename(columns={
    "ths200y0": "temp_mean",     # yearly mean temperature in °C
})
df = df[["year", "temp_mean"]].dropna()

# 2. Key numbers
first_year, last_year = df["year"].min(), df["year"].max()
early = df[df["year"] <= 1900]["temp_mean"].mean()
recent = df[df["year"] > last_year - 10]["temp_mean"].mean()


def trend_per_decade(data):
    """Slope of a straight line through the data, in °C per 10 years."""
    slope, _ = np.polyfit(data["year"], data["temp_mean"], 1)
    return slope * 10


print(f"Data from {first_year} to {last_year}")
print(f"Average {first_year}-1900:        {early:.1f} °C")
print(f"Average of the last 10 years:  {recent:.1f} °C")
print(f"Difference:                    {recent - early:+.1f} °C")
print(f"Trend over the whole period:   {trend_per_decade(df):+.2f} °C per decade")
print(f"Trend since 1980:              {trend_per_decade(df[df['year'] >= 1980]):+.2f} °C per decade")

# 3. Shared settings for both charts
reference = df[(df["year"] >= 1901) & (df["year"] <= 2000)]["temp_mean"].mean()
anomaly = df["temp_mean"] - reference
limit = anomaly.abs().max()
norm = plt.Normalize(vmin=-limit, vmax=limit)
cmap = plt.colormaps["RdYlBu_r"]

# 4. Chart: yearly temperature with smoothed trend
trend_line = df["temp_mean"].rolling(10, center=True, min_periods=5).mean()
trend_since_1980 = trend_per_decade(df[df["year"] >= 1980])

fig, ax = plt.subplots(figsize=(11, 5))
ax.axhline(reference, color="gray", linestyle="--", linewidth=1)
ax.text(last_year, reference - 0.25, f"1901-2000 average ({reference:.1f} °C)",
        ha="right", fontsize=9, color="gray")
points = ax.scatter(df["year"], df["temp_mean"], c=anomaly, cmap=cmap, norm=norm,
                    s=25, edgecolor="gray", linewidth=0.3)
colorbar = fig.colorbar(points, ax=ax, pad=0.01)
colorbar.set_label("°C vs. 1901-2000 average\n(+ warmer, − colder)")
ax.plot(df["year"], trend_line, color="black", linewidth=2.5)

ax.text(0.01, 0.97,
        f"{first_year}-1900: {early:.1f} °C\n"
        f"Last 10 years: {recent:.1f} °C\n"
        f"Difference: {recent - early:+.1f} °C\n"
        f"Since 1980: {trend_since_1980:+.1f} °C per decade",
        transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", edgecolor="lightgray"))

legend_items = [
    Line2D([], [], marker="o", linestyle="", markersize=6,
           markerfacecolor="lightgray", markeredgecolor="gray",
           label="One year (colour: difference to 1901-2000, see scale)"),
    Line2D([], [], color="black", linewidth=2.5, label="Trend (smoothed over 10 years)"),
]
ax.legend(handles=legend_items, loc="lower right", frameon=False, fontsize=9)

ax.set_title(f"Yearly mean temperature in Bern, {first_year}-{last_year}", fontsize=13)
ax.set_xlabel("Year")
ax.set_ylabel("Temperature (°C)")
ax.grid(axis="y", alpha=0.3)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
ax.text(1.0, -0.15, "Source: MeteoSwiss", transform=ax.transAxes,
        ha="right", fontsize=8, color="gray")
fig.tight_layout()
fig.savefig(FIG_DIR / "bern_temperature.png", dpi=150, bbox_inches="tight")


# 5. Warming stripes: one stripe per year
fig, ax = plt.subplots(figsize=(11, 3))
ax.bar(df["year"], 1, width=1, color=cmap(norm(anomaly.to_numpy())))
ax.set_xlim(first_year - 0.5, last_year + 0.5)
ax.set_yticks([])
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.set_xlabel("Year")
ax.set_title(f"Warming stripes for Bern, {first_year}-{last_year}\n"
             f"Each stripe is one year, coloured by its difference to the "
             f"1901-2000 average ({reference:.1f} °C)", fontsize=10)
colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, pad=0.02)
colorbar.set_label("°C vs. 1901-2000")
ax.text(1.0, -0.35, "Source: MeteoSwiss", transform=ax.transAxes,
        ha="right", fontsize=8, color="gray")
fig.tight_layout()
fig.savefig(FIG_DIR / "bern_warming_stripes.png", dpi=150, bbox_inches="tight")

print("Charts saved in the folder 'figures'.")