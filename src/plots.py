"""Figures: choropleth, top/bottom bar chart, speedup chart."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d0d7de"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
})


def plot_choropleth(agg: pd.DataFrame, geojson: Path, out: Path) -> None:
    gdf = gpd.read_file(geojson).merge(agg, on="neighbourhood", how="left")
    fig, ax = plt.subplots(figsize=(10, 6))
    gdf.plot(
        column="mean_sentiment", cmap="viridis", ax=ax, legend=True,
        edgecolor="white", linewidth=0.6,
        legend_kwds={"label": "Mean VADER compound score", "shrink": 0.6},
        missing_kwds={"color": "#eeeeee", "label": "Too few reviews"},
    )
    # Label only the larger outer areas; inner-city areas are too small to label legibly.
    areas = gdf.to_crs(3111).area
    for (_, r), a in zip(gdf.iterrows(), areas):
        if pd.notna(r["mean_sentiment"]) and a > 2e8:
            p = r.geometry.representative_point()
            ax.annotate(r["neighbourhood"], (p.x, p.y), fontsize=6, ha="center", color=INK)
    ax.set_axis_off()
    ax.set_title("Airbnb guest review sentiment by Melbourne council area", loc="left")
    ax.text(0, -0.02, "Data: Inside Airbnb (CC BY 4.0). Sentiment: VADER. Grey = fewer than threshold reviews.", transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_bottom(agg: pd.DataFrame, out: Path, n: int = 10) -> None:
    s = agg.sort_values("mean_sentiment")
    sel = pd.concat([s.head(n), s.tail(n)]).drop_duplicates("neighbourhood")
    median = agg["mean_sentiment"].median()
    colors = ["#cf6a2b" if v < median else "#2b7bb9" for v in sel["mean_sentiment"]]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(sel) + 1.2))
    ax.barh(sel["neighbourhood"], sel["mean_sentiment"], color=colors)
    lo = sel["mean_sentiment"].min()
    ax.set_xlim(lo - 0.02, sel["mean_sentiment"].max() + 0.01)
    ax.axvline(median, color=MUTED, lw=1, ls="--")
    ax.text(median, len(sel) - 0.4, " median", color=MUTED, fontsize=8, va="bottom")
    ax.set_xlabel("Mean VADER compound score (axis does not start at 0)")
    ax.set_title(f"Highest and lowest {n} council areas by review sentiment", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.5)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_speedup(bench: pd.DataFrame, out: Path, n_texts: int, cpus: int | None) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    w = bench["workers"]
    ax.plot(w, w, ls="--", color=MUTED, lw=1, label="Ideal (linear)")
    ax.plot(w, bench["speedup"], marker="o", color="#2b7bb9", lw=2, label="Measured")
    for x, y in zip(w, bench["speedup"]):
        ax.annotate(f"{y:.1f}x", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xticks(list(w))
    ax.set_xlabel("Worker processes")
    ax.set_ylabel("Speedup vs 1 process")
    ax.set_title(f"VADER scoring speedup ({n_texts:,} reviews, {cpus} CPU cores)", loc="left")
    ax.grid(color=GRID, lw=0.5)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
