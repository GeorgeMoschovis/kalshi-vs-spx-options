"""Draw the two charts in results/ from the output of compare.py.

Usage: python src/charts.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PROCESSED, RESULTS = ROOT / "data" / "processed", ROOT / "results"
MIN_BINS = 5  # smaller calibration groups say nothing, so they are not drawn

# One colour per source; the bar chart compares two methods, so it uses two other colours
KALSHI, OPTIONS, MAIN, CHECK_C = "#257de0", "#f47230", "#6a4ce2", "#00b894"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": AXIS, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.8,
})


def wilson(wins, n, z=1.96):
    """95% interval for a share, which also works for few observations."""
    share = wins / n
    centre = (share + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return centre - half, centre + half


def calibration_table(df, column):
    """Group the bins by predicted probability: 0-10%, 10-20%, ..., 90-100%."""
    groups = pd.cut(df[column], np.linspace(0, 1, 11), include_lowest=True)
    table = df.groupby(groups, observed=True).agg(
        predicted=(column, "mean"), actual=("result", "mean"),
        wins=("result", "sum"), bins=("result", "size"))
    table["low"], table["high"] = wilson(table["wins"], table["bins"])
    return table


def titles(ax, title, subtitle):
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=28)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=MUTED, fontsize=9.5)


def calibration_chart(df):
    fig, ax = plt.subplots(figsize=(7, 6.4))
    ax.plot([0, 0.9], [0, 0.9], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
    ax.text(0.76, 0.775, "perfect calibration", rotation=45, rotation_mode="anchor",
            color=MUTED, fontsize=9, ha="center")
    for column, name, color in [("kalshi_prob", "Kalshi", KALSHI),
                                ("options_prob", "SPXW options", OPTIONS)]:
        table = calibration_table(df, column)
        print(f"\nCalibration, {name}\n{table.round(3).to_string()}")
        table = table[table["bins"] >= MIN_BINS]
        ax.vlines(table["predicted"], table["low"], table["high"], color=color, linewidth=1.5, alpha=0.55)
        ax.plot(table["predicted"], table["actual"], color=color, linewidth=2, marker="o",
                markersize=9, markeredgecolor="white", markeredgewidth=1.5, label=name)
    ticks = np.linspace(0, 0.8, 5)
    ax.set(xlim=(0, 0.9), ylim=(0, 0.9), xticks=ticks, yticks=ticks,
           xlabel="Predicted probability (group average)", ylabel="Share of bins that won")
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.grid(True)
    ax.legend(frameon=False, loc="upper left")
    titles(ax, "Calibration at 12:00 ET",
           f"{df['date'].nunique()} days, bins grouped in 10% steps (groups under {MIN_BINS} bins not shown). "
           "Vertical lines: 95% intervals")
    fig.savefig(RESULTS / "calibration.png", dpi=160, bbox_inches="tight")


def distance_chart(tables):
    fig, ax = plt.subplots(figsize=(8.6, 5))
    width = 0.34
    for sample, label, color, side in [("main", "Main sample (mid price)", MAIN, -1),
                                       ("c: no bid counts as 0", "Check (c): no bid counts as 0", CHECK_C, 1)]:
        table = tables[tables["sample"] == sample].reset_index(drop=True)
        x = table.index + side * (width / 2 + 0.01)
        ax.bar(x, 100 * table["mean_diff"], width, color=color, label=label)
        ax.vlines(x, 100 * table["diff_low"], 100 * table["diff_high"], color=INK, linewidth=1)
        # Label only the centre group, which is the main point of the chart
        centre = table.index[table["distance_group"] == "-25 to +25"][0]
        ax.text(x[centre], 100 * table["diff_low"][centre] - 0.12,
                f"{100 * table['mean_diff'][centre]:+.1f}", ha="center", va="top", fontsize=9.5)
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_xticks(table.index, table["distance_group"])
    ax.set(xlabel="Distance of the bin centre from the noon forward (index points)",
           ylabel="Kalshi minus options (percentage points)", ylim=(-4.9, 1.6))
    ax.tick_params(axis="x", length=0)
    ax.grid(True, axis="y")
    ax.legend(frameon=False, loc="lower left")
    titles(ax, "Most of the gap near the forward comes from bins without a bid",
           "Average probability per bin, Kalshi minus options. Vertical lines: 95% bootstrap intervals")
    fig.savefig(RESULTS / "difference_by_distance.png", dpi=160, bbox_inches="tight")


def main():
    RESULTS.mkdir(exist_ok=True)
    calibration_chart(pd.read_csv(PROCESSED / "comparison.csv"))
    distance_chart(pd.read_csv(PROCESSED / "brier_by_distance.csv"))
    print(f"\nSaved 2 charts to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
