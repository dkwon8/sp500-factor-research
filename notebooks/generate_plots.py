"""
Generate all analysis plots for the factor research project.
Saves PNGs to notebooks/ for embedding in the README.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as yf

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.backtest import (
    apply_transaction_costs,
    backtest_long_short,
)
from src.data import load_prices
from src.factors import compute_all_factors
from src.metrics import compute_ic, factor_decay_curve, ic_summary

# ── Style ────────────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = {
    "momentum_12_1": "#2563EB",
    "reversal_1m": "#DC2626",
    "low_volatility": "#059669",
    "beta_neutral_momentum": "#7C3AED",
}
LABELS = {
    "momentum_12_1": "Momentum (12-1)",
    "reversal_1m": "Reversal (1M)",
    "low_volatility": "Low Volatility",
    "beta_neutral_momentum": "Beta-Neutral Mom.",
}

PLOTS_DIR = Path(__file__).parent / "plots"
PLOTS_DIR.mkdir(exist_ok=True)


def save(fig, name):
    fig.savefig(PLOTS_DIR / f"{name}.png", dpi=150, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  Saved {name}.png")


# ── Load data ────────────────────────────────────────────────────────────────
print("Loading prices...")
prices = load_prices()

print("Downloading SPY...")
spy = yf.download(
    "SPY", start="2015-01-01", end="2025-12-31",
    auto_adjust=True, progress=False
)["Close"]
if isinstance(spy, pd.DataFrame):
    spy = spy.iloc[:, 0]

print("Computing factors...")
factors = compute_all_factors(prices, spy)

print("Running backtests...")
results = {}
for name, factor_df in factors.items():
    results[name] = backtest_long_short(factor_df, prices)


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 1: Cumulative long/short returns — all four factors
# ══════════════════════════════════════════════════════════════════════════════
print("\nPlot 1: Cumulative returns...")

fig, ax = plt.subplots(figsize=(12, 6))

for name, res in results.items():
    ls = res["long_short_returns"].dropna()
    cum = (1 + ls).cumprod()
    ax.plot(cum.index, cum.values, label=LABELS[name], color=COLORS[name],
            linewidth=1.8)

ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
ax.set_title("Cumulative Long/Short Returns (Q5 − Q1)", fontsize=14, fontweight="bold")
ax.set_ylabel("Growth of $1")
ax.set_xlabel("")
ax.legend(loc="upper left", framealpha=0.9)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.2f"))

save(fig, "01_cumulative_returns")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 2: Cumulative returns — gross vs post-cost for beta-neutral momentum
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 2: Gross vs post-cost...")

fig, ax = plt.subplots(figsize=(12, 6))

res_bn = results["beta_neutral_momentum"]
ls_gross = res_bn["long_short_returns"].dropna()
turnover = res_bn["turnover"]

for cost, style, alpha in [(0, "-", 1.0), (5, "--", 0.8), (10, ":", 0.6)]:
    if cost == 0:
        ls = ls_gross
        label = "Gross"
    else:
        ls = apply_transaction_costs(ls_gross, turnover, cost_bps=cost)
        label = f"After {cost}bps/side"
    cum = (1 + ls).cumprod()
    ax.plot(cum.index, cum.values, label=label, color=COLORS["beta_neutral_momentum"],
            linestyle=style, alpha=alpha, linewidth=1.8)

ax.axhline(1.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)
ax.set_title("Beta-Neutral Momentum — Transaction Cost Sensitivity", fontsize=14,
             fontweight="bold")
ax.set_ylabel("Growth of $1")
ax.legend(loc="upper left", framealpha=0.9)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%.2f"))

save(fig, "02_cost_sensitivity")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 3: IC time series with 12-month rolling average (beta-neutral only)
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 3: IC time series...")

fig, ax = plt.subplots(figsize=(12, 5))

ic_bn = compute_ic(factors["beta_neutral_momentum"], prices, horizon_months=1)
rolling_ic = ic_bn.rolling(12, min_periods=6).mean()

ax.bar(ic_bn.index, ic_bn.values, width=25, alpha=0.35,
       color=COLORS["beta_neutral_momentum"], label="Monthly IC")
ax.plot(rolling_ic.index, rolling_ic.values, color=COLORS["beta_neutral_momentum"],
        linewidth=2.2, label="12-Month Rolling Mean")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Beta-Neutral Momentum — Monthly IC (1M Forward)", fontsize=14,
             fontweight="bold")
ax.set_ylabel("Spearman IC")
ax.legend(loc="upper left", framealpha=0.9)

save(fig, "03_ic_timeseries")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 4: Factor decay curves — all four factors
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 4: Factor decay curves...")

fig, ax = plt.subplots(figsize=(10, 6))
horizons = [1, 2, 3, 6, 12]

for name, factor_df in factors.items():
    decay = factor_decay_curve(factor_df, prices, horizons=horizons)
    ax.plot(horizons, decay["mean_ic"].values, marker="o", label=LABELS[name],
            color=COLORS[name], linewidth=2, markersize=7)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Factor Decay — Mean IC by Forecast Horizon", fontsize=14,
             fontweight="bold")
ax.set_xlabel("Horizon (Months)")
ax.set_ylabel("Mean IC")
ax.set_xticks(horizons)
ax.legend(loc="best", framealpha=0.9)

save(fig, "04_factor_decay")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 5: Quintile monotonicity — average monthly return by quintile
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 5: Quintile returns...")

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

for ax, (name, res) in zip(axes.flat, results.items()):
    qr = res["quintile_returns"].dropna()
    means = qr.mean() * 12 * 100  # annualized, in percent

    bars = ax.bar(
        [f"Q{i}" for i in range(1, 6)],
        means.values,
        color=[COLORS[name] if i in (0, 4) else "lightgray" for i in range(5)],
        edgecolor="gray",
        linewidth=0.5,
    )

    # Highlight Q1 and Q5
    bars[0].set_alpha(0.6)
    bars[4].set_alpha(1.0)

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(LABELS[name], fontsize=12, fontweight="bold")
    ax.set_ylabel("Ann. Return (%)")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))

fig.suptitle("Quintile Returns — Annualized Average by Factor Score Bucket",
             fontsize=14, fontweight="bold", y=1.01)
fig.tight_layout()

save(fig, "05_quintile_returns")


# ══════════════════════════════════════════════════════════════════════════════
# PLOT 6: Summary statistics table as a figure
# ══════════════════════════════════════════════════════════════════════════════
print("Plot 6: Summary table...")

rows = []
for name, res in results.items():
    ls = res["long_short_returns"].dropna()
    to = res["turnover"]
    ic = compute_ic(factors[name], prices, horizon_months=1)
    s = ic_summary(ic)

    ann_ret = ls.mean() * 12
    ann_vol = ls.std() * np.sqrt(12)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

    ls_ac = apply_transaction_costs(ls, to, cost_bps=5)
    sharpe_ac = (ls_ac.mean() * 12) / (ls_ac.std() * np.sqrt(12))

    # Max drawdown
    cum = (1 + ls).cumprod()
    peak = cum.cummax()
    dd = (cum - peak) / peak
    max_dd = dd.min()

    rows.append({
        "Factor": LABELS[name],
        "Ann. Return": f"{ann_ret:.2%}",
        "Ann. Vol": f"{ann_vol:.2%}",
        "Sharpe": f"{sharpe:.2f}",
        "Sharpe (5bps)": f"{sharpe_ac:.2f}",
        "Mean IC": f"{s['mean_ic']:.4f}",
        "IC IR": f"{s['ic_ir']:.3f}",
        "Hit Rate": f"{s['hit_rate']:.1%}",
        "Turnover": f"{to.mean():.1%}",
        "Max DD": f"{max_dd:.1%}",
    })

summary_df = pd.DataFrame(rows)

fig, ax = plt.subplots(figsize=(14, 3))
ax.axis("off")

table = ax.table(
    cellText=summary_df.values,
    colLabels=summary_df.columns,
    cellLoc="center",
    loc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.6)

# Style header
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor("#2563EB")
        cell.set_text_props(color="white", fontweight="bold")
    else:
        cell.set_facecolor("#F8FAFC" if row % 2 == 0 else "white")

fig.suptitle("Factor Performance Summary — S&P 500, 2015–2025",
             fontsize=13, fontweight="bold", y=0.95)

save(fig, "06_summary_table")


print(f"\nAll plots saved to {PLOTS_DIR.resolve()}")
print("Done.")