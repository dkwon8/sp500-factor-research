"""
Information Coefficient (IC) and factor decay analysis.

Information Coefficient: the Spearman rank correlation between a factor's
score at time t and forward returns at time t+h. It answers:
"how well does the score predict the ranking of future returns?"

    IC = 0.00  →  no predictive power
    IC = 0.03  →  meaningful signal at the monthly horizon
    IC = 0.05  →  strong signal
    IC > 0.10  →  usually too good to be true, check for look-ahead

IC is the quant researcher's default metric because it's directly tied
to Sharpe via the Fundamental Law of Active Management:

    Sharpe ≈ IC × sqrt(breadth)

where breadth is the number of independent bets per year. So IC of 0.03
across ~500 stocks × 12 months = 6,000 bets/yr →
Sharpe ≈ 0.03 × sqrt(6,000) ≈ 2.3 in theory. Reality is much lower
because bets aren't independent, but the intuition holds.

Factor decay: how does IC change as we extend the forecast horizon?
Fast decay (IC drops rapidly with horizon) means the signal is short-lived
and demands high turnover. Slow decay means the signal is durable and
supports lower-turnover implementation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_ic(
    factor: pd.DataFrame,
    prices: pd.DataFrame,
    horizon_months: int = 1,
) -> pd.Series:
    """
    Compute Spearman rank IC at each rebalance date.

    Parameters
    ----------
    factor : pd.DataFrame
        Wide DataFrame of factor scores (date x ticker).
    prices : pd.DataFrame
        Wide DataFrame of prices, same index.
    horizon_months : int
        Forecast horizon in months. IC at horizon h measures the
        correlation between factor score at t and return from t to t+h.

    Returns
    -------
    pd.Series
        IC value per rebalance date.
    """
    # Rebalance dates = month-ends
    rebalance_dates = pd.DatetimeIndex(
        prices.groupby(prices.index.to_period("M"))
        .apply(lambda g: g.index[-1])
        .values
    )

    factor_at_rebal = factor.reindex(rebalance_dates)
    prices_at_rebal = prices.reindex(rebalance_dates)

    # Forward h-month return: (P_{t+h} - P_t) / P_t
    forward_returns = prices_at_rebal.pct_change(
        periods=horizon_months, fill_method=None
    ).shift(-horizon_months)

    ics = pd.Series(index=rebalance_dates, dtype=float)

    for date in rebalance_dates:
        if date not in factor_at_rebal.index or date not in forward_returns.index:
            continue

        f = factor_at_rebal.loc[date]
        r = forward_returns.loc[date]

        # Align, drop NaN
        valid = pd.concat([f, r], axis=1).dropna()
        if len(valid) < 30:
            continue

        rho, _ = spearmanr(valid.iloc[:, 0], valid.iloc[:, 1])
        ics.loc[date] = rho

    return ics.dropna()


def ic_summary(ic_series: pd.Series) -> dict:
    """
    Summary statistics for an IC time series.

    Returns
    -------
    dict with keys:
        mean_ic     — average IC across time
        ic_ir       — Information Ratio: mean(IC) / std(IC).
                      Analogous to Sharpe but for the signal itself.
                      IR > 0.5 is considered strong.
        hit_rate    — fraction of periods with positive IC
        n_periods   — number of observations
    """
    if len(ic_series) == 0:
        return {"mean_ic": np.nan, "ic_ir": np.nan, "hit_rate": np.nan, "n_periods": 0}

    return {
        "mean_ic": ic_series.mean(),
        "ic_ir": ic_series.mean() / ic_series.std() if ic_series.std() > 0 else np.nan,
        "hit_rate": (ic_series > 0).mean(),
        "n_periods": len(ic_series),
    }


def factor_decay_curve(
    factor: pd.DataFrame,
    prices: pd.DataFrame,
    horizons: list[int] = [1, 2, 3, 6, 12],
) -> pd.DataFrame:
    """
    Compute mean IC at each forecast horizon to visualize signal decay.

    A factor with steep decay (IC drops from 0.04 at 1M to 0.005 at 6M)
    is short-lived and demands frequent rebalancing. A factor with slow
    decay stays useful over longer horizons and supports lower turnover.

    Returns
    -------
    pd.DataFrame
        Columns: mean_ic, ic_ir, hit_rate. Index: horizon (months).
    """
    rows = {}
    for h in horizons:
        ic_series = compute_ic(factor, prices, horizon_months=h)
        rows[h] = ic_summary(ic_series)

    df = pd.DataFrame(rows).T
    df.index.name = "horizon_months"
    return df


if __name__ == "__main__":
    import yfinance as yf

    from src.data import load_prices
    from src.factors import compute_all_factors

    prices = load_prices()

    print("Downloading SPY as market proxy...")
    spy = yf.download(
        "SPY", start="2015-01-01", end="2025-12-31",
        auto_adjust=True, progress=False,
    )["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0]

    factors = compute_all_factors(prices, spy)

    print("\n" + "=" * 80)
    print("INFORMATION COEFFICIENT — 1-Month Forward")
    print("=" * 80)
    print(f"{'Factor':<26} {'Mean IC':>10} {'IC IR':>10} {'Hit Rate':>10} {'N':>6}")
    print("-" * 80)

    for name, factor_df in factors.items():
        ic = compute_ic(factor_df, prices, horizon_months=1)
        s = ic_summary(ic)
        print(
            f"{name:<26} "
            f"{s['mean_ic']:>10.4f} "
            f"{s['ic_ir']:>10.3f} "
            f"{s['hit_rate']:>10.2%} "
            f"{s['n_periods']:>6d}"
        )

    print("\n" + "=" * 80)
    print("FACTOR DECAY — Mean IC at 1, 2, 3, 6, 12 Month Horizons")
    print("=" * 80)

    for name, factor_df in factors.items():
        decay = factor_decay_curve(factor_df, prices)
        print(f"\n{name}:")
        print(decay.round(4).to_string())