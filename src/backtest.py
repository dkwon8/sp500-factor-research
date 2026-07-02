"""
Portfolio construction and backtesting.

For each factor, we build a long/short quintile portfolio:
  - At each rebalance date, rank all stocks cross-sectionally by their
    factor score
  - Long the top quintile (highest scores), short the bottom quintile
  - Hold for one month, then rebalance

This is the standard quant research construction — it's how Fama and
French characterized factor returns in the 1990s, and it's still the
default "does this factor work" test today.

Key design choices:
  - Monthly rebalance: matches the horizon most anomalies are measured at
  - Equal-weight within quintiles: keeps it simple; value-weight is a
    real alternative but introduces size-factor contamination
  - Fully-invested long/short: $1 long, $1 short. Dollar-neutral by
    construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


N_QUINTILES = 5


def get_rebalance_dates(prices: pd.DataFrame) -> list[pd.Timestamp]:
    """
    Return the last trading day of each month in the price index.
    These are our rebalance dates.
    """
    # Convert index to monthly periods, take the last date within each
    month_end_map = prices.groupby(prices.index.to_period("M")).apply(
        lambda g: g.index[-1]
    )
    return list(month_end_map.values)


def form_quintile_portfolios(
    factor: pd.DataFrame,
    rebalance_dates: list[pd.Timestamp],
    n_quintiles: int = N_QUINTILES,
) -> pd.DataFrame:
    """
    At each rebalance date, assign each stock to a quintile 1..5 based on
    its factor score. Quintile 5 = highest scores, quintile 1 = lowest.

    Returns
    -------
    pd.DataFrame
        Index: rebalance dates. Columns: tickers. Values: quintile
        assignment (1-5) or NaN if factor score was NaN that date.
    """
    # Get factor scores only on rebalance dates
    factor_at_rebal = factor.reindex(rebalance_dates)

    # Rank cross-sectionally (per row), then bucket into quintiles
    # pd.qcut with duplicates="drop" handles ties gracefully
    def to_quintiles(row):
        # Drop NaN before ranking; assign NaN back afterward
        valid = row.dropna()
        if len(valid) < n_quintiles * 5:
            # Not enough tickers to form meaningful quintiles
            return pd.Series(np.nan, index=row.index)

        # qcut with labels 1..5 (highest quintile = 5)
        quintiles = pd.qcut(
            valid, n_quintiles, labels=range(1, n_quintiles + 1), duplicates="drop"
        )
        return quintiles.reindex(row.index)

    return factor_at_rebal.apply(to_quintiles, axis=1)


def compute_monthly_returns(
    prices: pd.DataFrame,
    rebalance_dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """
    Compute forward one-month returns for each stock at each rebalance
    date. Return at date t = price at (t + 1 month) / price at t - 1.

    Used to evaluate what portfolios formed at t earned over the next month.
    """
    # Price at each rebalance date
    prices_at_rebal = prices.reindex(rebalance_dates)

    # Forward one-month return = pct_change with shift(-1)
    forward_returns = prices_at_rebal.pct_change(fill_method=None).shift(-1)

    return forward_returns


def backtest_long_short(
    factor: pd.DataFrame,
    prices: pd.DataFrame,
) -> dict:
    """
    Run a full long/short quintile backtest for a single factor.

    Parameters
    ----------
    factor : pd.DataFrame
        Wide DataFrame of factor scores (date x ticker).
    prices : pd.DataFrame
        Wide DataFrame of prices (date x ticker), same index as factor.

    Returns
    -------
    dict with keys:
        "quintile_returns" : pd.DataFrame — monthly returns by quintile
        "long_short_returns" : pd.Series — Q5 - Q1 monthly returns
        "turnover" : pd.Series — fraction of long portfolio changed each month
        "rebalance_dates" : list[pd.Timestamp]
    """
    rebalance_dates = get_rebalance_dates(prices)
    quintiles = form_quintile_portfolios(factor, rebalance_dates)
    forward_returns = compute_monthly_returns(prices, rebalance_dates)

    # For each rebalance date, compute the equal-weighted return of each quintile
    quintile_returns = pd.DataFrame(
        index=rebalance_dates, columns=range(1, N_QUINTILES + 1), dtype=float
    )

    for date in rebalance_dates:
        if date not in quintiles.index or date not in forward_returns.index:
            continue

        q_row = quintiles.loc[date]
        r_row = forward_returns.loc[date]

        for q in range(1, N_QUINTILES + 1):
            members = q_row[q_row == q].index
            if len(members) == 0:
                continue
            quintile_returns.loc[date, q] = r_row.reindex(members).mean()

    # Long/short return: top quintile minus bottom quintile
    long_short_returns = quintile_returns[N_QUINTILES] - quintile_returns[1]

    # Turnover: what fraction of the long portfolio (Q5) changed month to month
    turnover = pd.Series(index=rebalance_dates, dtype=float)
    prev_long = set()
    for date in rebalance_dates:
        if date not in quintiles.index:
            continue
        current_long = set(quintiles.loc[date][quintiles.loc[date] == N_QUINTILES].index)
        if prev_long:
            # Fraction of previous holdings no longer in the portfolio
            churn = len(prev_long - current_long) / max(len(prev_long), 1)
            turnover.loc[date] = churn
        prev_long = current_long

    return {
        "quintile_returns": quintile_returns.dropna(how="all"),
        "long_short_returns": long_short_returns.dropna(),
        "turnover": turnover.dropna(),
        "rebalance_dates": rebalance_dates,
    }


def apply_transaction_costs(
    long_short_returns: pd.Series,
    turnover: pd.Series,
    cost_bps: float,
) -> pd.Series:
    """
    Subtract transaction costs from gross long/short returns.

    Cost model: turnover × (cost_bps / 10000) × 2, because a long/short
    portfolio trades on both sides. Each rebalance, we trade `turnover`
    fraction of both the long and short books.

    Parameters
    ----------
    long_short_returns : pd.Series
        Gross monthly long/short returns.
    turnover : pd.Series
        Monthly turnover (0-1 scale).
    cost_bps : float
        Round-trip cost in basis points, per side.
    """
    cost = turnover.reindex(long_short_returns.index).fillna(0) * (cost_bps / 10000) * 2
    return long_short_returns - cost


if __name__ == "__main__":
    import yfinance as yf

    from src.data import load_prices
    from src.factors import compute_all_factors

    prices = load_prices()

    print("Downloading SPY as market proxy...")
    spy = yf.download(
        "SPY", start="2015-01-01", end="2025-12-31",
        auto_adjust=True, progress=False
    )["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0]

    factors = compute_all_factors(prices, spy)

    print("\n" + "=" * 80)
    print("BACKTEST RESULTS — Long/Short Quintile Portfolios, Monthly Rebalance")
    print("=" * 80)

    for name, factor_df in factors.items():
        result = backtest_long_short(factor_df, prices)
        ls = result["long_short_returns"]
        turnover = result["turnover"]

        # Annualize: monthly returns × 12 for mean, × sqrt(12) for vol
        ann_return = ls.mean() * 12
        ann_vol = ls.std() * np.sqrt(12)
        sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

        # Post-cost sharpe at 5bps per side
        ls_after_cost = apply_transaction_costs(ls, turnover, cost_bps=5)
        ann_return_ac = ls_after_cost.mean() * 12
        ann_vol_ac = ls_after_cost.std() * np.sqrt(12)
        sharpe_ac = ann_return_ac / ann_vol_ac if ann_vol_ac > 0 else np.nan

        print(f"\n{name}")
        print(f"  Rebalances: {len(ls)}")
        print(f"  Gross annualized return: {ann_return:>7.2%}")
        print(f"  Gross annualized vol:    {ann_vol:>7.2%}")
        print(f"  Gross Sharpe:            {sharpe:>7.2f}")
        print(f"  Avg monthly turnover:    {turnover.mean():>7.2%}")
        print(f"  Post-cost Sharpe (5bps): {sharpe_ac:>7.2f}")