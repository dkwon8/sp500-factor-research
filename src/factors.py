"""
Factor definitions.

A factor is a function that takes price data and returns a cross-sectional
score for each (date, ticker) pair. The convention: higher score = expected
to outperform.

We implement four price-based factors:

  1. Momentum (12-1)  — trailing 12-month return, excluding the most recent
                        month. Excluding the last month avoids contamination
                        from the well-documented short-term reversal effect.

  2. Reversal (1M)    — negative of the last-month return. Stocks that
                        dropped tend to bounce back; stocks that rallied
                        tend to give back. This is a real anomaly at short
                        horizons that reverses at 12M (hence momentum works
                        at 12M but reversal works at 1M).

  3. Low Volatility   — negative of trailing 60-day realized volatility.
                        Higher score = lower vol. The "low vol anomaly"
                        is one of the most robust findings in finance —
                        low-vol stocks earn higher risk-adjusted returns
                        than CAPM predicts.

  4. Beta-Neutral Mom — momentum residuals after regressing out market beta.
                        Isolates idiosyncratic momentum from just "high-beta
                        stocks did well because the market did well".

All factors are computed as of month-end and used for the next month's
portfolio. This mimics a realistic monthly-rebalance workflow and avoids
look-ahead bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Approximate trading-day counts. 21 days ≈ 1 month, 252 ≈ 1 year.
DAYS_PER_MONTH = 21
DAYS_PER_YEAR = 252


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Simple daily returns from prices.

    Note: we use simple returns (pct_change) rather than log returns because
    we're going to be summing cross-sectionally (portfolio return = weighted
    sum of ticker returns), and simple returns are additive across assets.
    Log returns would be additive across time but not across assets.
    """
    return prices.pct_change(fill_method=None)


def month_end_dates(prices: pd.DataFrame) -> pd.DatetimeIndex:
    """
    Return the last trading day of each calendar month in the price index.
    These are our rebalance dates.
    """
    # Group by year-month, take the last date in each group
    return prices.groupby(prices.index.to_period("M")).apply(
        lambda g: g.index[-1]
    ).values


def momentum_12_1(prices: pd.DataFrame) -> pd.DataFrame:
    """
    12-month momentum, excluding the most recent month.

    At each date t, this is the total return from (t - 12 months) to
    (t - 1 month). The one-month gap excludes short-term reversal
    contamination — a classic Jegadeesh & Titman (1993) construction.

    Returns a DataFrame with the same shape as prices, factor score
    per (date, ticker). NaN for the first ~13 months.
    """
    # Price 21 days ago (excluding the most recent month)
    price_last_month = prices.shift(DAYS_PER_MONTH)

    # Price 252 days ago (a year ago)
    price_year_ago = prices.shift(DAYS_PER_YEAR)

    # 12-1 return: (P_{t-1m} - P_{t-12m}) / P_{t-12m}
    return (price_last_month - price_year_ago) / price_year_ago


def reversal_1m(prices: pd.DataFrame) -> pd.DataFrame:
    """
    1-month reversal.

    Score = negative of the trailing 21-day return. Stocks with weak
    recent returns tend to bounce back over the next month.
    """
    trailing_return = (prices - prices.shift(DAYS_PER_MONTH)) / prices.shift(DAYS_PER_MONTH)
    return -trailing_return


def low_volatility(prices: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """
    Low-volatility factor.

    Score = negative of trailing 60-day realized volatility of daily
    returns. Higher score = lower vol = expected to outperform on a
    risk-adjusted basis.
    """
    returns = compute_returns(prices)
    rolling_vol = returns.rolling(window, min_periods=window // 2).std()
    return -rolling_vol


def beta_neutral_momentum(
    prices: pd.DataFrame,
    market_returns: pd.Series,
    beta_window: int = DAYS_PER_YEAR,
) -> pd.DataFrame:
    """
    Beta-neutral momentum.

    Strips out market exposure from each stock's returns before computing
    momentum. This isolates idiosyncratic momentum — the part not
    explained by "high-beta stock in a bull market".

    Method:
    1. Compute rolling beta of each stock to the market (1-year window)
    2. Compute residual returns: r_i - beta_i * r_market
    3. Compute cumulative residual return over the 12-1 window

    Parameters
    ----------
    prices : pd.DataFrame
        Wide DataFrame of prices (date x ticker).
    market_returns : pd.Series
        Daily returns of the market proxy (e.g. SPY).
    beta_window : int
        Rolling window for beta estimation.
    """
    stock_returns = compute_returns(prices)

    # Align market returns to stock returns index
    market_returns = market_returns.reindex(stock_returns.index)

    # Rolling beta = Cov(r_i, r_m) / Var(r_m), computed per column
    market_var = market_returns.rolling(beta_window).var()
    covariances = stock_returns.rolling(beta_window).cov(market_returns)
    betas = covariances.divide(market_var, axis=0)

    # Residual returns = r_i - beta_i * r_m
    market_component = betas.multiply(market_returns, axis=0)
    residual_returns = stock_returns - market_component

    # Cumulative residual return over the 12-1 window
    # Compound residuals over the window from (t-12m) to (t-1m)
    cum_residuals = (1 + residual_returns).rolling(
        DAYS_PER_YEAR - DAYS_PER_MONTH, min_periods=DAYS_PER_YEAR // 2
    ).apply(np.prod, raw=True) - 1

    # Shift by one month so the score at date t uses only info up to (t-1m)
    return cum_residuals.shift(DAYS_PER_MONTH)


def compute_all_factors(
    prices: pd.DataFrame,
    market_prices: pd.Series,
) -> dict[str, pd.DataFrame]:
    """
    Compute all four factors and return them keyed by name.
    """
    market_returns = market_prices.pct_change(fill_method=None)

    return {
        "momentum_12_1": momentum_12_1(prices),
        "reversal_1m": reversal_1m(prices),
        "low_volatility": low_volatility(prices),
        "beta_neutral_momentum": beta_neutral_momentum(prices, market_returns),
    }


if __name__ == "__main__":
    import yfinance as yf

    from src.data import load_prices

    prices = load_prices()

    # SPY as market proxy
    print("Downloading SPY as market proxy...")
    spy = yf.download("SPY", start="2015-01-01", end="2025-12-31",
                      auto_adjust=True, progress=False)["Close"]
    if isinstance(spy, pd.DataFrame):
        spy = spy.iloc[:, 0]

    factors = compute_all_factors(prices, spy)

    for name, factor_df in factors.items():
        # For each factor, show a small diagnostic
        latest = factor_df.dropna(how="all").iloc[-1]
        print(f"\n{name}:")
        print(f"  Shape: {factor_df.shape}")
        print(f"  Non-NaN cells: {factor_df.notna().sum().sum():,}")
        print(f"  Latest date: {factor_df.dropna(how='all').index[-1].date()}")
        print(f"  Latest values — mean: {latest.mean():.4f}, "
              f"std: {latest.std():.4f}, "
              f"min: {latest.min():.4f}, max: {latest.max():.4f}")