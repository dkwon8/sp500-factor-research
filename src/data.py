"""
Price data pipeline.

Downloads adjusted daily closes for the S&P 500 universe from Yahoo Finance
and caches to parquet. Parquet is a columnar format — fast reads, small
files, and preserves dtypes (unlike CSV).

We aggressively cache because pulling ~500 tickers over 10 years hits the
Yahoo API hard. Doing it once and reading from disk after is the difference
between a 5-minute iteration cycle and a 5-second one.
"""

from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from src.universe import get_sp500_tickers


DATA_DIR = Path(__file__).parent.parent / "data"
PRICES_PATH = DATA_DIR / "prices.parquet"

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

# yfinance rate-limits aggressive requests. Batching ~50 tickers per call
# is a reasonable middle ground — fewer HTTP round-trips than one-by-one,
# but small enough that a single failure doesn't cost us 500 tickers.
BATCH_SIZE = 50


def download_prices(
    tickers: list[str],
    start: str = START_DATE,
    end: str = END_DATE,
) -> pd.DataFrame:
    """
    Download adjusted close prices for a list of tickers.

    Parameters
    ----------
    tickers : list[str]
        Ticker symbols (yfinance format, dashes not dots).
    start, end : str
        Date range, ISO format.

    Returns
    -------
    pd.DataFrame
        Wide-format DataFrame — index is date, columns are tickers,
        values are adjusted close prices. Tickers that failed to
        download are simply absent from the columns.
    """
    frames = []

    for i in tqdm(range(0, len(tickers), BATCH_SIZE), desc="Downloading batches"):
        batch = tickers[i : i + BATCH_SIZE]

        # auto_adjust=True gives us split- and dividend-adjusted prices,
        # which is what we want for return calculations. progress=False
        # suppresses yfinance's own progress bar so tqdm is the only one.
        data = yf.download(
            batch,
            start=start,
            end=end,
            auto_adjust=True,
            progress=False,
            threads=True,
        )

        # yfinance returns a MultiIndex on columns when downloading multiple
        # tickers: (Price, Ticker). We want just adjusted close.
        if isinstance(data.columns, pd.MultiIndex):
            close = data["Close"]
        else:
            # Single ticker fallback — shouldn't happen with our batch size >1
            # but defensive programming
            close = data[["Close"]].rename(columns={"Close": batch[0]})

        frames.append(close)

    prices = pd.concat(frames, axis=1)

    # Drop tickers that are entirely NaN (download failures, delistings)
    prices = prices.dropna(how="all", axis=1)

    return prices


def load_prices(force_refresh: bool = False) -> pd.DataFrame:
    """
    Load cached prices, downloading only if the cache is missing.

    Parameters
    ----------
    force_refresh : bool
        If True, re-download even if the cache exists.

    Returns
    -------
    pd.DataFrame
        Wide DataFrame of adjusted closes (date x ticker).
    """
    DATA_DIR.mkdir(exist_ok=True)

    if PRICES_PATH.exists() and not force_refresh:
        print(f"Loading cached prices from {PRICES_PATH}")
        return pd.read_parquet(PRICES_PATH)

    print("Cache miss — downloading prices from Yahoo Finance")
    tickers = get_sp500_tickers()
    prices = download_prices(tickers)

    prices.to_parquet(PRICES_PATH)
    print(f"Cached {prices.shape[1]} tickers x {prices.shape[0]} days to {PRICES_PATH}")

    return prices


if __name__ == "__main__":
    prices = load_prices()
    print(f"\nShape: {prices.shape}")
    print(f"Date range: {prices.index.min().date()} to {prices.index.max().date()}")
    print(f"Sample tickers: {list(prices.columns[:5])}")
    print(f"\nHead:\n{prices.iloc[:5, :5]}")
    print(f"\nMissing data % per ticker (first 10):")
    print((prices.isna().mean() * 100).head(10).round(2))