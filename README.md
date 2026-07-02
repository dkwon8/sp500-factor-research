# Cross-Sectional Factor Research on the S&P 500

A systematic alpha research pipeline that constructs and evaluates four price-based equity factors on the S&P 500 universe (2015–2025). Implements cross-sectional ranking, long/short quintile portfolios with monthly rebalance, Information Coefficient analysis, factor decay curves, and transaction cost modeling.

## Motivation

Quantitative investment firms generate returns by identifying persistent statistical relationships — **factors** — between observable stock characteristics and future returns. This project replicates a miniature version of that workflow: define a hypothesis (e.g., "stocks with strong trailing momentum will outperform"), express it as a cross-sectional score, form portfolios, and measure whether the signal is real, durable, and tradeable after costs.

The goal is not to discover a new alpha but to build the infrastructure and intuition for systematic factor evaluation — the same process that underlies research at firms like WorldQuant, AQR, and Two Sigma.

## Universe & Data

- **Universe:** Current S&P 500 constituents (~503 tickers), sourced from Wikipedia
- **Period:** January 2015 – December 2025 (~2,765 trading days)
- **Data:** Daily adjusted close prices via Yahoo Finance, cached to Parquet
- **Market proxy:** SPY (SPDR S&P 500 ETF) for beta estimation

**Survivorship bias caveat:** We use the *current* S&P 500 membership list, not point-in-time constituent snapshots. This means our universe only contains companies that survived long enough to remain in the index today. Stocks that were removed due to bankruptcy, acquisition, or poor performance are excluded, which biases returns upward for all strategies. Production-grade research corrects for this with point-in-time data from providers like Compustat or Bloomberg.

## Factor Definitions

### 1. Momentum (12-1)

Trailing 12-month total return, excluding the most recent month. The one-month skip avoids contamination from the well-documented short-term reversal effect (Jegadeesh & Titman, 1993).

$$\text{Mom}_{12\text{-}1}(t) = \frac{P_{t-21} - P_{t-252}}{P_{t-252}}$$

### 2. Reversal (1M)

Negative of the trailing 21-day (one-month) return. Stocks that dropped recently tend to bounce; stocks that rallied tend to give back.

$$\text{Rev}_{1M}(t) = -\frac{P_t - P_{t-21}}{P_{t-21}}$$

### 3. Low Volatility

Negative of trailing 60-day realized volatility (standard deviation of daily returns). Higher score = lower volatility. The "low-volatility anomaly" is one of the most robust findings in empirical finance — low-vol stocks historically earn higher risk-adjusted returns than CAPM predicts.

$$\text{LowVol}(t) = -\sigma_{60d}(r_t)$$

### 4. Beta-Neutral Momentum

Momentum residuals after regressing out market beta exposure. Isolates *idiosyncratic* momentum from market-driven returns. This matters because in a bull market, high-beta stocks mechanically appear as momentum winners — beta-neutral momentum strips that effect out.

1. Estimate rolling 252-day beta: $\beta_i = \text{Cov}(r_i, r_m) / \text{Var}(r_m)$
2. Compute residual returns: $\epsilon_i = r_i - \beta_i \cdot r_m$
3. Compound residuals over the 12-1 window (skip most recent month)

## Methodology

**Portfolio construction:** At each month-end rebalance date, all stocks with valid factor scores are ranked cross-sectionally and sorted into quintiles (Q1 = lowest scores, Q5 = highest). The long/short portfolio goes long Q5, short Q1, equal-weighted within each quintile. This is a dollar-neutral construction — $1 long, $1 short.

**Rebalance frequency:** Monthly (last trading day of each calendar month).

**Information Coefficient:** Spearman rank correlation between factor scores at time *t* and forward returns at time *t+h*. Computed at each rebalance date, then averaged over time.

**Transaction cost model:** Cost per rebalance = turnover × cost-per-side × 2 (both long and short books trade). Evaluated at 5bps and 10bps per side.

## Results

![Summary Table](notebooks/plots/06_summary_table.png)

| Factor | Ann. Return | Ann. Vol | Sharpe | Sharpe (5bps) | Mean IC | IC IR | Hit Rate | Turnover | Max DD |
|---|---|---|---|---|---|---|---|---|---|
| Momentum (12-1) | -0.15% | 15.42% | -0.01 | -0.03 | -0.0071 | -0.036 | 51.3% | 24.0% | -31.3% |
| Reversal (1M) | -0.94% | 12.78% | -0.07 | -0.15 | 0.0039 | 0.024 | 49.2% | 77.2% | -39.7% |
| Low Volatility | -13.52% | 19.20% | -0.70 | -0.72 | -0.0261 | -0.113 | 46.2% | 24.3% | -83.7% |
| Beta-Neutral Mom. | 2.86% | 14.46% | 0.20 | 0.18 | 0.0065 | 0.035 | 51.9% | 23.4% | -31.7% |

### Cumulative Long/Short Returns

![Cumulative Returns](notebooks/plots/01_cumulative_returns.png)

Beta-neutral momentum was the only factor to finish above $1.00 over the sample period. Low volatility suffered a dramatic and sustained drawdown, reflecting a decade-long regime where high-volatility growth and technology names massively outperformed defensive, low-vol sectors (utilities, staples). Raw momentum and reversal flat-lined, generating essentially no long/short return.

### Factor Decay — Signal Durability Across Horizons

![Factor Decay](notebooks/plots/04_factor_decay.png)

Beta-neutral momentum's IC *increased* from 0.007 at 1-month to 0.024 at 6-month horizon before stabilizing at 0.018 at 12 months, with hit rate peaking at 61%. This upward-sloping decay curve indicates a durable, medium-horizon signal — consistent with the academic finding that idiosyncratic momentum takes several months to fully manifest.

Low volatility's IC was negative at every horizon and worsened from -0.026 (1M) to -0.087 (12M), confirming that the underperformance was a persistent regime effect, not monthly noise.

### Transaction Cost Sensitivity

![Cost Sensitivity](notebooks/plots/02_cost_sensitivity.png)

Beta-neutral momentum's Sharpe degraded from 0.20 (gross) to 0.18 (5bps/side) to ~0.15 (10bps/side). The modest erosion reflects low turnover (23.4%), which preserves most of the gross signal. By contrast, reversal's 77% turnover made its already-negative Sharpe substantially worse after costs — a clear example of why turnover-adjusted metrics matter more than gross performance.

### IC Time Series — Beta-Neutral Momentum

![IC Time Series](notebooks/plots/03_ic_timeseries.png)

Monthly IC for beta-neutral momentum fluctuated between -0.15 and +0.20 with a 12-month rolling mean that was positive for the majority of the sample period. The signal was not concentrated in any single regime or year.

### Quintile Return Monotonicity

![Quintile Returns](notebooks/plots/05_quintile_returns.png)

A well-behaved factor should produce monotonically increasing returns from Q1 to Q5. Beta-neutral momentum shows the cleanest monotonic spread. Low volatility shows an inverted spread — Q1 (highest vol) dramatically outperformed Q5 (lowest vol), consistent with the high-vol growth regime of 2015–2025.

## Key Findings

**1. Raw single-factor signals struggled in 2015–2025 US large caps.** Of four factors tested, only beta-neutral momentum delivered positive long/short returns. This is consistent with published academic research showing that traditional equity factors (value, momentum, low vol) have experienced a prolonged drawdown in US markets, particularly post-2020.

**2. Stripping out market beta isolates real signal.** Raw 12-1 momentum had IC of -0.007 (essentially zero). After regressing out each stock's rolling beta to SPY, beta-neutral momentum delivered IC of +0.007 at 1M, growing to +0.024 at 6M. The market-driven component was masking a small but consistent idiosyncratic signal — exactly the kind of decomposition market-neutral quant funds perform.

**3. Transaction costs are a binding constraint.** Reversal (1M) showed slightly positive IC (0.004) but 77% monthly turnover, producing a post-cost Sharpe of -0.15. The signal existed but was untradeable. Beta-neutral momentum survived costs (Sharpe 0.20 → 0.18) because of its 23% turnover.

**4. The low-vol anomaly inverted in this regime.** Long-low-vol / short-high-vol lost 13.5% annualized with a max drawdown of 83.7%. The short book contained the mega-cap tech and AI names (AMD, NVDA, HOOD, CVNA) that dominated the decade; the long book held utilities and staples that lagged. This illustrates regime dependency — the low-vol anomaly is robust over 100+ years of data but can invert over any specific decade.

**5. No single factor is a strategy.** The results demonstrate why quantitative funds combine dozens or hundreds of decorrelated signals rather than betting on any single anomaly. Diversification across factors, geographies, and asset classes is what converts small ICs into investable Sharpe ratios — a direct application of the Fundamental Law of Active Management (Sharpe ≈ IC × √breadth).

## Limitations

- **Survivorship bias:** Current S&P 500 constituents only. Companies removed from the index before 2025 are excluded, biasing all returns upward.
- **No point-in-time index membership:** We apply today's membership list retroactively. In reality, the S&P 500 composition changes quarterly.
- **Look-ahead in universe construction:** Using current constituents means we implicitly "know" which companies survived — a form of selection bias.
- **Equal-weight portfolios:** Real portfolios are often value-weighted or risk-weighted. Equal-weight gives disproportionate influence to small-cap names within the S&P 500.
- **Simplified cost model:** Flat basis-point cost ignores market impact (which scales with trade size), bid-ask spreads (which vary by liquidity), and borrowing costs for short positions.
- **No liquidity filter:** Extremely low-vol names in Q5 may be illiquid or involved in pending M&A (artificially compressing vol), which would not be tradeable at our assumed costs.
- **Single-country, single-asset-class:** Results may differ substantially in international equities, small caps, or other asset classes where factor premia have been more robust.
- **No multiple-testing adjustment:** We tested four factors and selected the one that worked. In a rigorous research setting, this requires a Bonferroni or similar correction to the significance of the beta-neutral momentum result.

## Project Structure