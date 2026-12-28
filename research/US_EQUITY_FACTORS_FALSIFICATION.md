# US equity cross-sectional factors: falsification (2016-2026, OOS 2021-01-01 to 2026-12-24)

**Hard verdict: NO-GO.** None of the 36 pre-registered sleeve/universe tests survives Benjamini-Hochberg FDR (smallest q = 0.182). The one sleeve whose OOS Sharpe 95% CI sits above zero, broad-universe volatility-scaled 12-1 momentum long/short (Sharpe +0.88 [+0.19, +1.59]), fails FDR (q = 0.182), was weak in-sample (Sharpe +0.17), loses that CI once 2022 is dropped (+0.68 [-0.09, +1.39]), and its profit comes from shorting beaten-down speculative losers, which is exactly where borrow is expensive and hard to obtain. It is not promoted to CONDITIONAL.

$0 live capital, $0 BigQuery, $0 paid APIs, zero new downloads. Script: `research/us_equity_factors_falsification.py`.

Reproduce:
```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/us_equity_factors_falsification.py
```

## Data and universes

- **Universe A, S&P 500.** Current members from `data/spl106/universe.json` (500 names, with GICS sector). Daily prices from cached Yahoo JSON in `data/spl106/` and `data/spl105/` (all 500 found), 2015-06 to 2026-12-24. Eligible at signal date: observed close, close >= $5, non-zero volume. About 453-498 names eligible.
  - **Survivorship:** this is today's membership, so firms dropped from the index or delisted since 2016 are missing. That helps long-only sleeves and any sleeve that buys past losers (tax-loss rebound).
- **Universe B, broad liquid US equities.** `data/spl120/prices.lzma`: 3,154 tickers with Yahoo history, of which 3,127 are equities (25 ETFs and 2 mutual funds dropped). Contemporaneous filter at each signal close: trailing-20d dollar ADV >= $20M and close >= $5, non-zero volume. Eligible count ranges from about 590 (2017) to about 1,230 (2026).
  - **Survivorship:** the candidate list is issuers that had Form 4 insider open-market purchases, not the full CRSP universe. Of 4,193 candidates, 935 returned Yahoo 404 and 104 had no timestamps, so about 25% of candidates, disproportionately delisted or acquired names, are absent. Only 38 priced equity series end before Dec 2026, and those end in mid/late 2026.
  - **Panel start:** the broad panel starts **2017-06-01**, not 2016. With a 252-day lookback, broad 12-1 momentum starts at the 2018-06-29 signal, and broad 52-week-high and beta sleeves at 2018-03-29. The broad in-sample window is therefore about 2018-07 to 2020-12.
  - **Price screen caveat:** Yahoo `close` is split-adjusted, so the "$5" screen is on split-adjusted prices. Names that later reverse-split can show large historical adjusted prices (for example GOVX, EVFM). Dollar volume is split-invariant, so the ADV screen is unaffected.
- **Benchmarks and cash:** SPY and IWM from `data/spl117/`; exact daily 3-month T-bill from `data/spl117/DGS3MO.csv.gz` (lagged one day).
- **Data errors:** 881 broad-panel daily adjusted moves above +400% or below -95% were set to zero; only 3 of them touch names that were eligible in the prior 25 days.

## Design (pre-registered)

- Signals use data through close t. Primary execution is **open t+1**; robustness is **close t+1**. Never same-day close. Positions drift buy-and-hold between rebalances.
- Monthly rebalance at month-end close for momentum, vol-scaled momentum, 52-week high, BAB and IVOL. Weekly rebalance at week-end close for residual reversal. Tax-loss: rank YTD losers at the close before entry, enter at the open of Dec 20 (or next trading day), exit at the open of Jan 15 (or next trading day), T-bills otherwise. The incomplete Dec 2026 window is excluded.
- 1. **12-1 momentum:** close(t-21)/close(t-252) - 1. Long/short top vs bottom decile (dollar-neutral, 100/100). Long-only top quintile vs SPY.
- 2. **Vol-scaled 12-1 momentum (Barroso-Santa-Clara):** leverage = 12% / trailing-126d realized volatility of the unscaled sleeve's excess return through the signal close, capped at 3x. Applied to the long/short book and, as an extra, to the long-only quintile. Average leverage was 0.45-0.67 because realized momentum volatility ran above 12%; the cap never bound.
- 3. **52-week-high momentum:** close / trailing-252d high. Long/short deciles and long-only top quintile.
- 4. **BAB and low IVOL:** beta = trailing-252d beta vs SPY, shrunk 0.6*beta + 0.4. Beta-neutral BAB longs the low-beta decile at 1/beta_L and shorts the high-beta decile at 1/beta_H; also an unlevered dollar-neutral version and a long-only low-beta quintile. Low IVOL: trailing-63d residual volatility vs SPY; long lowest-IVOL decile / short highest, plus long-only lowest quintile.
- 5. **Residual reversal:** 10d and 20d sums of daily beta-adjusted residuals vs SPY (beta from before the window), and vs the sector peer median where the sector is known (current S&P 500 sector labels; for universe B only names that are current S&P members have a sector, about 23 names per leg). Long worst decile / short best decile, weekly.
- 6. **December-January tax-loss rebound:** worst YTD decile, long-only with T-bill cash, and hedged 100% short SPY or IWM.
- **Costs:** 5 bps/side and 10 bps/side on traded notional (sum of absolute weight changes). Short borrow 50 bps/yr (A) and 100 bps/yr (B) on short notional. Long/short books earn T-bill on equity collateral; long-only books earn T-bill on idle cash; beta-neutral BAB financing is rf*(1 - long exposure + short exposure).
- **Statistics:** OOS 2021-01-04 to 2026-12-24 (1,502 trading days). Sharpe on daily excess over T-bills, 95% CI from a circular block bootstrap (21-day blocks, 2,000 draws). One-sided Newey-West (21 lags) p-values: excess over T-bills for long/short and hedged sleeves, active return vs SPY for long-only sleeves. BH FDR across all 36 primary tests (open t+1, 10 bps).

## Primary results (open t+1, 10 bps/side)

Benchmarks OOS: SPY CAGR 13.65%, vol 16.9%, Sharpe 0.64 [-0.04, 1.40], max DD -24.5%. IWM CAGR 6.67%, Sharpe 0.25. IS (2016-2020) SPY CAGR 15.11%, Sharpe 0.78.

| Universe | Sleeve | Type | OOS CAGR | OOS excess vs T-bill | Vol | Sharpe [95% CI] | Max DD | Turnover/yr | IS CAGR | IS Sharpe | Sharpe - SPY [95% CI] | FDR p | BH q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A S&P 500 | MOM_LS | ls | +10.65% | +7.14% | 30.6% | +0.37 [-0.35, +1.09] | -43.2% | 14.7 | -5.5% | -0.10 | - | 0.146 | 0.586 |
| A S&P 500 | MOM_LO | long | +20.12% | +16.61% | 21.8% | +0.79 [+0.11, +1.54] | -26.3% | 6.2 | +21.8% | +0.94 | +0.16 [-0.24, +0.57] | 0.059 | 0.474 |
| A S&P 500 | MOM_VS_LS | ls | +9.97% | +6.46% | 12.7% | +0.54 [-0.18, +1.24] | -12.1% | 7.0 | -2.6% | -0.20 | - | 0.066 | 0.474 |
| A S&P 500 | MOM_VS_LO | long | +13.45% | +9.95% | 12.9% | +0.78 [+0.10, +1.51] | -15.3% | 3.9 | +11.7% | +0.68 | +0.14 [-0.30, +0.58] | 0.588 | 0.998 |
| A S&P 500 | HIGH52_LS | ls | -11.35% | -14.85% | 26.9% | -0.44 [-1.25, +0.28] | -57.5% | 25.7 | -19.8% | -0.65 | - | 0.885 | 0.998 |
| A S&P 500 | HIGH52_LO | long | +12.52% | +9.01% | 14.1% | +0.66 [-0.05, +1.45] | -19.2% | 12.5 | +13.2% | +0.71 | +0.03 [-0.50, +0.55] | 0.639 | 0.998 |
| A S&P 500 | BAB_BETANEUTRAL | bab | -7.62% | -11.13% | 39.9% | -0.09 [-0.90, +0.69] | -68.3% | 10.5 | -8.4% | -0.19 | - | 0.587 | 0.998 |
| A S&P 500 | BAB_DOLLAR_LS | ls | -23.30% | -26.80% | 39.3% | -0.57 [-1.35, +0.19] | -86.5% | 7.5 | -22.5% | -0.68 | - | 0.933 | 0.998 |
| A S&P 500 | LOWBETA_LO | long | +9.30% | +5.80% | 12.2% | +0.51 [-0.20, +1.25] | -15.9% | 2.1 | +12.7% | +0.74 | -0.13 [-0.92, +0.62] | 0.792 | 0.998 |
| A S&P 500 | LOWIVOL_LS | ls | -21.11% | -24.61% | 27.0% | -0.87 [-1.66, -0.11] | -80.9% | 15.4 | -23.1% | -1.25 | - | 0.984 | 0.998 |
| A S&P 500 | LOWIVOL_LO | long | +11.76% | +8.25% | 13.7% | +0.63 [-0.13, +1.42] | -16.1% | 6.4 | +14.2% | +0.74 | -0.01 [-0.53, +0.53] | 0.710 | 0.998 |
| A S&P 500 | REV10_MKT_LS | ls | -16.34% | -19.85% | 21.4% | -0.89 [-1.52, -0.29] | -70.3% | 131.5 | -0.4% | +0.03 | - | 0.998 | 0.998 |
| A S&P 500 | REV10_SEC_LS | ls | -11.66% | -15.16% | 18.0% | -0.79 [-1.46, -0.17] | -59.4% | 136.9 | -1.9% | -0.09 | - | 0.993 | 0.998 |
| A S&P 500 | REV20_MKT_LS | ls | -11.73% | -15.24% | 22.3% | -0.60 [-1.24, +0.04] | -61.5% | 95.3 | +0.5% | +0.07 | - | 0.971 | 0.998 |
| A S&P 500 | REV20_SEC_LS | ls | -9.87% | -13.37% | 19.3% | -0.62 [-1.22, -0.02] | -59.5% | 101.4 | +2.2% | +0.15 | - | 0.979 | 0.998 |
| A S&P 500 | TAXLOSS_LO | long | +8.56% | +5.06% | 5.3% | +0.93 [+0.21, +1.52] | -4.4% | 1.8 | +8.7% | +1.27 | +0.30 [-0.67, +1.07] | 0.828 | 0.998 |
| A S&P 500 | TAXLOSS_HEDGE_SPY | ls | +6.83% | +3.33% | 3.9% | +0.83 [+0.11, +1.44] | -3.4% | 3.7 | +4.3% | +0.96 | - | 0.037 | 0.449 |
| A S&P 500 | TAXLOSS_HEDGE_IWM | ls | +5.13% | +1.62% | 3.1% | +0.52 [-0.26, +1.17] | -4.9% | 3.7 | +4.2% | +0.97 | - | 0.096 | 0.557 |
| B Broad | MOM_LS | ls | +22.16% | +18.66% | 33.7% | +0.66 [+0.00, +1.38] | -39.4% | 18.3 | +4.3% | +0.30 | - | 0.026 | 0.449 |
| B Broad | MOM_LO | long | +7.87% | +4.36% | 27.7% | +0.29 [-0.37, +1.05] | -35.4% | 7.4 | +19.5% | +0.69 | -0.35 [-0.93, +0.20] | 0.659 | 0.998 |
| B Broad | MOM_VS_LS | ls | +14.56% | +11.06% | 12.4% | +0.88 [+0.19, +1.59] | -12.6% | 7.5 | +2.9% | +0.17 | - | 0.005 | 0.182 |
| B Broad | MOM_VS_LO | long | +5.79% | +2.28% | 12.4% | +0.24 [-0.47, +0.99] | -15.9% | 3.6 | +1.1% | +0.08 | -0.40 [-0.98, +0.16] | 0.969 | 0.998 |
| B Broad | HIGH52_LS | ls | +12.54% | +9.04% | 37.9% | +0.41 [-0.31, +1.20] | -38.5% | 26.3 | -12.0% | -0.09 | - | 0.128 | 0.575 |
| B Broad | HIGH52_LO | long | +7.65% | +4.15% | 16.2% | +0.32 [-0.36, +0.98] | -20.3% | 11.7 | +14.4% | +0.65 | -0.31 [-0.80, +0.14] | 0.923 | 0.998 |
| B Broad | BAB_BETANEUTRAL | bab | -7.83% | -11.34% | 32.6% | -0.19 [-1.01, +0.60] | -64.9% | 12.7 | +4.7% | +0.26 | - | 0.681 | 0.998 |
| B Broad | BAB_DOLLAR_LS | ls | -9.31% | -12.82% | 43.4% | -0.09 [-0.85, +0.63] | -73.4% | 11.7 | -13.2% | -0.20 | - | 0.593 | 0.998 |
| B Broad | LOWBETA_LO | long | +2.91% | -0.60% | 13.8% | +0.03 [-0.70, +0.77] | -24.4% | 3.8 | +12.5% | +0.59 | -0.61 [-1.29, +0.06] | 0.977 | 0.998 |
| B Broad | LOWIVOL_LS | ls | +16.98% | +13.47% | 39.3% | +0.51 [-0.34, +1.33] | -48.6% | 18.4 | -24.9% | -0.95 | - | 0.108 | 0.557 |
| B Broad | LOWIVOL_LO | long | +8.40% | +4.89% | 14.2% | +0.40 [-0.31, +1.15] | -18.0% | 5.6 | +6.9% | +0.35 | -0.24 [-0.75, +0.25] | 0.910 | 0.998 |
| B Broad | REV10_MKT_LS | ls | -7.88% | -11.39% | 24.7% | -0.35 [-0.99, +0.30] | -50.2% | 129.1 | +3.0% | +0.19 | - | 0.866 | 0.998 |
| B Broad | REV10_SEC_LS | ls | -11.52% | -15.03% | 19.9% | -0.69 [-1.45, -0.01] | -55.6% | 140.4 | -1.4% | -0.02 | - | 0.977 | 0.998 |
| B Broad | REV20_MKT_LS | ls | +3.43% | -0.08% | 26.6% | +0.13 [-0.45, +0.72] | -31.2% | 94.3 | +13.5% | +0.53 | - | 0.330 | 0.998 |
| B Broad | REV20_SEC_LS | ls | -11.06% | -14.56% | 20.8% | -0.63 [-1.30, +0.04] | -62.9% | 104.4 | +0.0% | +0.05 | - | 0.971 | 0.998 |
| B Broad | TAXLOSS_LO | long | +6.28% | +2.78% | 8.0% | +0.37 [-0.51, +1.23] | -18.2% | 1.8 | +10.2% | +1.08 | -0.27 [-1.31, +0.75] | 0.883 | 0.998 |
| B Broad | TAXLOSS_HEDGE_SPY | ls | +4.54% | +1.03% | 6.6% | +0.18 [-0.70, +1.12] | -16.9% | 3.7 | +5.7% | +0.87 | - | 0.354 | 0.998 |
| B Broad | TAXLOSS_HEDGE_IWM | ls | +3.00% | -0.51% | 5.2% | -0.07 [-0.77, +0.81] | -15.4% | 3.8 | +5.5% | +1.02 | - | 0.565 | 0.998 |

Turnover is annual traded notional divided by equity (both legs). IS windows differ by sleeve because of lookback requirements; broad IS starts in 2017-2018.

### Yearly OOS returns and execution/cost robustness

| Universe | Sleeve | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | 5bp Sharpe | close t+1 CAGR | close t+1 Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| A | MOM_LS | -18.3% | +37.0% | -21.4% | +54.5% | +13.0% | +19.0% | +0.40 | +8.35% | +0.30 |
| A | MOM_LO | +22.0% | -4.9% | +21.5% | +41.7% | +18.8% | +25.6% | +0.81 | +19.96% | +0.79 |
| A | MOM_VS_LS | -6.5% | +19.6% | -6.7% | +33.8% | +8.9% | +15.9% | +0.57 | +9.08% | +0.48 |
| A | MOM_VS_LO | +12.2% | -2.0% | +17.5% | +29.6% | +8.3% | +17.0% | +0.79 | +13.46% | +0.78 |
| A | HIGH52_LS | -21.6% | +28.6% | -39.8% | +12.6% | -16.7% | -14.4% | -0.39 | -14.12% | -0.56 |
| A | HIGH52_LO | +28.9% | -6.4% | +9.4% | +23.5% | +11.8% | +10.9% | +0.71 | +11.14% | +0.58 |
| A | BAB_BETANEUTRAL | -6.8% | +27.1% | -35.1% | -5.6% | -18.9% | +5.9% | -0.07 | -8.43% | -0.11 |
| A | BAB_DOLLAR_LS | -27.2% | +46.8% | -49.4% | -21.6% | -35.6% | -24.6% | -0.56 | -24.20% | -0.60 |
| A | LOWBETA_LO | +20.3% | -1.1% | +2.6% | +13.3% | +7.8% | +14.0% | +0.52 | +9.15% | +0.50 |
| A | LOWIVOL_LS | -13.4% | +22.2% | -31.4% | -21.2% | -33.5% | -36.0% | -0.84 | -21.52% | -0.89 |
| A | LOWIVOL_LO | +26.3% | -2.5% | +14.5% | +14.2% | +10.9% | +8.7% | +0.65 | +11.74% | +0.63 |
| A | REV10_MKT_LS | -20.6% | -9.8% | -16.1% | +1.1% | -20.7% | -28.4% | -0.58 | -19.74% | -1.09 |
| A | REV10_SEC_LS | -11.7% | -8.7% | -14.5% | -7.1% | -17.2% | -10.0% | -0.41 | -12.22% | -0.84 |
| A | REV20_MKT_LS | +2.1% | +3.1% | -7.2% | -11.6% | -23.3% | -28.3% | -0.39 | -12.06% | -0.63 |
| A | REV20_SEC_LS | -2.1% | -2.7% | -16.3% | -11.6% | -21.6% | -2.6% | -0.36 | -10.26% | -0.66 |
| A | TAXLOSS_LO | +13.2% | +3.2% | +18.0% | +5.5% | +5.9% | +5.9% | +0.95 | +7.58% | +0.75 |
| A | TAXLOSS_HEDGE_SPY | +7.5% | +5.7% | +13.5% | +4.9% | +5.4% | +4.0% | +0.88 | +6.21% | +0.66 |
| A | TAXLOSS_HEDGE_IWM | +0.3% | +6.5% | +10.1% | +9.3% | +6.3% | -1.3% | +0.59 | +4.80% | +0.41 |
| B | MOM_LS | -10.7% | +93.3% | -7.4% | +49.3% | +32.2% | +4.5% | +0.69 | +21.96% | +0.66 |
| B | MOM_LO | +13.1% | -13.4% | +10.0% | +19.3% | +11.0% | +10.0% | +0.30 | +7.48% | +0.27 |
| B | MOM_VS_LS | +0.8% | +30.2% | +5.1% | +29.0% | +16.3% | +8.7% | +0.91 | +14.63% | +0.89 |
| B | MOM_VS_LO | +5.6% | -4.2% | +8.8% | +14.3% | +3.5% | +7.4% | +0.25 | +5.79% | +0.24 |
| B | HIGH52_LS | -11.3% | +73.7% | -29.8% | +41.6% | +27.6% | +3.6% | +0.45 | +9.51% | +0.34 |
| B | HIGH52_LO | +19.6% | -12.5% | +5.3% | +24.1% | +10.5% | +2.8% | +0.36 | +6.54% | +0.26 |
| B | BAB_BETANEUTRAL | -20.8% | +25.7% | -25.2% | +5.7% | -22.3% | +0.5% | -0.17 | -7.62% | -0.18 |
| B | BAB_DOLLAR_LS | -31.3% | +75.1% | -41.8% | +6.3% | -27.5% | +3.5% | -0.08 | -10.15% | -0.11 |
| B | LOWBETA_LO | +8.6% | -7.1% | +0.1% | +9.8% | +0.9% | +6.0% | +0.04 | +3.07% | +0.04 |
| B | LOWIVOL_LS | +7.9% | +115.9% | -14.1% | +19.4% | +7.1% | -0.4% | +0.53 | +17.39% | +0.52 |
| B | LOWIVOL_LO | +23.5% | -7.5% | +7.7% | +15.3% | +8.7% | +4.8% | +0.42 | +8.40% | +0.40 |
| B | REV10_MKT_LS | -8.5% | -4.2% | +5.2% | -1.0% | +6.6% | -37.0% | -0.09 | -8.66% | -0.38 |
| B | REV10_SEC_LS | -9.9% | -10.6% | -15.9% | -6.0% | -10.1% | -15.8% | -0.34 | -11.40% | -0.71 |
| B | REV20_MKT_LS | -13.1% | +11.1% | +9.0% | +5.8% | +8.2% | +1.4% | +0.31 | +6.59% | +0.24 |
| B | REV20_SEC_LS | +3.8% | -10.8% | -22.1% | -17.8% | -14.3% | -2.0% | -0.38 | -11.74% | -0.68 |
| B | TAXLOSS_LO | +12.9% | -8.7% | +16.2% | +1.8% | +5.7% | +11.6% | +0.38 | +5.07% | +0.23 |
| B | TAXLOSS_HEDGE_SPY | +7.1% | -6.6% | +11.5% | +1.1% | +5.3% | +9.7% | +0.21 | +3.68% | +0.06 |
| B | TAXLOSS_HEDGE_IWM | +0.2% | -5.8% | +8.1% | +5.6% | +6.2% | +4.2% | -0.03 | +2.45% | -0.17 |
| bench | SPY | +28.7% | -18.2% | +26.2% | +24.9% | +17.7% | +9.8% | - | - | Sharpe 0.64 |
| bench | IWM | +14.5% | -20.5% | +16.8% | +11.4% | +12.7% | +10.1% | - | - | Sharpe 0.25 |

## What the results say, family by family

**1. 12-1 momentum.** S&P long/short: OOS CAGR +10.65%, Sharpe +0.37 [-0.35, +1.09], but IS Sharpe -0.10, and it lost 18.3% in 2021 and 21.4% in 2023. S&P long-only top quintile: CAGR +20.12% vs SPY 13.65%, Sharpe +0.79 vs 0.64, Sharpe difference +0.16 [-0.24, +0.57], active-return p = 0.059, BH q = 0.474. That long-only result is on current index members, which flatters it, and it does not replicate in the broad universe: broad long-only momentum CAGR +7.87%, Sharpe +0.29, Sharpe difference vs SPY -0.35 [-0.93, +0.20]. Broad long/short momentum looks strong (CAGR +22.16%, Sharpe +0.66 [+0.00, +1.38], q = 0.449) but is driven by the short leg: in 2022 the broad loser decile returned -57.5% while SPY returned -18.2%, and in 2024 the loser decile returned -19.7% while SPY returned +24.9%. The long (winner) leg of broad momentum trailed SPY in 2021, 2023, 2024, 2025 and 2026.

**2. Volatility-scaled momentum.** Scaling cuts drawdowns sharply (broad long/short max DD -39.4% to -12.6%) and lifts Sharpe. Broad vol-scaled long/short is the best result in the study: OOS CAGR +14.56%, excess +11.06%, Sharpe +0.88 [+0.19, +1.59], positive in every OOS year (+0.8%, +30.2%, +5.1%, +29.0%, +16.3%, +8.7%), beta to SPY +0.03. It still fails: BH q = 0.182; IS Sharpe +0.17 (2018-07 to 2020); excluding 2022, OOS Sharpe +0.68 [-0.09, +1.39]. S&P vol-scaled long/short: Sharpe +0.54 [-0.18, +1.24], IS -0.20.

**3. 52-week high.** S&P long/short loses (Sharpe -0.44, IS -0.65). Broad long/short Sharpe +0.41 [-0.31, +1.20], IS -0.09, with +73.7% in 2022 and losses in 2021 and 2023. Long-only versions trail or match SPY on Sharpe (S&P difference +0.03; broad -0.31).

**4. BAB and low IVOL.** Beta-neutral BAB is negative OOS in both universes (S&P Sharpe -0.09, broad -0.19), and the dollar-neutral versions are worse (S&P -0.57, broad -0.09). Low-IVOL long/short is significantly negative in the S&P (Sharpe -0.87 [-1.66, -0.11]). Broad low-IVOL long/short Sharpe +0.51 [-0.34, +1.33] is one year: +115.9% in 2022, IS Sharpe -0.95, and about flat to negative in 2023-2026. Long-only low-beta and low-IVOL quintiles have lower volatility but trail SPY on Sharpe in both universes.

**5. Residual reversal.** Every 10d and 20d market- and sector-neutral reversal book is negative OOS after 10 bps, with annual traded notional of about 94-140x equity. S&P 10d market-neutral Sharpe -0.89 [-1.52, -0.29]. The best, broad 20d market-neutral, is Sharpe +0.13 [-0.45, +0.72] at 10 bps (+0.31 at 5 bps) after IS Sharpe +0.53. Weekly reversal does not survive costs.

**6. Tax-loss rebound.** S&P long-only: CAGR +8.56% with cash earning T-bills the rest of the year, Sharpe +0.93, but it trails SPY by 5.88%/yr in active return and its Sharpe difference vs SPY is +0.30 [-0.67, +1.07]. S&P hedged vs SPY: CAGR +6.83%, Sharpe +0.83 [+0.11, +1.44], positive in every calendar year 2018-2026, p = 0.037, BH q = 0.449. Window returns of the S&P loser decile beat SPY in 8 of 9 windows, but the edge is small in dollars (about +3.3%/yr excess) and sits on current members only: losers that later left the index are missing, which biases a rebound trade upward. In the broad universe the same trade fails: hedged vs SPY Sharpe +0.18 [-0.70, +1.12], hedged vs IWM -0.07, and the broad loser decile lost 13.33% in the Dec 2021-Jan 2022 window and 6.65% in Dec 2023-Jan 2024.

## Stress tests on the positive-looking sleeves

| Universe | ADV min | Sleeve | Borrow | OOS CAGR | OOS Sharpe | NW t | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | $20M | momLS | 1.0% | +22.16% | +0.66 | +1.95 | -11% | +93% | -7% | +49% | +32% | +5% |
| B | $20M | momVS_LS | 1.0% | +14.56% | +0.88 | +2.57 | +1% | +30% | +5% | +29% | +16% | +9% |
| B | $20M | momLS | 3.0% | +19.77% | +0.60 | +1.77 | -13% | +90% | -9% | +46% | +30% | +3% |
| B | $20M | momVS_LS | 3.0% | +13.66% | +0.82 | +2.39 | +0% | +29% | +4% | +28% | +15% | +8% |
| B | $20M | momLS | 10.0% | +11.76% | +0.40 | +1.17 | -19% | +78% | -15% | +37% | +21% | -4% |
| B | $20M | momVS_LS | 10.0% | +10.55% | +0.59 | +1.74 | -2% | +26% | +1% | +23% | +12% | +6% |
| B | $20M | momLO | 0.0% | +7.87% | +0.29 | +0.83 | +13% | -13% | +10% | +19% | +11% | +10% |
| B | $20M | highLS | 1.0% | +12.54% | +0.41 | +1.14 | -11% | +74% | -30% | +42% | +28% | +4% |
| B | $20M | highLS | 3.0% | +10.33% | +0.36 | +0.99 | -13% | +70% | -31% | +39% | +25% | +2% |
| B | $20M | highLS | 10.0% | +2.92% | +0.18 | +0.48 | -19% | +60% | -36% | +30% | +17% | -5% |
| B | $20M | ivolLS | 1.0% | +16.98% | +0.51 | +1.24 | +8% | +116% | -14% | +19% | +7% | -0% |
| B | $20M | ivolLS | 3.0% | +14.67% | +0.46 | +1.11 | +6% | +112% | -16% | +17% | +5% | -2% |
| B | $20M | ivolLS | 10.0% | +6.95% | +0.28 | +0.68 | -1% | +99% | -22% | +9% | -2% | -9% |
| B | $50M | momLS | 1.0% | +15.58% | +0.48 | +1.37 | -23% | +91% | -13% | +62% | +13% | +1% |
| B | $50M | momVS_LS | 1.0% | +12.48% | +0.73 | +2.02 | -2% | +28% | +2% | +36% | +9% | +7% |
| B | $50M | momLS | 3.0% | +13.31% | +0.43 | +1.22 | -24% | +88% | -15% | +59% | +11% | -1% |
| B | $50M | momVS_LS | 3.0% | +11.66% | +0.67 | +1.86 | -3% | +27% | +2% | +34% | +8% | +6% |
| B | $50M | momLS | 10.0% | +5.69% | +0.24 | +0.69 | -30% | +76% | -21% | +48% | +3% | -8% |
| B | $50M | momVS_LS | 10.0% | +8.86% | +0.47 | +1.30 | -4% | +24% | -1% | +29% | +5% | +4% |
| B | $50M | momLO | 0.0% | +7.74% | +0.28 | +0.80 | +8% | -9% | +8% | +25% | +9% | +9% |
| B | $50M | highLS | 1.0% | +10.40% | +0.37 | +1.05 | -11% | +89% | -32% | +41% | +10% | +2% |
| B | $50M | highLS | 3.0% | +8.23% | +0.32 | +0.91 | -13% | +85% | -33% | +38% | +8% | -0% |
| B | $50M | highLS | 10.0% | +0.94% | +0.15 | +0.43 | -19% | +73% | -38% | +29% | +0% | -7% |
| B | $50M | ivolLS | 1.0% | +9.63% | +0.35 | +0.87 | -8% | +118% | -16% | +5% | -2% | -1% |
| B | $50M | ivolLS | 3.0% | +7.45% | +0.31 | +0.76 | -10% | +114% | -17% | +2% | -4% | -2% |
| B | $50M | ivolLS | 10.0% | +0.15% | +0.15 | +0.38 | -16% | +100% | -23% | -4% | -11% | -9% |
| B | $100M | momLS | 1.0% | +18.69% | +0.54 | +1.55 | -23% | +95% | -16% | +59% | +30% | +7% |
| B | $100M | momVS_LS | 1.0% | +13.13% | +0.77 | +2.19 | -1% | +26% | +1% | +32% | +16% | +9% |
| B | $100M | momLS | 3.0% | +16.36% | +0.49 | +1.41 | -25% | +92% | -18% | +56% | +28% | +5% |
| B | $100M | momVS_LS | 3.0% | +12.37% | +0.72 | +2.04 | -2% | +25% | +0% | +31% | +15% | +8% |
| B | $100M | momLS | 10.0% | +8.55% | +0.32 | +0.91 | -30% | +79% | -23% | +46% | +19% | -2% |
| B | $100M | momVS_LS | 10.0% | +9.74% | +0.53 | +1.51 | -4% | +23% | -2% | +27% | +12% | +6% |
| B | $100M | momLO | 0.0% | +10.51% | +0.37 | +1.03 | +9% | -8% | +10% | +34% | +16% | +7% |
| B | $100M | highLS | 1.0% | +7.43% | +0.30 | +0.81 | +3% | +89% | -40% | +25% | +1% | +4% |
| B | $100M | highLS | 3.0% | +5.31% | +0.25 | +0.67 | +1% | +86% | -42% | +23% | -1% | +2% |
| B | $100M | highLS | 10.0% | -1.80% | +0.07 | +0.20 | -5% | +74% | -46% | +14% | -8% | -5% |
| B | $100M | ivolLS | 1.0% | +10.88% | +0.38 | +0.94 | +32% | +115% | -28% | +2% | -8% | -3% |
| B | $100M | ivolLS | 3.0% | +8.68% | +0.33 | +0.83 | +29% | +111% | -30% | -0% | -10% | -5% |
| B | $100M | ivolLS | 10.0% | +1.29% | +0.18 | +0.44 | +21% | +98% | -35% | -7% | -16% | -11% |
| A | $0M | momLS | 0.5% | +10.65% | +0.37 | +1.05 | -18% | +37% | -21% | +55% | +13% | +19% |
| A | $0M | momVS_LS | 0.5% | +9.97% | +0.54 | +1.51 | -6% | +20% | -7% | +34% | +9% | +16% |
| A | $0M | momLS | 3.0% | +7.90% | +0.29 | +0.82 | -20% | +34% | -23% | +51% | +10% | +16% |
| A | $0M | momVS_LS | 3.0% | +8.71% | +0.45 | +1.26 | -7% | +18% | -8% | +32% | +8% | +15% |
| A | $0M | momLS | 10.0% | +0.56% | +0.06 | +0.17 | -26% | +25% | -29% | +41% | +3% | +8% |
| A | $0M | momVS_LS | 10.0% | +5.27% | +0.20 | +0.55 | -10% | +14% | -11% | +27% | +4% | +13% |
| A | $0M | momLO | 0.0% | +20.12% | +0.79 | +2.29 | +22% | -5% | +22% | +42% | +19% | +26% |
| A | $0M | highLS | 0.5% | -11.35% | -0.44 | -1.20 | -22% | +29% | -40% | +13% | -17% | -14% |
| A | $0M | highLS | 3.0% | -13.57% | -0.53 | -1.45 | -24% | +26% | -41% | +10% | -19% | -16% |
| A | $0M | highLS | 10.0% | -19.51% | -0.80 | -2.16 | -29% | +17% | -45% | +2% | -24% | -22% |
| A | $0M | ivolLS | 0.5% | -21.11% | -0.87 | -2.15 | -13% | +22% | -31% | -21% | -34% | -36% |
| A | $0M | ivolLS | 3.0% | -23.11% | -0.96 | -2.38 | -16% | +19% | -33% | -23% | -35% | -38% |
| A | $0M | ivolLS | 10.0% | -28.46% | -1.23 | -3.02 | -21% | +11% | -38% | -28% | -40% | -42% |

Tax-loss holding-window returns (open entry to open exit):

| Universe | Entry year | Entry | Exit | N | Losers | EW universe | SPY | IWM | T-bill |
|---|---|---|---|---|---|---|---|---|---|
| A | 2017 | 2017-12-20 | 2018-01-16 | 46 | +5.64% | +2.91% | +3.24% | +1.94% | 0.10% |
| A | 2018 | 2018-12-20 | 2019-01-15 | 46 | +8.02% | +5.38% | +4.81% | +7.35% | 0.16% |
| A | 2019 | 2019-12-20 | 2020-01-15 | 47 | +4.83% | +2.04% | +2.41% | +0.73% | 0.11% |
| A | 2020 | 2020-12-21 | 2021-01-15 | 47 | +10.76% | +5.05% | +2.94% | +9.82% | 0.01% |
| A | 2021 | 2021-12-20 | 2022-01-18 | 48 | +2.23% | +1.84% | +0.44% | -2.01% | 0.01% |
| A | 2022 | 2022-12-20 | 2023-01-17 | 48 | +15.18% | +6.87% | +4.89% | +8.83% | 0.32% |
| A | 2023 | 2023-12-20 | 2024-01-16 | 49 | -1.17% | -0.72% | +0.20% | -4.51% | 0.37% |
| A | 2024 | 2024-12-20 | 2025-01-15 | 49 | +3.29% | +2.92% | +1.89% | +2.49% | 0.28% |
| A | 2025 | 2025-12-22 | 2026-01-15 | 49 | +2.10% | +3.62% | +1.21% | +5.24% | 0.25% |
| B | 2018 | 2018-12-20 | 2019-01-15 | 63 | +12.58% | +7.14% | +4.81% | +7.35% | 0.16% |
| B | 2019 | 2019-12-20 | 2020-01-15 | 63 | +2.21% | +1.88% | +2.41% | +0.73% | 0.11% |
| B | 2020 | 2020-12-21 | 2021-01-15 | 78 | +15.13% | +8.54% | +2.94% | +9.82% | 0.01% |
| B | 2021 | 2021-12-20 | 2022-01-18 | 87 | -13.33% | -1.24% | +0.44% | -2.01% | 0.01% |
| B | 2022 | 2022-12-20 | 2023-01-17 | 79 | +13.15% | +8.90% | +4.89% | +8.83% | 0.32% |
| B | 2023 | 2023-12-20 | 2024-01-16 | 87 | -6.65% | -3.02% | +0.20% | -4.51% | 0.37% |
| B | 2024 | 2024-12-20 | 2025-01-15 | 93 | +5.06% | +3.72% | +1.89% | +2.49% | 0.28% |
| B | 2025 | 2025-12-22 | 2026-01-15 | 107 | +7.12% | +4.25% | +1.21% | +5.24% | 0.25% |

Borrow and liquidity stress, OOS, open t+1, 10 bps/side:

- Broad vol-scaled momentum long/short stays positive under stress but weakens: Sharpe +0.88 at 1% borrow, +0.82 at 3%, +0.59 at 10%. At ADV >= $50M it is +0.73 (1% borrow) and +0.47 (10% borrow); at ADV >= $100M, +0.77 and +0.53. Plain broad momentum long/short drops from +0.66 to +0.40 at 10% borrow.
- The short leg is the problem. In broad momentum short legs, 44% of name-months have ADV below $50M and 11% have split-adjusted prices below $10; the leg is full of speculative names (AMC, GME, MARA, CVNA, biotech) that are often hard to borrow. A flat 100 bps/yr borrow assumption is generous for that leg.
- S&P momentum long/short falls to Sharpe +0.06 at 10% borrow.

### Survivorship

- **Long side:** survivorship helps long-only sleeves and loser-buying sleeves. The S&P long-only momentum quintile (+0.16 Sharpe vs SPY, CI crosses zero) and the S&P tax-loss rebound are the two results that look best on the survivorship-biased current-member list, and both are weaker or negative in the broad universe. Even with that bias they do not clear FDR, so the bias does not change the verdict.
- **Short side:** missing delisted names matter most for sleeves that short losers (momentum, low IVOL, high 52-week-low). Delisted failures usually end badly, so leaving them out tends to understate short-leg profits; acquisition delistings at a premium go the other way. So the broad momentum long/short result is probably not a survivorship artifact, but it cannot be checked without delisted price histories, and it fails on FDR, in-sample weakness, 2022 dependence and borrow cost regardless.
- The broad candidate list itself (Form 4 insider-purchase issuers) is a selection, not the full market.

## Verdict

**NO-GO** for all six families on both universes. No sleeve clears BH q < 0.10. Long-only sleeves do not beat SPY on Sharpe with a CI above zero. The strongest pocket, broad volatility-scaled 12-1 momentum long/short, is rejected for the reasons above and is not carried as CONDITIONAL.

## Unanswered questions

- Delisted-inclusive broad-universe prices (CRSP-style) to measure the short-leg survivorship effect directly.
- Actual borrow fees and availability for the speculative names in the loser deciles.
- Point-in-time S&P 500 membership instead of the current list.
- Contemporaneous unadjusted prices for the $5 screen (split events were not cached).
- Sector labels for non-S&P names, so sector-neutral reversal can be tested on the full broad universe.
- Longer broad history before 2017-06 for a longer in-sample window.

## Capital and disk

$0 live capital, $0 BigQuery, $0 paid APIs, zero downloads. Scratch in `data/spl121/` is under 1 MB.
