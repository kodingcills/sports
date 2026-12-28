# Cross-sectional US large-cap PEAD and 5-day short-term reversal: falsification

**Verdict: NO-GO overall.** Neither family produces a net-of-cost edge that beats a passive alternative out of sample (2021–2026) with a confidence interval that excludes zero, once entries are placed strictly after the earnings reaction is fully known and the benchmark accounts for survivorship.

- **Test A, PEAD long-only: NO-GO.** The in-sample pick (5-day hold, enter at the next open) made 27.7%/yr OOS, but it holds about 1.7 stocks on average, had a −41.9% drawdown, and its alpha versus SPY is +17.7% with a 95% CI of [−0.6%, +36.2%]. Against the equal-weight universe of the same stocks (Sharpe 0.98) its Sharpe difference is −0.07 [−0.91, +0.78].
- **Test A, PEAD long-short: CONDITIONAL, weak.** There is a real short-horizon drift signal: 5-day top-minus-bottom spreads are positive OOS, and shuffled-label placebos reject at p = 0.003 to 0.023. But the in-sample pick enters at the reaction-day close, which assumes a fill at the closing print that defines the signal. The delayed-entry pick (next open) has OOS Sharpe 0.59 [−0.18, 1.37] and alpha +21.4% [−4.9%, +47.7%]. The next-close entry drops to Sharpe 0.41, and 2026 is −22.2%. The best 10 days supply 68–119% of OOS excess return. It would need point-in-time constituents, measured closing-auction fills, and more names before it is anything but a lead.
- **Test B, 5-day reversal: NO-GO.** Long-short reversal loses money OOS in every variant (Sharpe −0.35 to −0.62), and it is negative or flat even before trading costs. Long-only reversal is leveraged equity beta (beta 1.24–1.30) with negative alpha versus the equal-weight universe.

Reproduce with: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/equity_pead_reversal_falsification.py` (writes `data/spl105/results.json`, gitignored).

## Data and protocol

- **Universe:** the 101 S&P 100 listings on Wikipedia as of 2026-09-21. GOOG was dropped because it is the same issuer as GOOGL, which leaves **100 stocks**. **This is today's constituent list, so it has survivorship bias**: names that were dropped from the index, acquired, or collapsed are missing, and names added after big run-ups are included. The bias shows up directly in the data. The equal-weight portfolio of these 100 stocks returned **19.46%/yr OOS versus 13.65%/yr for SPY**. Any long-only result compared only with SPY is flattered, so long-only strategies are also compared with this equal-weight universe. A NO-GO under this bias is stronger than it looks. A GO would need point-in-time constituents.
- **Late listings** enter when they start trading: DELL 2016-08-17, UBER 2019-05-10, PLTR 2020-09-30, GEV 2024-03-27, SNDK 2025-02-13. There are no missing prices inside any listing span.
- **Prices:** Yahoo Finance public chart JSON, daily OHLCV plus adjusted close, 2015-06-01 to 2026-12-24. Adjusted open = open × adjclose / close.
- **Earnings dates:** SEC EDGAR `data.sec.gov/submissions` JSON, using the **acceptance timestamp** of 8-K filings with Item 2.02, converted from UTC to New York time. Holding-company reorganisations moved XOM, BLK, DIS, AVGO and LIN filings to new CIKs, so the predecessor CIKs (0000034088, 0001364742, 0001001039, 0001649338, 0000884905) were added. Without them XOM had 2 events and BLK had 9. Amendments and duplicate 2.02 filings within 5 days were collapsed. **4,692 earnings events** have prices (4,493 from 2016 on), about 400 per year, across all 100 stocks.
- **Reaction day t:** BMO (accepted before 09:30 ET) means t is that session. Accepted during the session means t is that session. AMC (accepted at or after 16:00 ET), or accepted on a non-trading day, means t is the next session. Counts: BMO 2,618, AMC 1,991, intraday 81, non-trading day 2. Mean absolute market-adjusted reaction: AMC 5.0%, BMO 3.2%, which is consistent with the reaction landing on day t. Spot checks (AAPL, JPM, WMT, NFLX, META) line up with known announcement dates.
- **Signal:** earnings-reaction excess return = stock close-to-close return on day t minus SPY's, known at the close of t.
- **Causal quintiles:** each event's reaction is ranked against all events with reaction days in the prior 365 days up to and including t (at least 50 events). Top quintile means percentile > 0.8, bottom quintile means percentile ≤ 0.2. No future events are used. OOS buckets: top 518, bottom 506, middle 1,452.
- **Entries tested:** `close_t` (reaction-day close, which needs a market-on-close order placed before the signal is final), `open_t1` (next open), `close_t1` (next close). Holding windows are 5, 20, 40 and 60 trading days. A new earnings event for a stock replaces its old position.
- **Portfolios:** PEAD long-only holds the active top-quintile names equal-weighted, with idle cash in T-bills. PEAD long-short is $1 long top quintile and $1 short bottom quintile, with the cash earning T-bills. If one side is empty, that side sits in cash. Reversal ranks the 5-day return (raw, or minus the equal-weight sector mean for sector-neutral), goes long the bottom decile and short the top decile ($1 / $1), or long-only the bottom decile. It is rebalanced weekly (last session of the week) or daily, with weights set at the close and earning the next day's return. Weights drift between trades.
- **Split:** selection on **2016-01-04 to 2020-12-31** by in-sample net Sharpe at 10 bp. Held-out **OOS 2021-01-04 to 2026-12-24 (1,502 sessions)**.
- **Costs:** 10 bp round trip (5 bp per side on traded notional), plus 5 bp as a sensitivity. Short legs pay **50 bp/yr borrow**. Breakeven is the round-trip bp at which the OOS mean excess return over T-bills is zero.
- **Risk-free rate:** FRED DGS3MO, previous close, divided by 252.
- **Uncertainty:** 10-day circular block bootstrap, 2,000 resamples, 95% CIs. Sharpe is excess over T-bills. Alpha is the annualised intercept against the benchmark's excess return.
- **Turnover** is one-way per year, meaning the sum of absolute weight changes divided by 2.

### Benchmarks, OOS 2021–2026

| | CAGR | Sharpe [95% CI] | Max DD |
|---|---|---|---|
| SPY buy & hold | 13.65% | 0.64 [−0.09, 1.40] | −24.5% |
| Equal-weight 100-stock universe (survivorship-biased) | 19.46% | 0.98 [0.22, 1.79] | −23.2% |
| T-bill (DGS3MO) | 3.51% | n/a | 0 |

## Test A: PEAD, all 24 variants, OOS 2021–2026, net of 10 bp + borrow

| Variant | IS Sharpe | OOS CAGR | OOS excess vs T-bill | OOS Sharpe [95% CI] | Alpha vs SPY [95% CI] | Sharpe diff vs SPY [95% CI] | Max DD | Turnover/yr | Breakeven RT |
|---|---|---|---|---|---|---|---|---|---|
| LO h5 close_t | 1.37 | 31.7% | +28.1% | 1.00 [0.25, 1.74] | +20.8% [+1.0, +39.6] | +0.36 [−0.47, +1.17] | −42.5% | 39.8x | 80 bp |
| **LO h5 open_t1 (IS pick)** | 1.40 | 27.7% | +24.2% | 0.90 [0.16, 1.61] | +17.7% [−0.6, +36.2] | +0.27 [−0.55, +1.07] | −41.9% | 42.1x | 69 bp |
| LO h5 close_t1 | 1.10 | 21.1% | +17.6% | 0.71 [−0.06, 1.45] | +12.1% [−7.3, +31.0] | +0.08 [−0.76, +0.88] | −43.4% | 39.8x | 59 bp |
| LO h20 close_t | 0.95 | 24.9% | +21.4% | 0.89 [0.11, 1.65] | +12.3% [−2.5, +27.2] | +0.25 [−0.38, +0.91] | −39.0% | 24.4x | 99 bp |
| LO h20 open_t1 | 1.02 | 23.5% | +20.0% | 0.84 [0.08, 1.58] | +11.3% [−2.7, +25.7] | +0.20 [−0.44, +0.85] | −36.2% | 25.2x | 92 bp |
| LO h20 close_t1 | 0.75 | 18.6% | +15.1% | 0.68 [−0.07, 1.44] | +7.1% [−7.3, +22.3] | +0.04 [−0.60, +0.68] | −44.6% | 24.4x | 78 bp |
| LO h40 close_t | 1.00 | 21.0% | +17.4% | 0.91 [0.17, 1.63] | +7.3% [−0.7, +16.0] | +0.27 [−0.17, +0.69] | −29.9% | 15.2x | 125 bp |
| LO h40 open_t1 | 1.00 | 20.1% | +16.6% | 0.86 [0.13, 1.59] | +6.6% [−1.6, +15.3] | +0.23 [−0.23, +0.64] | −29.0% | 15.9x | 115 bp |
| LO h40 close_t1 | 0.94 | 16.1% | +12.6% | 0.68 [−0.05, 1.41] | +3.1% [−5.0, +11.5] | +0.05 [−0.41, +0.46] | −29.3% | 15.2x | 98 bp |
| LO h60 close_t | 1.04 | 20.9% | +17.4% | 0.94 [0.19, 1.71] | +6.7% [+0.6, +12.9] | +0.30 [−0.04, +0.63] | −26.9% | 7.9x | 229 bp |
| LO h60 open_t1 | 1.04 | 20.3% | +16.8% | 0.91 [0.17, 1.68] | +6.2% [+0.1, +12.4] | +0.28 [−0.07, +0.60] | −26.9% | 8.6x | 204 bp |
| LO h60 close_t1 | 1.02 | 18.0% | +14.5% | 0.80 [0.07, 1.57] | +4.2% [−2.0, +10.5] | +0.17 [−0.20, +0.50] | −27.8% | 7.8x | 198 bp |
| **LS h5 close_t (IS pick)** | 1.09 | 26.8% | +23.3% | 0.77 [0.01, 1.51] | +27.5% [+1.4, +53.0] | +0.13 [−0.99, +1.28] | −41.4% | 82.9x | 42 bp |
| **LS h5 open_t1 (delayed-entry IS pick)** | 0.98 | 19.5% | +16.0% | 0.59 [−0.18, 1.37] | +21.4% [−4.9, +47.7] | −0.05 [−1.17, +1.06] | −50.9% | 89.6x | 33 bp |
| LS h5 close_t1 | 0.32 | 12.2% | +8.7% | 0.41 [−0.33, 1.16] | +14.0% [−10.6, +38.0] | −0.23 [−1.27, +0.82] | −52.7% | 83.0x | 26 bp |
| LS h20 close_t | 0.22 | 8.6% | +5.1% | 0.32 [−0.47, 1.03] | +10.0% [−9.1, +27.9] | −0.32 [−1.41, +0.79] | −34.9% | 49.8x | 26 bp |
| LS h20 open_t1 | 0.25 | 7.9% | +4.3% | 0.29 [−0.47, 1.01] | +9.5% [−9.8, +27.2] | −0.35 [−1.45, +0.77] | −37.3% | 52.2x | 24 bp |
| LS h20 close_t1 | −0.38 | −0.5% | −4.0% | −0.04 [−0.83, 0.73] | +1.1% [−18.0, +20.3] | −0.68 [−1.81, +0.46] | −46.5% | 49.8x | 8 bp |
| LS h40 close_t | 0.08 | 5.4% | +1.9% | 0.19 [−0.56, 0.96] | +4.7% [−6.4, +15.7] | −0.44 [−1.53, +0.64] | −24.6% | 30.4x | 20 bp |
| LS h40 open_t1 | −0.06 | 4.5% | +1.0% | 0.14 [−0.59, 0.88] | +4.0% [−7.2, +15.0] | −0.50 [−1.60, +0.59] | −24.9% | 32.4x | 17 bp |
| LS h40 close_t1 | −0.22 | −1.0% | −4.5% | −0.22 [−0.99, 0.55] | −1.6% [−12.9, +9.7] | −0.86 [−2.00, +0.27] | −30.2% | 30.5x | < 0 |
| LS h60 close_t | 0.16 | 6.8% | +3.2% | 0.32 [−0.44, 1.12] | +5.1% [−3.6, +14.0] | −0.31 [−1.50, +0.86] | −20.4% | 16.5x | 33 bp |
| LS h60 open_t1 | 0.04 | 6.2% | +2.7% | 0.28 [−0.47, 1.08] | +4.6% [−4.1, +13.7] | −0.36 [−1.54, +0.82] | −22.9% | 18.3x | 28 bp |
| LS h60 close_t1 | −0.10 | 2.5% | −1.0% | −0.02 [−0.79, 0.76] | +1.1% [−7.4, +10.0] | −0.66 [−1.88, +0.50] | −23.3% | 16.5x | 8 bp |

At 5 bp round trip, the OOS Sharpe is 0.98 for LO h5 open_t1, 1.07 for LO h5 close_t, 0.89 for LS h5 close_t, 0.72 for LS h5 open_t1 and 0.54 for LS h5 close_t1. Costs are not what kills PEAD. The drift per event is small, and the portfolios are concentrated.

### Event-level drift (gross, market-adjusted, mean per event)

| Entry, hold | IS top | IS bottom | IS top − bottom | OOS top | OOS bottom | OOS top − bottom |
|---|---|---|---|---|---|---|
| close_t, 5d | +0.45% | −0.31% | +0.75% | +0.46% | −0.21% | +0.67% |
| open_t1, 5d | +0.47% | −0.24% | +0.71% | +0.32% | −0.25% | +0.57% |
| close_t1, 5d | +0.52% | −0.01% | +0.52% | +0.24% | −0.13% | +0.37% |
| close_t, 20d | +1.09% | −0.16% | +1.25% | +0.95% | −0.10% | +1.05% |
| open_t1, 20d | +1.10% | −0.08% | +1.18% | +0.81% | −0.13% | +0.94% |
| close_t1, 20d | +0.98% | +0.32% | +0.66% | +0.45% | +0.19% | +0.26% |
| close_t1, 40d | +1.37% | +1.38% | −0.01% | +0.12% | +0.47% | −0.35% |
| close_t1, 60d | +2.62% | +2.16% | +0.46% | +0.53% | +0.70% | −0.17% |

The drift is real but small: under 1% per event over 5 days, and about 0.4% if you enter at the next close. A 10 bp round trip plus borrow takes a visible bite out of that. By 40–60 days, with next-close entry, the spread is gone or reversed OOS. Classic PEAD over one to three months does not show up in these mega-caps in 2021–2026.

### Long-only PEAD versus the survivorship-biased equal-weight universe, OOS

| Variant | Alpha vs EW [95% CI] | Sharpe diff vs EW [95% CI] |
|---|---|---|
| LO h5 open_t1 (IS pick) | +14.0% [−4.5, +32.6] | −0.07 [−0.91, +0.78] |
| LO h5 close_t | +17.1% [−1.7, +36.6] | +0.02 [−0.81, +0.88] |
| LO h20 open_t1 | +5.8% [−8.6, +20.2] | −0.14 [−0.80, +0.47] |
| LO h60 open_t1 | +0.3% [−5.3, +6.2] | −0.06 [−0.39, +0.27] |
| LO h60 close_t | +0.8% [−4.9, +6.5] | −0.04 [−0.36, +0.29] |

The longer-hold long-only versions have beta of about 0.95–0.98 and simply track the universe. Their alpha versus SPY (+6% to +7%) is roughly the survivorship gap between this universe and SPY.

### Placebo: bucket labels shuffled across events (300 draws), OOS Sharpe

| Variant | Actual | Placebo mean | Placebo 95th pct | p-value |
|---|---|---|---|---|
| LS h5 close_t | 0.77 | −0.28 | 0.45 | 0.003 |
| LS h5 open_t1 | 0.59 | −0.26 | 0.38 | 0.017 |
| LS h5 close_t1 | 0.41 | −0.33 | 0.22 | 0.023 |
| LO h5 close_t | 1.00 | 0.49 | 0.99 | 0.050 |
| LO h5 open_t1 | 0.90 | 0.45 | 0.96 | 0.073 |
| LO h5 close_t1 | 0.71 | 0.29 | 0.84 | 0.116 |

The earnings-reaction ranking carries information for the long-short spread, even with next-close entry. That is a statistical signal, not a demonstrated investable edge. The long-short portfolios are not comparable to SPY on Sharpe because their volatility and beta differ. Their alpha CIs are the relevant test, and only the reaction-close entry clears zero.

### Fragility of the 5-day long-short PEAD, OOS

- Average positions: about 4.1 (close entries) and 3.4 (next open). Earnings cluster in seasons, so the book is often 1–3 names per side.
- The best 10 days account for 68% of OOS excess return for close_t, 84% for open_t1 and 119% for close_t1.
- Excluding 2025, OOS Sharpe is 0.59 (close_t), 0.41 (open_t1) and 0.24 (close_t1).
- Year by year, net:

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Dec 24) |
|---|---|---|---|---|---|---|
| LS h5 close_t | +37.2% | +7.0% | +5.1% | +28.7% | +72.7% | +20.2% |
| LS h5 open_t1 | +49.9% | −19.1% | −0.1% | +29.8% | +62.5% | +13.2% |
| LS h5 close_t1 | +29.5% | −14.6% | +17.9% | +31.5% | +48.7% | −22.2% |
| LO h5 open_t1 (IS pick) | +46.0% | −23.2% | +16.4% | +45.4% | +91.9% | +17.7% |
| SPY | +28.7% | −18.2% | +26.2% | +24.9% | +17.7% | +9.8% |

## Test B: 5-day cross-sectional reversal, OOS 2021–2026, net of 10 bp + borrow

| Variant | IS Sharpe | OOS CAGR | OOS excess vs T-bill | OOS Sharpe [95% CI] | Alpha vs SPY [95% CI] | Beta | Sharpe diff vs SPY [95% CI] | Max DD | Turnover/yr | Breakeven RT | OOS Sharpe at 5 bp | Gross OOS Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| W raw LS | 0.14 | −11.0% | −14.5% | −0.35 [−1.08, 0.33] | −13.5% [−34.4, +7.1] | 0.27 | −0.99 [−2.10, +0.01] | −64.5% | 90.0x | < 0 | −0.20 | −0.05 |
| **W raw LO (IS pick)** | 0.97 | 20.3% | +16.8% | 0.69 [0.03, 1.37] | +5.3% [−6.2, +16.4] | 1.24 | +0.06 [−0.40, +0.50] | −29.0% | 45.4x | 51 bp | 0.78 | 0.86 |
| W sector-neutral LS | 0.08 | −8.1% | −11.6% | −0.35 [−1.10, 0.40] | −10.7% [−28.9, +8.2] | 0.19 | −0.99 [−2.11, +0.05] | −57.7% | 88.5x | 0 bp | −0.17 | 0.00 |
| W sector-neutral LO | 0.89 | 21.9% | +18.4% | 0.76 [0.08, 1.49] | +6.2% [−3.8, +16.7] | 1.25 | +0.12 [−0.31, +0.53] | −35.9% | 44.6x | 54 bp | 0.85 | 0.93 |
| D raw LS | −0.63 | −18.7% | −22.2% | −0.60 [−1.34, 0.08] | −22.8% [−45.5, −1.0] | 0.35 | −1.24 [−2.38, −0.27] | −87.7% | 205.8x | 1 bp | −0.28 | 0.05 |
| D raw LO | 0.52 | 18.7% | +15.2% | 0.62 [−0.03, 1.30] | +3.7% [−8.4, +15.9] | 1.30 | −0.01 [−0.50, +0.45] | −35.8% | 104.0x | 27 bp | 0.81 | 0.99 |
| D sector-neutral LS | −0.83 | −15.0% | −18.5% | −0.62 [−1.34, 0.09] | −18.6% [−36.4, +0.3] | 0.21 | −1.26 [−2.38, −0.25] | −81.7% | 201.7x | 2 bp | −0.24 | 0.15 |
| D sector-neutral LO | 0.59 | 20.2% | +16.7% | 0.69 [0.01, 1.37] | +4.8% [−6.2, +16.5] | 1.27 | +0.05 [−0.43, +0.50] | −37.5% | 102.0x | 28 bp | 0.88 | 1.07 |

Against the equal-weight universe, OOS: W raw LO alpha −2.0% [−12.3, +8.7], Sharpe difference −0.28 [−0.76, +0.16]. W sector-neutral LO alpha −1.1% [−11.4, +9.3], Sharpe difference −0.22 [−0.67, +0.19]. The long-only "reversal" portfolios are high-beta baskets of recent losers in a survivorship-biased universe. They are not a reversal premium.

Year by year, net:

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Dec 24) |
|---|---|---|---|---|---|---|
| W raw LS (IS pick, LS) | −36.7% | +23.5% | −23.0% | +4.6% | −11.2% | −10.6% |
| W sector-neutral LS | −29.9% | +9.9% | −8.2% | −0.8% | −6.1% | −7.9% |
| W raw LO (IS pick) | +11.8% | −17.6% | +25.3% | +27.6% | +47.1% | +39.3% |
| W sector-neutral LO | +8.2% | −24.7% | +40.9% | +28.7% | +54.2% | +42.7% |
| D raw LS | −31.8% | −29.4% | −26.2% | −20.9% | −20.2% | +29.8% |

Short-term reversal in liquid large caps has turned into short-term continuation or noise in this period. The long-short spread is negative before costs in the weekly raw version.

## Blunt verdict

- **PEAD long-only: NO-GO.** High headline CAGRs come from concentration (about 1.7 names for the 5-day pick), cash sitting in T-bills part of the time, and survivorship. No variant beats the equal-weight universe on Sharpe, and the selected variant's alpha CI versus SPY includes zero.
- **PEAD long-short: CONDITIONAL, weak.** The 5-day spread is statistically distinguishable from shuffled labels, but it is small per event. It is economically convincing only with a reaction-day closing fill, it rests on a handful of days and on 2025, it holds about 4 positions, it has −41% to −53% drawdowns, and the delayed-entry versions do not clear zero alpha. It is not proven net-of-cost edge.
- **5-day reversal: NO-GO.** Long-short loses money, and long-only is beta.
- **Overall: NO-GO.**

## What is still open

1. Point-in-time S&P 100 or S&P 500 constituents, including delisted names, to remove survivorship. This matters most for long-only results.
2. A broader universe (S&P 500 or Russell 1000/2000 point-in-time). PEAD is historically stronger in smaller, less-covered stocks, and 100 mega-caps with about 4 active positions is a thin test of the long-short spread.
3. Execution at the reaction-day close: whether a market-on-close order can be placed using prices shortly before the close, and what auction slippage is. This decides whether the LS h5 close_t result is reachable.
4. Earnings surprise measured against analyst consensus (SUE) rather than the price reaction. Consensus data is generally paid, so it was not used.
5. Some Item 2.02 filings are not quarterly earnings (for example Tesla delivery reports and pre-announcements), which adds noise to the event set.
6. Taxes: short holding periods make gains short-term. Not modelled.

## Cost and safety

$0 live capital, $0 BigQuery, $0 paid APIs. Public Yahoo chart JSON, SEC EDGAR submissions JSON, and the FRED CSV reused from `data/spl101/`, all cached under `data/spl105/` (gitignored). No edits to `src/`.

