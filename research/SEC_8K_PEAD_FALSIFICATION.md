# Post-earnings announcement drift (PEAD) and earnings-gap / volume-surge / 52-week-high continuation: falsification

**Verdict: NO-GO.** Across 151 pre-registered post-announcement sleeves on the current S&P 500, none clears the held-out gate. No sleeve has an OOS Benjamini-Hochberg q below 0.05 (smallest q = 0.283), and no sleeve beats SPY on Sharpe with a 95% CI above zero (best lower bound -0.05). There is a real post-earnings *mean* drift among big earnings winners in 2023-2026, but it is a right-tail effect in high-beta momentum names, it does not beat simply holding SPY on a risk-adjusted basis, and the short side of PEAD is absent or reversed.

- **Best sleeve:** long stocks with reaction-day abnormal return EAR > +8%, hold 60 trading days, enter at the open after the reaction day. OOS (2023-01-03 to 2026-12-24) CAGR **+34.8%**, net Sharpe over T-bills **1.35 [0.45, 2.37]**, but Sharpe difference vs SPY only **+0.41 [-0.05, 0.88]**, BH q = 0.283. SPY itself returned +19.6%/yr, Sharpe 0.94. The sleeve has beta 1.17 to SPY, so much of the extra return is extra market exposure.
- **The drift is tail-driven.** For EAR > +8% held 60 days OOS, the mean abnormal return vs SPY is **+3.58% [+1.36, +5.96]** (clustered by reaction date), but the **median is -0.63%** and the hit rate is **48.7%**. The top 10 events supply 61% of the summed abnormal return. The biggest contributors are SMCI, AXON, PLTR, AMD, LITE, NVDA. Dropping the top 5 contributing tickers leaves Sharpe 1.21 [0.31, 2.26] but Sharpe difference vs SPY +0.27 [-0.21, 0.77].
- **Short legs lose.** Every short-losers sleeve has a negative OOS Sharpe (-0.77 to -1.96). In 2018-2022, earnings losers kept drifting down (for example EAR < -8%, 60 days: signed event return -3.18% [-5.00, -1.44], meaning losers underperformed). In 2023-2026 they did not (median signed +2.65%, meaning the typical loser beat SPY afterwards).
- **Dollar-neutral long-short PEAD fails.** Best L/S is EAR > +8% vs EAR < -8%, 60 days: Sharpe 0.45 [-0.55, 1.47], +9.3%/yr, and it collapses ex-top-5 tickers to Sharpe 0.07 [-0.92, 1.09]. Its event-level spread is positive OOS (+1.98% [+0.56, +3.49]) but negative in-sample (-0.46% [-1.72, +0.74]), so it is not stable across periods.
- **Reversal control:** fading |EAR| > 8% loses. Fade L/S Sharpe -1.10 [-2.03, -0.14] at 5 days and -1.78 [-2.66, -0.96] at 20 days. Post-earnings reversal does not dominate; neither drift (net, risk-adjusted vs SPY) nor reversal is tradable here.
- **Relation to earlier work:** commit b37dce3 tested PRE-earnings drift (T-5 to T-1). Earlier commits 152dcd7 and 4756401 did test post-earnings PEAD, but only 5- and 10-day holds with OOS 2021-2026. This study is post-announcement only and adds 20/40/60-day holds, EAR thresholds, volatility-standardised surprise, gap/volume/close-location filters, the 52-week-high anchor and the reversal control, with OOS 2023-2026. The conclusion is the same: no net, SPY-beating edge.

Reproduce: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sec_8k_pead_falsification.py` (writes `data/spl137/results.json`, gitignored). $0 live capital, $0 paid data, zero downloads.

## Data and timestamp discipline

- **Universe:** current S&P 500 issuer list cached in `data/spl106/universe.json`, 500 issuers after dropping dual-class duplicates (GOOG, FOX, NWS). **Survivorship bias:** this is today's list. Companies that were dropped, acquired or collapsed are missing, and names added after large run-ups are included. That flatters long-only sleeves. Dollar-neutral long-short removes the index-level part of the bias but not the cross-sectional part (missing failed losers would have helped the short leg if they kept falling, and hurt it if they were acquired at a premium). Every long-only result below should be read with that caveat.
- **Prices:** cached Yahoo daily OHLCV plus adjusted close, 2015-06-01 to 2026-12-24 (`data/spl106/`, `data/spl105/`). Adjusted open/high/low = raw x adjclose/close. The known DHR/Fortive spin-off adjustment artifact (2016-07-05) is fixed as in earlier studies.
- **Earnings timestamps:** SEC EDGAR submissions JSON in `data/spl106/` and `data/spl105/`, 8-K and 8-K/A with Item 2.02, plus predecessor CIKs for XOM, BLK, DIS, AVGO, LIN, BG, FERG, SW. **`acceptanceDateTime` is present for every filing**, so the time-of-day rule applies and the filingDate-only fallback was not needed. 23,180 filings after accession de-duplication; 22,776 after dropping repeat filings by the same ticker within 5 days; 22,300 have the 60-day history needed for features. Timing: BMO 11,958, AMC 9,893, intraday 922, non-trading day 3.
- **Reaction day rule (acceptance time in ET):**
  - accepted before 09:30 ET on a trading day: t_rxn = that session;
  - accepted 09:30-16:00 ET: t_rxn = that session. The signal uses that day's close and entry is the next open, which is strictly after acceptance;
  - accepted at/after 16:00 ET, or on a non-trading day: t_rxn = next session.
- **Alignment check by volume:** for each event, the offset in [-2, +2] around t_rxn with the largest volume relative to the prior-20-session median. The peak sits on t_rxn for **75.6%** of BMO, **76.7%** of AMC, **63.4%** of intraday and **75.6%** of all 21,795 events from 2016. Ten random filings:

| Ticker | Accepted (ET) | Timing | t_rxn | Volume ratio at offsets -2..+2 |
|---|---|---|---|---|
| URI | 2026-04-22 16:24 | AMC | 2026-04-23 | 0.87, 1.18, **3.31**, 2.11, 1.07 |
| BRK-B | 2023-08-07 13:13 | intraday | 2023-08-07 | 1.05, 1.02, **1.93**, 1.23, 1.58 |
| OMC | 2025-02-04 16:14 | AMC | 2025-02-05 | 1.52, 1.39, **3.38**, 1.64, 0.80 |
| ESS | 2025-10-29 16:37 | AMC | 2025-10-30 | 1.32, 2.23, **2.85**, 2.24, 1.61 |
| APD | 2018-11-06 08:39 | BMO | 2018-11-06 | 1.34, 1.38, **1.71**, 1.00, 0.90 |
| EQIX | 2025-07-30 16:15 | AMC | 2025-07-31 | 1.01, 0.94, **1.54**, 0.83, 0.89 |
| VZ | 2023-04-25 06:50 | BMO | 2023-04-25 | 1.53, 1.31, **1.60**, 1.38, 1.85 |
| PFE | 2024-07-30 08:04 | BMO | 2024-07-30 | 1.20, 1.40, **3.02**, 1.38, 1.34 |
| SRE | 2023-02-28 11:05 | intraday | 2023-02-28 | 1.01, 1.12, **3.41**, 1.81, 1.24 |
| LNT | 2023-11-02 18:02 | AMC | 2023-11-03 | 1.26, **1.41**, 1.60, 1.14, 0.96 |

  Eight of ten peak exactly on t_rxn; LNT peaks one day earlier and VZ one day later, both with mild ratios. The alignment is consistent with the rule.
- **Broader coverage check:** `data/spl120/prices.lzma` holds 3,154 tickers, 2,879 of them outside the S&P 500, but only open, close, adjusted close and volume (no high/low, so the close-location filter cannot be computed), and it covers only 275 of the 500 S&P 500 tickers. No cached SEC 8-K submissions exist outside the S&P 500 (`data/spl105/` and `data/spl106/` are the only submissions caches). Broadening the universe would need downloads, which this test does not allow. So the test is S&P 500 only.
- **Entries:** primary entry is the **open of t_rxn + 1**, exit at the **open of t_rxn + 1 + H**, H in {5, 10, 20, 40, 60}. Delay check: entry open of t_rxn + 2, exit open of t_rxn + 2 + H. Optimistic sensitivity: entry at the t_rxn close, exit at the t_rxn + H close.
- **Split:** in-sample 2018-01-01 to 2022-12-31 (9,829 events, 1,259 sessions); held-out OOS 2023-01-01 to 2026-12-24 (8,241 events, 999 sessions). No parameter was selected on OOS.

## Signals (pre-registered)

- EAR = stock close-to-close return on t_rxn minus SPY's.
- Family 1, EAR: long EAR > +3%, +5%, +8%, causal top decile, causal top quintile; short EAR < -3%, -5%, -8%, causal bottom decile, bottom quintile; dollar-neutral L/S for each of the five pairs. Causal percentile ranks the event against events with reaction days in the prior 365 days up to and including t_rxn (at least 50 events), all known by the t_rxn close.
- Family 2, SUE_price = EAR / RV_60d, RV_60d = std of daily returns over the 60 sessions before t_rxn. Long > +1.5, +2, +3; short < -1.5, -2, -3; L/S pairs.
- Family 3, gap-and-go: long EAR > +5%, volume(t_rxn)/ADV_20 > 2, close location (C-L)/(H-L) >= 0.70; short EAR < -5%, volume ratio > 2, close location <= 0.30; L/S.
- Family 4, 52-week-high anchor: long EAR > +3% (or +5%) and close(t_rxn) / max adjusted high over the 252 sessions ending t_rxn >= 0.90.
- Family 5, reversal control: short EAR > +8%, long EAR < -8%, and L/S fade, at H = 5 and 20.
- 29 signal definitions x 5 holds + 6 fade sleeves = **151 sleeves**.

## Portfolio construction and statistics

- **Event study:** abnormal return vs SPY from entry to exit, signed in the trade direction (short legs sign-flipped; L/S pools both legs). Mean, median, hit rate, and a 95% CI from a bootstrap that resamples **reaction dates** (clusters), so many reports on the same day count as one cluster.
- **Calendar-time portfolio:** overlapping positions, equal-weighted within each leg, max 10% per name. A leg with fewer than 10 names is partly in cash. L/S legs are scaled to the smaller leg's gross exposure so the book is dollar neutral. Uninvested cash earns DGS3MO T-bills (previous day). Short proceeds earn **0%** (small US retail); no borrow fee is charged, which flatters shorts. Costs 10 bps/side on traded notional, 20 bps/side stress. Daily returns are marked close to close, with open trades executed at the open.
- **Uncertainty:** stationary block bootstrap (mean block 21 sessions, 2,000 resamples) for the 95% CI of excess Sharpe over T-bills and of the Sharpe difference vs SPY. One-sided p-values come from the centred bootstrap. **BH FDR across all 151 sleeves** on the OOS excess-Sharpe p-values.
- **Pass rule:** OOS excess-Sharpe CI > 0 and BH q < 0.05 at 10 bps/side; long-only sleeves must also beat SPY with Sharpe-difference CI > 0.

### Benchmarks, OOS 2023-2026

| | CAGR | Sharpe over T-bills [95% CI] | Max DD |
|---|---|---|---|
| SPY buy and hold | +19.6% | 0.94 [0.14, 1.90] | -18.8% |
| Equal-weight current S&P 500 (survivorship-biased) | +20.7% | 1.04 | n/a |
| T-bill (DGS3MO) | +4.8% | n/a | 0 |

SPY by year: 2023 +26.2%, 2024 +24.9%, 2025 +17.7%, 2026 to Dec 24 +9.8%.

## Results

**Gate outcome: 0 of 151 sleeves pass.** 17 sleeves (all long-only) have an OOS excess-Sharpe CI above zero, but all of them are equity beta: none has a Sharpe-difference-vs-SPY CI above zero, and none has BH q < 0.05.

### Best long-only sleeves and key controls, OOS 2023-2026, net 10 bps/side

| Sleeve | IS Sharpe | OOS CAGR | OOS Sharpe [95% CI] | Sharpe diff vs SPY [95% CI] | BH q | Event mean AR [clustered CI] | Event median AR | Hit |
|---|---|---|---|---|---|---|---|---|
| EAR > +8%, h60 | 0.57 | +34.8% | 1.35 [0.45, 2.37] | +0.41 [-0.05, 0.88] | 0.283 | +3.58% [+1.36, +5.96] | -0.63% | 0.487 |
| EAR top decile, h60 | 0.69 | +32.0% | 1.30 [0.41, 2.33] | +0.36 [-0.09, 0.83] | 0.283 | +3.24% [+1.38, +5.31] | -0.06% | 0.495 |
| EAR > +8%, h40 | 0.60 | +32.5% | 1.26 [0.37, 2.21] | +0.32 [-0.25, 0.88] | 0.283 | +1.93% [+0.62, +3.31] | -0.19% | 0.497 |
| EAR > +8%, h20 | 0.69 | +25.1% | 1.18 [0.26, 2.13] | +0.25 [-0.56, 0.97] | 0.283 | +1.59% [+0.78, +2.41] | +0.33% | 0.528 |
| EAR > +5%, h60 | 0.60 | +24.1% | 1.09 [0.27, 2.05] | +0.16 [-0.29, 0.61] | 0.283 | +1.19% [-0.01, +2.52] | -1.40% | 0.459 |
| Gap/volume/strong close long, h60 | 0.53 | +21.6% | 0.97 [0.16, 1.92] | +0.03 [-0.47, 0.50] | 0.283 | +0.85% [-0.51, +2.35] | -1.58% | 0.443 |
| 52w-high + EAR > +5%, h60 | 0.70 | +17.3% | 0.77 [-0.08, 1.72] | -0.17 [-0.71, 0.35] | 0.380 | +0.21% [-0.98, +1.38] | -1.49% | 0.445 |
| SUE > 3, h60 | 0.58 | +18.9% | 0.94 [0.15, 1.86] | +0.01 [-0.49, 0.50] | 0.283 | +0.24% [-0.81, +1.49] | -1.70% | 0.440 |
| L/S EAR 8%, h60 | -0.75 | +9.3% | 0.45 [-0.55, 1.47] | -0.49 [-1.79, 0.67] | 0.749 | +1.98% [+0.56, +3.49] | +1.23% | 0.531 |
| L/S EAR decile, h60 | -0.46 | +7.2% | 0.28 [-0.73, 1.32] | -0.66 [-1.94, 0.51] | 0.926 | +1.83% [+0.64, +3.11] | +1.26% | 0.536 |
| Short EAR < -8%, h60 | -0.87 | -18.7% | -1.12 [-2.04, -0.32] | -2.06 [-3.85, -0.54] | 1.000 | +0.23% [-1.50, +1.85] (signed) | +2.65% (signed) | 0.579 |
| Fade L/S, h5 | -0.83 | -6.7% | -1.10 [-2.03, -0.14] | -2.04 [-3.52, -0.74] | 1.000 | -0.16% [-0.50, +0.20] | -0.17% | 0.482 |
| Fade L/S, h20 | -0.80 | -17.1% | -1.78 [-2.66, -0.96] | -2.71 [-4.11, -1.56] | 1.000 | -0.75% [-1.38, -0.15] | -0.62% | 0.463 |

### Robustness of the best sleeves (computed for every sleeve; see appendix)

| Sleeve | Net 20 bps/side Sharpe | t+2 open entry Sharpe [CI] | t+2 diff vs SPY [CI] | Ex-top-5 tickers | Ex-top-5 Sharpe [CI] | Ex-top-5 diff vs SPY [CI] | Optimistic t_rxn close-entry Sharpe |
|---|---|---|---|---|---|---|---|
| EAR > +8%, h60 | 1.26 | 1.31 [0.42, 2.33] | +0.37 [-0.10, 0.84] | SMCI, AXON, PLTR, AMD, LITE | 1.21 [0.31, 2.26] | +0.27 [-0.21, 0.77] | 1.32 |
| EAR top decile, h60 | 1.20 | 1.26 [0.37, 2.30] | +0.33 [-0.13, 0.78] | PLTR, SMCI, APP, AXON, TSLA | 1.12 [0.26, 2.15] | +0.18 [-0.29, 0.66] | 1.28 |
| EAR > +8%, h20 | 0.96 | 1.08 [0.19, 2.02] | +0.14 [-0.60, 0.82] | SMCI, CRWD, NVDA, LITE, AMD | 0.93 [0.04, 1.83] | -0.01 [-0.79, 0.74] | 1.26 |
| L/S EAR 8%, h60 | 0.09 | 0.45 [-0.56, 1.46] | -0.48 [-1.77, 0.70] | AXON, PLTR, APP, XYZ, LITE | 0.07 [-0.92, 1.09] | -0.86 [-2.14, 0.28] | 0.34 |

Costs are not the binding constraint for the long-only books (breakeven 150+ bps/side for EAR > +8% h60, turnover about 9x per year). The binding constraints are beta, benchmark choice and multiple testing. Entering at the reaction-day close, which is not tradable once the close is known, barely changes the result (1.32 vs 1.35).

Year by year, net, OOS: EAR > +8% h60 made +56.2%, +30.7%, +27.6%, +25.2% in 2023-2026, against SPY +26.2%, +24.9%, +17.7%, +9.8%. It beat SPY in raw return every year, but with beta 1.17 and a -26.9% max drawdown, and the Sharpe difference CI includes zero.

### Is there any post-earnings drift at all?

All events, long, abnormal return vs SPY from the t_rxn+1 open:

| Hold | IS 2018-2022 mean AR [clustered CI] | OOS 2023-2026 mean AR [clustered CI] | OOS median |
|---|---|---|---|
| 5 | +0.19% [+0.08, +0.31] | +0.02% [-0.16, +0.19] | -0.15% |
| 10 | +0.38% [+0.22, +0.54] | +0.00% [-0.23, +0.24] | -0.28% |
| 20 | +0.78% [+0.52, +1.02] | +0.09% [-0.24, +0.40] | -0.52% |
| 40 | +0.71% [+0.44, +0.99] | -0.56% [-0.97, -0.14] | -1.61% |
| 60 | +1.00% [+0.66, +1.34] | -0.57% [-1.03, -0.09] | -2.10% |

Current S&P 500 members beat SPY after earnings in 2018-2022 at every horizon. In 2023-2026 the average event did not, and at 40 and 60 days it lagged SPY. Survivorship bias makes the in-sample long-side drift look better than a point-in-time universe would.

Mean abnormal return by causal EAR decile (0 = worst reaction, 9 = best), entry t_rxn+1 open:

| Period, hold | D0 | D1 | D2 | D3 | D4 | D5 | D6 | D7 | D8 | D9 |
|---|---|---|---|---|---|---|---|---|---|---|
| IS, 20d | +0.92% | +0.51% | +0.74% | +0.38% | +0.52% | +0.86% | +0.68% | +1.02% | +0.64% | +1.42% |
| IS, 60d | +2.09% | +0.53% | +1.14% | +1.11% | +0.28% | +0.08% | +0.21% | +1.47% | +0.62% | +2.29% |
| OOS, 20d | +0.21% | +0.36% | -0.31% | -0.00% | -0.62% | -0.09% | -0.64% | +0.68% | -0.20% | +1.39% |
| OOS, 60d | -0.39% | -0.75% | +0.38% | -1.43% | -1.30% | -1.26% | -2.07% | -1.14% | -1.31% | **+3.24%** |

OOS the only clearly positive bucket is the top decile, and it is a mean effect (median about zero). The bottom decile does not continue down. There is no monotone PEAD gradient.

## Critical assessment

- **Long-only "Sharpe CI > 0" is not evidence of edge.** A fully invested long book in 2023-2026 earns a high Sharpe over T-bills just by holding stocks. The right comparison is SPY (or the equal-weight universe, Sharpe 1.04), and on that comparison nothing passes.
- **Mean vs median.** The event-study mean for big winners is positive with a CI above zero, but the median is negative at 40-60 days. A strategy earns the mean, so this is not disqualifying by itself, but it means the result depends on a handful of extreme winners (SMCI, PLTR, CVNA, APP), which is fragile and concentrated.
- **Event study vs portfolio.** L/S event spreads at 60 days are positive OOS, yet the calendar-time L/S portfolios are weak. The event study weights each event equally, while the portfolio weights each day; long holds overlap heavily across earnings seasons, and costs on a gross-2 book apply. The IS event spread for L/S EAR 8% h60 is negative, so the OOS spread is not a stable feature.
- **Short side.** With 0% short rebate and no borrow fee, shorts are treated generously, and they still lose.
- **Limits.** S&P 500 only, survivorship-biased; no point-in-time constituents; daily bars only, so no opening-auction slippage model beyond fixed bps; 8-K Item 2.02 acceptance is a proxy for the earnings release time (usually the same moment, occasionally later).

## Appendix: all 151 sleeves

### A. Performance, event study, turnover, breakeven (OOS, net 10 bps/side)

| Sleeve | Kind | IS Sharpe | OOS CAGR | OOS Sharpe [95% CI] | Sharpe diff vs SPY [95% CI] | BH q | OOS events | Event mean AR [clustered 95% CI] | Median AR | Hit | Avg pos | Turnover/yr | Breakeven bps/side |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EAR_gt3|h5 | long | 0.26 | +7.4% | 0.26 [-0.70, 1.27] | -0.67 [-1.83, 0.46] | 0.926 | 2410 | +0.09% [-0.17, +0.34] | -0.09% | 0.489 | 12.1 | 35.0x | 14.62 |
| EAR_gt3|h10 | long | 0.54 | +13.7% | 0.66 [-0.19, 1.54] | -0.28 [-1.27, 0.62] | 0.389 | 2407 | +0.23% [-0.11, +0.55] | -0.07% | 0.494 | 24.1 | 30.3x | 25.23 |
| EAR_gt3|h20 | long | 0.68 | +16.8% | 0.78 [0.03, 1.61] | -0.16 [-0.95, 0.60] | 0.306 | 2400 | +0.65% [+0.21, +1.10] | -0.02% | 0.499 | 48.2 | 26.1x | 33.24 |
| EAR_gt3|h40 | long | 0.60 | +18.2% | 0.85 [0.08, 1.72] | -0.08 [-0.65, 0.45] | 0.283 | 2273 | +0.12% [-0.50, +0.75] | -0.95% | 0.460 | 95.9 | 16.9x | 49.21 |
| EAR_gt3|h60 | long | 0.59 | +20.7% | 0.99 [0.20, 1.91] | 0.05 [-0.42, 0.51] | 0.283 | 2230 | +0.37% [-0.53, +1.32] | -1.50% | 0.446 | 142.4 | 8.2x | 103.42 |
| EAR_lt-3|h5 | short | -0.90 | -17.4% | -1.84 [-2.88, -0.78] | -2.77 [-4.39, -1.22] | 1.000 | 2210 | -0.01% [-0.26, +0.25] | +0.18% | 0.516 | 11.1 | 35.6x | -22.21 |
| EAR_lt-3|h10 | short | -0.47 | -18.7% | -1.64 [-2.62, -0.73] | -2.57 [-4.31, -1.05] | 1.000 | 2209 | -0.12% [-0.46, +0.23] | +0.27% | 0.515 | 22.1 | 31.5x | -28.41 |
| EAR_lt-3|h20 | short | -0.92 | -19.1% | -1.39 [-2.37, -0.55] | -2.33 [-4.08, -0.82] | 1.000 | 2203 | -0.13% [-0.62, +0.32] | +0.51% | 0.528 | 44.2 | 26.8x | -35.31 |
| EAR_lt-3|h40 | short | -0.79 | -20.6% | -1.56 [-2.47, -0.80] | -2.50 [-4.27, -1.04] | 1.000 | 2123 | +0.18% [-0.51, +0.85] | +1.68% | 0.576 | 87.8 | 17.4x | -65.66 |
| EAR_lt-3|h60 | short | -0.72 | -17.6% | -1.38 [-2.32, -0.60] | -2.31 [-4.16, -0.80] | 1.000 | 2093 | +0.19% [-0.79, +1.03] | +2.36% | 0.576 | 130.3 | 9.4x | -111.14 |
| LS_EAR3|h5 | ls | -1.30 | -10.2% | -1.49 [-2.56, -0.50] | -2.43 [-3.79, -1.14] | 1.000 | 4620 | +0.04% [-0.12, +0.23] | +0.02% | 0.502 | 22.9 | 68.1x | -0.96 |
| LS_EAR3|h10 | ls | -0.44 | -7.8% | -1.23 [-2.12, -0.36] | -2.17 [-3.58, -0.86] | 1.000 | 4616 | +0.07% [-0.15, +0.29] | +0.07% | 0.504 | 46.2 | 61.8x | 0.06 |
| LS_EAR3|h20 | ls | -0.96 | -7.2% | -1.15 [-1.99, -0.30] | -2.08 [-3.50, -0.73] | 1.000 | 4603 | +0.27% [-0.03, +0.57] | +0.17% | 0.513 | 92.0 | 52.8x | -1.02 |
| LS_EAR3|h40 | ls | -0.78 | -8.0% | -1.78 [-2.62, -0.86] | -2.71 [-4.03, -1.55] | 1.000 | 4396 | +0.15% [-0.28, +0.58] | +0.35% | 0.516 | 181.8 | 34.1x | -8.60 |
| LS_EAR3|h60 | ls | -0.69 | -2.4% | -1.23 [-2.22, -0.29] | -2.17 [-3.59, -0.95] | 1.000 | 4323 | +0.28% [-0.39, +0.92] | +0.36% | 0.509 | 265.2 | 17.3x | -10.09 |
| EAR_gt5|h5 | long | 0.50 | +8.2% | 0.33 [-0.68, 1.35] | -0.60 [-1.69, 0.50] | 0.912 | 1521 | +0.09% [-0.19, +0.39] | -0.09% | 0.492 | 7.6 | 28.5x | 17.01 |
| EAR_gt5|h10 | long | 0.50 | +9.5% | 0.40 [-0.47, 1.34] | -0.54 [-1.51, 0.38] | 0.749 | 1519 | +0.25% [-0.14, +0.64] | -0.10% | 0.491 | 15.2 | 24.7x | 20.72 |
| EAR_gt5|h20 | long | 0.62 | +16.6% | 0.78 [-0.00, 1.64] | -0.16 [-0.89, 0.51] | 0.323 | 1515 | +0.73% [+0.18, +1.28] | -0.20% | 0.490 | 30.4 | 22.6x | 36.17 |
| EAR_gt5|h40 | long | 0.62 | +20.3% | 0.90 [0.11, 1.80] | -0.04 [-0.58, 0.48] | 0.283 | 1445 | +0.42% [-0.39, +1.21] | -0.95% | 0.464 | 60.6 | 16.9x | 55.21 |
| EAR_gt5|h60 | long | 0.60 | +24.1% | 1.09 [0.27, 2.05] | 0.16 [-0.29, 0.61] | 0.283 | 1421 | +1.19% [-0.01, +2.52] | -1.40% | 0.459 | 90.3 | 8.6x | 116.56 |
| EAR_lt-5|h5 | short | -0.74 | -13.3% | -1.50 [-2.48, -0.55] | -2.44 [-3.97, -1.00] | 1.000 | 1432 | +0.00% [-0.31, +0.31] | +0.34% | 0.527 | 7.2 | 28.8x | -21.63 |
| EAR_lt-5|h10 | short | -0.38 | -16.9% | -1.54 [-2.55, -0.60] | -2.47 [-4.23, -0.96] | 1.000 | 1431 | -0.19% [-0.62, +0.23] | +0.27% | 0.516 | 14.3 | 26.0x | -32.50 |
| EAR_lt-5|h20 | short | -0.78 | -18.5% | -1.36 [-2.42, -0.41] | -2.29 [-4.08, -0.72] | 1.000 | 1427 | -0.29% [-0.91, +0.27] | +0.60% | 0.530 | 28.6 | 23.9x | -39.22 |
| EAR_lt-5|h40 | short | -0.76 | -20.3% | -1.41 [-2.32, -0.64] | -2.34 [-4.08, -0.86] | 1.000 | 1368 | +0.22% [-0.56, +0.99] | +1.79% | 0.571 | 56.9 | 17.4x | -63.73 |
| EAR_lt-5|h60 | short | -0.81 | -17.5% | -1.26 [-2.17, -0.47] | -2.20 [-4.02, -0.68] | 1.000 | 1351 | +0.55% [-0.51, +1.58] | +2.77% | 0.582 | 84.7 | 9.8x | -104.25 |
| LS_EAR5|h5 | ls | -0.74 | -4.4% | -0.86 [-1.91, 0.09] | -1.79 [-3.07, -0.59] | 1.000 | 2953 | +0.05% [-0.15, +0.26] | +0.10% | 0.509 | 14.5 | 54.3x | 2.05 |
| LS_EAR5|h10 | ls | -0.30 | -7.6% | -1.18 [-2.10, -0.28] | -2.11 [-3.45, -0.85] | 1.000 | 2950 | +0.04% [-0.24, +0.32] | +0.07% | 0.503 | 29.4 | 50.1x | -1.96 |
| LS_EAR5|h20 | ls | -0.85 | -7.0% | -0.98 [-1.94, -0.11] | -1.92 [-3.29, -0.65] | 1.000 | 2942 | +0.23% [-0.16, +0.62] | +0.12% | 0.510 | 58.8 | 46.8x | -1.99 |
| LS_EAR5|h40 | ls | -0.47 | -5.7% | -1.10 [-1.99, -0.23] | -2.04 [-3.35, -0.93] | 1.000 | 2813 | +0.32% [-0.26, +0.88] | +0.40% | 0.516 | 116.7 | 34.1x | -4.85 |
| LS_EAR5|h60 | ls | -0.74 | +0.8% | -0.49 [-1.50, 0.44] | -1.42 [-2.80, -0.24] | 1.000 | 2772 | +0.88% [+0.06, +1.71] | +0.72% | 0.519 | 171.9 | 18.1x | 0.20 |
| EAR_gt8|h5 | long | 0.55 | +11.4% | 0.58 [-0.40, 1.57] | -0.35 [-1.46, 0.64] | 0.535 | 767 | +0.28% [-0.17, +0.73] | +0.08% | 0.508 | 3.8 | 19.2x | 27.95 |
| EAR_gt8|h10 | long | 0.65 | +15.2% | 0.76 [-0.22, 1.79] | -0.17 [-1.15, 0.77] | 0.380 | 765 | +0.77% [+0.17, +1.44] | +0.17% | 0.510 | 7.7 | 18.3x | 38.40 |
| EAR_gt8|h20 | long | 0.69 | +25.1% | 1.18 [0.26, 2.13] | 0.25 [-0.56, 0.97] | 0.283 | 763 | +1.59% [+0.78, +2.41] | +0.33% | 0.528 | 15.3 | 17.6x | 63.98 |
| EAR_gt8|h40 | long | 0.60 | +32.5% | 1.26 [0.37, 2.21] | 0.32 [-0.25, 0.88] | 0.283 | 725 | +1.93% [+0.62, +3.31] | -0.19% | 0.497 | 30.5 | 15.7x | 91.43 |
| EAR_gt8|h60 | long | 0.57 | +34.8% | 1.35 [0.45, 2.37] | 0.41 [-0.05, 0.88] | 0.283 | 715 | +3.58% [+1.36, +5.96] | -0.63% | 0.487 | 45.3 | 9.2x | 158.69 |
| EAR_lt-8|h5 | short | -0.59 | -7.9% | -1.04 [-1.89, -0.17] | -1.97 [-3.48, -0.60] | 1.000 | 693 | +0.01% [-0.47, +0.47] | +0.28% | 0.528 | 3.5 | 18.0x | -23.82 |
| EAR_lt-8|h10 | short | -0.31 | -10.1% | -1.01 [-1.94, -0.12] | -1.94 [-3.66, -0.48] | 1.000 | 692 | -0.09% [-0.70, +0.53] | +0.38% | 0.523 | 6.9 | 17.8x | -30.20 |
| EAR_lt-8|h20 | short | -0.65 | -12.4% | -0.95 [-1.85, -0.11] | -1.88 [-3.57, -0.39] | 1.000 | 691 | -0.17% [-1.08, +0.70] | +1.07% | 0.547 | 13.8 | 17.8x | -36.11 |
| EAR_lt-8|h40 | short | -0.64 | -19.6% | -1.14 [-2.02, -0.38] | -2.08 [-3.82, -0.59] | 1.000 | 655 | +0.38% [-0.86, +1.55] | +1.88% | 0.565 | 27.5 | 16.7x | -62.39 |
| EAR_lt-8|h60 | short | -0.87 | -18.7% | -1.12 [-2.04, -0.32] | -2.06 [-3.85, -0.54] | 1.000 | 649 | +0.23% [-1.50, +1.85] | +2.65% | 0.579 | 41.1 | 10.6x | -99.53 |
| LS_EAR8|h5 | ls | -0.15 | -0.6% | -0.48 [-1.44, 0.42] | -1.41 [-2.68, -0.30] | 1.000 | 1460 | +0.16% [-0.18, +0.50] | +0.17% | 0.518 | 6.9 | 34.0x | 2.96 |
| LS_EAR8|h10 | ls | 0.14 | +0.3% | -0.34 [-1.33, 0.60] | -1.28 [-2.61, -0.12] | 1.000 | 1457 | +0.36% [-0.09, +0.83] | +0.24% | 0.516 | 14.4 | 35.1x | 4.67 |
| LS_EAR8|h20 | ls | -0.12 | +5.9% | 0.15 [-0.71, 0.96] | -0.78 [-2.09, 0.28] | 0.978 | 1454 | +0.75% [+0.16, +1.35] | +0.62% | 0.537 | 29.0 | 35.7x | 12.71 |
| LS_EAR8|h40 | ls | -0.37 | +6.6% | 0.20 [-0.72, 1.07] | -0.74 [-1.95, 0.32] | 0.961 | 1380 | +1.20% [+0.33, +2.05] | +0.72% | 0.529 | 57.8 | 32.3x | 13.95 |
| LS_EAR8|h60 | ls | -0.75 | +9.3% | 0.45 [-0.55, 1.47] | -0.49 [-1.79, 0.67] | 0.749 | 1364 | +1.98% [+0.56, +3.49] | +1.23% | 0.531 | 85.3 | 19.5x | 22.45 |
| EAR_top_decile|h5 | long | 0.88 | +8.6% | 0.36 [-0.60, 1.34] | -0.57 [-1.65, 0.43] | 0.811 | 875 | +0.16% [-0.24, +0.56] | -0.04% | 0.497 | 4.4 | 21.3x | 20.27 |
| EAR_top_decile|h10 | long | 0.80 | +13.7% | 0.68 [-0.28, 1.64] | -0.26 [-1.24, 0.67] | 0.389 | 873 | +0.66% [+0.11, +1.23] | +0.05% | 0.504 | 8.7 | 19.5x | 33.22 |
| EAR_top_decile|h20 | long | 0.72 | +22.2% | 1.06 [0.17, 1.97] | 0.12 [-0.67, 0.83] | 0.283 | 871 | +1.39% [+0.65, +2.18] | +0.25% | 0.521 | 17.5 | 18.7x | 54.52 |
| EAR_top_decile|h40 | long | 0.72 | +29.5% | 1.18 [0.31, 2.13] | 0.25 [-0.30, 0.82] | 0.283 | 837 | +1.64% [+0.43, +2.88] | -0.09% | 0.498 | 34.9 | 16.2x | 81.13 |
| EAR_top_decile|h60 | long | 0.69 | +32.0% | 1.30 [0.41, 2.33] | 0.36 [-0.09, 0.83] | 0.283 | 828 | +3.24% [+1.38, +5.31] | -0.06% | 0.495 | 52.4 | 9.0x | 149.11 |
| EAR_top_quintile|h5 | long | 0.29 | +7.1% | 0.25 [-0.77, 1.28] | -0.69 [-1.76, 0.40] | 0.955 | 1691 | +0.07% [-0.20, +0.34] | -0.13% | 0.485 | 8.5 | 29.8x | 14.94 |
| EAR_top_quintile|h10 | long | 0.56 | +9.5% | 0.40 [-0.48, 1.33] | -0.54 [-1.52, 0.37] | 0.749 | 1689 | +0.21% [-0.16, +0.59] | -0.13% | 0.489 | 16.9 | 25.8x | 20.23 |
| EAR_top_quintile|h20 | long | 0.67 | +15.6% | 0.73 [-0.04, 1.59] | -0.20 [-0.90, 0.47] | 0.374 | 1685 | +0.62% [+0.10, +1.11] | -0.26% | 0.486 | 33.8 | 23.5x | 33.37 |
| EAR_top_quintile|h40 | long | 0.61 | +19.8% | 0.89 [0.09, 1.79] | -0.04 [-0.58, 0.47] | 0.283 | 1618 | +0.37% [-0.36, +1.18] | -0.94% | 0.464 | 67.5 | 17.0x | 53.58 |
| EAR_top_quintile|h60 | long | 0.61 | +23.3% | 1.07 [0.25, 2.03] | 0.14 [-0.30, 0.58] | 0.283 | 1594 | +1.05% [-0.07, +2.30] | -1.42% | 0.458 | 100.8 | 8.6x | 112.86 |
| EAR_bot_decile|h5 | short | -0.58 | -10.8% | -1.27 [-2.15, -0.38] | -2.21 [-3.75, -0.76] | 1.000 | 852 | -0.07% [-0.44, +0.37] | +0.16% | 0.519 | 4.3 | 21.3x | -25.96 |
| EAR_bot_decile|h10 | short | -0.25 | -13.4% | -1.26 [-2.26, -0.34] | -2.20 [-4.00, -0.68] | 1.000 | 851 | -0.21% [-0.76, +0.31] | +0.27% | 0.516 | 8.5 | 20.2x | -34.69 |
| EAR_bot_decile|h20 | short | -0.71 | -14.4% | -1.08 [-2.00, -0.23] | -2.01 [-3.75, -0.46] | 1.000 | 850 | -0.21% [-0.97, +0.55] | +0.86% | 0.541 | 17.0 | 19.6x | -37.66 |
| EAR_bot_decile|h40 | short | -0.73 | -19.4% | -1.17 [-2.01, -0.44] | -2.10 [-3.84, -0.66] | 1.000 | 814 | +0.38% [-0.63, +1.40] | +1.67% | 0.568 | 34.0 | 17.3x | -59.58 |
| EAR_bot_decile|h60 | short | -0.81 | -18.4% | -1.16 [-2.04, -0.39] | -2.10 [-3.89, -0.59] | 1.000 | 808 | +0.39% [-0.97, +1.74] | +2.44% | 0.578 | 51.0 | 10.4x | -100.90 |
| EAR_bot_quintile|h5 | short | -0.90 | -15.8% | -1.75 [-2.74, -0.73] | -2.68 [-4.22, -1.19] | 1.000 | 1683 | -0.06% [-0.35, +0.22] | +0.18% | 0.516 | 8.4 | 31.2x | -23.93 |
| EAR_bot_quintile|h10 | short | -0.43 | -18.1% | -1.65 [-2.65, -0.70] | -2.58 [-4.29, -1.07] | 1.000 | 1682 | -0.18% [-0.56, +0.18] | +0.27% | 0.515 | 16.9 | 28.0x | -32.13 |
| EAR_bot_quintile|h20 | short | -0.90 | -19.1% | -1.41 [-2.45, -0.48] | -2.35 [-4.15, -0.81] | 1.000 | 1677 | -0.28% [-0.82, +0.22] | +0.52% | 0.527 | 33.6 | 25.1x | -38.43 |
| EAR_bot_quintile|h40 | short | -0.79 | -19.8% | -1.42 [-2.34, -0.64] | -2.35 [-4.10, -0.87] | 1.000 | 1613 | +0.34% [-0.40, +1.07] | +1.85% | 0.577 | 66.9 | 17.4x | -62.21 |
| EAR_bot_quintile|h60 | short | -0.73 | -17.5% | -1.29 [-2.22, -0.47] | -2.23 [-4.07, -0.72] | 1.000 | 1595 | +0.57% [-0.43, +1.47] | +2.59% | 0.580 | 99.7 | 9.6x | -106.22 |
| LS_EAR_decile|h5 | ls | -0.40 | -3.0% | -0.69 [-1.68, 0.22] | -1.62 [-2.93, -0.48] | 1.000 | 1727 | +0.05% [-0.26, +0.35] | +0.07% | 0.508 | 8.3 | 39.4x | 0.90 |
| LS_EAR_decile|h10 | ls | 0.17 | -1.8% | -0.54 [-1.60, 0.43] | -1.48 [-2.89, -0.22] | 1.000 | 1724 | +0.23% [-0.16, +0.62] | +0.18% | 0.510 | 17.1 | 38.9x | 2.45 |
| LS_EAR_decile|h20 | ls | -0.56 | +2.0% | -0.15 [-1.00, 0.65] | -1.09 [-2.44, 0.06] | 1.000 | 1721 | +0.60% [+0.07, +1.14] | +0.46% | 0.531 | 34.4 | 38.6x | 7.50 |
| LS_EAR_decile|h40 | ls | -0.21 | +3.6% | -0.03 [-0.93, 0.81] | -0.96 [-2.17, 0.09] | 1.000 | 1651 | +1.02% [+0.28, +1.77] | +0.77% | 0.532 | 68.5 | 33.4x | 9.52 |
| LS_EAR_decile|h60 | ls | -0.46 | +7.2% | 0.28 [-0.73, 1.32] | -0.66 [-1.94, 0.51] | 0.926 | 1636 | +1.83% [+0.64, +3.11] | +1.26% | 0.536 | 102.1 | 19.1x | 17.27 |
| LS_EAR_quintile|h5 | ls | -1.18 | -8.5% | -1.32 [-2.39, -0.31] | -2.26 [-3.53, -1.08] | 1.000 | 3374 | +0.00% [-0.19, +0.20] | +0.00% | 0.500 | 16.6 | 57.5x | -1.35 |
| LS_EAR_quintile|h10 | ls | -0.32 | -8.8% | -1.37 [-2.33, -0.48] | -2.30 [-3.62, -1.01] | 1.000 | 3371 | +0.01% [-0.25, +0.28] | +0.04% | 0.502 | 33.7 | 53.3x | -2.53 |
| LS_EAR_quintile|h20 | ls | -0.91 | -8.7% | -1.19 [-2.17, -0.34] | -2.13 [-3.54, -0.85] | 1.000 | 3362 | +0.17% [-0.19, +0.51] | +0.08% | 0.507 | 67.2 | 48.4x | -3.64 |
| LS_EAR_quintile|h40 | ls | -0.68 | -5.6% | -1.18 [-2.10, -0.26] | -2.12 [-3.45, -0.98] | 1.000 | 3231 | +0.35% [-0.14, +0.82] | +0.48% | 0.520 | 133.3 | 34.2x | -4.69 |
| LS_EAR_quintile|h60 | ls | -0.58 | +0.1% | -0.64 [-1.64, 0.25] | -1.58 [-2.93, -0.39] | 1.000 | 3189 | +0.81% [+0.10, +1.54] | +0.74% | 0.519 | 196.4 | 17.9x | -2.20 |
| SUE_gt1p5|h5 | long | 0.31 | +4.1% | -0.00 [-1.01, 1.07] | -0.94 [-2.13, 0.25] | 1.000 | 2683 | -0.00% [-0.25, +0.24] | -0.14% | 0.482 | 13.4 | 35.9x | 9.98 |
| SUE_gt1p5|h10 | long | 0.39 | +9.8% | 0.43 [-0.45, 1.36] | -0.50 [-1.54, 0.48] | 0.744 | 2681 | +0.10% [-0.22, +0.43] | -0.16% | 0.487 | 26.9 | 30.8x | 18.97 |
| SUE_gt1p5|h20 | long | 0.60 | +12.5% | 0.58 [-0.15, 1.41] | -0.36 [-1.16, 0.40] | 0.389 | 2675 | +0.39% [-0.01, +0.84] | -0.18% | 0.491 | 53.7 | 26.5x | 25.32 |
| SUE_gt1p5|h40 | long | 0.57 | +14.7% | 0.70 [-0.08, 1.57] | -0.23 [-0.85, 0.38] | 0.380 | 2547 | -0.32% [-0.86, +0.23] | -1.17% | 0.444 | 106.8 | 17.2x | 39.30 |
| SUE_gt1p5|h60 | long | 0.60 | +17.6% | 0.88 [0.12, 1.78] | -0.06 [-0.56, 0.44] | 0.283 | 2501 | -0.34% [-1.16, +0.55] | -1.78% | 0.432 | 158.3 | 8.2x | 86.72 |
| SUE_lt-1p5|h5 | short | -0.98 | -17.0% | -1.96 [-2.91, -1.03] | -2.89 [-4.40, -1.47] | 1.000 | 2448 | -0.02% [-0.26, +0.23] | +0.10% | 0.511 | 12.3 | 36.5x | -20.97 |
| SUE_lt-1p5|h10 | short | -0.41 | -19.1% | -1.79 [-2.79, -0.89] | -2.73 [-4.42, -1.22] | 1.000 | 2447 | -0.11% [-0.42, +0.21] | +0.22% | 0.513 | 24.5 | 32.0x | -28.84 |
| SUE_lt-1p5|h20 | short | -0.91 | -18.3% | -1.44 [-2.52, -0.54] | -2.37 [-4.17, -0.86] | 1.000 | 2442 | -0.08% [-0.51, +0.34] | +0.45% | 0.528 | 49.0 | 27.2x | -33.20 |
| SUE_lt-1p5|h40 | short | -0.80 | -17.8% | -1.47 [-2.37, -0.69] | -2.41 [-4.10, -0.99] | 1.000 | 2359 | +0.73% [+0.10, +1.31] | +1.70% | 0.579 | 97.4 | 17.5x | -55.79 |
| SUE_lt-1p5|h60 | short | -0.78 | -15.5% | -1.33 [-2.21, -0.55] | -2.26 [-4.06, -0.79] | 1.000 | 2323 | +1.00% [+0.32, +1.65] | +2.35% | 0.578 | 144.7 | 9.2x | -99.76 |
| LS_SUE1p5|h5 | ls | -1.51 | -13.1% | -1.97 [-2.88, -1.08] | -2.90 [-4.12, -1.71] | 1.000 | 5131 | -0.01% [-0.16, +0.14] | -0.04% | 0.496 | 25.4 | 70.2x | -3.00 |
| LS_SUE1p5|h10 | ls | -0.63 | -11.8% | -1.79 [-2.71, -0.88] | -2.73 [-4.18, -1.40] | 1.000 | 5128 | -0.00% [-0.19, +0.19] | -0.01% | 0.499 | 51.3 | 63.0x | -3.32 |
| LS_SUE1p5|h20 | ls | -1.42 | -10.3% | -1.58 [-2.48, -0.71] | -2.51 [-3.98, -1.11] | 1.000 | 5117 | +0.16% [-0.09, +0.44] | +0.11% | 0.509 | 102.2 | 53.4x | -4.07 |
| LS_SUE1p5|h40 | ls | -0.89 | -7.9% | -1.89 [-2.80, -1.06] | -2.83 [-4.22, -1.64] | 1.000 | 4906 | +0.18% [-0.17, +0.54] | +0.19% | 0.509 | 202.5 | 34.5x | -8.39 |
| LS_SUE1p5|h60 | ls | -0.84 | -2.9% | -1.41 [-2.38, -0.55] | -2.35 [-3.69, -1.21] | 1.000 | 4824 | +0.30% [-0.22, +0.83] | +0.08% | 0.502 | 296.1 | 17.2x | -11.52 |
| SUE_gt2p0|h5 | long | 0.35 | +4.2% | 0.01 [-0.99, 1.08] | -0.92 [-2.12, 0.26] | 1.000 | 2257 | +0.02% [-0.22, +0.26] | -0.10% | 0.487 | 11.3 | 33.4x | 10.18 |
| SUE_gt2p0|h10 | long | 0.40 | +8.6% | 0.35 [-0.54, 1.32] | -0.58 [-1.65, 0.39] | 0.811 | 2255 | +0.14% [-0.18, +0.48] | -0.04% | 0.496 | 22.6 | 28.8x | 17.58 |
| SUE_gt2p0|h20 | long | 0.48 | +12.8% | 0.61 [-0.12, 1.44] | -0.33 [-1.09, 0.40] | 0.380 | 2249 | +0.44% [+0.00, +0.90] | -0.08% | 0.496 | 45.1 | 25.4x | 26.32 |
| SUE_gt2p0|h40 | long | 0.54 | +14.5% | 0.68 [-0.10, 1.54] | -0.25 [-0.85, 0.32] | 0.380 | 2140 | -0.25% [-0.84, +0.34] | -1.13% | 0.447 | 89.9 | 17.1x | 38.96 |
| SUE_gt2p0|h60 | long | 0.61 | +18.1% | 0.90 [0.13, 1.82] | -0.04 [-0.53, 0.46] | 0.283 | 2101 | -0.09% [-0.95, +0.91] | -1.74% | 0.437 | 133.3 | 8.3x | 88.32 |
| SUE_lt-2p0|h5 | short | -0.74 | -13.4% | -1.71 [-2.66, -0.80] | -2.64 [-4.13, -1.27] | 1.000 | 2030 | +0.05% [-0.20, +0.31] | +0.17% | 0.516 | 10.2 | 33.4x | -17.63 |
| SUE_lt-2p0|h10 | short | -0.22 | -16.3% | -1.66 [-2.66, -0.77] | -2.60 [-4.28, -1.13] | 1.000 | 2030 | -0.09% [-0.42, +0.22] | +0.19% | 0.512 | 20.3 | 29.6x | -26.54 |
| SUE_lt-2p0|h20 | short | -0.66 | -14.5% | -1.21 [-2.28, -0.33] | -2.15 [-3.89, -0.67] | 1.000 | 2026 | -0.05% [-0.50, +0.39] | +0.36% | 0.525 | 40.6 | 26.1x | -26.69 |
| SUE_lt-2p0|h40 | short | -0.73 | -15.9% | -1.32 [-2.23, -0.57] | -2.26 [-3.93, -0.87] | 1.000 | 1958 | +0.97% [+0.32, +1.62] | +1.80% | 0.586 | 80.9 | 17.5x | -49.14 |
| SUE_lt-2p0|h60 | short | -0.82 | -14.3% | -1.23 [-2.10, -0.48] | -2.17 [-3.95, -0.73] | 1.000 | 1928 | +1.36% [+0.63, +2.12] | +2.49% | 0.585 | 120.4 | 9.3x | -91.58 |
| LS_SUE2p0|h5 | ls | -0.99 | -9.5% | -1.55 [-2.51, -0.59] | -2.48 [-3.71, -1.30] | 1.000 | 4287 | +0.03% [-0.13, +0.20] | +0.00% | 0.501 | 21.2 | 64.4x | -1.03 |
| LS_SUE2p0|h10 | ls | -0.18 | -10.0% | -1.57 [-2.50, -0.64] | -2.50 [-3.90, -1.20] | 1.000 | 4285 | +0.03% [-0.18, +0.24] | +0.05% | 0.503 | 42.8 | 58.3x | -2.67 |
| LS_SUE2p0|h20 | ls | -1.18 | -6.3% | -1.04 [-1.98, -0.20] | -1.98 [-3.37, -0.65] | 1.000 | 4275 | +0.21% [-0.09, +0.52] | +0.11% | 0.510 | 85.4 | 51.1x | -0.46 |
| LS_SUE2p0|h40 | ls | -0.84 | -6.0% | -1.42 [-2.33, -0.57] | -2.35 [-3.66, -1.24] | 1.000 | 4098 | +0.34% [-0.03, +0.72] | +0.28% | 0.514 | 169.3 | 34.5x | -5.34 |
| LS_SUE2p0|h60 | ls | -0.89 | -1.0% | -0.93 [-1.89, -0.05] | -1.86 [-3.20, -0.79] | 1.000 | 4029 | +0.61% [+0.05, +1.19] | +0.33% | 0.508 | 248.5 | 17.4x | -5.78 |
| SUE_gt3p0|h5 | long | 0.55 | +4.5% | 0.03 [-0.91, 1.06] | -0.90 [-2.00, 0.21] | 1.000 | 1580 | +0.06% [-0.24, +0.34] | -0.09% | 0.489 | 7.9 | 27.7x | 10.57 |
| SUE_gt3p0|h10 | long | 0.51 | +7.3% | 0.27 [-0.60, 1.19] | -0.67 [-1.69, 0.30] | 0.915 | 1579 | +0.23% [-0.13, +0.62] | -0.03% | 0.498 | 15.8 | 24.2x | 16.27 |
| SUE_gt3p0|h20 | long | 0.31 | +13.3% | 0.67 [-0.10, 1.50] | -0.26 [-1.07, 0.50] | 0.380 | 1577 | +0.67% [+0.17, +1.18] | +0.06% | 0.505 | 31.6 | 22.4x | 29.30 |
| SUE_gt3p0|h40 | long | 0.51 | +15.9% | 0.75 [-0.04, 1.59] | -0.18 [-0.80, 0.38] | 0.346 | 1506 | -0.04% [-0.74, +0.70] | -1.11% | 0.452 | 63.1 | 17.2x | 42.58 |
| SUE_gt3p0|h60 | long | 0.58 | +18.9% | 0.94 [0.15, 1.86] | 0.01 [-0.49, 0.50] | 0.283 | 1481 | +0.24% [-0.81, +1.49] | -1.70% | 0.440 | 93.6 | 8.7x | 89.06 |
| SUE_lt-3p0|h5 | short | -0.52 | -8.1% | -1.32 [-2.29, -0.35] | -2.26 [-3.70, -0.90] | 1.000 | 1380 | +0.15% [-0.13, +0.43] | +0.36% | 0.531 | 6.9 | 27.1x | -13.25 |
| SUE_lt-3p0|h10 | short | -0.22 | -11.0% | -1.35 [-2.25, -0.49] | -2.29 [-3.89, -0.86] | 1.000 | 1380 | +0.07% [-0.28, +0.43] | +0.34% | 0.522 | 13.8 | 24.6x | -21.73 |
| SUE_lt-3p0|h20 | short | -0.49 | -6.8% | -0.77 [-1.77, 0.07] | -1.71 [-3.41, -0.26] | 1.000 | 1378 | +0.24% [-0.27, +0.75] | +0.70% | 0.544 | 27.6 | 22.7x | -13.65 |
| SUE_lt-3p0|h40 | short | -0.65 | -13.6% | -1.13 [-2.04, -0.39] | -2.07 [-3.70, -0.71] | 1.000 | 1334 | +1.44% [+0.74, +2.15] | +2.00% | 0.592 | 55.2 | 17.4x | -41.66 |
| SUE_lt-3p0|h60 | short | -0.68 | -12.4% | -1.08 [-1.96, -0.32] | -2.02 [-3.73, -0.59] | 1.000 | 1323 | +1.92% [+1.12, +2.75] | +2.77% | 0.599 | 82.5 | 9.6x | -77.17 |
| LS_SUE3p0|h5 | ls | -0.58 | -3.4% | -0.89 [-1.93, 0.12] | -1.82 [-3.13, -0.65] | 1.000 | 2960 | +0.10% [-0.09, +0.31] | +0.09% | 0.508 | 14.5 | 51.4x | 2.47 |
| LS_SUE3p0|h10 | ls | -0.16 | -4.9% | -1.04 [-2.08, -0.08] | -1.97 [-3.36, -0.73] | 1.000 | 2959 | +0.16% [-0.10, +0.40] | +0.15% | 0.509 | 29.5 | 48.1x | 0.40 |
| LS_SUE3p0|h20 | ls | -0.89 | +1.9% | -0.23 [-1.18, 0.74] | -1.17 [-2.60, 0.14] | 1.000 | 2955 | +0.47% [+0.11, +0.81] | +0.26% | 0.523 | 59.1 | 45.1x | 7.43 |
| LS_SUE3p0|h40 | ls | -0.77 | -2.2% | -0.71 [-1.57, 0.16] | -1.65 [-2.87, -0.62] | 1.000 | 2840 | +0.65% [+0.22, +1.11] | +0.41% | 0.518 | 117.7 | 34.5x | 0.58 |
| LS_SUE3p0|h60 | ls | -0.66 | +1.8% | -0.37 [-1.51, 0.73] | -1.31 [-2.70, -0.09] | 1.000 | 2804 | +1.03% [+0.36, +1.75] | +0.52% | 0.515 | 174.1 | 18.0x | 2.78 |
| GAPVOL_long|h5 | long | -0.21 | +3.9% | -0.04 [-0.94, 0.89] | -0.98 [-2.11, 0.10] | 1.000 | 737 | -0.09% [-0.51, +0.32] | -0.16% | 0.482 | 3.7 | 18.4x | 8.88 |
| GAPVOL_long|h10 | long | 0.14 | +6.9% | 0.24 [-0.69, 1.21] | -0.69 [-1.76, 0.34] | 0.926 | 735 | +0.13% [-0.39, +0.70] | -0.17% | 0.486 | 7.4 | 17.3x | 17.57 |
| GAPVOL_long|h20 | long | 0.41 | +13.1% | 0.64 [-0.17, 1.55] | -0.29 [-1.12, 0.46] | 0.389 | 734 | +0.76% [+0.04, +1.45] | -0.28% | 0.480 | 14.7 | 16.6x | 35.87 |
| GAPVOL_long|h40 | long | 0.55 | +16.2% | 0.69 [-0.08, 1.58] | -0.25 [-0.82, 0.30] | 0.380 | 709 | +0.43% [-0.62, +1.49] | -1.16% | 0.453 | 29.5 | 15.9x | 47.17 |
| GAPVOL_long|h60 | long | 0.53 | +21.6% | 0.97 [0.16, 1.92] | 0.03 [-0.47, 0.50] | 0.283 | 695 | +0.85% [-0.51, +2.35] | -1.58% | 0.443 | 43.9 | 9.0x | 100.44 |
| GAPVOL_short|h5 | short | -0.46 | -10.3% | -1.50 [-2.38, -0.65] | -2.43 [-3.88, -1.08] | 1.000 | 745 | -0.12% [-0.51, +0.25] | +0.02% | 0.503 | 3.7 | 19.1x | -29.35 |
| GAPVOL_short|h10 | short | -0.02 | -10.7% | -1.29 [-2.19, -0.48] | -2.22 [-3.79, -0.85] | 1.000 | 744 | -0.11% [-0.63, +0.40] | -0.16% | 0.489 | 7.5 | 18.2x | -32.03 |
| GAPVOL_short|h20 | short | -0.34 | -14.9% | -1.36 [-2.21, -0.56] | -2.29 [-3.87, -0.94] | 1.000 | 742 | -0.17% [-0.88, +0.56] | +0.61% | 0.534 | 14.9 | 17.9x | -44.96 |
| GAPVOL_short|h40 | short | -0.53 | -15.9% | -1.10 [-1.92, -0.39] | -2.04 [-3.66, -0.69] | 1.000 | 710 | +0.89% [-0.12, +1.87] | +1.77% | 0.569 | 29.7 | 16.6x | -51.05 |
| GAPVOL_short|h60 | short | -0.68 | -14.9% | -1.07 [-1.90, -0.32] | -2.00 [-3.72, -0.56] | 1.000 | 699 | +1.48% [+0.13, +2.69] | +2.25% | 0.585 | 44.3 | 10.3x | -83.38 |
| LS_GAPVOL|h5 | ls | -0.65 | -4.8% | -1.13 [-1.98, -0.25] | -2.07 [-3.22, -0.94] | 1.000 | 1482 | -0.11% [-0.38, +0.18] | -0.09% | 0.493 | 7.0 | 34.4x | -3.45 |
| LS_GAPVOL|h10 | ls | -0.09 | -3.4% | -0.88 [-1.69, -0.06] | -1.81 [-2.99, -0.73] | 1.000 | 1479 | +0.00% [-0.36, +0.37] | -0.16% | 0.487 | 14.5 | 34.6x | -1.13 |
| LS_GAPVOL|h20 | ls | -0.15 | -2.9% | -0.73 [-1.51, 0.12] | -1.66 [-2.84, -0.59] | 1.000 | 1476 | +0.29% [-0.21, +0.81] | +0.11% | 0.507 | 29.5 | 34.6x | -0.34 |
| LS_GAPVOL|h40 | ls | -0.05 | -3.5% | -0.71 [-1.53, 0.14] | -1.65 [-2.81, -0.59] | 1.000 | 1419 | +0.66% [-0.02, +1.31] | +0.25% | 0.511 | 59.0 | 32.3x | -1.78 |
| LS_GAPVOL|h60 | ls | -0.43 | +1.9% | -0.26 [-1.34, 0.74] | -1.20 [-2.55, 0.01] | 1.000 | 1394 | +1.16% [+0.27, +2.11] | +0.54% | 0.514 | 87.5 | 19.0x | 3.80 |
| HIGH52_EAR3|h5 | long | 0.11 | +5.6% | 0.13 [-0.77, 1.09] | -0.80 [-1.91, 0.27] | 1.000 | 1457 | +0.05% [-0.20, +0.32] | -0.11% | 0.488 | 7.3 | 26.9x | 12.42 |
| HIGH52_EAR3|h10 | long | 0.58 | +7.2% | 0.26 [-0.59, 1.19] | -0.67 [-1.67, 0.29] | 0.920 | 1457 | +0.17% [-0.21, +0.59] | -0.17% | 0.487 | 14.6 | 23.4x | 16.16 |
| HIGH52_EAR3|h20 | long | 0.38 | +8.1% | 0.30 [-0.47, 1.11] | -0.63 [-1.47, 0.11] | 0.811 | 1456 | +0.37% [-0.16, +0.90] | -0.19% | 0.488 | 29.2 | 21.9x | 19.07 |
| HIGH52_EAR3|h40 | long | 0.51 | +11.2% | 0.47 [-0.30, 1.29] | -0.46 [-1.14, 0.11] | 0.560 | 1386 | -0.35% [-0.99, +0.28] | -1.28% | 0.439 | 58.0 | 17.2x | 30.84 |
| HIGH52_EAR3|h60 | long | 0.67 | +14.7% | 0.67 [-0.11, 1.58] | -0.26 [-0.81, 0.29] | 0.380 | 1368 | -0.37% [-1.29, +0.55] | -1.99% | 0.431 | 85.9 | 8.5x | 70.23 |
| HIGH52_EAR5|h5 | long | 0.32 | +6.2% | 0.19 [-0.72, 1.11] | -0.74 [-1.79, 0.26] | 0.978 | 940 | +0.09% [-0.22, +0.41] | -0.13% | 0.487 | 4.7 | 21.1x | 14.29 |
| HIGH52_EAR5|h10 | long | 0.62 | +5.7% | 0.14 [-0.74, 1.07] | -0.80 [-1.76, 0.12] | 1.000 | 940 | +0.16% [-0.30, +0.61] | -0.23% | 0.478 | 9.4 | 19.0x | 13.95 |
| HIGH52_EAR5|h20 | long | 0.41 | +10.6% | 0.48 [-0.31, 1.34] | -0.45 [-1.23, 0.23] | 0.558 | 939 | +0.45% [-0.24, +1.09] | -0.26% | 0.483 | 18.8 | 18.3x | 27.35 |
| HIGH52_EAR5|h40 | long | 0.57 | +13.3% | 0.55 [-0.25, 1.43] | -0.38 [-1.00, 0.16] | 0.469 | 908 | -0.02% [-0.87, +0.82] | -1.15% | 0.453 | 37.5 | 16.1x | 38.76 |
| HIGH52_EAR5|h60 | long | 0.70 | +17.3% | 0.77 [-0.08, 1.72] | -0.17 [-0.71, 0.35] | 0.380 | 898 | +0.21% [-0.98, +1.38] | -1.49% | 0.445 | 55.8 | 8.9x | 81.37 |
| FADE_winners_short|h5 | short | -0.99 | -11.5% | -1.36 [-2.38, -0.36] | -2.29 [-3.90, -0.83] | 1.000 | 767 | -0.28% [-0.72, +0.15] | -0.08% | 0.492 | 3.8 | 19.6x | -31.27 |
| FADE_winners_short|h20 | short | -0.96 | -23.4% | -1.86 [-2.83, -0.92] | -2.79 [-4.60, -1.21] | 1.000 | 763 | -1.59% [-2.44, -0.76] | -0.33% | 0.472 | 15.3 | 18.6x | -70.68 |
| FADE_losers_long|h5 | long | 0.20 | +8.0% | 0.32 [-0.58, 1.19] | -0.61 [-1.70, 0.43] | 0.827 | 693 | -0.01% [-0.51, +0.47] | -0.28% | 0.472 | 3.5 | 17.6x | 20.61 |
| FADE_losers_long|h20 | long | 0.38 | +9.7% | 0.35 [-0.47, 1.23] | -0.58 [-1.35, 0.14] | 0.775 | 691 | +0.17% [-0.74, +1.08] | -1.07% | 0.453 | 13.8 | 16.9x | 28.05 |
| FADE_LS|h5 | ls | -0.83 | -6.7% | -1.10 [-2.03, -0.14] | -2.04 [-3.52, -0.74] | 1.000 | 1460 | -0.16% [-0.50, +0.20] | -0.17% | 0.482 | 6.9 | 34.0x | -6.31 |
| FADE_LS|h20 | ls | -0.80 | -17.1% | -1.78 [-2.66, -0.96] | -2.71 [-4.11, -1.56] | 1.000 | 1454 | -0.75% [-1.38, -0.15] | -0.62% | 0.463 | 29.0 | 35.7x | -21.72 |

### B. Year by year, drawdown, cost stress, delayed entry, ex-top-5, optimistic close entry

| Sleeve | 2023 | 2024 | 2025 | 2026 (to Dec 24) | Max DD | Net 20 bps Sharpe | t+2 open Sharpe [CI] | t+2 diff vs SPY [CI] | Ex-top-5 tickers | Ex-top-5 Sharpe [CI] | Ex-top-5 diff vs SPY [CI] | Optimistic close-entry Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| EAR_gt3|h5 | +4.0% | +16.2% | +13.3% | -3.2% | -16.5% | -0.30 | 0.15 [-0.90, 1.19] | -0.79 [-1.93, 0.26] | TSLA, P, NVDA, CRWD, NCLH | 0.15 [-0.85, 1.15] | -0.79 [-1.96, 0.35] | 0.48 |
| EAR_gt3|h10 | +23.9% | +20.7% | +7.4% | +3.8% | -14.9% | 0.22 | 0.72 [-0.13, 1.61] | -0.22 [-1.15, 0.60] | TSLA, CRWD, PLTR, MU, AVGO | 0.51 [-0.31, 1.40] | -0.43 [-1.42, 0.49] | 0.70 |
| EAR_gt3|h20 | +22.9% | +14.6% | +15.3% | +14.2% | -18.6% | 0.44 | 0.72 [-0.06, 1.56] | -0.22 [-0.98, 0.53] | TSLA, CRWD, FDS, SMCI, MRNA | 0.65 [-0.10, 1.51] | -0.28 [-1.09, 0.48] | 0.86 |
| EAR_gt3|h40 | +27.8% | +15.5% | +16.2% | +13.2% | -19.9% | 0.63 | 0.79 [0.00, 1.67] | -0.14 [-0.69, 0.36] | TSLA, MRNA, SMCI, WSM, FDS | 0.78 [-0.00, 1.67] | -0.15 [-0.74, 0.39] | 0.90 |
| EAR_gt3|h60 | +30.4% | +22.7% | +18.0% | +11.6% | -19.9% | 0.88 | 0.98 [0.19, 1.91] | 0.05 [-0.41, 0.49] | SMCI, TSLA, PLTR, MRNA, NVDA | 0.93 [0.15, 1.86] | -0.00 [-0.49, 0.46] | 0.99 |
| EAR_lt-3|h5 | -18.0% | -13.6% | -12.5% | -24.4% | -53.2% | -2.40 | -1.57 [-2.52, -0.63] | -2.50 [-4.11, -1.04] | DELL, NCLH, BF-B, P, CPRT | -2.00 [-3.02, -0.98] | -2.94 [-4.56, -1.38] | -1.92 |
| EAR_lt-3|h10 | -20.1% | -21.1% | -12.2% | -20.3% | -57.0% | -2.06 | -1.34 [-2.26, -0.52] | -2.28 [-3.98, -0.83] | CVNA, OKTA, DELL, BF-B, NCLH | -1.75 [-2.75, -0.86] | -2.69 [-4.45, -1.17] | -1.64 |
| EAR_lt-3|h20 | -21.7% | -14.5% | -13.5% | -25.3% | -56.9% | -1.70 | -1.40 [-2.38, -0.60] | -2.34 [-4.11, -0.85] | EQT, NCLH, CCL, DLTR, ADSK | -1.50 [-2.49, -0.67] | -2.44 [-4.21, -0.95] | -1.40 |
| EAR_lt-3|h40 | -23.3% | -14.0% | -18.7% | -25.4% | -60.0% | -1.77 | -1.46 [-2.35, -0.69] | -2.40 [-4.20, -0.93] | ZBRA, APP, LVS, TSCO, BKR | -1.58 [-2.49, -0.82] | -2.52 [-4.28, -1.06] | -1.54 |
| EAR_lt-3|h60 | -23.4% | -9.8% | -16.6% | -19.6% | -53.7% | -1.49 | -1.36 [-2.27, -0.57] | -2.30 [-4.11, -0.76] | LVS, APP, GNRC, DG, XYZ | -1.41 [-2.35, -0.63] | -2.35 [-4.19, -0.84] | -1.39 |
| LS_EAR3|h5 | -9.9% | +0.3% | -2.2% | -26.3% | -36.5% | -2.83 | -1.44 [-2.33, -0.44] | -2.37 [-3.70, -1.12] | NCLH, P, NFLX, DELL, TSLA | -1.68 [-2.72, -0.69] | -2.62 [-3.97, -1.32] | -1.38 |
| LS_EAR3|h10 | -2.6% | -1.7% | -8.3% | -17.5% | -35.2% | -2.46 | -0.90 [-1.75, -0.08] | -1.83 [-3.24, -0.58] | DELL, PLTR, CVNA, TSLA, P | -1.44 [-2.37, -0.51] | -2.37 [-3.82, -1.03] | -1.15 |
| LS_EAR3|h20 | -5.1% | -7.6% | -1.8% | -13.8% | -28.6% | -2.18 | -1.27 [-2.23, -0.38] | -2.20 [-3.72, -0.84] | TSLA, DLTR, CRWD, ADBE, JBL | -1.35 [-2.23, -0.51] | -2.28 [-3.78, -0.93] | -1.06 |
| LS_EAR3|h40 | -4.5% | -4.1% | -5.3% | -17.1% | -29.7% | -2.71 | -1.69 [-2.53, -0.81] | -2.63 [-3.91, -1.48] | TSLA, ZBRA, XYZ, FDS, SMCI | -1.85 [-2.72, -0.90] | -2.78 [-4.06, -1.60] | -1.63 |
| LS_EAR3|h60 | -2.7% | +7.4% | -1.4% | -12.0% | -16.7% | -1.84 | -1.21 [-2.20, -0.28] | -2.14 [-3.57, -0.91] | PLTR, XYZ, APP, MRNA, TRGP | -1.46 [-2.39, -0.58] | -2.39 [-3.78, -1.21] | -1.24 |
| EAR_gt5|h5 | +8.4% | +20.8% | +7.5% | -2.9% | -17.1% | -0.14 | 0.19 [-0.90, 1.29] | -0.74 [-1.90, 0.33] | TSLA, BE, P, DXCM, CRWD | 0.10 [-0.90, 1.12] | -0.84 [-1.96, 0.24] | 0.47 |
| EAR_gt5|h10 | +19.1% | +21.9% | +3.4% | -4.7% | -16.0% | 0.03 | 0.49 [-0.41, 1.49] | -0.44 [-1.41, 0.43] | TSLA, CRWD, P, SMCI, PLTR | 0.23 [-0.66, 1.16] | -0.70 [-1.68, 0.26] | 0.50 |
| EAR_gt5|h20 | +26.0% | +16.4% | +12.3% | +11.5% | -20.5% | 0.48 | 0.70 [-0.09, 1.55] | -0.23 [-0.92, 0.41] | CRWD, SMCI, TSLA, WSM, MRNA | 0.64 [-0.13, 1.50] | -0.29 [-1.04, 0.40] | 0.89 |
| EAR_gt5|h40 | +33.6% | +16.1% | +15.9% | +15.9% | -22.3% | 0.70 | 0.84 [0.06, 1.74] | -0.09 [-0.63, 0.42] | SMCI, WSM, TSLA, MRNA, MU | 0.81 [0.01, 1.72] | -0.12 [-0.70, 0.42] | 0.97 |
| EAR_gt5|h60 | +36.8% | +24.1% | +20.2% | +15.4% | -21.8% | 0.99 | 1.10 [0.28, 2.05] | 0.17 [-0.29, 0.60] | SMCI, PLTR, WDC, LITE, NVDA | 0.97 [0.18, 1.90] | 0.04 [-0.45, 0.52] | 1.08 |
| EAR_lt-5|h5 | -13.4% | -9.3% | -3.5% | -25.2% | -43.4% | -1.97 | -1.38 [-2.37, -0.46] | -2.31 [-3.94, -0.87] | DELL, P, NFLX, CPRT, AXON | -1.62 [-2.59, -0.69] | -2.56 [-4.11, -1.11] | -1.58 |
| EAR_lt-5|h10 | -15.3% | -22.1% | -6.6% | -22.0% | -54.8% | -1.90 | -1.30 [-2.24, -0.46] | -2.24 [-3.93, -0.77] | CVNA, DELL, NCLH, OKTA, PLTR | -1.67 [-2.66, -0.74] | -2.60 [-4.33, -1.08] | -1.52 |
| EAR_lt-5|h20 | -22.0% | -16.9% | -7.1% | -26.1% | -55.4% | -1.63 | -1.40 [-2.45, -0.48] | -2.34 [-4.11, -0.78] | NCLH, EQT, NFLX, HPQ, ADBE | -1.45 [-2.50, -0.49] | -2.38 [-4.17, -0.79] | -1.37 |
| EAR_lt-5|h40 | -26.6% | -15.0% | -17.1% | -21.3% | -59.5% | -1.60 | -1.32 [-2.24, -0.57] | -2.26 [-4.02, -0.76] | ZBRA, TSCO, KEYS, KMI, EQT | -1.44 [-2.35, -0.66] | -2.37 [-4.10, -0.89] | -1.38 |
| EAR_lt-5|h60 | -25.2% | -9.1% | -17.9% | -16.4% | -53.5% | -1.37 | -1.24 [-2.17, -0.43] | -2.17 [-3.99, -0.63] | KMI, ZBRA, DRI, IT, TRGP | -1.29 [-2.20, -0.49] | -2.22 [-4.06, -0.71] | -1.28 |
| LS_EAR5|h5 | +1.5% | +5.7% | +2.7% | -24.1% | -24.9% | -1.91 | -0.99 [-1.96, 0.01] | -1.92 [-3.18, -0.77] | P, RKT, DELL, AXON, TSLA | -0.99 [-2.04, 0.01] | -1.93 [-3.21, -0.73] | -0.90 |
| LS_EAR5|h10 | +3.1% | -0.7% | -5.0% | -24.7% | -35.5% | -2.15 | -0.84 [-1.65, -0.04] | -1.77 [-3.04, -0.61] | P, PLTR, DELL, CVNA, LITE | -1.40 [-2.38, -0.43] | -2.33 [-3.70, -1.06] | -1.05 |
| LS_EAR5|h20 | -0.6% | -9.3% | +1.9% | -18.2% | -29.2% | -1.79 | -1.06 [-2.09, -0.19] | -2.00 [-3.46, -0.73] | COIN, TSLA, CRWD, NCLH, LITE | -1.21 [-2.29, -0.26] | -2.15 [-3.61, -0.83] | -0.87 |
| LS_EAR5|h40 | -4.5% | -4.5% | -3.2% | -10.2% | -23.1% | -1.84 | -1.05 [-1.90, -0.16] | -1.99 [-3.28, -0.83] | WSM, ZBRA, STX, SMCI, KEYS | -1.17 [-2.10, -0.27] | -2.10 [-3.44, -0.98] | -0.92 |
| LS_EAR5|h60 | -0.0% | +9.3% | -0.6% | -4.9% | -12.3% | -0.98 | -0.43 [-1.42, 0.48] | -1.36 [-2.75, -0.15] | PLTR, APP, XYZ, AXON, LITE | -0.85 [-1.82, 0.04] | -1.78 [-3.12, -0.61] | -0.56 |
| EAR_gt8|h5 | +21.8% | +28.7% | +1.6% | -3.5% | -14.1% | 0.26 | 0.53 [-0.49, 1.58] | -0.41 [-1.48, 0.61] | BE, CRWD, P, PLTR, AMD | 0.28 [-0.77, 1.32] | -0.65 [-1.83, 0.41] | 0.62 |
| EAR_gt8|h10 | +30.8% | +38.9% | -0.1% | -3.6% | -14.4% | 0.49 | 0.86 [-0.19, 2.02] | -0.07 [-1.08, 0.88] | SMCI, LITE, CRWD, BE, P | 0.52 [-0.45, 1.50] | -0.41 [-1.41, 0.57] | 0.74 |
| EAR_gt8|h20 | +47.6% | +28.0% | +14.8% | +12.1% | -18.8% | 0.96 | 1.08 [0.19, 2.02] | 0.14 [-0.60, 0.82] | SMCI, CRWD, NVDA, LITE, AMD | 0.93 [0.04, 1.83] | -0.01 [-0.79, 0.74] | 1.26 |
| EAR_gt8|h40 | +54.6% | +24.3% | +19.7% | +32.8% | -27.0% | 1.11 | 1.21 [0.33, 2.17] | 0.28 [-0.29, 0.80] | SMCI, AMD, WSM, TWLO, COIN | 1.06 [0.21, 2.03] | 0.13 [-0.44, 0.71] | 1.31 |
| EAR_gt8|h60 | +56.2% | +30.7% | +27.6% | +25.2% | -26.9% | 1.26 | 1.31 [0.42, 2.33] | 0.37 [-0.10, 0.84] | SMCI, AXON, PLTR, AMD, LITE | 1.21 [0.31, 2.26] | 0.27 [-0.21, 0.77] | 1.32 |
| EAR_lt-8|h5 | -8.5% | -5.7% | +6.0% | -21.0% | -27.9% | -1.34 | -0.93 [-1.70, -0.20] | -1.86 [-3.37, -0.55] | AMZN, INTC, RKT, NOW, LULU | -1.16 [-2.03, -0.29] | -2.10 [-3.61, -0.72] | -1.24 |
| EAR_lt-8|h10 | -8.4% | -13.7% | +1.8% | -18.5% | -39.9% | -1.26 | -0.84 [-1.75, -0.00] | -1.77 [-3.50, -0.35] | CVNA, PYPL, NOW, PLTR, EXPE | -1.12 [-2.01, -0.27] | -2.05 [-3.72, -0.62] | -1.03 |
| EAR_lt-8|h20 | -19.0% | -13.5% | +1.2% | -16.7% | -41.3% | -1.15 | -0.98 [-1.93, -0.14] | -1.92 [-3.68, -0.41] | CVNA, NTAP, ADBE, STX, NOW | -0.97 [-1.88, -0.15] | -1.91 [-3.60, -0.42] | -1.03 |
| EAR_lt-8|h40 | -34.9% | -9.1% | -18.3% | -12.7% | -58.3% | -1.30 | -1.09 [-1.95, -0.31] | -2.02 [-3.78, -0.53] | SYF, ZBRA, F, BNY, JBL | -1.19 [-2.06, -0.45] | -2.13 [-3.87, -0.65] | -1.15 |
| EAR_lt-8|h60 | -32.5% | -2.3% | -21.2% | -15.3% | -56.7% | -1.23 | -1.08 [-1.97, -0.28] | -2.01 [-3.82, -0.50] | PYPL, SYF, GNRC, PLTR, TRGP | -1.12 [-2.02, -0.33] | -2.06 [-3.83, -0.55] | -1.14 |
| LS_EAR8|h5 | +6.7% | +7.8% | +4.7% | -19.1% | -22.4% | -1.14 | -0.40 [-1.33, 0.53] | -1.34 [-2.49, -0.31] | RKT, P, INTC, XYZ, FSLR | -0.67 [-1.62, 0.28] | -1.61 [-2.86, -0.50] | -0.63 |
| LS_EAR8|h10 | +8.7% | +15.6% | +1.2% | -20.4% | -24.7% | -0.98 | 0.12 [-0.72, 0.95] | -0.82 [-2.00, 0.19] | CVNA, P, LITE, PLTR, NOW | -0.49 [-1.46, 0.46] | -1.43 [-2.69, -0.26] | -0.36 |
| LS_EAR8|h20 | +13.8% | +5.6% | +13.0% | -7.4% | -13.3% | -0.41 | 0.13 [-0.70, 1.01] | -0.80 [-2.09, 0.25] | CRWD, SMCI, LITE, STX, NVDA | -0.09 [-1.00, 0.76] | -1.02 [-2.41, 0.13] | 0.19 |
| LS_EAR8|h40 | +2.2% | +8.7% | -0.0% | +15.9% | -11.8% | -0.30 | 0.22 [-0.66, 1.08] | -0.71 [-1.88, 0.34] | XYZ, JBL, TRGP, ZBRA, SMCI | 0.11 [-0.82, 0.97] | -0.82 [-2.07, 0.24] | 0.28 |
| LS_EAR8|h60 | +4.7% | +24.9% | +2.9% | +5.8% | -10.5% | 0.09 | 0.45 [-0.56, 1.46] | -0.48 [-1.77, 0.70] | AXON, PLTR, APP, XYZ, LITE | 0.07 [-0.92, 1.09] | -0.86 [-2.14, 0.28] | 0.34 |
| EAR_top_decile|h5 | +14.4% | +27.6% | +4.1% | -8.6% | -16.9% | 0.01 | 0.44 [-0.63, 1.51] | -0.49 [-1.64, 0.57] | BE, TSLA, CRWD, P, DXCM | 0.08 [-0.89, 1.05] | -0.86 [-1.93, 0.14] | 0.43 |
| EAR_top_decile|h10 | +27.2% | +34.4% | +4.0% | -6.4% | -17.0% | 0.39 | 0.86 [-0.13, 1.95] | -0.07 [-1.09, 0.85] | TSLA, CRWD, SMCI, PLTR, LITE | 0.47 [-0.46, 1.44] | -0.46 [-1.44, 0.50] | 0.67 |
| EAR_top_decile|h20 | +37.5% | +26.6% | +16.1% | +9.4% | -18.3% | 0.82 | 0.98 [0.09, 1.92] | 0.05 [-0.70, 0.72] | SMCI, TSLA, CRWD, MRNA, WSM | 0.89 [0.02, 1.76] | -0.05 [-0.84, 0.68] | 1.15 |
| EAR_top_decile|h40 | +43.8% | +22.7% | +20.8% | +30.6% | -26.7% | 1.02 | 1.14 [0.26, 2.08] | 0.20 [-0.34, 0.74] | SMCI, TSLA, WSM, MRNA, COIN | 1.03 [0.18, 1.99] | 0.10 [-0.48, 0.70] | 1.25 |
| EAR_top_decile|h60 | +45.4% | +30.6% | +28.6% | +23.1% | -26.7% | 1.20 | 1.26 [0.37, 2.30] | 0.33 [-0.13, 0.78] | PLTR, SMCI, APP, AXON, TSLA | 1.12 [0.26, 2.15] | 0.18 [-0.29, 0.66] | 1.28 |
| EAR_top_quintile|h5 | +7.7% | +18.8% | +6.9% | -4.0% | -17.1% | -0.25 | 0.13 [-0.97, 1.21] | -0.81 [-1.97, 0.26] | TSLA, P, BE, CRWD, NVDA | 0.03 [-0.98, 1.06] | -0.91 [-2.03, 0.19] | 0.40 |
| EAR_top_quintile|h10 | +20.3% | +21.4% | +1.5% | -3.5% | -15.8% | 0.01 | 0.52 [-0.37, 1.47] | -0.41 [-1.35, 0.44] | TSLA, CRWD, PLTR, P, BE | 0.22 [-0.65, 1.14] | -0.71 [-1.71, 0.22] | 0.47 |
| EAR_top_quintile|h20 | +23.5% | +14.9% | +11.0% | +12.7% | -20.2% | 0.42 | 0.66 [-0.10, 1.52] | -0.27 [-0.94, 0.36] | CRWD, TSLA, SMCI, MRNA, WSM | 0.61 [-0.16, 1.47] | -0.33 [-1.06, 0.38] | 0.82 |
| EAR_top_quintile|h40 | +31.0% | +15.7% | +15.6% | +16.9% | -22.3% | 0.69 | 0.84 [0.06, 1.75] | -0.09 [-0.62, 0.42] | SMCI, MRNA, TSLA, WSM, VRT | 0.81 [0.01, 1.70] | -0.13 [-0.72, 0.42] | 0.97 |
| EAR_top_quintile|h60 | +35.8% | +24.2% | +19.0% | +14.1% | -21.7% | 0.97 | 1.07 [0.26, 2.03] | 0.14 [-0.29, 0.57] | SMCI, PLTR, TSLA, WDC, CVNA | 0.93 [0.14, 1.88] | -0.00 [-0.47, 0.45] | 1.07 |
| EAR_bot_decile|h5 | -14.1% | -8.4% | +2.8% | -21.4% | -36.6% | -1.62 | -1.16 [-2.03, -0.37] | -2.10 [-3.63, -0.73] | P, DELL, CPRT, AXON, AMZN | -1.34 [-2.23, -0.46] | -2.28 [-3.83, -0.83] | -1.42 |
| EAR_bot_decile|h10 | -12.8% | -18.4% | -1.5% | -19.4% | -48.0% | -1.55 | -1.03 [-1.95, -0.19] | -1.96 [-3.71, -0.52] | CVNA, DELL, NCLH, PLTR, VST | -1.40 [-2.35, -0.49] | -2.33 [-4.09, -0.82] | -1.22 |
| EAR_bot_decile|h20 | -21.1% | -14.0% | -3.8% | -17.4% | -46.0% | -1.30 | -1.09 [-2.02, -0.25] | -2.02 [-3.78, -0.53] | ADBE, NCLH, NFLX, EQT, TSCO | -1.21 [-2.12, -0.35] | -2.14 [-3.90, -0.65] | -1.09 |
| EAR_bot_decile|h40 | -29.2% | -10.1% | -21.6% | -14.7% | -58.0% | -1.34 | -1.09 [-1.91, -0.36] | -2.02 [-3.74, -0.56] | ZBRA, KMI, TSCO, TRGP, EQT | -1.20 [-2.03, -0.47] | -2.13 [-3.87, -0.68] | -1.14 |
| EAR_bot_decile|h60 | -27.8% | -4.6% | -22.5% | -16.2% | -56.0% | -1.26 | -1.11 [-2.02, -0.33] | -2.05 [-3.86, -0.54] | KMI, TRGP, ZBRA, GNRC, NFLX | -1.20 [-2.08, -0.43] | -2.13 [-3.95, -0.64] | -1.17 |
| EAR_bot_quintile|h5 | -19.3% | -11.4% | -4.9% | -25.8% | -49.6% | -2.25 | -1.45 [-2.47, -0.53] | -2.39 [-3.99, -0.93] | DELL, P, NCLH, CPRT, BKR | -1.87 [-2.88, -0.86] | -2.81 [-4.39, -1.29] | -1.83 |
| EAR_bot_quintile|h10 | -19.1% | -22.7% | -7.1% | -22.2% | -56.0% | -2.04 | -1.31 [-2.24, -0.45] | -2.25 [-3.92, -0.78] | CVNA, OKTA, DELL, ROST, BF-B | -1.75 [-2.73, -0.81] | -2.69 [-4.39, -1.18] | -1.59 |
| EAR_bot_quintile|h20 | -21.2% | -17.0% | -7.7% | -28.3% | -56.6% | -1.70 | -1.39 [-2.41, -0.48] | -2.32 [-4.09, -0.82] | EQT, BKR, HPQ, NCLH, TGT | -1.46 [-2.52, -0.53] | -2.40 [-4.22, -0.87] | -1.44 |
| EAR_bot_quintile|h40 | -24.4% | -15.3% | -16.6% | -21.8% | -58.4% | -1.61 | -1.30 [-2.23, -0.55] | -2.24 [-3.99, -0.72] | ZBRA, APP, KMI, TSCO, LVS | -1.43 [-2.35, -0.65] | -2.37 [-4.10, -0.88] | -1.39 |
| EAR_bot_quintile|h60 | -25.4% | -9.9% | -16.5% | -16.9% | -53.4% | -1.40 | -1.25 [-2.18, -0.45] | -2.19 [-4.03, -0.66] | APP, HUM, GNRC, IT, KMI | -1.33 [-2.27, -0.51] | -2.27 [-4.11, -0.76] | -1.30 |
| LS_EAR_decile|h5 | +2.4% | +6.6% | +2.5% | -20.9% | -23.4% | -1.43 | -0.55 [-1.50, 0.41] | -1.48 [-2.71, -0.37] | P, RKT, TSLA, DXCM, AXON | -0.77 [-1.71, 0.10] | -1.71 [-2.98, -0.61] | -0.70 |
| LS_EAR_decile|h10 | +6.7% | +9.6% | +1.7% | -21.8% | -28.5% | -1.25 | -0.06 [-0.91, 0.74] | -0.99 [-2.25, 0.11] | PLTR, CVNA, P, LITE, DELL | -0.73 [-1.78, 0.25] | -1.67 [-3.09, -0.40] | -0.49 |
| LS_EAR_decile|h20 | +5.9% | +2.6% | +8.8% | -8.7% | -15.4% | -0.77 | -0.13 [-0.95, 0.69] | -1.07 [-2.39, 0.04] | CRWD, SMCI, MRNA, NFLX, LITE | -0.31 [-1.22, 0.55] | -1.25 [-2.65, -0.00] | -0.03 |
| LS_EAR_decile|h40 | +0.1% | +7.0% | -3.2% | +11.2% | -11.5% | -0.57 | 0.03 [-0.87, 0.87] | -0.90 [-2.09, 0.13] | ZBRA, WSM, XYZ, SMCI, COIN | -0.13 [-1.11, 0.73] | -1.07 [-2.32, 0.05] | 0.15 |
| LS_EAR_decile|h60 | +3.7% | +21.2% | +1.8% | +2.8% | -11.5% | -0.10 | 0.30 [-0.73, 1.32] | -0.64 [-1.95, 0.55] | PLTR, APP, AXON, MRNA, XYZ | -0.08 [-1.06, 0.92] | -1.02 [-2.27, 0.13] | 0.21 |
| LS_EAR_quintile|h5 | -8.1% | +2.5% | -0.0% | -25.4% | -31.6% | -2.47 | -1.30 [-2.29, -0.25] | -2.23 [-3.51, -1.04] | P, DELL, TSLA, NCLH, XYZ | -1.50 [-2.58, -0.49] | -2.44 [-3.73, -1.23] | -1.35 |
| LS_EAR_quintile|h10 | +0.1% | -1.7% | -7.6% | -23.6% | -38.5% | -2.45 | -0.96 [-1.87, -0.11] | -1.90 [-3.23, -0.65] | CVNA, PLTR, P, TSLA, DELL | -1.60 [-2.57, -0.66] | -2.53 [-3.85, -1.23] | -1.27 |
| LS_EAR_quintile|h20 | -1.5% | -11.2% | -0.4% | -20.2% | -33.6% | -2.06 | -1.21 [-2.27, -0.31] | -2.15 [-3.65, -0.86] | TSLA, CRWD, COIN, TGT, SMCI | -1.37 [-2.47, -0.42] | -2.31 [-3.81, -0.95] | -1.09 |
| LS_EAR_quintile|h40 | -3.8% | -5.4% | -2.9% | -10.0% | -22.6% | -1.97 | -1.06 [-1.96, -0.16] | -1.99 [-3.35, -0.79] | WSM, ZBRA, XYZ, COIN, APP | -1.36 [-2.34, -0.44] | -2.30 [-3.63, -1.15] | -0.98 |
| LS_EAR_quintile|h60 | -1.3% | +8.5% | +0.2% | -6.6% | -12.6% | -1.17 | -0.54 [-1.55, 0.36] | -1.48 [-2.84, -0.28] | PLTR, APP, XYZ, AXON, LITE | -0.99 [-1.97, -0.10] | -1.93 [-3.30, -0.78] | -0.68 |
| SUE_gt1p5|h5 | +1.0% | +16.9% | +3.0% | -3.6% | -17.4% | -0.64 | -0.13 [-1.19, 0.94] | -1.07 [-2.24, 0.05] | TSLA, BE, P, NVDA, DXCM | -0.18 [-1.19, 0.92] | -1.11 [-2.31, 0.07] | 0.26 |
| SUE_gt1p5|h10 | +17.8% | +18.2% | +3.7% | +0.4% | -16.2% | -0.05 | 0.47 [-0.42, 1.39] | -0.47 [-1.49, 0.42] | CRWD, TSLA, MU, WSM, P | 0.26 [-0.58, 1.18] | -0.67 [-1.70, 0.29] | 0.54 |
| SUE_gt1p5|h20 | +16.4% | +12.5% | +7.0% | +13.8% | -17.5% | 0.20 | 0.52 [-0.24, 1.38] | -0.42 [-1.23, 0.37] | CRWD, SMCI, JBL, ADBE, WSM | 0.42 [-0.32, 1.27] | -0.51 [-1.34, 0.29] | 0.69 |
| SUE_gt1p5|h40 | +21.2% | +13.6% | +10.0% | +13.6% | -18.9% | 0.46 | 0.68 [-0.12, 1.55] | -0.26 [-0.84, 0.32] | WSM, SMCI, TSLA, TWLO, MU | 0.64 [-0.15, 1.51] | -0.29 [-0.93, 0.34] | 0.78 |
| SUE_gt1p5|h60 | +25.0% | +20.7% | +13.6% | +11.0% | -18.0% | 0.77 | 0.87 [0.12, 1.77] | -0.06 [-0.56, 0.43] | SMCI, TSLA, AXON, WSM, WDC | 0.82 [0.07, 1.72] | -0.12 [-0.64, 0.40] | 0.89 |
| SUE_lt-1p5|h5 | -17.2% | -14.1% | -12.3% | -23.3% | -52.8% | -2.58 | -1.71 [-2.64, -0.81] | -2.65 [-4.19, -1.25] | DELL, NCLH, P, BF-B, ADBE | -2.15 [-3.09, -1.22] | -3.09 [-4.63, -1.66] | -1.99 |
| SUE_lt-1p5|h10 | -23.9% | -21.8% | -10.3% | -19.1% | -57.7% | -2.25 | -1.40 [-2.31, -0.58] | -2.33 [-4.03, -0.89] | OKTA, ROIV, DELL, FDX, BF-B | -1.88 [-2.87, -0.96] | -2.81 [-4.52, -1.31] | -1.77 |
| SUE_lt-1p5|h20 | -20.6% | -16.3% | -11.0% | -24.1% | -55.3% | -1.77 | -1.43 [-2.49, -0.55] | -2.37 [-4.12, -0.87] | ROIV, EQT, DLTR, CNC, LUV | -1.50 [-2.60, -0.58] | -2.43 [-4.23, -0.91] | -1.46 |
| SUE_lt-1p5|h40 | -21.0% | -13.8% | -15.6% | -20.2% | -54.2% | -1.69 | -1.37 [-2.27, -0.59] | -2.31 [-4.02, -0.90] | ZBRA, KMI, DG, UAL, APP | -1.49 [-2.40, -0.70] | -2.43 [-4.11, -1.00] | -1.45 |
| SUE_lt-1p5|h60 | -20.9% | -8.9% | -13.7% | -17.4% | -48.7% | -1.45 | -1.30 [-2.17, -0.53] | -2.23 [-4.02, -0.75] | GNRC, DG, KMI, IT, XYZ | -1.36 [-2.25, -0.59] | -2.30 [-4.11, -0.83] | -1.34 |
| LS_SUE1p5|h5 | -13.0% | -1.5% | -10.8% | -25.0% | -44.8% | -3.45 | -1.95 [-2.81, -1.04] | -2.88 [-4.16, -1.63] | DELL, P, NCLH, VTRS, AXON | -2.08 [-2.96, -1.21] | -3.01 [-4.23, -1.84] | -1.75 |
| LS_SUE1p5|h10 | -10.5% | -6.2% | -10.9% | -18.8% | -41.2% | -3.12 | -1.24 [-2.11, -0.38] | -2.17 [-3.61, -0.91] | DELL, ROIV, P, WSM, OKTA | -2.03 [-2.94, -1.11] | -2.96 [-4.39, -1.65] | -1.60 |
| LS_SUE1p5|h20 | -8.1% | -11.7% | -6.3% | -14.4% | -36.2% | -2.68 | -1.70 [-2.68, -0.82] | -2.63 [-4.18, -1.25] | CRWD, DLTR, ROIV, COIN, ADBE | -1.82 [-2.81, -0.89] | -2.76 [-4.27, -1.32] | -1.47 |
| LS_SUE1p5|h40 | -7.1% | -5.6% | -7.5% | -11.2% | -28.1% | -2.89 | -1.77 [-2.68, -0.92] | -2.71 [-4.04, -1.52] | WSM, SMCI, ZBRA, KEYS, TWLO | -1.96 [-2.86, -1.11] | -2.89 [-4.27, -1.69] | -1.69 |
| LS_SUE1p5|h60 | -4.2% | +6.2% | -2.3% | -10.3% | -14.8% | -2.07 | -1.36 [-2.32, -0.47] | -2.29 [-3.71, -1.12] | SMCI, AXON, XYZ, WSM, APP | -1.66 [-2.63, -0.81] | -2.59 [-3.97, -1.44] | -1.42 |
| SUE_gt2p0|h5 | +2.5% | +17.2% | +2.8% | -4.6% | -17.2% | -0.58 | -0.06 [-1.13, 1.00] | -1.00 [-2.19, 0.15] | BE, P, CRWD, NVDA, KEYS | -0.16 [-1.17, 0.94] | -1.09 [-2.28, 0.09] | 0.27 |
| SUE_gt2p0|h10 | +17.2% | +20.3% | +3.1% | -4.5% | -16.1% | -0.11 | 0.50 [-0.46, 1.48] | -0.44 [-1.47, 0.49] | CRWD, WSM, P, SMCI, MU | 0.18 [-0.69, 1.10] | -0.76 [-1.79, 0.21] | 0.49 |
| SUE_gt2p0|h20 | +17.4% | +15.7% | +8.1% | +9.6% | -15.6% | 0.23 | 0.49 [-0.25, 1.32] | -0.45 [-1.20, 0.26] | CRWD, SMCI, WSM, JBL, ADBE | 0.43 [-0.28, 1.25] | -0.51 [-1.32, 0.25] | 0.76 |
| SUE_gt2p0|h40 | +23.1% | +14.3% | +8.7% | +11.7% | -19.7% | 0.45 | 0.63 [-0.15, 1.49] | -0.30 [-0.88, 0.24] | SMCI, WSM, TWLO, DDOG, AMD | 0.62 [-0.16, 1.49] | -0.32 [-0.93, 0.26] | 0.77 |
| SUE_gt2p0|h60 | +27.7% | +21.5% | +12.8% | +10.6% | -18.8% | 0.78 | 0.89 [0.13, 1.80] | -0.04 [-0.54, 0.44] | SMCI, AXON, WSM, AMD, PLTR | 0.83 [0.07, 1.74] | -0.11 [-0.61, 0.39] | 0.91 |
| SUE_lt-2p0|h5 | -16.1% | -13.2% | -3.7% | -19.5% | -44.8% | -2.32 | -1.60 [-2.47, -0.77] | -2.53 [-3.98, -1.21] | DELL, P, NCLH, VTRS, AXON | -1.84 [-2.81, -0.93] | -2.77 [-4.27, -1.39] | -1.77 |
| SUE_lt-2p0|h10 | -20.4% | -21.9% | -5.8% | -15.9% | -52.2% | -2.11 | -1.26 [-2.21, -0.41] | -2.19 [-3.88, -0.73] | ROIV, FDX, NCLH, DELL, OKTA | -1.76 [-2.73, -0.88] | -2.70 [-4.36, -1.22] | -1.60 |
| SUE_lt-2p0|h20 | -18.5% | -16.0% | -5.3% | -17.3% | -46.3% | -1.54 | -1.30 [-2.36, -0.45] | -2.23 [-3.95, -0.79] | NCLH, ROIV, DLTR, TGT, MDT | -1.26 [-2.34, -0.36] | -2.20 [-3.95, -0.71] | -1.23 |
| SUE_lt-2p0|h40 | -21.0% | -13.1% | -13.1% | -15.6% | -50.0% | -1.55 | -1.26 [-2.17, -0.49] | -2.19 [-3.89, -0.80] | ZBRA, UAL, KMI, APP, TRGP | -1.34 [-2.24, -0.58] | -2.27 [-3.94, -0.88] | -1.28 |
| SUE_lt-2p0|h60 | -20.9% | -8.8% | -11.5% | -15.2% | -46.0% | -1.36 | -1.21 [-2.09, -0.46] | -2.14 [-3.91, -0.69] | KMI, NCLH, APP, TRGP, DG | -1.26 [-2.13, -0.50] | -2.19 [-3.97, -0.75] | -1.24 |
| LS_SUE2p0|h5 | -9.9% | -1.4% | -4.7% | -20.5% | -34.3% | -2.92 | -1.66 [-2.61, -0.68] | -2.60 [-3.82, -1.43] | P, DELL, AXON, VTRS, NFLX | -1.71 [-2.66, -0.75] | -2.64 [-3.84, -1.46] | -1.35 |
| LS_SUE2p0|h10 | -6.4% | -3.7% | -9.2% | -19.6% | -37.6% | -2.78 | -0.91 [-1.87, 0.03] | -1.84 [-3.25, -0.58] | P, DELL, ROIV, ROST, CVNA | -1.68 [-2.63, -0.74] | -2.61 [-4.00, -1.30] | -1.33 |
| LS_SUE2p0|h20 | -4.6% | -8.6% | -2.8% | -9.0% | -23.8% | -2.02 | -1.31 [-2.37, -0.39] | -2.25 [-3.75, -0.91] | CRWD, ADBE, ROIV, DLTR, NCLH | -1.25 [-2.24, -0.36] | -2.19 [-3.66, -0.83] | -0.92 |
| LS_SUE2p0|h40 | -5.8% | -4.4% | -6.0% | -7.7% | -22.5% | -2.33 | -1.39 [-2.32, -0.51] | -2.32 [-3.60, -1.20] | WSM, SMCI, ZBRA, TWLO, NOW | -1.49 [-2.41, -0.62] | -2.43 [-3.71, -1.28] | -1.18 |
| LS_SUE2p0|h60 | -1.8% | +7.0% | -0.5% | -8.2% | -11.8% | -1.52 | -0.89 [-1.91, 0.04] | -1.82 [-3.18, -0.69] | SMCI, AXON, WSM, APP, MRNA | -1.18 [-2.16, -0.30] | -2.12 [-3.47, -1.01] | -0.92 |
| SUE_gt3p0|h5 | +2.7% | +14.6% | +2.4% | -1.1% | -13.7% | -0.51 | 0.05 [-0.99, 1.12] | -0.89 [-2.07, 0.25] | CRWD, BE, P, AMD, NVDA | -0.14 [-1.10, 0.86] | -1.07 [-2.22, 0.07] | 0.27 |
| SUE_gt3p0|h10 | +11.3% | +16.9% | +6.7% | -4.8% | -15.0% | -0.16 | 0.46 [-0.46, 1.41] | -0.48 [-1.50, 0.50] | CRWD, P, WSM, SMCI, MU | 0.10 [-0.74, 1.01] | -0.83 [-1.87, 0.16] | 0.38 |
| SUE_gt3p0|h20 | +15.3% | +15.6% | +13.2% | +8.6% | -14.9% | 0.32 | 0.54 [-0.27, 1.40] | -0.39 [-1.17, 0.37] | SMCI, CRWD, WSM, AMD, COO | 0.52 [-0.25, 1.35] | -0.41 [-1.27, 0.38] | 0.84 |
| SUE_gt3p0|h40 | +25.2% | +14.5% | +11.9% | +11.9% | -20.2% | 0.52 | 0.75 [-0.04, 1.60] | -0.19 [-0.76, 0.37] | TWLO, SMCI, WSM, AMD, DDOG | 0.68 [-0.10, 1.53] | -0.26 [-0.87, 0.31] | 0.86 |
| SUE_gt3p0|h60 | +28.2% | +22.0% | +15.6% | +9.9% | -19.6% | 0.82 | 0.94 [0.14, 1.86] | 0.01 [-0.50, 0.50] | TWLO, AXON, AMD, SMCI, WSM | 0.91 [0.12, 1.81] | -0.02 [-0.55, 0.48] | 0.95 |
| SUE_lt-3p0|h5 | -10.4% | -7.2% | -0.5% | -13.4% | -29.2% | -1.88 | -1.22 [-2.10, -0.38] | -2.15 [-3.55, -0.90] | DELL, AXON, NTAP, CPRT, VTRS | -1.38 [-2.36, -0.42] | -2.32 [-3.77, -0.95] | -1.45 |
| SUE_lt-3p0|h10 | -9.1% | -15.4% | -6.1% | -12.6% | -41.6% | -1.77 | -1.10 [-1.99, -0.28] | -2.04 [-3.63, -0.61] | NCLH, ROIV, DELL, CVS, VTRS | -1.43 [-2.32, -0.61] | -2.36 [-3.94, -1.00] | -1.34 |
| SUE_lt-3p0|h20 | -10.2% | -9.4% | -0.7% | -6.4% | -30.8% | -1.10 | -0.86 [-1.84, -0.02] | -1.80 [-3.53, -0.36] | NCLH, ROIV, TGT, ADBE, DLTR | -0.87 [-1.84, -0.02] | -1.80 [-3.49, -0.38] | -0.82 |
| SUE_lt-3p0|h40 | -17.2% | -10.1% | -11.2% | -15.1% | -45.8% | -1.35 | -1.06 [-1.96, -0.30] | -1.99 [-3.61, -0.63] | ZBRA, JBL, GPN, TSCO, ROIV | -1.18 [-2.08, -0.45] | -2.12 [-3.74, -0.75] | -1.11 |
| SUE_lt-3p0|h60 | -16.9% | -7.0% | -9.6% | -15.3% | -40.8% | -1.21 | -1.07 [-1.96, -0.28] | -2.00 [-3.69, -0.56] | PYPL, MRNA, TRGP, DG, CHTR | -1.14 [-2.03, -0.37] | -2.07 [-3.79, -0.64] | -1.10 |
| LS_SUE3p0|h5 | -6.0% | +3.4% | +2.7% | -12.8% | -15.4% | -2.04 | -0.94 [-1.90, 0.01] | -1.88 [-3.01, -0.75] | AXON, DELL, P, RKT, VTRS | -0.94 [-2.02, 0.05] | -1.88 [-3.17, -0.72] | -0.85 |
| LS_SUE3p0|h10 | -1.6% | +1.2% | -1.3% | -16.5% | -28.8% | -2.10 | -0.50 [-1.41, 0.37] | -1.43 [-2.73, -0.23] | P, DELL, AXON, NCLH, KEYS | -1.20 [-2.20, -0.22] | -2.13 [-3.49, -0.89] | -0.81 |
| LS_SUE3p0|h20 | +5.1% | -2.8% | +6.1% | -0.7% | -14.2% | -1.14 | -0.42 [-1.42, 0.53] | -1.35 [-2.80, -0.05] | CRWD, SMCI, COO, TGT, NCLH | -0.44 [-1.38, 0.53] | -1.38 [-2.84, -0.05] | -0.11 |
| LS_SUE3p0|h40 | +0.3% | -0.9% | -1.0% | -7.2% | -17.7% | -1.47 | -0.59 [-1.41, 0.24] | -1.53 [-2.67, -0.54] | SMCI, JBL, ZBRA, TWLO, ULTA | -0.85 [-1.68, 0.01] | -1.78 [-2.97, -0.76] | -0.52 |
| LS_SUE3p0|h60 | +3.3% | +9.4% | +4.2% | -8.8% | -12.7% | -0.88 | -0.34 [-1.46, 0.74] | -1.27 [-2.65, -0.07] | SMCI, AXON, APP, LITE, PLTR | -0.76 [-1.89, 0.32] | -1.69 [-3.12, -0.46] | -0.41 |
| GAPVOL_long|h5 | +2.3% | +22.5% | +0.9% | -8.1% | -14.8% | -0.43 | -0.01 [-0.91, 0.95] | -0.94 [-2.04, 0.12] | BE, PLTR, P, GEN, DRI | -0.36 [-1.21, 0.57] | -1.29 [-2.45, -0.20] | -0.04 |
| GAPVOL_long|h10 | +10.1% | +28.3% | -1.4% | -6.5% | -14.0% | -0.08 | 0.33 [-0.60, 1.35] | -0.61 [-1.61, 0.40] | PLTR, SMCI, P, LITE, BE | -0.12 [-1.02, 0.87] | -1.05 [-2.13, 0.01] | 0.32 |
| GAPVOL_long|h20 | +14.2% | +23.5% | +9.9% | +5.2% | -15.1% | 0.39 | 0.69 [-0.14, 1.59] | -0.24 [-1.08, 0.53] | SMCI, PLTR, AMD, NVDA, P | 0.37 [-0.44, 1.25] | -0.56 [-1.42, 0.22] | 0.68 |
| GAPVOL_long|h40 | +18.6% | +20.2% | +15.5% | +9.9% | -23.6% | 0.50 | 0.67 [-0.10, 1.55] | -0.27 [-0.82, 0.25] | SMCI, EQT, WSM, PLTR, TWLO | 0.54 [-0.20, 1.44] | -0.39 [-1.01, 0.18] | 0.77 |
| GAPVOL_long|h60 | +24.9% | +28.5% | +24.5% | +8.7% | -21.8% | 0.86 | 0.98 [0.18, 1.92] | 0.04 [-0.46, 0.49] | PLTR, SMCI, AMD, WSM, STX | 0.76 [-0.02, 1.71] | -0.18 [-0.71, 0.31] | 0.95 |
| GAPVOL_short|h5 | -9.3% | -14.2% | -2.2% | -14.5% | -35.0% | -1.87 | -1.20 [-2.11, -0.32] | -2.14 [-3.63, -0.80] | VTRS, NCLH, IBM, DECK, CCL | -1.55 [-2.42, -0.72] | -2.49 [-3.93, -1.16] | -1.66 |
| GAPVOL_short|h10 | -7.7% | -22.6% | +1.0% | -11.6% | -39.4% | -1.59 | -1.17 [-2.06, -0.35] | -2.10 [-3.70, -0.74] | CVNA, NCLH, FSLR, PLTR, EXPE | -1.37 [-2.26, -0.58] | -2.30 [-3.86, -0.94] | -1.30 |
| GAPVOL_short|h20 | -16.2% | -18.5% | -5.0% | -18.6% | -48.2% | -1.60 | -1.29 [-2.14, -0.49] | -2.23 [-3.83, -0.86] | NCLH, CVNA, FSLR, AIG, MGM | -1.38 [-2.23, -0.60] | -2.32 [-3.90, -0.96] | -1.40 |
| GAPVOL_short|h40 | -23.9% | -12.2% | -14.2% | -12.0% | -50.6% | -1.29 | -1.02 [-1.84, -0.29] | -1.95 [-3.61, -0.57] | CVNA, TSCO, ZBRA, XYZ, COIN | -1.16 [-1.97, -0.48] | -2.10 [-3.71, -0.75] | -1.09 |
| GAPVOL_short|h60 | -23.6% | -7.9% | -14.0% | -13.0% | -47.9% | -1.18 | -1.02 [-1.86, -0.28] | -1.96 [-3.71, -0.50] | GNRC, APP, TRGP, TSCO, PLTR | -1.09 [-1.92, -0.34] | -2.03 [-3.75, -0.55] | -1.10 |
| LS_GAPVOL|h5 | -6.8% | -0.7% | +1.6% | -12.5% | -18.6% | -1.96 | -1.05 [-1.91, -0.18] | -1.98 [-3.10, -0.97] | DECK, GEN, BE, FSLR, P | -1.34 [-2.11, -0.50] | -2.27 [-3.36, -1.21] | -1.25 |
| LS_GAPVOL|h10 | -1.9% | +0.6% | +2.3% | -13.6% | -16.3% | -1.66 | -0.61 [-1.37, 0.15] | -1.55 [-2.69, -0.50] | PLTR, FSLR, P, NCLH, DECK | -1.10 [-1.90, -0.27] | -2.03 [-3.24, -0.93] | -0.80 |
| LS_GAPVOL|h20 | -4.0% | -1.9% | +7.3% | -12.1% | -14.3% | -1.42 | -0.67 [-1.52, 0.15] | -1.61 [-2.87, -0.47] | SMCI, PLTR, NCLH, STX, FSLR | -1.11 [-1.88, -0.35] | -2.05 [-3.26, -0.93] | -0.77 |
| LS_GAPVOL|h40 | -11.0% | +2.3% | +0.3% | -4.8% | -17.7% | -1.31 | -0.59 [-1.39, 0.25] | -1.53 [-2.69, -0.43] | EQT, PLTR, STX, ZBRA, SMCI | -0.92 [-1.71, -0.12] | -1.85 [-3.00, -0.79] | -0.57 |
| LS_GAPVOL|h60 | -6.0% | +14.4% | +7.3% | -6.6% | -12.5% | -0.68 | -0.15 [-1.21, 0.82] | -1.08 [-2.41, 0.12] | PLTR, GNRC, WSM, AXON, NVDA | -0.44 [-1.50, 0.55] | -1.37 [-2.72, -0.17] | -0.36 |
| HIGH52_EAR3|h5 | -0.9% | +12.6% | +13.9% | -2.3% | -10.1% | -0.42 | -0.05 [-1.01, 0.98] | -0.98 [-2.17, 0.08] | NVDA, TSLA, PLTR, CRWD, DECK | 0.03 [-0.87, 0.98] | -0.90 [-2.04, 0.21] | 0.25 |
| HIGH52_EAR3|h10 | +8.7% | +17.3% | +9.9% | -6.2% | -14.1% | -0.16 | 0.34 [-0.49, 1.23] | -0.60 [-1.56, 0.28] | PLTR, CRWD, TSLA, WSM, NVDA | 0.13 [-0.66, 1.02] | -0.80 [-1.81, 0.14] | 0.33 |
| HIGH52_EAR3|h20 | +1.7% | +10.9% | +14.8% | +5.0% | -13.6% | -0.03 | 0.23 [-0.54, 1.04] | -0.70 [-1.49, -0.01] | CRWD, SMCI, TSLA, ADBE, APA | 0.12 [-0.62, 0.91] | -0.82 [-1.66, -0.08] | 0.38 |
| HIGH52_EAR3|h40 | +6.5% | +14.4% | +13.0% | +10.8% | -18.5% | 0.24 | 0.44 [-0.32, 1.29] | -0.49 [-1.13, 0.04] | SMCI, TWLO, TSLA, MRNA, ANET | 0.39 [-0.36, 1.20] | -0.54 [-1.23, 0.04] | 0.55 |
| HIGH52_EAR3|h60 | +11.3% | +23.8% | +10.9% | +12.8% | -20.7% | 0.56 | 0.68 [-0.11, 1.60] | -0.26 [-0.80, 0.28] | SMCI, PLTR, NVDA, AXON, LITE | 0.59 [-0.18, 1.48] | -0.34 [-0.89, 0.19] | 0.67 |
| HIGH52_EAR5|h5 | +1.7% | +15.1% | +10.5% | -1.9% | -11.0% | -0.26 | 0.03 [-0.92, 1.01] | -0.91 [-2.07, 0.11] | AMD, PLTR, TSLA, CRWD, NVDA | 0.06 [-0.84, 0.99] | -0.88 [-1.96, 0.13] | 0.22 |
| HIGH52_EAR5|h10 | +7.6% | +19.2% | +6.1% | -8.3% | -13.9% | -0.21 | 0.25 [-0.61, 1.20] | -0.68 [-1.60, 0.14] | SMCI, PLTR, CRWD, CVNA, NVDA | 0.01 [-0.80, 0.89] | -0.92 [-1.90, -0.02] | 0.22 |
| HIGH52_EAR5|h20 | +10.3% | +15.8% | +15.5% | +1.3% | -15.3% | 0.20 | 0.39 [-0.42, 1.22] | -0.55 [-1.27, 0.11] | SMCI, CRWD, AMD, CVNA, P | 0.30 [-0.46, 1.11] | -0.64 [-1.44, 0.06] | 0.53 |
| HIGH52_EAR5|h40 | +10.5% | +17.2% | +17.4% | +7.9% | -21.2% | 0.36 | 0.54 [-0.24, 1.42] | -0.39 [-0.95, 0.13] | SMCI, AMD, TWLO, MRNA, MU | 0.46 [-0.32, 1.32] | -0.48 [-1.08, 0.04] | 0.65 |
| HIGH52_EAR5|h60 | +13.5% | +25.8% | +18.7% | +11.3% | -23.0% | 0.66 | 0.80 [-0.05, 1.74] | -0.14 [-0.66, 0.36] | SMCI, PLTR, NVDA, AXON, AMD | 0.69 [-0.14, 1.61] | -0.25 [-0.79, 0.30] | 0.75 |
| FADE_winners_short|h5 | -16.7% | -23.8% | -2.8% | -0.3% | -40.4% | -1.68 | -1.35 [-2.40, -0.35] | -2.29 [-4.00, -0.79] | MRNA, WST, ABNB, CIEN, LYV | -1.52 [-2.49, -0.55] | -2.46 [-4.05, -0.99] | -1.40 |
| FADE_winners_short|h20 | -33.8% | -24.9% | -16.9% | -15.7% | -65.5% | -2.09 | -1.76 [-2.72, -0.87] | -2.70 [-4.50, -1.09] | EXPE, GDDY, AVGO, DE, ABNB | -1.91 [-2.84, -1.00] | -2.85 [-4.62, -1.30] | -1.93 |
| FADE_losers_long|h5 | +12.7% | +7.3% | -7.9% | +21.9% | -15.5% | 0.02 | 0.20 [-0.59, 0.98] | -0.73 [-1.72, 0.13] | BE, COIN, SMCI, PLTR, WDC | 0.21 [-0.69, 1.07] | -0.73 [-1.82, 0.29] | 0.52 |
| FADE_losers_long|h20 | +22.2% | +12.9% | -6.3% | +11.5% | -23.0% | 0.16 | 0.39 [-0.44, 1.28] | -0.55 [-1.33, 0.14] | BE, SMCI, PCG, TSLA, WDC | 0.17 [-0.66, 1.05] | -0.76 [-1.53, -0.03] | 0.44 |
| FADE_LS|h5 | -8.9% | -13.5% | -11.9% | +9.4% | -35.0% | -1.77 | -1.34 [-2.36, -0.39] | -2.27 [-3.86, -0.89] | WST, FLEX, SMCI, HOOD, HII | -1.28 [-2.22, -0.29] | -2.21 [-3.67, -0.93] | -0.94 |
| FADE_LS|h20 | -19.9% | -16.5% | -22.9% | -8.0% | -55.8% | -2.33 | -1.77 [-2.71, -0.97] | -2.71 [-4.19, -1.51] | BE, PCG, EXPE, ABNB, PRU | -1.87 [-2.73, -1.03] | -2.80 [-4.18, -1.61] | -1.80 |

### C. Event-study sensitivities (IS, OOS primary, OOS t+2 open, OOS close-t optimistic)

| Sleeve | IS event mean AR [CI] | OOS open t+1 mean AR [CI] | OOS open t+2 mean AR [CI] | OOS close-t optimistic mean AR [CI] |
|---|---|---|---|---|
| EAR_gt3|h5 | +0.22% [+0.00, +0.42] | +0.09% [-0.17, +0.34] | +0.09% [-0.15, +0.34] | +0.11% [-0.15, +0.40] |
| EAR_gt3|h10 | +0.58% [+0.28, +0.88] | +0.23% [-0.11, +0.55] | +0.27% [-0.06, +0.58] | +0.26% [-0.07, +0.62] |
| EAR_gt3|h20 | +1.14% [+0.70, +1.60] | +0.65% [+0.21, +1.10] | +0.45% [+0.04, +0.87] | +0.69% [+0.24, +1.13] |
| EAR_gt3|h40 | +1.04% [+0.54, +1.55] | +0.12% [-0.50, +0.75] | -0.04% [-0.62, +0.59] | +0.21% [-0.43, +0.84] |
| EAR_gt3|h60 | +1.36% [+0.72, +2.02] | +0.37% [-0.53, +1.32] | +0.27% [-0.61, +1.18] | +0.36% [-0.55, +1.36] |
| EAR_lt-3|h5 | -0.21% [-0.45, +0.02] | -0.01% [-0.26, +0.25] | +0.02% [-0.23, +0.24] | -0.04% [-0.32, +0.22] |
| EAR_lt-3|h10 | -0.22% [-0.52, +0.08] | -0.12% [-0.46, +0.23] | -0.02% [-0.35, +0.31] | -0.13% [-0.48, +0.22] |
| EAR_lt-3|h20 | -0.77% [-1.22, -0.31] | -0.13% [-0.62, +0.32] | -0.16% [-0.61, +0.28] | -0.13% [-0.61, +0.33] |
| EAR_lt-3|h40 | -0.74% [-1.27, -0.20] | +0.18% [-0.51, +0.85] | +0.29% [-0.44, +0.93] | +0.14% [-0.57, +0.81] |
| EAR_lt-3|h60 | -1.30% [-1.97, -0.62] | +0.19% [-0.79, +1.03] | +0.19% [-0.83, +1.06] | +0.18% [-0.85, +1.06] |
| LS_EAR3|h5 | +0.02% [-0.14, +0.16] | +0.04% [-0.12, +0.23] | +0.05% [-0.10, +0.21] | +0.04% [-0.15, +0.22] |
| LS_EAR3|h10 | +0.21% [+0.02, +0.40] | +0.07% [-0.15, +0.29] | +0.13% [-0.06, +0.33] | +0.08% [-0.14, +0.31] |
| LS_EAR3|h20 | +0.24% [-0.07, +0.56] | +0.27% [-0.03, +0.57] | +0.16% [-0.12, +0.45] | +0.29% [-0.01, +0.62] |
| LS_EAR3|h40 | +0.21% [-0.15, +0.56] | +0.15% [-0.28, +0.58] | +0.12% [-0.31, +0.54] | +0.18% [-0.27, +0.62] |
| LS_EAR3|h60 | +0.11% [-0.35, +0.55] | +0.28% [-0.39, +0.92] | +0.23% [-0.40, +0.87] | +0.27% [-0.37, +0.93] |
| EAR_gt5|h5 | +0.33% [+0.05, +0.61] | +0.09% [-0.19, +0.39] | +0.06% [-0.21, +0.34] | +0.08% [-0.22, +0.37] |
| EAR_gt5|h10 | +0.68% [+0.29, +1.06] | +0.25% [-0.14, +0.64] | +0.26% [-0.14, +0.65] | +0.28% [-0.11, +0.69] |
| EAR_gt5|h20 | +1.14% [+0.54, +1.75] | +0.73% [+0.18, +1.28] | +0.57% [+0.04, +1.12] | +0.81% [+0.27, +1.38] |
| EAR_gt5|h40 | +1.24% [+0.53, +1.97] | +0.42% [-0.39, +1.21] | +0.27% [-0.56, +1.08] | +0.56% [-0.26, +1.42] |
| EAR_gt5|h60 | +1.84% [+0.90, +2.79] | +1.19% [-0.01, +2.52] | +1.06% [-0.13, +2.29] | +1.15% [-0.07, +2.46] |
| EAR_lt-5|h5 | -0.26% [-0.58, +0.06] | +0.00% [-0.31, +0.31] | +0.00% [-0.30, +0.30] | -0.05% [-0.40, +0.28] |
| EAR_lt-5|h10 | -0.20% [-0.58, +0.19] | -0.19% [-0.62, +0.23] | -0.06% [-0.48, +0.34] | -0.20% [-0.62, +0.23] |
| EAR_lt-5|h20 | -0.93% [-1.58, -0.31] | -0.29% [-0.91, +0.27] | -0.27% [-0.89, +0.31] | -0.29% [-0.88, +0.31] |
| EAR_lt-5|h40 | -1.04% [-1.76, -0.32] | +0.22% [-0.56, +0.99] | +0.33% [-0.50, +1.16] | +0.21% [-0.63, +1.01] |
| EAR_lt-5|h60 | -1.99% [-2.96, -0.99] | +0.55% [-0.51, +1.58] | +0.57% [-0.52, +1.53] | +0.52% [-0.58, +1.54] |
| LS_EAR5|h5 | +0.05% [-0.16, +0.26] | +0.05% [-0.15, +0.26] | +0.03% [-0.16, +0.25] | +0.02% [-0.21, +0.24] |
| LS_EAR5|h10 | +0.27% [+0.02, +0.53] | +0.04% [-0.24, +0.32] | +0.10% [-0.16, +0.37] | +0.05% [-0.24, +0.36] |
| LS_EAR5|h20 | +0.17% [-0.26, +0.61] | +0.23% [-0.16, +0.62] | +0.16% [-0.22, +0.53] | +0.28% [-0.15, +0.69] |
| LS_EAR5|h40 | +0.17% [-0.34, +0.71] | +0.32% [-0.26, +0.88] | +0.30% [-0.26, +0.83] | +0.39% [-0.19, +0.95] |
| LS_EAR5|h60 | +0.05% [-0.61, +0.71] | +0.88% [+0.06, +1.71] | +0.82% [+0.03, +1.61] | +0.84% [+0.06, +1.68] |
| EAR_gt8|h5 | +0.44% [-0.03, +0.91] | +0.28% [-0.17, +0.73] | +0.26% [-0.18, +0.68] | +0.28% [-0.18, +0.74] |
| EAR_gt8|h10 | +0.81% [+0.23, +1.38] | +0.77% [+0.17, +1.44] | +0.78% [+0.17, +1.42] | +0.74% [+0.14, +1.39] |
| EAR_gt8|h20 | +1.46% [+0.57, +2.34] | +1.59% [+0.78, +2.41] | +1.35% [+0.53, +2.15] | +1.68% [+0.83, +2.56] |
| EAR_gt8|h40 | +1.51% [+0.28, +2.76] | +1.93% [+0.62, +3.31] | +1.70% [+0.45, +2.95] | +2.05% [+0.70, +3.43] |
| EAR_gt8|h60 | +1.98% [+0.31, +3.81] | +3.58% [+1.36, +5.96] | +3.18% [+1.10, +5.33] | +3.45% [+1.28, +5.85] |
| EAR_lt-8|h5 | -0.14% [-0.70, +0.42] | +0.01% [-0.47, +0.47] | +0.03% [-0.41, +0.44] | -0.10% [-0.62, +0.42] |
| EAR_lt-8|h10 | +0.03% [-0.63, +0.73] | -0.09% [-0.70, +0.53] | +0.04% [-0.55, +0.63] | -0.16% [-0.83, +0.49] |
| EAR_lt-8|h20 | -0.92% [-2.00, +0.09] | -0.17% [-1.08, +0.70] | -0.19% [-1.04, +0.65] | -0.23% [-1.08, +0.64] |
| EAR_lt-8|h40 | -1.28% [-2.53, +0.02] | +0.38% [-0.86, +1.55] | +0.53% [-0.63, +1.69] | +0.25% [-1.03, +1.46] |
| EAR_lt-8|h60 | -3.18% [-5.00, -1.44] | +0.23% [-1.50, +1.85] | +0.52% [-1.17, +2.14] | +0.15% [-1.64, +1.69] |
| LS_EAR8|h5 | +0.16% [-0.22, +0.53] | +0.16% [-0.18, +0.50] | +0.15% [-0.14, +0.45] | +0.10% [-0.28, +0.46] |
| LS_EAR8|h10 | +0.44% [+0.01, +0.89] | +0.36% [-0.09, +0.83] | +0.43% [-0.00, +0.86] | +0.31% [-0.16, +0.77] |
| LS_EAR8|h20 | +0.33% [-0.33, +0.99] | +0.75% [+0.16, +1.35] | +0.62% [+0.08, +1.17] | +0.78% [+0.14, +1.44] |
| LS_EAR8|h40 | +0.19% [-0.71, +1.07] | +1.20% [+0.33, +2.05] | +1.15% [+0.30, +2.00] | +1.19% [+0.31, +2.10] |
| LS_EAR8|h60 | -0.46% [-1.72, +0.74] | +1.98% [+0.56, +3.49] | +1.91% [+0.66, +3.29] | +1.88% [+0.50, +3.36] |
| EAR_top_decile|h5 | +0.51% [+0.17, +0.84] | +0.16% [-0.24, +0.56] | +0.19% [-0.18, +0.60] | +0.17% [-0.24, +0.58] |
| EAR_top_decile|h10 | +0.91% [+0.48, +1.39] | +0.66% [+0.11, +1.23] | +0.70% [+0.15, +1.25] | +0.65% [+0.10, +1.22] |
| EAR_top_decile|h20 | +1.42% [+0.80, +2.05] | +1.39% [+0.65, +2.18] | +1.19% [+0.45, +1.94] | +1.50% [+0.77, +2.30] |
| EAR_top_decile|h40 | +1.63% [+0.77, +2.49] | +1.64% [+0.43, +2.88] | +1.44% [+0.40, +2.52] | +1.77% [+0.59, +3.03] |
| EAR_top_decile|h60 | +2.29% [+1.14, +3.53] | +3.24% [+1.38, +5.31] | +2.94% [+1.16, +4.91] | +3.13% [+1.21, +5.16] |
| EAR_top_quintile|h5 | +0.22% [-0.00, +0.45] | +0.07% [-0.20, +0.34] | +0.05% [-0.20, +0.31] | +0.08% [-0.18, +0.37] |
| EAR_top_quintile|h10 | +0.57% [+0.27, +0.88] | +0.21% [-0.16, +0.59] | +0.22% [-0.13, +0.59] | +0.25% [-0.13, +0.63] |
| EAR_top_quintile|h20 | +1.04% [+0.56, +1.51] | +0.62% [+0.10, +1.11] | +0.46% [-0.02, +0.95] | +0.70% [+0.19, +1.25] |
| EAR_top_quintile|h40 | +1.07% [+0.51, +1.66] | +0.37% [-0.36, +1.18] | +0.21% [-0.52, +0.97] | +0.51% [-0.24, +1.33] |
| EAR_top_quintile|h60 | +1.47% [+0.74, +2.22] | +1.05% [-0.07, +2.30] | +0.92% [-0.14, +2.12] | +1.03% [-0.08, +2.21] |
| EAR_bot_decile|h5 | -0.24% [-0.58, +0.11] | -0.07% [-0.44, +0.37] | -0.03% [-0.39, +0.33] | -0.14% [-0.57, +0.29] |
| EAR_bot_decile|h10 | -0.15% [-0.59, +0.28] | -0.21% [-0.76, +0.31] | -0.06% [-0.54, +0.43] | -0.24% [-0.79, +0.31] |
| EAR_bot_decile|h20 | -0.92% [-1.59, -0.23] | -0.21% [-0.97, +0.55] | -0.18% [-0.90, +0.54] | -0.21% [-0.96, +0.57] |
| EAR_bot_decile|h40 | -1.01% [-1.85, -0.16] | +0.38% [-0.63, +1.40] | +0.56% [-0.51, +1.55] | +0.33% [-0.68, +1.29] |
| EAR_bot_decile|h60 | -2.09% [-3.26, -0.98] | +0.39% [-0.97, +1.74] | +0.58% [-0.82, +1.86] | +0.34% [-1.05, +1.66] |
| EAR_bot_quintile|h5 | -0.19% [-0.44, +0.05] | -0.06% [-0.35, +0.22] | +0.01% [-0.26, +0.28] | -0.11% [-0.42, +0.18] |
| EAR_bot_quintile|h10 | -0.15% [-0.46, +0.14] | -0.18% [-0.56, +0.18] | -0.02% [-0.37, +0.36] | -0.18% [-0.55, +0.20] |
| EAR_bot_quintile|h20 | -0.72% [-1.18, -0.24] | -0.28% [-0.82, +0.22] | -0.23% [-0.77, +0.29] | -0.28% [-0.83, +0.27] |
| EAR_bot_quintile|h40 | -0.72% [-1.27, -0.16] | +0.34% [-0.40, +1.07] | +0.48% [-0.30, +1.22] | +0.32% [-0.42, +1.07] |
| EAR_bot_quintile|h60 | -1.34% [-2.03, -0.64] | +0.57% [-0.43, +1.47] | +0.65% [-0.29, +1.55] | +0.58% [-0.32, +1.50] |
| LS_EAR_decile|h5 | +0.14% [-0.10, +0.37] | +0.05% [-0.26, +0.35] | +0.08% [-0.17, +0.34] | +0.02% [-0.28, +0.34] |
| LS_EAR_decile|h10 | +0.38% [+0.09, +0.69] | +0.23% [-0.16, +0.62] | +0.32% [-0.04, +0.70] | +0.21% [-0.21, +0.62] |
| LS_EAR_decile|h20 | +0.25% [-0.25, +0.73] | +0.60% [+0.07, +1.14] | +0.51% [-0.01, +1.01] | +0.66% [+0.11, +1.16] |
| LS_EAR_decile|h40 | +0.31% [-0.29, +0.93] | +1.02% [+0.28, +1.77] | +1.01% [+0.30, +1.72] | +1.06% [+0.26, +1.83] |
| LS_EAR_decile|h60 | +0.09% [-0.73, +0.92] | +1.83% [+0.64, +3.11] | +1.78% [+0.72, +2.95] | +1.75% [+0.60, +2.96] |
| LS_EAR_quintile|h5 | +0.01% [-0.15, +0.18] | +0.00% [-0.19, +0.20] | +0.03% [-0.14, +0.21] | -0.01% [-0.22, +0.18] |
| LS_EAR_quintile|h10 | +0.21% [+0.01, +0.42] | +0.01% [-0.25, +0.28] | +0.10% [-0.13, +0.34] | +0.03% [-0.23, +0.30] |
| LS_EAR_quintile|h20 | +0.16% [-0.16, +0.50] | +0.17% [-0.19, +0.51] | +0.12% [-0.21, +0.44] | +0.21% [-0.17, +0.58] |
| LS_EAR_quintile|h40 | +0.18% [-0.21, +0.56] | +0.35% [-0.14, +0.82] | +0.35% [-0.13, +0.85] | +0.41% [-0.11, +0.89] |
| LS_EAR_quintile|h60 | +0.07% [-0.39, +0.56] | +0.81% [+0.10, +1.54] | +0.79% [+0.10, +1.48] | +0.80% [+0.09, +1.56] |
| SUE_gt1p5|h5 | +0.24% [+0.07, +0.41] | -0.00% [-0.25, +0.24] | +0.04% [-0.19, +0.29] | +0.05% [-0.21, +0.31] |
| SUE_gt1p5|h10 | +0.52% [+0.29, +0.74] | +0.10% [-0.22, +0.43] | +0.19% [-0.13, +0.49] | +0.14% [-0.19, +0.47] |
| SUE_gt1p5|h20 | +0.78% [+0.46, +1.13] | +0.39% [-0.01, +0.84] | +0.25% [-0.13, +0.66] | +0.45% [+0.03, +0.86] |
| SUE_gt1p5|h40 | +0.72% [+0.33, +1.13] | -0.32% [-0.86, +0.23] | -0.38% [-0.90, +0.19] | -0.20% [-0.77, +0.38] |
| SUE_gt1p5|h60 | +0.92% [+0.41, +1.43] | -0.34% [-1.16, +0.55] | -0.42% [-1.18, +0.39] | -0.32% [-1.13, +0.57] |
| SUE_lt-1p5|h5 | -0.18% [-0.37, +0.01] | -0.02% [-0.26, +0.23] | -0.01% [-0.22, +0.23] | -0.04% [-0.28, +0.20] |
| SUE_lt-1p5|h10 | -0.21% [-0.48, +0.04] | -0.11% [-0.42, +0.21] | +0.01% [-0.30, +0.30] | -0.09% [-0.43, +0.21] |
| SUE_lt-1p5|h20 | -0.64% [-1.03, -0.28] | -0.08% [-0.51, +0.34] | -0.07% [-0.50, +0.35] | -0.08% [-0.51, +0.36] |
| SUE_lt-1p5|h40 | -0.56% [-1.00, -0.11] | +0.73% [+0.10, +1.31] | +0.84% [+0.24, +1.44] | +0.69% [+0.06, +1.33] |
| SUE_lt-1p5|h60 | -1.12% [-1.68, -0.52] | +1.00% [+0.32, +1.65] | +1.02% [+0.33, +1.67] | +1.01% [+0.33, +1.65] |
| LS_SUE1p5|h5 | +0.04% [-0.08, +0.17] | -0.01% [-0.16, +0.14] | +0.02% [-0.12, +0.16] | +0.01% [-0.16, +0.16] |
| LS_SUE1p5|h10 | +0.18% [+0.02, +0.34] | -0.00% [-0.19, +0.19] | +0.10% [-0.09, +0.29] | +0.03% [-0.17, +0.23] |
| LS_SUE1p5|h20 | +0.12% [-0.13, +0.37] | +0.16% [-0.09, +0.44] | +0.10% [-0.14, +0.36] | +0.20% [-0.07, +0.46] |
| LS_SUE1p5|h40 | +0.13% [-0.17, +0.42] | +0.18% [-0.17, +0.54] | +0.21% [-0.15, +0.57] | +0.23% [-0.15, +0.60] |
| LS_SUE1p5|h60 | -0.03% [-0.40, +0.36] | +0.30% [-0.22, +0.83] | +0.28% [-0.22, +0.79] | +0.32% [-0.19, +0.83] |
| SUE_gt2p0|h5 | +0.29% [+0.10, +0.47] | +0.02% [-0.22, +0.26] | +0.04% [-0.21, +0.29] | +0.08% [-0.19, +0.37] |
| SUE_gt2p0|h10 | +0.57% [+0.33, +0.81] | +0.14% [-0.18, +0.48] | +0.22% [-0.11, +0.56] | +0.20% [-0.11, +0.54] |
| SUE_gt2p0|h20 | +0.74% [+0.39, +1.10] | +0.44% [+0.00, +0.90] | +0.30% [-0.11, +0.71] | +0.51% [+0.06, +0.95] |
| SUE_gt2p0|h40 | +0.74% [+0.29, +1.17] | -0.25% [-0.84, +0.34] | -0.35% [-0.93, +0.24] | -0.12% [-0.74, +0.50] |
| SUE_gt2p0|h60 | +0.88% [+0.30, +1.49] | -0.09% [-0.95, +0.91] | -0.17% [-1.08, +0.72] | -0.05% [-0.97, +0.92] |
| SUE_lt-2p0|h5 | -0.13% [-0.34, +0.09] | +0.05% [-0.20, +0.31] | +0.04% [-0.19, +0.29] | +0.04% [-0.22, +0.29] |
| SUE_lt-2p0|h10 | -0.09% [-0.37, +0.19] | -0.09% [-0.42, +0.22] | +0.02% [-0.31, +0.35] | -0.05% [-0.37, +0.30] |
| SUE_lt-2p0|h20 | -0.49% [-0.89, -0.09] | -0.05% [-0.50, +0.39] | -0.05% [-0.53, +0.43] | -0.02% [-0.51, +0.43] |
| SUE_lt-2p0|h40 | -0.48% [-0.97, +0.04] | +0.97% [+0.32, +1.62] | +1.07% [+0.41, +1.69] | +0.95% [+0.29, +1.63] |
| SUE_lt-2p0|h60 | -1.19% [-1.85, -0.57] | +1.36% [+0.63, +2.12] | +1.37% [+0.53, +2.15] | +1.40% [+0.68, +2.10] |
| LS_SUE2p0|h5 | +0.10% [-0.04, +0.24] | +0.03% [-0.13, +0.20] | +0.04% [-0.11, +0.20] | +0.06% [-0.12, +0.23] |
| LS_SUE2p0|h10 | +0.26% [+0.09, +0.44] | +0.03% [-0.18, +0.24] | +0.13% [-0.09, +0.34] | +0.08% [-0.13, +0.30] |
| LS_SUE2p0|h20 | +0.17% [-0.08, +0.45] | +0.21% [-0.09, +0.52] | +0.13% [-0.15, +0.43] | +0.26% [-0.05, +0.56] |
| LS_SUE2p0|h40 | +0.17% [-0.17, +0.50] | +0.34% [-0.03, +0.72] | +0.33% [-0.08, +0.72] | +0.40% [-0.00, +0.78] |
| LS_SUE2p0|h60 | -0.08% [-0.49, +0.37] | +0.61% [+0.05, +1.19] | +0.57% [+0.01, +1.15] | +0.64% [+0.09, +1.22] |
| SUE_gt3p0|h5 | +0.37% [+0.11, +0.62] | +0.06% [-0.24, +0.34] | +0.07% [-0.21, +0.37] | +0.12% [-0.18, +0.45] |
| SUE_gt3p0|h10 | +0.61% [+0.32, +0.88] | +0.23% [-0.13, +0.62] | +0.31% [-0.06, +0.68] | +0.30% [-0.09, +0.68] |
| SUE_gt3p0|h20 | +0.63% [+0.26, +1.02] | +0.67% [+0.17, +1.18] | +0.50% [+0.03, +0.97] | +0.77% [+0.26, +1.34] |
| SUE_gt3p0|h40 | +0.92% [+0.34, +1.46] | -0.04% [-0.74, +0.70] | -0.18% [-0.84, +0.49] | +0.12% [-0.54, +0.87] |
| SUE_gt3p0|h60 | +0.74% [-0.03, +1.49] | +0.24% [-0.81, +1.49] | +0.13% [-0.87, +1.25] | +0.27% [-0.82, +1.51] |
| SUE_lt-3p0|h5 | -0.15% [-0.42, +0.10] | +0.15% [-0.13, +0.43] | +0.14% [-0.12, +0.41] | +0.09% [-0.21, +0.37] |
| SUE_lt-3p0|h10 | -0.07% [-0.41, +0.27] | +0.07% [-0.28, +0.43] | +0.16% [-0.20, +0.51] | +0.08% [-0.30, +0.44] |
| SUE_lt-3p0|h20 | -0.35% [-0.85, +0.15] | +0.24% [-0.27, +0.75] | +0.24% [-0.30, +0.73] | +0.24% [-0.30, +0.73] |
| SUE_lt-3p0|h40 | -0.24% [-0.86, +0.39] | +1.44% [+0.74, +2.15] | +1.56% [+0.82, +2.27] | +1.39% [+0.71, +2.12] |
| SUE_lt-3p0|h60 | -0.89% [-1.64, -0.10] | +1.92% [+1.12, +2.75] | +1.97% [+1.11, +2.81] | +1.92% [+1.07, +2.76] |
| LS_SUE3p0|h5 | +0.12% [-0.07, +0.30] | +0.10% [-0.09, +0.31] | +0.11% [-0.10, +0.29] | +0.11% [-0.11, +0.32] |
| LS_SUE3p0|h10 | +0.29% [+0.07, +0.51] | +0.16% [-0.10, +0.40] | +0.24% [-0.01, +0.49] | +0.20% [-0.08, +0.46] |
| LS_SUE3p0|h20 | +0.16% [-0.14, +0.48] | +0.47% [+0.11, +0.81] | +0.38% [+0.05, +0.73] | +0.52% [+0.15, +0.89] |
| LS_SUE3p0|h40 | +0.37% [-0.03, +0.79] | +0.65% [+0.22, +1.11] | +0.64% [+0.17, +1.10] | +0.72% [+0.24, +1.20] |
| LS_SUE3p0|h60 | -0.03% [-0.57, +0.51] | +1.03% [+0.36, +1.75] | +1.00% [+0.37, +1.67] | +1.05% [+0.39, +1.74] |
| GAPVOL_long|h5 | +0.02% [-0.42, +0.45] | -0.09% [-0.51, +0.32] | -0.02% [-0.45, +0.43] | -0.10% [-0.51, +0.34] |
| GAPVOL_long|h10 | +0.37% [-0.18, +0.91] | +0.13% [-0.39, +0.70] | +0.30% [-0.23, +0.84] | +0.18% [-0.39, +0.76] |
| GAPVOL_long|h20 | +0.83% [+0.09, +1.55] | +0.76% [+0.04, +1.45] | +0.72% [+0.04, +1.41] | +0.78% [+0.05, +1.53] |
| GAPVOL_long|h40 | +1.44% [+0.34, +2.64] | +0.43% [-0.62, +1.49] | +0.40% [-0.61, +1.45] | +0.51% [-0.56, +1.56] |
| GAPVOL_long|h60 | +1.10% [-0.23, +2.55] | +0.85% [-0.51, +2.35] | +0.87% [-0.57, +2.52] | +0.79% [-0.62, +2.21] |
| GAPVOL_short|h5 | -0.02% [-0.42, +0.38] | -0.12% [-0.51, +0.25] | +0.01% [-0.38, +0.40] | -0.20% [-0.60, +0.19] |
| GAPVOL_short|h10 | +0.20% [-0.29, +0.72] | -0.11% [-0.63, +0.40] | -0.01% [-0.48, +0.46] | -0.13% [-0.66, +0.38] |
| GAPVOL_short|h20 | -0.40% [-1.15, +0.36] | -0.17% [-0.88, +0.56] | -0.07% [-0.75, +0.62] | -0.19% [-0.90, +0.53] |
| GAPVOL_short|h40 | -0.43% [-1.45, +0.55] | +0.89% [-0.12, +1.87] | +1.13% [+0.11, +2.06] | +0.81% [-0.18, +1.79] |
| GAPVOL_short|h60 | -1.49% [-2.69, -0.33] | +1.48% [+0.13, +2.69] | +1.59% [+0.25, +2.82] | +1.41% [+0.17, +2.59] |
| LS_GAPVOL|h5 | +0.00% [-0.32, +0.31] | -0.11% [-0.38, +0.18] | -0.01% [-0.27, +0.26] | -0.15% [-0.45, +0.15] |
| LS_GAPVOL|h10 | +0.28% [-0.08, +0.66] | +0.00% [-0.36, +0.37] | +0.14% [-0.20, +0.50] | +0.02% [-0.35, +0.42] |
| LS_GAPVOL|h20 | +0.20% [-0.32, +0.74] | +0.29% [-0.21, +0.81] | +0.32% [-0.16, +0.81] | +0.29% [-0.22, +0.80] |
| LS_GAPVOL|h40 | +0.48% [-0.27, +1.20] | +0.66% [-0.02, +1.31] | +0.76% [+0.07, +1.44] | +0.66% [-0.01, +1.35] |
| LS_GAPVOL|h60 | -0.22% [-1.14, +0.67] | +1.16% [+0.27, +2.11] | +1.23% [+0.26, +2.17] | +1.10% [+0.14, +2.08] |
| HIGH52_EAR3|h5 | +0.24% [-0.01, +0.48] | +0.05% [-0.20, +0.32] | +0.05% [-0.21, +0.31] | +0.06% [-0.23, +0.35] |
| HIGH52_EAR3|h10 | +0.68% [+0.37, +1.00] | +0.17% [-0.21, +0.59] | +0.23% [-0.14, +0.60] | +0.18% [-0.18, +0.54] |
| HIGH52_EAR3|h20 | +0.85% [+0.45, +1.27] | +0.37% [-0.16, +0.90] | +0.19% [-0.32, +0.69] | +0.40% [-0.13, +0.92] |
| HIGH52_EAR3|h40 | +0.76% [+0.20, +1.33] | -0.35% [-0.99, +0.28] | -0.53% [-1.13, +0.10] | -0.22% [-0.89, +0.46] |
| HIGH52_EAR3|h60 | +0.67% [-0.06, +1.44] | -0.37% [-1.29, +0.55] | -0.43% [-1.38, +0.54] | -0.42% [-1.36, +0.47] |
| HIGH52_EAR5|h5 | +0.33% [-0.03, +0.68] | +0.09% [-0.22, +0.41] | +0.03% [-0.28, +0.34] | +0.06% [-0.25, +0.41] |
| HIGH52_EAR5|h10 | +0.80% [+0.34, +1.27] | +0.16% [-0.30, +0.61] | +0.14% [-0.29, +0.59] | +0.19% [-0.24, +0.62] |
| HIGH52_EAR5|h20 | +0.66% [+0.11, +1.23] | +0.45% [-0.24, +1.09] | +0.29% [-0.33, +0.92] | +0.48% [-0.15, +1.16] |
| HIGH52_EAR5|h40 | +0.87% [+0.10, +1.61] | -0.02% [-0.87, +0.82] | -0.22% [-1.05, +0.61] | +0.15% [-0.69, +1.05] |
| HIGH52_EAR5|h60 | +0.94% [-0.14, +1.98] | +0.21% [-0.98, +1.38] | +0.14% [-1.07, +1.34] | +0.14% [-0.98, +1.31] |
| FADE_winners_short|h5 | -0.44% [-0.91, +0.02] | -0.28% [-0.72, +0.15] | -0.26% [-0.72, +0.17] | -0.28% [-0.75, +0.17] |
| FADE_winners_short|h20 | -1.46% [-2.32, -0.56] | -1.59% [-2.44, -0.76] | -1.35% [-2.17, -0.54] | -1.68% [-2.50, -0.83] |
| FADE_losers_long|h5 | +0.14% [-0.44, +0.69] | -0.01% [-0.51, +0.47] | -0.03% [-0.46, +0.42] | +0.10% [-0.41, +0.62] |
| FADE_losers_long|h20 | +0.92% [-0.09, +2.00] | +0.17% [-0.74, +1.08] | +0.19% [-0.63, +1.06] | +0.23% [-0.63, +1.13] |
| FADE_LS|h5 | -0.16% [-0.54, +0.20] | -0.16% [-0.50, +0.20] | -0.15% [-0.46, +0.15] | -0.10% [-0.46, +0.26] |
| FADE_LS|h20 | -0.33% [-0.97, +0.33] | -0.75% [-1.38, -0.15] | -0.62% [-1.24, -0.05] | -0.78% [-1.41, -0.14] |
