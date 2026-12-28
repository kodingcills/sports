# Scale 5-day long-short PEAD to the full S&P 500: falsification

**Verdict: NO-GO.** Scaling the 5-day long-short PEAD from the S&P 100 to the full S&P 500 does not turn the weak conditional signal from the earlier large-cap study into a diversified, net-of-cost alpha. It kills it.

- The original 5-day quintile long-short, which had OOS Sharpe 0.59 (next open) and 0.41 (next close) on the S&P 100, is **negative** on the S&P 500 at every delayed entry: Sharpe **-0.78** (uncapped, next open), **-0.38** (uncapped, next close), **-0.69** and **-0.33** with 10% caps. The random-bucket placebo does not reject (p = 0.78 and 0.40 uncapped). Even the theoretical upper bound, a fill at the reaction-day close, is negative (Sharpe -0.42 uncapped, -0.35 capped).
- The variant picked on 2016-2020 among all delayed-entry variants is the **5-day decile, 10% cap, next open**. Out of sample it made **1.2%/yr**, Sharpe **-0.11 [-0.86, 0.63]**, alpha vs SPY **-1.0% [-10.2%, +8.4%]**, and lost **26.1%** in 2026.
- The scale-up did fix concentration: the 5-day quintile book holds about 17-20 names instead of about 4. The 10% cap also cut drawdowns (for example -79.8% to -37.4% on the uncapped vs capped 5-day quintile, next open). Neither creates an edge that is not there.
- The ex-S&P-100 slice (the ~400 smaller S&P 500 names) is **worse**, not better: 5-day quintile top-minus-bottom drift is negative OOS at both delayed entries, and the capped next-open portfolio has Sharpe -0.87 with an alpha CI entirely below zero.
- One pocket is left open and is **not** a pass: **10-day decile** spreads. Event-level top-minus-bottom drift over 10 days is about +0.43% to +0.46% OOS at delayed entries, and the uncapped 10-day decile next-close portfolio has OOS Sharpe 0.67 with placebo p = 0.013. But it was not the in-sample pick, its Sharpe CI includes zero ([-0.09, 1.48]), it lost 31.8% in 2026, its uncapped drawdown is -53%, and the 10% cap cuts its CAGR from 20.2% to 9.4%. It is a lead for a future pre-registered test, not evidence of edge.

Reproduce with: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sp500_pead_scale_falsification.py (writes data/spl106/results.json, gitignored).

## Data and protocol

- **Universe:** Wikipedia "List of S&P 500 companies", current list: 503 listings. Dual-class listings of the same issuer were deduplicated (dropped GOOG, FOX, NWS; kept GOOGL, FOXA, NWSA), leaving **500 issuers**, all with Yahoo prices. **This is today's list, so it has survivorship bias** (see below). 100 of these issuers are the S&P 100 names from the earlier study.
- **Prices:** Yahoo Finance public chart JSON, daily OHLCV plus adjusted close, 2015-06-01 to 2026-12-24. 100 stock files plus SPY were reused from data/spl105/; 399 stock files were downloaded. No holes inside any listing span.
- **Price artifact fixed:** Yahoo records the Danaher/Fortive spin-off (DHR, 2016-07-05) as a 1319:1000 "split" in adjusted close, producing a fake **+61%** adjusted return on a day the close rose 3.6%. The pre-spin adjusted history was rescaled so the adjusted return matches the close-to-close return. Other large moves (MRNA 2026-08-19, ECHO 2025-08-26, PCG 2019-01-24, RKT 2021-03-02) are real price moves. The fix is in 2016 and does not change any OOS number materially.
- **Earnings dates:** SEC EDGAR data.sec.gov/submissions JSON, acceptance timestamps of 8-K filings with Item 2.02, converted to New York time. 100 submissions files were reused from data/spl105/. Predecessor CIKs were added for holding-company reorganisations and redomiciles: XOM, BLK, DIS, AVGO, LIN (as before) plus Bunge (BG, predecessor 0001144519), Ferguson (FERG, 0001832433) and Smurfit Westrock (SW, WestRock 0001732845). **22,743 earnings events** have prices (21,805 from 2016 on; 9,567 in 2016-2020, 12,238 in 2021-2026), across all 500 issuers. Recent listings and spin-offs naturally have few events (for example VYLR 1, FDXF 3, HONA 3). CRH has 12 because it filed 6-Ks, not 8-K Item 2.02, before its US listing.
- **Reaction day t and signal:** identical to the earlier study. BMO means t is that session; AMC or non-trading-day acceptance means t is the next session. Signal = stock close-to-close return on day t minus SPY's. Causal percentile: ranked against events with reaction days in the prior 365 days up to and including t.
- **Buckets:** quintile = top/bottom 20%; decile = top/bottom 10%.
- **Entries:** open_t1 (next open) and close_t1 (next close) are the realistic tests. close_t (reaction-day close) is reported only as a theoretical upper bound. Holds: 5 and 10 trading days. Exit timing and daily accounting are identical to the earlier study; restricting this code to the S&P 100 reproduces its 5-day long-short results exactly (OOS Sharpe 0.77 close_t, 0.59 open_t1, 0.41 close_t1; CAGR 26.8%, 19.5%, 12.2%).
- **Portfolio:** $1 long top bucket, $1 short bottom bucket, equal-weighted within each side, rebalanced daily (as before). **Uncapped:** each side fully invested. **10% cap:** each name gets min(1/n_side, 10%) of capital, so a side with fewer than 10 names is only partly invested. Uninvested cash earns T-bills. The long-short book earns T-bills on its cash balance, as before.
- **Refinements (pre-registered, selected on 2016-2020 only):** (a) volume-surge confirmation: keep a top/bottom event only if reaction-day volume > 2x the prior 20-session average volume (53.6% of events qualify); (b) sector-neutral ranking: percentile computed within the GICS sector over the prior 365 days (at least 30 same-sector events); (c) ex-S&P-100 slice: the ~400 issuers not in the S&P 100, with percentiles computed within that slice.
- **Selection:** highest in-sample (2016-01-04 to 2020-12-31) net Sharpe at 10 bp round trip + 50 bp/yr borrow, among delayed entries only. Held-out **OOS 2021-01-04 to 2026-12-24 (1,502 sessions)**.
- **Costs:** 10 bp round trip, with 5 bp and 15 bp sensitivity, plus 50 bp/yr borrow on the short leg. Breakeven = round-trip bp at which OOS mean excess over T-bills is zero.
- **Uncertainty:** 10-day circular block bootstrap, 2,000 resamples, 95% CIs. Sharpe is excess over T-bills (FRED DGS3MO, reused from data/spl101/). Alpha is the annualised intercept vs SPY excess return.
- **Placebo:** bucket labels shuffled across ranked events (same counts), 300 draws, p = (1 + #{placebo Sharpe >= actual}) / 301.

### Benchmarks, OOS 2021-2026

| | CAGR | Sharpe | Max DD |
|---|---|---|---|
| SPY buy & hold | 13.65% | 0.64 | -24.5% |
| Equal-weight S&P 500 universe (survivorship-biased) | 16.64% | 0.81 | -20.5% |
| T-bill (DGS3MO) | 3.51% | n/a | 0 |

## Headline results, OOS 2021-2026, net of 10 bp + borrow

| Variant | IS Sharpe | OOS CAGR [95% CI] | OOS Sharpe [95% CI] | Alpha vs SPY [95% CI] | Beta | Max DD | Avg positions | Ex-2025 Sharpe | Breakeven RT | Placebo p |
|---|---|---|---|---|---|---|---|---|---|---|
| 5d quintile uncapped, open_t1 | -0.57 | -21.3% [-37.1, -2.5] | -0.78 [-1.53, -0.06] | -21.3% [-43.8, -0.0] | -0.16 | -79.8% | 16.7 | -0.95 | < 0 | 0.781 |
| 5d quintile uncapped, close_t1 | -0.68 | -10.2% [-27.1, +10.8] | -0.38 [-1.10, 0.39] | -8.9% [-29.0, +11.7] | -0.14 | -73.4% | 20.1 | -0.23 | 1 bp | 0.402 |
| 5d quintile cap10, open_t1 | 0.30 | -5.3% [-13.4, +3.5] | -0.69 [-1.44, 0.07] | -7.9% [-16.8, +1.0] | -0.02 | -37.4% | 16.7 | -0.86 | < 0 | 0.585 |
| 5d quintile cap10, close_t1 | -0.03 | -0.6% [-8.6, +8.2] | -0.33 [-1.14, 0.49] | -3.3% [-11.8, +5.2] | -0.02 | -33.0% | 20.1 | -0.33 | 4 bp | 0.206 |
| 5d quintile uncapped, close_t (upper bound) | -0.52 | -11.8% [-28.8, +8.6] | -0.42 [-1.14, 0.31] | -10.1% [-31.0, +10.1] | -0.17 | -66.4% | 20.1 | -0.36 | 0 bp | n/a |
| **5d decile cap10, open_t1 (IS pick, all delayed)** | 1.23 | 1.2% [-7.7, +11.1] | -0.11 [-0.86, 0.63] | -1.0% [-10.2, +8.4] | -0.04 | -28.4% | 8.7 | -0.17 | 7 bp | 0.196 |
| 5d decile cap10, close_t1 (same spec) | 0.80 | 3.2% [-5.6, +12.4] | 0.03 [-0.76, 0.79] | +0.8% [-8.3, +9.5] | -0.04 | -32.9% | 10.4 | 0.10 | 11 bp | 0.116 |
| 10d decile uncapped, open_t1 (IS pick, uncapped core) | 0.39 | 12.5% [-9.6, +40.5] | 0.43 [-0.29, 1.21] | +14.4% [-7.1, +37.0] | -0.16 | -48.5% | 17.3 | 0.43 | 25 bp | 0.033 |
| 10d decile uncapped, close_t1 | 0.32 | 20.2% [-3.7, +50.4] | 0.67 [-0.09, 1.48] | +21.0% [-0.7, +44.0] | -0.19 | -53.4% | 19.0 | 0.55 | 34 bp | 0.013 |
| 10d decile cap10, open_t1 | 1.05 | 6.0% [-3.2, +15.1] | 0.25 [-0.47, 0.93] | +3.7% [-5.6, +12.2] | -0.05 | -28.2% | 17.3 | 0.22 | 18 bp | n/a |
| 10d decile cap10, close_t1 | 0.54 | 9.4% [+0.0, +19.5] | 0.52 [-0.21, 1.25] | +7.0% [-1.9, +16.0] | -0.07 | -26.1% | 19.0 | 0.38 | 27 bp | n/a |

The IS pick has only about 8.7 average positions because the 5-day decile is a thin bucket and the 10% cap leaves it partly in cash (average gross exposure 0.72). The hoped-for 15-25 positions shows up in the 5-day quintile (16.7-20.1) and the 10-day books (17-37), not in the selected 5-day decile.

Top-10-day share of excess return is not meaningful for books whose total excess is near zero or negative (shares above 100% or negative); it is listed in the appendix only for completeness. For the positive 10-day decile books it is 56-102%.

### Cost sensitivity, OOS Sharpe

| Variant | 0 bp | 5 bp | 10 bp | 15 bp |
|---|---|---|---|---|
| 5d quintile uncapped, open_t1 | -0.33 | -0.56 | -0.78 | -1.01 |
| 5d quintile uncapped, close_t1 | 0.06 | -0.16 | -0.38 | -0.60 |
| 5d quintile cap10, open_t1 | -0.18 | -0.43 | -0.69 | -0.95 |
| 5d quintile cap10, close_t1 | 0.21 | -0.06 | -0.33 | -0.60 |
| 5d decile cap10, open_t1 (IS pick) | 0.22 | 0.06 | -0.11 | -0.28 |
| 5d decile cap10, close_t1 | 0.39 | 0.21 | 0.03 | -0.15 |
| 10d decile uncapped, open_t1 | 0.72 | 0.58 | 0.43 | 0.29 |
| 10d decile uncapped, close_t1 | 0.96 | 0.81 | 0.67 | 0.53 |
| 10d decile cap10, close_t1 | 0.83 | 0.67 | 0.52 | 0.36 |

Costs are not what kills the 5-day quintile: even gross of trading costs, next-open is negative and next-close is about zero.

### Year by year, net, OOS

| Variant | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Dec 24) |
|---|---|---|---|---|---|---|
| 5d quintile uncapped, open_t1 | +3.5% | -46.9% | -21.0% | +20.7% | -8.0% | -50.3% |
| 5d quintile uncapped, close_t1 | +24.5% | -35.8% | +18.0% | +58.8% | -28.5% | -50.8% |
| 5d quintile cap10, open_t1 | +11.0% | -18.3% | -8.1% | +8.7% | +5.7% | -24.4% |
| 5d quintile cap10, close_t1 | +18.6% | -10.1% | +9.3% | +16.9% | +0.5% | -29.5% |
| 5d decile cap10, open_t1 (IS pick) | +14.3% | -1.1% | +1.8% | +18.8% | +6.5% | -26.1% |
| 5d decile cap10, close_t1 | +15.5% | +2.0% | +13.6% | +27.0% | +0.0% | -29.1% |
| 10d decile uncapped, open_t1 | +47.1% | -2.2% | +37.5% | +31.3% | +13.5% | -31.4% |
| 10d decile uncapped, close_t1 | +17.5% | +6.8% | +77.7% | +35.9% | +44.9% | -31.8% |
| 10d decile cap10, close_t1 | +4.4% | +12.3% | +18.3% | +14.7% | +19.5% | -10.1% |
| SPY | +28.7% | -18.2% | +26.2% | +24.9% | +17.7% | +9.8% |

2026 is negative for every variant in this table.

## Event-level drift (gross, market-adjusted, mean per event)

| Signal, entry, hold | IS top - bottom | OOS top | OOS bottom | OOS top - bottom |
|---|---|---|---|---|
| Quintile, close_t, 5d | +0.22% | +0.22% | +0.15% | +0.07% |
| Quintile, open_t1, 5d | +0.17% | +0.10% | +0.08% | +0.01% |
| Quintile, close_t1, 5d | +0.25% | +0.13% | +0.05% | +0.07% |
| Quintile, open_t1, 10d | +0.51% | +0.28% | +0.16% | +0.12% |
| Quintile, close_t1, 10d | +0.40% | +0.31% | +0.16% | +0.15% |
| Decile, open_t1, 5d | +0.55% | +0.24% | +0.14% | +0.11% |
| Decile, close_t1, 5d | +0.42% | +0.19% | +0.08% | +0.11% |
| Decile, open_t1, 10d | +0.95% | +0.66% | +0.23% | +0.43% |
| Decile, close_t1, 10d | +0.70% | +0.62% | +0.15% | +0.46% |
| Ex-S&P-100 quintile, open_t1, 5d | +0.04% | +0.03% | +0.16% | -0.14% |
| Ex-S&P-100 quintile, close_t1, 5d | +0.20% | +0.09% | +0.10% | -0.01% |

On the S&P 100 the 5-day quintile spread was +0.57% (next open) and +0.37% (next close) OOS. On the S&P 500 it is +0.01% and +0.07%. The drift that existed in the mega-caps does not show up across the broader index at a 5-day horizon. Note also that both legs of the quintile drift are positive relative to SPY OOS (bottom +0.08% at next open), so the short leg does not earn its keep.

## Refinements, OOS 2021-2026, net of 10 bp + borrow

| Refinement, IS-selected delayed variant | IS Sharpe | OOS CAGR | OOS Sharpe [95% CI] | Alpha vs SPY [95% CI] | Max DD | Avg pos | Placebo p (open_t1 / close_t1) |
|---|---|---|---|---|---|---|---|
| Volume surge: 5d decile cap10, open_t1 | 1.08 | 2.5% | -0.02 [-0.81, 0.76] | +0.2% [-9.0, +9.3] | -24.4% | 7.8 | 0.173 / 0.140 |
| Sector-neutral: 10d decile cap10, open_t1 | 1.00 | 5.0% | 0.18 [-0.52, 0.86] | +2.4% [-5.9, +10.5] | -28.3% | 17.1 | 0.043 / 0.010 |
| Ex-S&P-100: 5d decile cap10, open_t1 | 0.71 | -1.5% | -0.36 [-1.14, 0.41] | -3.8% [-13.1, +5.3] | -30.4% | 6.9 | 0.485 / 0.385 |

- **Volume confirmation** does not rescue the 5-day signal. The volume-filtered 10-day decile is the best-looking pocket OOS (uncapped close_t1 Sharpe 0.76 [-0.04, 1.57], alpha +21.8% [+0.6, +42.9], 2026 -6.6%), but its in-sample Sharpe is **-0.05**, so it could not have been chosen in advance.
- **Sector-neutral ranking** gives placebo p = 0.043 (open_t1) and 0.010 (close_t1) for the 10-day decile cap10, so the ranking carries some information, but the selected portfolio's OOS Sharpe is 0.18 and its alpha CI spans zero. The uncapped sector-neutral 10-day decile close_t1 has Sharpe 0.74 and alpha CI above zero, but lost 48.1% in 2026 with a -55.8% drawdown.
- **Ex-S&P-100**: PEAD is not stronger in the smaller S&P 500 names. Every ex-S&P-100 5-day variant is negative OOS at delayed entries.

Across all 64 delayed-entry variants, **none** has a Sharpe CI above zero. Two have an alpha-vs-SPY CI above zero (volume-filtered and sector-neutral 10-day decile, uncapped, close_t1); both are uncapped, neither was selected in-sample, and both lost money in 2026 (volume -6.6%, sector -48.1%).

## Why the scale-up failed

1. **The 5-day drift is a mega-cap phenomenon in this sample, or noise.** The S&P 100 result was already conditional and concentrated. Adding ~400 names diluted it to about zero per event rather than diversifying a stable premium.
2. **Diversification worked mechanically but there was nothing to diversify.** Positions rose from ~4 to ~17-20, and caps cut drawdowns sharply, but a diversified portfolio of a zero-mean signal is still zero-mean, minus costs.
3. **Caps helped in-sample Sharpe by lowering volatility** (more cash in T-bills on thin days), which is why the IS selection favours capped deciles. That is a risk reduction, not alpha.
4. **Short leg:** bottom-bucket names often kept rising relative to SPY OOS, so the short side lost money.

## Survivorship bias

The universe is today's S&P 500. Names that were removed, acquired, or collapsed are missing, and names added after strong runs are included. A long-short, roughly market-neutral book (beta -0.02 to -0.19 here) is less exposed to this than a long-only book, because the common upward drift of survivors largely cancels between legs. The direction of the remaining bias is **not one-sided**:
- If missing delisted names were negative-surprise stocks that kept falling (bankruptcy, collapse), their absence removes short-leg profits and biases the short leg **against** the strategy.
- If missing negative-surprise names were acquired at a premium or rebounded, their absence removes short-leg losses and biases the short leg **in favour** of the strategy.
- Missing positive-surprise names that later collapsed would have hurt the long leg, so their absence flatters the long leg.
Because the verdict is NO-GO, and the bias direction is ambiguous rather than clearly against the strategy, this is a caveat, not a rescue. A GO would still need point-in-time constituents including delisted names.

## What is still open

1. **10-day decile drift** (+0.43% to +0.46% per event OOS at delayed entries) is the only remaining PEAD lead. It needs a pre-registered test on fresh data or a different universe, with caps, before it means anything; on this sample it was not the in-sample pick and broke down in 2026.
2. Point-in-time S&P 500 constituents including delisted names.
3. Earnings surprise vs analyst consensus (SUE), which is usually paid data and was not used.
4. Some Item 2.02 filings are not quarterly earnings (pre-announcements, delivery reports), adding noise.
5. Execution costs for a 15-40 name long-short book of S&P 500 stocks are approximated by 5-15 bp round trip; borrow on hard-to-borrow names is not modelled beyond 50 bp/yr.

## Cost and safety

$0 live capital, $0 BigQuery, $0 paid APIs. Public Yahoo chart JSON, SEC EDGAR submissions JSON (polite User-Agent, <= 6 requests/s), Wikipedia constituent list, and FRED DGS3MO reused from data/spl101/. Cached under data/spl106/ (gitignored), reusing data/spl105/. No edits to src/.

## Appendix: all 96 variants, OOS 2021-2026, net of 10 bp + borrow


| Variant | IS Sharpe | OOS CAGR [95% CI] | Excess vs T-bill | OOS Sharpe [95% CI] | Alpha vs SPY [95% CI] | Beta | Max DD | Avg pos | Top-10 share | Ex-2025 Sharpe | Breakeven RT | Turnover/yr |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_q|h5|uncapped|close_t | -0.52 | -11.8% [-28.8, +8.6] | -15.3% | -0.42 [-1.14, 0.31] | -10.1% [-31.0, +10.1] | -0.17 | -66.4% | 20.1 | -107% | -0.36 | 0 bp | 121x |
| base_q|h5|uncapped|open_t1 | -0.57 | -21.3% [-37.1, -2.5] | -24.8% | -0.78 [-1.53, -0.06] | -21.3% [-43.8, -0.0] | -0.16 | -79.8% | 16.7 | -54% | -0.95 | -7 bp | 133x |
| base_q|h5|uncapped|close_t1 | -0.68 | -10.2% [-27.1, +10.8] | -13.7% | -0.38 [-1.10, 0.39] | -8.9% [-29.0, +11.7] | -0.14 | -73.4% | 20.1 | -126% | -0.23 | 1 bp | 121x |
| base_q|h5|cap10|close_t | 0.44 | -1.1% [-8.9, +7.5] | -4.6% | -0.35 [-1.08, 0.42] | -3.6% [-11.6, +4.8] | -0.03 | -27.2% | 20.1 | -118% | -0.33 | 3 bp | 58x |
| base_q|h5|cap10|open_t1 | 0.30 | -5.3% [-13.4, +3.5] | -8.8% | -0.69 [-1.44, 0.07] | -7.9% [-16.8, +1.0] | -0.02 | -37.4% | 16.7 | -57% | -0.86 | -3 bp | 61x |
| base_q|h5|cap10|close_t1 | -0.03 | -0.6% [-8.6, +8.2] | -4.1% | -0.33 [-1.14, 0.49] | -3.3% [-11.8, +5.2] | -0.02 | -33.0% | 20.1 | -111% | -0.33 | 4 bp | 57x |
| base_q|h10|uncapped|close_t | 0.22 | -0.0% [-15.1, +17.4] | -3.5% | -0.07 [-0.85, 0.74] | -0.6% [-16.7, +15.1] | -0.08 | -48.1% | 36.8 | -699% | 0.14 | 8 bp | 85x |
| base_q|h10|uncapped|open_t1 | 0.12 | -5.4% [-19.6, +11.2] | -8.9% | -0.32 [-1.08, 0.45] | -6.2% [-22.3, +9.9] | -0.05 | -52.2% | 33.4 | -138% | -0.24 | 3 bp | 92x |
| base_q|h10|uncapped|close_t1 | -0.16 | 2.1% [-13.0, +19.0] | -1.4% | 0.03 [-0.77, 0.82] | +1.7% [-14.5, +16.8] | -0.10 | -47.8% | 36.8 | 1717% | 0.06 | 11 bp | 85x |
| base_q|h10|cap10|close_t | 0.38 | 0.8% [-7.7, +9.3] | -2.7% | -0.18 [-0.95, 0.52] | -1.5% [-10.1, +6.7] | -0.05 | -28.1% | 36.8 | -223% | -0.18 | 6 bp | 51x |
| base_q|h10|cap10|open_t1 | 0.41 | -2.1% [-10.1, +6.3] | -5.6% | -0.44 [-1.22, 0.29] | -4.5% [-13.3, +3.8] | -0.04 | -33.0% | 33.4 | -86% | -0.48 | 1 bp | 53x |
| base_q|h10|cap10|close_t1 | -0.09 | 3.0% [-5.0, +11.4] | -0.5% | 0.01 [-0.73, 0.73] | +0.8% [-7.4, +8.8] | -0.07 | -22.9% | 36.8 | 5547% | -0.20 | 10 bp | 51x |
| base_d|h5|uncapped|close_t | 0.32 | 1.0% [-22.4, +31.9] | -2.5% | 0.10 [-0.66, 0.88] | +5.1% [-21.3, +30.7] | -0.17 | -60.8% | 10.4 | 432% | 0.08 | 13 bp | 104x |
| base_d|h5|uncapped|open_t1 | 0.18 | -12.3% [-32.1, +13.4] | -15.8% | -0.30 [-1.01, 0.44] | -8.5% [-34.3, +17.1] | -0.19 | -65.6% | 8.7 | -135% | -0.42 | 1 bp | 113x |
| base_d|h5|uncapped|close_t1 | -0.06 | 1.6% [-19.9, +29.3] | -1.9% | 0.10 [-0.64, 0.88] | +4.8% [-19.1, +28.5] | -0.15 | -71.5% | 10.4 | 446% | 0.30 | 13 bp | 104x |
| base_d|h5|cap10|close_t | 1.27 | 5.7% [-3.7, +16.1] | +2.2% | 0.23 [-0.54, 0.98] | +3.3% [-5.9, +12.7] | -0.04 | -25.6% | 10.4 | 222% | 0.30 | 17 bp | 41x |
| base_d|h5|cap10|open_t1 | 1.23 | 1.2% [-7.7, +11.1] | -2.3% | -0.11 [-0.86, 0.63] | -1.0% [-10.2, +8.4] | -0.04 | -28.4% | 8.7 | -462% | -0.17 | 7 bp | 43x |
| base_d|h5|cap10|close_t1 | 0.80 | 3.2% [-5.6, +12.4] | -0.3% | 0.03 [-0.76, 0.79] | +0.8% [-8.3, +9.5] | -0.04 | -32.9% | 10.4 | 1592% | 0.10 | 11 bp | 41x |
| base_d|h10|uncapped|close_t | 0.61 | 19.1% [-5.1, +48.3] | +15.6% | 0.63 [-0.14, 1.44] | +20.0% [-2.4, +41.8] | -0.16 | -46.8% | 19.0 | 71% | 0.72 | 33 bp | 80x |
| base_d|h10|uncapped|open_t1 | 0.39 | 12.5% [-9.6, +40.5] | +9.0% | 0.43 [-0.29, 1.21] | +14.4% [-7.1, +37.0] | -0.16 | -48.5% | 17.3 | 102% | 0.43 | 25 bp | 86x |
| base_d|h10|uncapped|close_t1 | 0.32 | 20.2% [-3.7, +50.4] | +16.7% | 0.67 [-0.09, 1.48] | +21.0% [-0.7, +44.0] | -0.19 | -53.4% | 19.0 | 65% | 0.55 | 34 bp | 80x |
| base_d|h10|cap10|close_t | 0.96 | 9.2% [-0.3, +19.1] | +5.7% | 0.49 [-0.24, 1.15] | +6.8% [-2.6, +15.5] | -0.06 | -24.3% | 19.0 | 89% | 0.55 | 26 bp | 38x |
| base_d|h10|cap10|open_t1 | 1.05 | 6.0% [-3.2, +15.1] | +2.5% | 0.25 [-0.47, 0.93] | +3.7% [-5.6, +12.2] | -0.05 | -28.2% | 17.3 | 174% | 0.22 | 18 bp | 39x |
| base_d|h10|cap10|close_t1 | 0.54 | 9.4% [+0.0, +19.5] | +5.9% | 0.52 [-0.21, 1.25] | +7.0% [-1.9, +16.0] | -0.07 | -26.1% | 19.0 | 84% | 0.38 | 27 bp | 38x |
| vol_q|h5|uncapped|close_t | -0.38 | -12.6% [-29.8, +8.2] | -16.1% | -0.47 [-1.24, 0.30] | -11.6% [-32.9, +9.0] | -0.14 | -63.4% | 15.9 | -89% | -0.55 | -1 bp | 115x |
| vol_q|h5|uncapped|open_t1 | -0.50 | -22.2% [-37.9, -2.7] | -25.7% | -0.83 [-1.57, -0.08] | -22.9% [-45.2, -1.5] | -0.13 | -79.7% | 13.2 | -48% | -1.20 | -9 bp | 127x |
| vol_q|h5|uncapped|close_t1 | -0.36 | -9.8% [-25.7, +9.8] | -13.3% | -0.40 [-1.14, 0.37] | -9.2% [-28.4, +10.1] | -0.11 | -56.5% | 15.9 | -109% | -0.32 | 1 bp | 115x |
| vol_q|h5|cap10|close_t | 0.47 | 0.3% [-8.6, +9.8] | -3.2% | -0.22 [-1.06, 0.56] | -2.3% [-11.3, +6.7] | -0.03 | -23.2% | 15.9 | -201% | -0.19 | 5 bp | 52x |
| vol_q|h5|cap10|open_t1 | 0.35 | -3.5% [-12.3, +6.7] | -7.0% | -0.54 [-1.37, 0.32] | -6.1% [-15.7, +3.9] | -0.02 | -32.8% | 13.2 | -78% | -0.71 | -2 bp | 55x |
| vol_q|h5|cap10|close_t1 | 0.03 | -0.3% [-8.8, +9.0] | -3.9% | -0.31 [-1.16, 0.55] | -3.0% [-11.9, +6.0] | -0.02 | -29.7% | 15.9 | -135% | -0.34 | 4 bp | 52x |
| vol_q|h10|uncapped|close_t | 0.07 | 3.4% [-11.5, +21.2] | -0.1% | 0.09 [-0.66, 0.89] | +2.4% [-13.1, +18.5] | -0.05 | -32.1% | 29.0 | 439% | 0.21 | 12 bp | 84x |
| vol_q|h10|uncapped|open_t1 | 0.09 | -3.9% [-18.1, +13.5] | -7.4% | -0.25 [-1.01, 0.56] | -5.0% [-21.0, +11.7] | -0.02 | -44.6% | 26.4 | -156% | -0.18 | 4 bp | 90x |
| vol_q|h10|uncapped|close_t1 | -0.20 | 4.1% [-9.9, +20.9] | +0.6% | 0.12 [-0.63, 0.92] | +3.2% [-11.1, +18.3] | -0.08 | -38.7% | 29.0 | 330% | 0.06 | 13 bp | 83x |
| vol_q|h10|cap10|close_t | 0.26 | 3.3% [-5.2, +12.6] | -0.2% | 0.04 [-0.71, 0.80] | +0.9% [-7.9, +9.5] | -0.04 | -22.3% | 29.0 | 1000% | 0.08 | 11 bp | 47x |
| vol_q|h10|cap10|open_t1 | 0.27 | 0.3% [-8.1, +9.2] | -3.2% | -0.22 [-1.00, 0.52] | -2.3% [-11.1, +6.2] | -0.02 | -25.5% | 26.4 | -187% | -0.26 | 5 bp | 48x |
| vol_q|h10|cap10|close_t1 | -0.25 | 2.7% [-5.6, +11.6] | -0.8% | -0.01 [-0.79, 0.74] | +0.4% [-8.1, +8.8] | -0.05 | -21.6% | 29.0 | -3988% | -0.25 | 10 bp | 47x |
| vol_d|h5|uncapped|close_t | 0.04 | 5.6% [-19.2, +36.7] | +2.0% | 0.22 [-0.57, 1.05] | +9.0% [-17.3, +34.1] | -0.18 | -46.6% | 9.4 | 197% | 0.21 | 17 bp | 101x |
| vol_d|h5|uncapped|open_t1 | 0.04 | -8.7% [-30.2, +18.0] | -12.2% | -0.22 [-1.01, 0.57] | -5.0% [-30.9, +20.4] | -0.19 | -58.6% | 7.8 | -197% | -0.35 | 4 bp | 111x |
| vol_d|h5|uncapped|close_t1 | -0.17 | 5.9% [-15.9, +32.8] | +2.4% | 0.23 [-0.53, 1.02] | +8.2% [-14.5, +30.8] | -0.15 | -57.0% | 9.4 | 194% | 0.45 | 17 bp | 101x |
| vol_d|h5|cap10|close_t | 1.10 | 6.9% [-2.4, +17.5] | +3.4% | 0.33 [-0.45, 1.13] | +4.4% [-4.6, +13.8] | -0.04 | -22.1% | 9.4 | 154% | 0.44 | 20 bp | 38x |
| vol_d|h5|cap10|open_t1 | 1.08 | 2.5% [-6.8, +12.5] | -1.0% | -0.02 [-0.81, 0.76] | +0.2% [-9.0, +9.3] | -0.04 | -24.4% | 7.8 | -2533% | -0.07 | 9 bp | 39x |
| vol_d|h5|cap10|close_t1 | 0.66 | 3.1% [-5.9, +12.9] | -0.4% | 0.02 [-0.81, 0.84] | +0.7% [-8.5, +9.8] | -0.04 | -27.2% | 9.4 | 2084% | 0.14 | 11 bp | 38x |
| vol_d|h10|uncapped|close_t | 0.25 | 25.5% [+0.1, +54.9] | +22.0% | 0.85 [0.02, 1.67] | +24.7% [+3.0, +46.0] | -0.16 | -28.9% | 17.1 | 52% | 1.00 | 39 bp | 78x |
| vol_d|h10|uncapped|open_t1 | 0.30 | 16.5% [-5.7, +44.4] | +13.0% | 0.57 [-0.21, 1.36] | +17.4% [-4.2, +38.3] | -0.17 | -30.9% | 15.6 | 77% | 0.60 | 29 bp | 84x |
| vol_d|h10|uncapped|close_t1 | -0.05 | 22.0% [-1.8, +50.4] | +18.5% | 0.76 [-0.04, 1.57] | +21.8% [+0.6, +42.9] | -0.18 | -35.6% | 17.1 | 56% | 0.63 | 35 bp | 78x |
| vol_d|h10|cap10|close_t | 0.81 | 12.6% [+2.9, +23.3] | +9.1% | 0.75 [0.01, 1.46] | +9.7% [+0.5, +18.7] | -0.05 | -13.8% | 17.1 | 60% | 0.86 | 36 bp | 36x |
| vol_d|h10|cap10|open_t1 | 0.90 | 8.8% [-0.6, +18.5] | +5.3% | 0.47 [-0.29, 1.18] | +6.2% [-3.1, +14.8] | -0.04 | -17.9% | 15.6 | 95% | 0.50 | 25 bp | 37x |
| vol_d|h10|cap10|close_t1 | 0.27 | 10.4% [+0.9, +20.4] | +6.9% | 0.60 [-0.16, 1.36] | +7.8% [-1.6, +16.6] | -0.06 | -18.7% | 17.1 | 74% | 0.50 | 30 bp | 36x |
| sec_q|h5|uncapped|close_t | -0.44 | -8.5% [-27.7, +14.2] | -12.0% | -0.27 [-1.03, 0.48] | -6.1% [-28.4, +15.8] | -0.18 | -57.3% | 19.9 | -164% | -0.23 | 3 bp | 118x |
| sec_q|h5|uncapped|open_t1 | -0.58 | -19.0% [-36.0, +1.2] | -22.6% | -0.67 [-1.43, 0.08] | -18.1% [-40.7, +3.8] | -0.19 | -78.3% | 16.6 | -63% | -0.82 | -6 bp | 129x |
| sec_q|h5|uncapped|close_t1 | -0.48 | -16.4% [-32.4, +3.9] | -19.9% | -0.63 [-1.36, 0.15] | -16.3% [-37.1, +5.0] | -0.11 | -72.6% | 19.9 | -67% | -0.44 | -5 bp | 118x |
| sec_q|h5|cap10|close_t | 0.54 | 0.7% [-7.2, +9.5] | -2.8% | -0.19 [-0.88, 0.54] | -1.8% [-9.8, +6.5] | -0.03 | -20.1% | 19.9 | -228% | -0.18 | 6 bp | 56x |
| sec_q|h5|cap10|open_t1 | 0.46 | -4.4% [-12.5, +4.5] | -7.9% | -0.61 [-1.32, 0.15] | -7.0% [-15.6, +1.9] | -0.03 | -34.1% | 16.6 | -69% | -0.73 | -2 bp | 59x |
| sec_q|h5|cap10|close_t1 | 0.13 | -3.0% [-10.5, +5.0] | -6.5% | -0.57 [-1.31, 0.21] | -5.8% [-13.8, +2.2] | -0.01 | -34.2% | 19.9 | -68% | -0.54 | -1 bp | 56x |
| sec_q|h10|uncapped|close_t | -0.08 | 2.5% [-13.4, +21.3] | -1.0% | 0.07 [-0.67, 0.84] | +2.6% [-13.7, +19.2] | -0.11 | -35.8% | 36.5 | 680% | 0.23 | 12 bp | 86x |
| sec_q|h10|uncapped|open_t1 | -0.21 | -4.3% [-19.4, +14.5] | -7.8% | -0.23 [-0.98, 0.56] | -4.3% [-21.4, +13.5] | -0.09 | -43.3% | 33.2 | -184% | -0.15 | 4 bp | 92x |
| sec_q|h10|uncapped|close_t1 | -0.06 | -0.2% [-15.6, +18.3] | -3.7% | -0.07 [-0.84, 0.76] | -0.4% [-16.9, +16.6] | -0.09 | -46.0% | 36.5 | -678% | 0.00 | 8 bp | 86x |
| sec_q|h10|cap10|close_t | 0.34 | 4.7% [-2.9, +12.6] | +1.2% | 0.16 [-0.51, 0.81] | +2.2% [-5.4, +9.4] | -0.04 | -15.3% | 36.5 | 227% | 0.17 | 14 bp | 50x |
| sec_q|h10|cap10|open_t1 | 0.37 | 0.1% [-7.2, +7.9] | -3.4% | -0.24 [-0.93, 0.43] | -2.4% [-10.3, +5.2] | -0.03 | -22.4% | 33.2 | -145% | -0.30 | 5 bp | 51x |
| sec_q|h10|cap10|close_t1 | -0.01 | 3.5% [-3.8, +11.1] | -0.0% | 0.05 [-0.62, 0.72] | +1.0% [-6.3, +8.1] | -0.05 | -17.9% | 36.5 | 753% | -0.13 | 11 bp | 50x |
| sec_d|h5|uncapped|close_t | 0.16 | 8.8% [-15.3, +39.6] | +5.3% | 0.32 [-0.44, 1.11] | +12.1% [-12.7, +36.6] | -0.17 | -68.0% | 10.2 | 135% | 0.63 | 20 bp | 99x |
| sec_d|h5|uncapped|open_t1 | 0.11 | -2.3% [-23.4, +25.3] | -5.8% | -0.00 [-0.72, 0.75] | +1.7% [-21.9, +25.5] | -0.18 | -69.6% | 8.5 | -8477% | 0.19 | 10 bp | 107x |
| sec_d|h5|uncapped|close_t1 | -0.03 | 4.4% [-16.9, +32.2] | +0.9% | 0.18 [-0.54, 0.98] | +7.3% [-15.6, +30.0] | -0.15 | -74.2% | 10.2 | 248% | 0.44 | 16 bp | 99x |
| sec_d|h5|cap10|close_t | 1.03 | 6.8% [-2.0, +16.8] | +3.3% | 0.33 [-0.42, 1.12] | +4.2% [-4.4, +13.3] | -0.04 | -23.1% | 10.2 | 161% | 0.41 | 20 bp | 39x |
| sec_d|h5|cap10|open_t1 | 0.92 | 3.4% [-5.6, +13.4] | -0.1% | 0.05 [-0.73, 0.81] | +1.0% [-8.3, +10.2] | -0.04 | -26.9% | 8.5 | 1034% | 0.03 | 11 bp | 41x |
| sec_d|h5|cap10|close_t1 | 0.64 | 2.3% [-5.6, +10.7] | -1.2% | -0.06 [-0.83, 0.68] | -0.3% [-8.4, +7.6] | -0.03 | -34.2% | 10.2 | -836% | -0.01 | 8 bp | 39x |
| sec_d|h10|uncapped|close_t | 0.68 | 22.9% [-0.8, +52.1] | +19.4% | 0.75 [-0.00, 1.52] | +22.5% [+0.7, +43.5] | -0.12 | -49.3% | 18.8 | 59% | 0.92 | 37 bp | 78x |
| sec_d|h10|uncapped|open_t1 | 0.59 | 18.4% [-4.8, +46.5] | +14.9% | 0.61 [-0.14, 1.37] | +18.8% [-3.0, +40.3] | -0.11 | -52.6% | 17.1 | 72% | 0.72 | 31 bp | 83x |
| sec_d|h10|uncapped|close_t1 | 0.59 | 22.7% [-1.0, +53.0] | +19.2% | 0.74 [-0.01, 1.55] | +22.5% [+0.7, +44.0] | -0.13 | -55.8% | 18.8 | 60% | 0.77 | 37 bp | 78x |
| sec_d|h10|cap10|close_t | 0.90 | 8.5% [+0.3, +17.6] | +5.0% | 0.45 [-0.21, 1.12] | +5.7% [-2.2, +13.7] | -0.03 | -22.0% | 18.8 | 105% | 0.58 | 25 bp | 36x |
| sec_d|h10|cap10|open_t1 | 1.00 | 5.0% [-3.2, +13.8] | +1.5% | 0.18 [-0.52, 0.86] | +2.4% [-5.9, +10.5] | -0.03 | -28.3% | 17.1 | 267% | 0.22 | 16 bp | 38x |
| sec_d|h10|cap10|close_t1 | 0.38 | 7.5% [-0.7, +15.9] | +4.0% | 0.39 [-0.31, 1.06] | +4.9% [-3.3, +12.6] | -0.04 | -23.5% | 18.8 | 121% | 0.29 | 22 bp | 36x |
| ex100_q|h5|uncapped|close_t | -0.34 | -13.4% [-31.6, +8.1] | -16.9% | -0.47 [-1.23, 0.30] | -12.2% [-35.3, +9.7] | -0.13 | -72.2% | 16.0 | -92% | -0.32 | -2 bp | 113x |
| ex100_q|h5|uncapped|open_t1 | -0.39 | -23.1% [-38.8, -4.1] | -26.6% | -0.82 [-1.56, -0.09] | -23.5% [-46.3, -1.0] | -0.14 | -82.2% | 13.3 | -50% | -0.84 | -10 bp | 124x |
| ex100_q|h5|uncapped|close_t1 | -0.48 | -11.1% [-29.1, +10.1] | -14.6% | -0.41 [-1.21, 0.37] | -10.0% [-32.0, +11.1] | -0.13 | -68.4% | 16.0 | -104% | -0.17 | -0 bp | 113x |
| ex100_q|h5|cap10|close_t | 0.11 | -3.9% [-11.2, +4.6] | -7.4% | -0.65 [-1.45, 0.16] | -6.7% [-14.7, +1.9] | -0.02 | -34.1% | 16.0 | -68% | -0.57 | -4 bp | 50x |
| ex100_q|h5|cap10|open_t1 | 0.02 | -6.5% [-14.2, +1.9] | -10.0% | -0.87 [-1.65, -0.07] | -9.3% [-17.8, -0.5] | -0.03 | -39.4% | 13.3 | -50% | -0.94 | -8 bp | 53x |
| ex100_q|h5|cap10|close_t1 | -0.00 | -2.8% [-10.2, +5.1] | -6.3% | -0.58 [-1.33, 0.21] | -5.5% [-13.3, +2.3] | -0.03 | -30.9% | 16.0 | -73% | -0.55 | -2 bp | 50x |
| ex100_q|h10|uncapped|close_t | 0.24 | -3.1% [-18.6, +14.8] | -6.6% | -0.18 [-0.98, 0.56] | -3.5% [-21.5, +13.3] | -0.04 | -49.7% | 29.2 | -282% | -0.14 | 5 bp | 85x |
| ex100_q|h10|uncapped|open_t1 | 0.20 | -10.4% [-25.3, +6.2] | -13.9% | -0.50 [-1.30, 0.23] | -11.6% [-29.8, +5.5] | -0.01 | -62.7% | 26.6 | -96% | -0.47 | -3 bp | 91x |
| ex100_q|h10|uncapped|close_t1 | 0.02 | -0.3% [-15.5, +17.2] | -3.8% | -0.07 [-0.87, 0.70] | -0.7% [-17.2, +15.6] | -0.08 | -45.7% | 29.2 | -701% | -0.11 | 8 bp | 85x |
| ex100_q|h10|cap10|close_t | 0.17 | -1.0% [-8.4, +6.7] | -4.6% | -0.36 [-1.08, 0.34] | -3.7% [-11.5, +3.8] | -0.02 | -30.8% | 29.2 | -104% | -0.35 | 1 bp | 45x |
| ex100_q|h10|cap10|open_t1 | 0.13 | -4.2% [-11.5, +3.4] | -7.7% | -0.67 [-1.37, 0.05] | -7.1% [-15.0, +0.7] | -0.01 | -35.2% | 26.6 | -54% | -0.73 | -5 bp | 47x |
| ex100_q|h10|cap10|close_t1 | 0.05 | 0.5% [-6.6, +8.1] | -3.0% | -0.23 [-0.91, 0.47] | -2.0% [-9.2, +5.3] | -0.04 | -23.3% | 29.2 | -170% | -0.44 | 5 bp | 45x |
| ex100_d|h5|uncapped|close_t | 0.03 | -8.9% [-30.1, +17.1] | -12.4% | -0.21 [-0.96, 0.55] | -5.2% [-31.6, +18.9] | -0.17 | -71.7% | 8.3 | -196% | -0.10 | 3 bp | 95x |
| ex100_d|h5|uncapped|open_t1 | -0.02 | -22.3% [-40.3, +0.3] | -25.8% | -0.65 [-1.38, 0.08] | -20.5% [-47.0, +4.5] | -0.20 | -81.7% | 6.9 | -60% | -0.61 | -12 bp | 103x |
| ex100_d|h5|uncapped|close_t1 | -0.39 | -4.2% [-25.3, +22.3] | -7.7% | -0.09 [-0.85, 0.69] | -0.8% [-25.5, +22.7] | -0.18 | -74.6% | 8.3 | -535% | 0.18 | 7 bp | 94x |
| ex100_d|h5|cap10|close_t | 0.98 | 2.6% [-6.7, +12.4] | -0.9% | -0.02 [-0.84, 0.78] | +0.2% [-9.2, +9.3] | -0.04 | -29.4% | 8.3 | -3001% | 0.11 | 9 bp | 34x |
| ex100_d|h5|cap10|open_t1 | 0.71 | -1.5% [-10.1, +7.8] | -5.0% | -0.36 [-1.14, 0.41] | -3.8% [-13.1, +5.3] | -0.04 | -30.4% | 6.9 | -149% | -0.37 | -2 bp | 36x |
| ex100_d|h5|cap10|close_t1 | 0.58 | -0.1% [-8.3, +8.3] | -3.6% | -0.27 [-1.05, 0.47] | -2.5% [-11.0, +5.6] | -0.04 | -32.5% | 8.3 | -194% | -0.20 | 1 bp | 34x |
| ex100_d|h10|uncapped|close_t | 0.32 | 10.2% [-12.1, +36.1] | +6.7% | 0.36 [-0.38, 1.09] | +12.3% [-9.7, +33.4] | -0.14 | -42.7% | 15.1 | 124% | 0.41 | 24 bp | 77x |
| ex100_d|h10|uncapped|open_t1 | 0.33 | 1.6% [-18.6, +25.1] | -1.9% | 0.09 [-0.62, 0.77] | +4.3% [-17.2, +25.0] | -0.15 | -46.8% | 13.7 | 499% | 0.08 | 13 bp | 81x |
| ex100_d|h10|uncapped|close_t1 | 0.20 | 13.4% [-8.6, +39.7] | +9.9% | 0.46 [-0.28, 1.19] | +15.2% [-6.6, +35.7] | -0.16 | -40.4% | 15.1 | 99% | 0.39 | 28 bp | 77x |
| ex100_d|h10|cap10|close_t | 0.65 | 4.8% [-4.5, +13.7] | +1.3% | 0.16 [-0.61, 0.85] | +2.5% [-7.0, +10.7] | -0.05 | -24.6% | 15.1 | 274% | 0.29 | 16 bp | 33x |
| ex100_d|h10|cap10|open_t1 | 0.61 | 0.9% [-7.5, +9.4] | -2.6% | -0.16 [-0.90, 0.52] | -1.3% [-10.0, +6.8] | -0.05 | -25.4% | 13.7 | -296% | -0.13 | 5 bp | 34x |
| ex100_d|h10|cap10|close_t1 | 0.39 | 4.0% [-5.0, +13.4] | +0.5% | 0.10 [-0.64, 0.85] | +1.8% [-7.4, +10.5] | -0.06 | -26.4% | 15.1 | 444% | 0.00 | 14 bp | 33x |


### Year by year, all variants (net %)

| Variant | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Dec 24) |
|---|---|---|---|---|---|---|
| base_q|h5|uncapped|close_t | +32.5 | -26.9 | -14.8 | +26.4 | -22.9 | -41.4 |
| base_q|h5|uncapped|open_t1 | +3.5 | -46.9 | -21.0 | +20.7 | -8.0 | -50.3 |
| base_q|h5|uncapped|close_t1 | +24.5 | -35.8 | +18.0 | +58.8 | -28.5 | -50.8 |
| base_q|h5|cap10|close_t | +18.9 | -4.3 | -1.4 | +10.5 | -1.4 | -23.3 |
| base_q|h5|cap10|open_t1 | +11.0 | -18.3 | -8.1 | +8.7 | +5.7 | -24.4 |
| base_q|h5|cap10|close_t1 | +18.6 | -10.1 | +9.3 | +16.9 | +0.5 | -29.5 |
| base_q|h10|uncapped|close_t | +16.5 | -18.1 | +41.5 | +20.2 | -18.4 | -24.6 |
| base_q|h10|uncapped|open_t1 | +19.7 | -29.1 | +29.5 | +9.3 | -13.2 | -31.1 |
| base_q|h10|uncapped|close_t1 | +6.2 | -17.5 | +48.8 | +24.8 | -0.4 | -30.1 |
| base_q|h10|cap10|close_t | +13.7 | +1.7 | +5.9 | -0.8 | +1.1 | -14.8 |
| base_q|h10|cap10|open_t1 | +13.8 | -0.7 | +0.3 | -1.6 | +0.3 | -21.2 |
| base_q|h10|cap10|close_t1 | +11.2 | -2.0 | +9.4 | +4.1 | +16.2 | -17.5 |
| base_d|h5|uncapped|close_t | +22.5 | +7.9 | -14.2 | +83.1 | +3.0 | -50.3 |
| base_d|h5|uncapped|open_t1 | +4.8 | -13.8 | -25.2 | +50.6 | +3.8 | -56.6 |
| base_d|h5|uncapped|close_t1 | +18.2 | -2.3 | +48.1 | +101.0 | -24.7 | -57.4 |
| base_d|h5|cap10|close_t | +18.6 | +12.0 | +10.2 | +21.5 | +1.6 | -23.0 |
| base_d|h5|cap10|open_t1 | +14.3 | -1.1 | +1.8 | +18.8 | +6.5 | -26.1 |
| base_d|h5|cap10|close_t1 | +15.5 | +2.0 | +13.6 | +27.0 | +0.0 | -29.1 |
| base_d|h10|uncapped|close_t | +37.3 | +13.6 | +51.2 | +51.8 | +7.3 | -26.2 |
| base_d|h10|uncapped|open_t1 | +47.1 | -2.2 | +37.5 | +31.3 | +13.5 | -31.4 |
| base_d|h10|uncapped|close_t1 | +17.5 | +6.8 | +77.7 | +35.9 | +44.9 | -31.8 |
| base_d|h10|cap10|close_t | +13.4 | +21.4 | +20.4 | +10.8 | +5.9 | -13.0 |
| base_d|h10|cap10|open_t1 | +12.8 | +14.5 | +11.5 | +11.7 | +8.8 | -19.1 |
| base_d|h10|cap10|close_t1 | +4.4 | +12.3 | +18.3 | +14.7 | +19.5 | -10.1 |
| vol_q|h5|uncapped|close_t | +11.8 | -23.6 | -36.9 | +18.7 | -8.9 | -23.3 |
| vol_q|h5|uncapped|open_t1 | -5.0 | -42.8 | -47.1 | +14.2 | +17.2 | -41.8 |
| vol_q|h5|uncapped|close_t1 | +5.8 | -20.1 | -17.6 | +53.1 | -22.0 | -34.9 |
| vol_q|h5|cap10|close_t | +24.9 | -0.1 | -5.1 | +7.7 | -1.1 | -19.4 |
| vol_q|h5|cap10|open_t1 | +17.0 | -13.1 | -11.1 | +8.4 | +7.6 | -23.5 |
| vol_q|h5|cap10|close_t1 | +21.7 | -9.9 | +1.8 | +16.6 | +2.5 | -26.6 |
| vol_q|h10|uncapped|close_t | +23.3 | -0.3 | +3.0 | +18.8 | -7.3 | -12.6 |
| vol_q|h10|uncapped|open_t1 | +26.4 | -8.4 | -8.4 | +6.1 | -11.4 | -20.7 |
| vol_q|h10|uncapped|close_t1 | +3.4 | -3.2 | +4.5 | +28.2 | +10.6 | -14.5 |
| vol_q|h10|cap10|close_t | +18.6 | +11.2 | -1.1 | -0.4 | +1.9 | -8.1 |
| vol_q|h10|cap10|open_t1 | +18.0 | +7.8 | -7.6 | -0.6 | +2.8 | -15.4 |
| vol_q|h10|cap10|close_t1 | +7.4 | +2.9 | -0.5 | +6.1 | +17.8 | -14.5 |
| vol_d|h5|uncapped|close_t | +28.0 | +21.6 | -29.2 | +78.7 | +7.3 | -34.7 |
| vol_d|h5|uncapped|open_t1 | +19.2 | -0.2 | -41.4 | +47.8 | +8.9 | -48.1 |
| vol_d|h5|uncapped|close_t1 | +21.0 | +3.9 | +11.3 | +105.7 | -22.5 | -37.1 |
| vol_d|h5|cap10|close_t | +28.8 | +9.4 | +8.5 | +18.1 | +0.9 | -18.1 |
| vol_d|h5|cap10|open_t1 | +22.1 | -1.3 | -0.6 | +15.8 | +7.0 | -21.9 |
| vol_d|h5|cap10|close_t1 | +21.5 | -6.6 | +10.6 | +25.6 | -2.4 | -21.8 |
| vol_d|h10|uncapped|close_t | +31.7 | +45.8 | +14.9 | +55.3 | +9.1 | +3.8 |
| vol_d|h10|uncapped|open_t1 | +40.8 | +26.1 | -3.0 | +33.4 | +14.9 | -5.5 |
| vol_d|h10|uncapped|close_t1 | -1.1 | +29.8 | +28.4 | +43.3 | +48.0 | -6.6 |
| vol_d|h10|cap10|close_t | +18.9 | +26.9 | +13.2 | +15.5 | +5.6 | -2.5 |
| vol_d|h10|cap10|open_t1 | +18.1 | +18.8 | +4.2 | +15.2 | +7.5 | -8.7 |
| vol_d|h10|cap10|close_t1 | +2.3 | +16.3 | +11.0 | +19.6 | +17.6 | -2.8 |
| sec_q|h5|uncapped|close_t | -7.3 | -17.8 | +8.1 | +10.9 | -17.1 | -22.5 |
| sec_q|h5|uncapped|open_t1 | -28.2 | -33.3 | -0.9 | -0.1 | -5.9 | -36.5 |
| sec_q|h5|uncapped|close_t1 | -7.0 | -28.0 | +19.9 | +31.2 | -37.0 | -48.2 |
| sec_q|h5|cap10|close_t | +6.1 | +2.2 | +4.1 | +9.1 | +1.3 | -16.4 |
| sec_q|h5|cap10|open_t1 | +1.6 | -12.4 | -3.9 | +6.7 | +4.9 | -20.2 |
| sec_q|h5|cap10|close_t1 | +6.6 | -6.4 | +10.0 | +11.0 | -2.4 | -30.0 |
| sec_q|h10|uncapped|close_t | +9.5 | -14.1 | +34.3 | +18.4 | -13.2 | -10.7 |
| sec_q|h10|uncapped|open_t1 | +7.9 | -24.0 | +23.2 | +7.0 | -12.6 | -18.5 |
| sec_q|h10|uncapped|close_t1 | -7.0 | -18.0 | +39.3 | +24.3 | -6.6 | -19.7 |
| sec_q|h10|cap10|close_t | +11.0 | +6.7 | +9.5 | +2.8 | +4.6 | -5.8 |
| sec_q|h10|cap10|open_t1 | +8.9 | +3.0 | +2.4 | +0.1 | +4.7 | -16.3 |
| sec_q|h10|cap10|close_t1 | +6.4 | +0.2 | +10.6 | +3.5 | +15.1 | -12.8 |
| sec_d|h5|uncapped|close_t | +40.7 | +15.9 | +29.6 | +99.6 | -32.5 | -41.9 |
| sec_d|h5|uncapped|open_t1 | +28.2 | -12.1 | +21.8 | +70.7 | -29.0 | -47.7 |
| sec_d|h5|uncapped|close_t1 | +28.8 | -12.0 | +68.9 | +123.3 | -28.6 | -57.6 |
| sec_d|h5|cap10|close_t | +20.4 | +7.8 | +13.0 | +22.9 | +1.9 | -19.4 |
| sec_d|h5|cap10|open_t1 | +15.1 | -0.5 | +8.2 | +21.6 | +5.5 | -23.2 |
| sec_d|h5|cap10|close_t1 | +12.1 | +2.6 | +14.5 | +22.3 | +0.9 | -29.5 |
| sec_d|h10|uncapped|close_t | +60.3 | +14.8 | +98.3 | +55.2 | +0.1 | -39.7 |
| sec_d|h10|uncapped|open_t1 | +70.4 | -1.4 | +92.8 | +43.5 | +3.6 | -43.3 |
| sec_d|h10|uncapped|close_t1 | +42.3 | +19.9 | +101.6 | +58.0 | +20.1 | -48.1 |
| sec_d|h10|cap10|close_t | +19.4 | +14.7 | +17.6 | +14.9 | +1.4 | -13.6 |
| sec_d|h10|cap10|open_t1 | +15.2 | +7.7 | +12.9 | +15.1 | +2.7 | -19.4 |
| sec_d|h10|cap10|close_t1 | +8.6 | +5.8 | +17.8 | +14.9 | +14.2 | -13.3 |
| ex100_q|h5|uncapped|close_t | +43.3 | -24.3 | -10.4 | +17.1 | -32.2 | -45.0 |
| ex100_q|h5|uncapped|open_t1 | +12.7 | -35.6 | -25.7 | +4.1 | -25.2 | -50.2 |
| ex100_q|h5|uncapped|close_t1 | +45.9 | -32.3 | +16.5 | +31.0 | -37.8 | -47.0 |
| ex100_q|h5|cap10|close_t | +11.8 | -4.8 | +3.2 | +2.0 | -7.1 | -24.4 |
| ex100_q|h5|cap10|open_t1 | +4.1 | -12.9 | -3.5 | +2.5 | -0.9 | -24.5 |
| ex100_q|h5|cap10|close_t1 | +7.9 | -9.2 | +10.8 | +10.0 | -3.0 | -27.2 |
| ex100_q|h10|uncapped|close_t | +22.9 | -23.8 | +38.9 | +5.7 | -6.8 | -35.0 |
| ex100_q|h10|uncapped|open_t1 | +24.2 | -27.4 | +25.2 | -5.6 | -13.5 | -43.6 |
| ex100_q|h10|uncapped|close_t1 | +16.0 | -18.9 | +44.7 | +12.7 | +3.5 | -38.0 |
| ex100_q|h10|cap10|close_t | +9.9 | +3.3 | +9.1 | -6.8 | -1.1 | -17.7 |
| ex100_q|h10|cap10|open_t1 | +4.9 | +1.8 | +3.2 | -8.1 | -0.2 | -23.5 |
| ex100_q|h10|cap10|close_t1 | +3.2 | -0.2 | +11.9 | +1.1 | +12.7 | -21.5 |
| ex100_d|h5|uncapped|close_t | +23.5 | -1.8 | -23.3 | +88.2 | -25.5 | -56.1 |
| ex100_d|h5|uncapped|open_t1 | -3.6 | -15.1 | -33.9 | +46.1 | -30.3 | -59.7 |
| ex100_d|h5|uncapped|close_t1 | +11.8 | -7.1 | +34.6 | +107.7 | -36.8 | -57.9 |
| ex100_d|h5|cap10|close_t | +13.9 | +5.4 | +11.1 | +19.2 | -3.9 | -23.7 |
| ex100_d|h5|cap10|open_t1 | +6.9 | -5.3 | +5.4 | +15.8 | +1.1 | -26.7 |
| ex100_d|h5|cap10|close_t1 | +6.9 | -5.3 | +12.8 | +25.3 | -2.2 | -29.0 |
| ex100_d|h10|uncapped|close_t | +35.8 | +10.4 | +20.3 | +51.3 | +3.5 | -36.9 |
| ex100_d|h10|uncapped|open_t1 | +38.6 | -2.8 | +3.3 | +26.5 | +3.9 | -40.1 |
| ex100_d|h10|uncapped|close_t1 | +17.8 | -0.9 | +55.6 | +39.4 | +26.3 | -33.8 |
| ex100_d|h10|cap10|close_t | +7.9 | +16.5 | +17.1 | +9.0 | -2.4 | -15.7 |
| ex100_d|h10|cap10|open_t1 | +4.8 | +8.1 | +9.1 | +7.7 | +0.2 | -20.9 |
| ex100_d|h10|cap10|close_t1 | -3.9 | +9.5 | +13.8 | +13.2 | +11.1 | -16.3 |
| SPY | +28.7 | -18.2 | +26.2 | +24.9 | +17.7 | +9.8 |


### Placebo tests (300 draws)

| Variant | Actual OOS Sharpe | Placebo mean | Placebo 95th pct | p-value |
|---|---|---|---|---|
| base_d|h10|uncapped|close_t1 | 0.67 | -0.35 | 0.36 | 0.013 |
| base_d|h10|uncapped|open_t1 | 0.43 | -0.35 | 0.37 | 0.033 |
| base_d|h5|cap10|close_t1 | 0.03 | -0.50 | 0.20 | 0.116 |
| base_d|h5|cap10|open_t1 | -0.11 | -0.47 | 0.19 | 0.196 |
| base_q|h5|cap10|close_t1 | -0.33 | -0.65 | -0.03 | 0.206 |
| base_q|h5|cap10|open_t1 | -0.69 | -0.64 | -0.06 | 0.585 |
| base_q|h5|uncapped|close_t1 | -0.38 | -0.49 | 0.19 | 0.402 |
| base_q|h5|uncapped|open_t1 | -0.78 | -0.49 | 0.04 | 0.781 |
| ex100_d|h5|cap10|close_t1 | -0.27 | -0.41 | 0.22 | 0.385 |
| ex100_d|h5|cap10|open_t1 | -0.36 | -0.39 | 0.20 | 0.485 |
| sec_d|h10|cap10|close_t1 | 0.39 | -0.43 | 0.20 | 0.010 |
| sec_d|h10|cap10|open_t1 | 0.18 | -0.43 | 0.15 | 0.043 |
| vol_d|h5|cap10|close_t1 | 0.02 | -0.48 | 0.22 | 0.140 |
| vol_d|h5|cap10|open_t1 | -0.02 | -0.46 | 0.17 | 0.173 |


### Event-level drift, all signals

| Signal, entry, hold | IS top | IS bottom | IS top-bottom | OOS top | OOS bottom | OOS top-bottom | OOS n top/bottom |
|---|---|---|---|---|---|---|---|
| base_q|close_t|h5 | +0.17% | -0.05% | +0.22% | +0.22% | +0.15% | +0.07% | 2524/2499 |
| base_q|close_t|h10 | +0.47% | -0.09% | +0.56% | +0.41% | +0.22% | +0.19% | 2522/2496 |
| base_q|open_t1|h5 | +0.15% | -0.02% | +0.17% | +0.10% | +0.08% | +0.01% | 2524/2499 |
| base_q|open_t1|h10 | +0.45% | -0.06% | +0.51% | +0.28% | +0.16% | +0.12% | 2522/2496 |
| base_q|close_t1|h5 | +0.28% | +0.04% | +0.25% | +0.13% | +0.05% | +0.07% | 2524/2496 |
| base_q|close_t1|h10 | +0.46% | +0.07% | +0.40% | +0.31% | +0.16% | +0.15% | 2522/2495 |
| base_d|close_t|h5 | +0.47% | -0.10% | +0.57% | +0.36% | +0.19% | +0.16% | 1303/1298 |
| base_d|close_t|h10 | +0.77% | -0.19% | +0.96% | +0.77% | +0.28% | +0.49% | 1301/1297 |
| base_d|open_t1|h5 | +0.48% | -0.07% | +0.55% | +0.24% | +0.14% | +0.11% | 1303/1298 |
| base_d|open_t1|h10 | +0.78% | -0.17% | +0.95% | +0.66% | +0.23% | +0.43% | 1301/1297 |
| base_d|close_t1|h5 | +0.46% | +0.04% | +0.42% | +0.19% | +0.08% | +0.11% | 1303/1297 |
| base_d|close_t1|h10 | +0.68% | -0.03% | +0.70% | +0.62% | +0.15% | +0.46% | 1301/1296 |
| vol_q|close_t|h5 | +0.12% | -0.16% | +0.28% | +0.17% | +0.07% | +0.10% | 1907/2062 |
| vol_q|close_t|h10 | +0.33% | -0.24% | +0.56% | +0.36% | +0.12% | +0.24% | 1905/2059 |
| vol_q|open_t1|h5 | +0.12% | -0.11% | +0.23% | +0.09% | +0.01% | +0.08% | 1907/2062 |
| vol_q|open_t1|h10 | +0.32% | -0.18% | +0.51% | +0.28% | +0.07% | +0.21% | 1905/2059 |
| vol_q|close_t1|h5 | +0.19% | -0.05% | +0.24% | +0.06% | +0.00% | +0.06% | 1907/2059 |
| vol_q|close_t1|h10 | +0.35% | -0.07% | +0.42% | +0.27% | +0.05% | +0.22% | 1905/2058 |
| sec_q|close_t|h5 | +0.28% | -0.07% | +0.35% | +0.25% | +0.10% | +0.16% | 2538/2449 |
| sec_q|close_t|h10 | +0.52% | -0.12% | +0.64% | +0.43% | +0.20% | +0.23% | 2536/2447 |
| sec_q|open_t1|h5 | +0.24% | -0.07% | +0.31% | +0.09% | +0.03% | +0.07% | 2538/2449 |
| sec_q|open_t1|h10 | +0.48% | -0.12% | +0.61% | +0.27% | +0.13% | +0.14% | 2536/2447 |
| sec_q|close_t1|h5 | +0.31% | -0.03% | +0.34% | +0.10% | +0.05% | +0.05% | 2538/2447 |
| sec_q|close_t1|h10 | +0.43% | +0.01% | +0.42% | +0.34% | +0.18% | +0.16% | 2536/2447 |
| ex100_q|close_t|h5 | +0.09% | +0.00% | +0.08% | +0.14% | +0.23% | -0.09% | 2011/1985 |
| ex100_q|close_t|h10 | +0.35% | -0.07% | +0.42% | +0.30% | +0.32% | -0.03% | 2010/1983 |
| ex100_q|open_t1|h5 | +0.06% | +0.02% | +0.04% | +0.03% | +0.16% | -0.14% | 2011/1985 |
| ex100_q|open_t1|h10 | +0.32% | -0.06% | +0.38% | +0.18% | +0.25% | -0.07% | 2010/1983 |
| ex100_q|close_t1|h5 | +0.24% | +0.05% | +0.20% | +0.09% | +0.10% | -0.01% | 2011/1983 |
| ex100_q|close_t1|h10 | +0.46% | +0.04% | +0.41% | +0.29% | +0.22% | +0.07% | 2010/1982 |
