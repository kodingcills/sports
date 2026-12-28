# Hourly Crypto Microstructure Falsification: BTC-to-Alt Lead-Lag, UTC Sessions/Weekends, Intraday Cross-Sectional Momentum/Reversal

**Verdict: NO-GO.** Across 139 pre-registered sleeves on Binance USDT-M perpetual 1h klines, **zero** sleeves clear held-out OOS (2023-01-01 to 2026-12-25) Sharpe CI > 0 with Benjamini-Hochberg q < 0.05 at the primary 10 bps/side. The smallest OOS q is **1.000** and the smallest OOS one-sided p is **0.240**. At 10 bps/side only 5 of 139 sleeves have a positive OOS Sharpe, and all 5 are low-turnover BTC/ETH/alt weekend or weekday long-only calendars whose CIs span zero and which **trail buy-and-hold** of the same asset. No sleeve passed, so the conditional robustness battery (drop top-5 coins, 1h delayed execution) was not triggered; the universe is already the US-accessible majors list, and IS results are reported for every sleeve.

$0 live capital, $0 BigQuery, $0 paid APIs.

- Script: `research/crypto_hourly_microstructure_falsification.py`
- Rerun: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_hourly_microstructure_falsification.py` (writes `data/spl133/results.json`)

## 1. Data

- `data/spl116/hourly_snap.parquet` is **not** a full hourly series: its downloader keeps only 1h bars starting at 00, 01, 04 and 08 UTC. `data/spl112/hourly/*_1h_snap.csv` keeps only 00, 01, 02, 04 and 08 UTC. `data/spl108`, `data/spl119` and `data/spl123` hold daily data only. No full hourly klines were cached.
- Fallback allowed by the brief: compact 1h klines for the 20 US-accessible majors (`BTC ETH SOL BNB XRP ADA DOGE AVAX LINK LTC BCH DOT UNI AAVE ATOM NEAR ARB OP SUI APT`, USDT-M perps) were pulled from the free public `data.binance.vision` archive, 2020-11-01 through 2026-12-27 23:00 UTC, 1,004,617 bars. Stored as a delta-encoded wide parquet `data/spl133/hourly_1h_wide_delta.parquet` (3.9 MB; `data/spl133/` is 4.1 MB total, under the 10 MB cap). Prices are stored as exact 1e-8 integers and reconstruct exactly.
- Integrity: hourly close of the 23:00 bar equals the cached `data/spl116/daily.parquet` daily close on 41,845 of 41,845 coin-days, and the 00:00 hourly open equals the daily open on 41,841 of 41,841. Four coins (LTC, NEAR, SOL, XRP) have two exchange gaps in Feb-Mar 2022 (IS only; 73h and 49h). The return across a gap is assigned to the bar before the gap.
- `open(t+1)` is **not** exactly `close(t)`: only 43% of contiguous bars match exactly; the median absolute difference is 0.17 bp and the mean 0.84 bp. Execution uses the actual next-bar open.
- Dollar volume for the causal universe comes from `data/spl116/daily.parquet` quote volume.
- Consequence of the data limit: the full survivorship-free Top-30/Top-50 universe (including delisted coins) could not be ranked hourly, because full hourly bars for the other ~900 symbols are not on disk. The tested universe is the fixed 20-major list, filtered causally (listed, bar present, trailing-30d dollar volume from completed prior days available). Eligible count averages 16.0 (2021), 16.6 (2022), 19.3 (2023) and 20.0 (2024-2026). Top-30 therefore means "all eligible majors". These majors are exactly the US-accessible subset the brief asks to check, and they are the most liquid, lowest-cost perps, so a failure here is not explained by small-coin execution costs.

## 2. Design

- Periods: in-sample 2021-01-01 to 2022-12-31; **held-out OOS 2023-01-01 to 2026-12-25**; post-spot-BTC-ETF sub-period 2024-01-11 to 2026-12-25. The last scored bar is 2026-12-25 23:00 UTC, exiting at the 2026-12-26 00:00 open.
- Execution: a signal computed at the close of hour t is executed at the open of hour t+1. Session calendars are known in advance, so the position is set at the session-start open.
- Costs: 0 (gross), 5 and 10 bps per side on every unit of traded notional, including weight drift between rebalances and final liquidation. **Primary = 10 bps/side.** Returns are price-only; perpetual funding is not charged (see limitations).
- Statistics: hourly net returns are compounded into daily UTC returns. Sharpe is annualized with sqrt(365) on raw daily returns. 95% CIs are from a 20-day circular block bootstrap (2,000 draws). One-sided p-values for mean > 0 use the centered bootstrap. BH-FDR is applied across all 139 sleeves, separately for OOS and for the ETF sub-period.
- Exposure conventions: directional lead-lag = 100% in the alt basket (or the 5 residual picks). BTC-hedged lead-lag = 50% alt leg / 50% BTC leg (gross 1). Cross-sectional = +50% long top-5 / -50% short bottom-5 (gross 1). Session long-only = 100% during the window, flat otherwise. Session long/short = +100% in the window, -100% outside it.

### Pre-registered sleeves (139)

1. **BTC-to-alt lead-lag (72).** BTC trailing 1h or 2h return beyond +/-1% or +/-2% (symmetric up/down), hold 1h, 2h or 4h. Continuation (long alts after a BTC pump, short after a dump) and reversal; each directional and BTC-hedged. Residual-laggard variant: trailing-30d hourly beta to BTC; after a BTC pump, long the 5 alts with the lowest residual (alt return - beta x BTC return); after a BTC dump, short the 5 alts with the highest residual; directional and BTC-hedged. Alt basket = eligible majors excluding BTC, equal weight. A new signal while in a position refreshes the position and restarts the hold clock. Events over the full sample: 4,338 (1h lookback, 1%), 894 (1h, 2%), 8,167 (2h, 1%), 2,248 (2h, 2%).
2. **UTC sessions and weekends (27).** BTC, ETH, and the equal-weight alt basket x {US equity hours 13:00-20:00 UTC Mon-Fri, Asia 00:00-08:00 UTC, Europe 08:00-13:00 UTC} x {long-only, long-session/short-rest}, plus {weekend long-only (Fri 21:00 to Sun 21:00 UTC), weekday long-only (Sun 21:00 to Fri 21:00 UTC), long weekend/short weekday}.
3. **Intraday cross-sectional (40).** Rebalance every 1h, 4h, 8h, 12h (aligned to 00:00 UTC) x trailing 1h, 4h, 8h, 12h, 24h return x momentum (long top-5 / short bottom-5) and reversal.

## 3. Benchmarks (buy-and-hold, price-only)

| Asset | IS Sharpe | OOS Sharpe | OOS CAGR | OOS MaxDD | ETF-period Sharpe | ETF-period CAGR |
|---|---|---|---|---|---|---|
| BTC | -0.02 | 0.82 | +31.9% | -65.4% | 0.29 | +2.3% |
| ETH | 0.74 | 0.43 | +7.4% | -72.5% | 0.09 | -15.2% |
| Alt basket (equal weight, ex-BTC) | 1.06 | 0.37 | +2.3% | -82.1% | -0.03 | -23.8% |

## 4. Results

### 4.1 Family summary (OOS 2023-01-01 to 2026-12-25)

| Family | Sleeves | Gross Sharpe > 0 | 5 bp Sharpe > 0 | 10 bp Sharpe > 0 | Best gross Sharpe | Best 10 bp Sharpe | Min OOS p (10 bp) |
|---|---|---|---|---|---|---|---|
| BTC-to-alt lead-lag | 72 | 30 | 4 | 0 | 0.96 (2h lookback, 2% threshold, 4h hold, reversal, BTC-hedged) | -0.25 (same, directional) | 1.000 |
| Sessions / weekends | 27 | 16 | 6 | 5 | 1.20 (BTC Europe hours long-only) | 0.33 (BTC weekday long-only) | 0.240 |
| Cross-sectional | 40 | 20 | 0 | 0 | 1.63 (12h rebalance, 8h lookback, momentum) | -3.03 (12h rebalance, 24h lookback, momentum) | 1.000 |

### 4.2 BTC-to-alt lead-lag

- There is no exploitable lagged catch-up. Gross OOS Sharpes sit between about -0.95 and +0.96, and the gross fee break-even is at most about 7.6 bps/side (2h lookback, 2% threshold, 4h hold, reversal, directional), below the 10 bp retail taker cost and barely above 5 bp.
- The best 10 bp OOS sleeve is `LL_btc2h_thr2_hold4h_REV_DIR`: Sharpe -0.25 [-1.07, 0.70], CAGR -10.1%. At 5 bp it is +0.23, and gross +0.70, but its IS gross Sharpe is 0.86 and IS 10 bp is -0.39.
- The 1% threshold fires thousands of times, so turnover is 2-4x per day and 10 bp/side drives lead-lag 10 bp OOS CAGRs down to between -6% and -83%/yr.
- BTC-hedged versions are worse than their directional counterparts at 10 bp in 36 of 36 pairs, because the hedge adds a second traded leg without adding gross return.
- The residual-laggard sleeves behave like the plain basket sleeves and do not improve on them.

### 4.3 UTC sessions and weekends

Gross mean hourly return by session (bps per hour):

| Asset | Period | Asia 00-08 | Europe 08-13 | US 13-20 | Late 20-24 | Weekend / hr | Weekday / hr |
|---|---|---|---|---|---|---|---|
| BTC | IS 2021-22 | -0.28 | 0.29 | -0.71 | 1.48 | 0.22 | -0.08 |
| BTC | OOS 2023-26 | 0.05 | 1.20 | -0.16 | 1.32 | 0.55 | 0.40 |
| BTC | ETF 2024-26 | -0.04 | 0.96 | -0.62 | 0.91 | 0.26 | 0.12 |
| ETH | IS | -0.36 | 0.31 | 1.57 | 2.58 | 1.43 | 0.59 |
| ETH | OOS | 0.43 | 0.93 | -0.94 | 1.41 | 0.58 | 0.18 |
| ETH | ETF | 0.32 | 0.89 | -1.55 | 1.33 | 0.43 | -0.09 |
| Alt basket | IS | 1.96 | -0.22 | 1.03 | 2.32 | 1.72 | 1.12 |
| Alt basket | OOS | 0.54 | 0.23 | -0.84 | 2.01 | 0.55 | 0.22 |
| Alt basket | ETF | 0.36 | -0.02 | -1.15 | 1.34 | 0.09 | -0.03 |

- **A gross pattern exists but is not stable and is not tradable.** OOS, BTC's best hours are Europe (08-13 UTC) and late UTC (20-24), and US hours are flat to negative. But in-sample, ETH and alts earned most in US hours, the opposite of OOS. The pattern flipped between periods.
- BTC Europe-hours long-only has the best gross OOS Sharpe of the family, 1.20, and beats BTC buy-and-hold gross by +0.38. At 5 bp/side it falls to -0.79 (-14.9%/yr) and at 10 bp to **-2.78 [-3.72, -1.89]**, -41.0%/yr, because it trades twice a day.
- Every intraday session sleeve (US, Asia, Europe; long-only or long/short; 18 sleeves) is negative at 10 bp OOS, with Sharpe between -4.20 and -1.65.
- Weekend/weekday long-only sleeves trade only twice a week, so costs hurt less. Best 10 bp OOS: BTC weekday long-only **0.33 [-0.72, 1.35]**, CAGR +5.1%, but it trails BTC buy-and-hold (Sharpe 0.82) by -0.49, has IS Sharpe -0.22, and loses in 2025 (-22%) and 2026 (-46%). BTC weekend long-only is 0.19 [-0.81, 0.97], +1.8%/yr, vs-BH -0.63. In the ETF sub-period every weekend/weekday sleeve is negative or ~0 at 10 bp except ETH weekend long-only at 0.01.

| Sleeve | OOS gross Sharpe | OOS 5bp | OOS 10bp | Sharpe - BH (gross / 5bp / 10bp), OOS | ETF gross | ETF 10bp | Sharpe - BH 10bp, ETF | OOS years 10bp 2023/24/25/26 |
|---|---|---|---|---|---|---|---|---|
| SESS_BTC_US_LO | -0.32 | -1.17 | -2.02 | -1.14 / -1.99 / -2.84 | -0.57 | -2.24 | -2.53 | -42% / -37% / -56% / -56% |
| SESS_BTC_US_LS | -1.20 | -2.32 | -3.43 | -2.02 / -3.14 / -4.25 | -0.98 | -3.14 | -3.42 | -89% / -86% / -82% / -72% |
| SESS_BTC_ASIA_LO | 0.05 | -1.60 | -3.25 | -0.77 / -2.42 / -4.07 | -0.06 | -3.19 | -3.47 | -48% / -40% / -56% / -63% |
| SESS_BTC_ASIA_LS | -0.83 | -2.51 | -4.20 | -1.64 / -3.33 / -5.02 | -0.38 | -3.67 | -3.96 | -91% / -87% / -82% / -80% |
| SESS_BTC_EU_LO | 1.20 | -0.79 | -2.78 | 0.38 / -1.61 / -3.60 | 0.94 | -2.93 | -3.22 | -29% / -36% / -48% / -48% |
| SESS_BTC_EU_LS | 0.11 | -1.48 | -3.08 | -0.71 / -2.30 / -3.90 | 0.44 | -2.69 | -2.98 | -84% / -86% / -77% / -63% |
| SESS_BTC_WKND_LO | 0.85 | 0.52 | 0.19 | 0.03 / -0.30 / -0.63 | 0.37 | -0.25 | -0.54 | +27% / +0% / -2% / -14% |
| SESS_BTC_WKDY_LO | 0.57 | 0.45 | 0.33 | -0.25 / -0.37 / -0.49 | 0.17 | -0.06 | -0.35 | +64% / +79% / -22% / -46% |
| SESS_BTC_WKND_LS | -0.25 | -0.52 | -0.79 | -1.07 / -1.34 / -1.61 | -0.02 | -0.56 | -0.85 | -48% / -66% / -18% / +5% |
| SESS_ETH_US_LO | -0.77 | -1.44 | -2.10 | -1.19 / -1.86 / -2.53 | -1.06 | -2.30 | -2.39 | -41% / -67% / -72% / -50% |
| SESS_ETH_US_LS | -1.40 | -2.27 | -3.14 | -1.82 / -2.70 / -3.57 | -1.41 | -3.02 | -3.11 | -85% / -94% / -94% / -64% |
| SESS_ETH_ASIA_LO | 0.40 | -0.83 | -2.05 | -0.03 / -1.25 / -2.48 | 0.27 | -1.99 | -2.08 | -42% / -30% / -51% / -63% |
| SESS_ETH_ASIA_LS | -0.02 | -1.26 | -2.49 | -0.45 / -1.68 / -2.92 | 0.21 | -2.11 | -2.20 | -85% / -77% / -83% / -81% |
| SESS_ETH_EU_LO | 0.73 | -0.85 | -2.42 | 0.31 / -1.27 / -2.85 | 0.65 | -2.30 | -2.39 | -39% / -39% / -47% / -51% |
| SESS_ETH_EU_LS | 0.13 | -1.09 | -2.31 | -0.29 / -1.51 / -2.74 | 0.42 | -1.87 | -1.96 | -85% / -83% / -82% / -68% |
| SESS_ETH_WKND_LO | 0.58 | 0.37 | 0.16 | 0.16 / -0.05 / -0.26 | 0.40 | 0.01 | -0.08 | +15% / +16% / -5% / -19% |
| SESS_ETH_WKDY_LO | 0.21 | 0.12 | 0.03 | -0.21 / -0.30 / -0.39 | -0.08 | -0.24 | -0.33 | +34% / +2% / -24% / -47% |
| SESS_ETH_WKND_LS | 0.06 | -0.15 | -0.37 | -0.37 / -0.58 / -0.79 | 0.26 | -0.15 | -0.24 | -44% / -39% / -39% / -11% |
| SESS_ALT_US_LO | -0.61 | -1.26 | -1.91 | -0.98 / -1.63 / -2.28 | -0.73 | -1.97 | -1.95 | -52% / -59% / -62% / -56% |
| SESS_ALT_US_LS | -1.10 | -1.89 | -2.68 | -1.47 / -2.26 / -3.05 | -0.83 | -2.33 | -2.30 | -93% / -94% / -82% / -73% |
| SESS_ALT_ASIA_LO | 0.41 | -0.62 | -1.65 | 0.03 / -1.00 / -2.03 | 0.25 | -1.74 | -1.72 | -35% / -22% / -60% / -64% |
| SESS_ALT_ASIA_LS | 0.03 | -1.07 | -2.17 | -0.34 / -1.44 / -2.55 | 0.26 | -1.88 | -1.85 | -87% / -78% / -81% / -82% |
| SESS_ALT_EU_LO | 0.15 | -1.22 | -2.59 | -0.23 / -1.59 / -2.96 | -0.02 | -2.66 | -2.63 | -39% / -60% / -55% / -50% |
| SESS_ALT_EU_LS | -0.27 | -1.36 | -2.44 | -0.65 / -1.73 / -2.82 | -0.01 | -2.08 | -2.05 | -89% / -95% / -79% / -68% |
| SESS_ALT_WKND_LO | 0.44 | 0.25 | 0.06 | 0.06 / -0.12 / -0.31 | 0.05 | -0.30 | -0.27 | +44% / +25% / -29% / -29% |
| SESS_ALT_WKDY_LO | 0.19 | 0.09 | -0.02 | -0.18 / -0.29 / -0.39 | -0.07 | -0.27 | -0.25 | +32% / +7% / -44% / -41% |
| SESS_ALT_WKND_LS | -0.06 | -0.27 | -0.49 | -0.43 / -0.65 / -0.87 | 0.01 | -0.41 | -0.39 | -40% / -48% / -44% / -34% |

### 4.4 Intraday cross-sectional momentum / reversal

- **A raw gross effect exists and fees crush it.** Gross OOS, momentum beats reversal in 18 of 20 matched cells: the best is 12h rebalance / 8h lookback momentum, gross Sharpe **1.63**, CAGR +37.4%, MaxDD -17.0%, and 2.11 in the ETF sub-period. Its gross IS Sharpe is only -0.14, so the gross effect is itself OOS-only.
- Its fee break-even is **3.04 bps/side**. At 5 bp it is -1.05 (-21.4%/yr); at 10 bp it is **-3.71 [-4.84, -2.51]**, -55.1%/yr.
- No cross-sectional sleeve has a positive Sharpe at even 5 bp/side. Hourly rebalancing turns over 8-35x per day and loses essentially everything (-94% to -100%/yr at 10 bp).

## 5. Verdict

**NO-GO.** At realistic retail taker cost (10 bps/side), none of the 139 pre-registered hourly sleeves has an OOS Sharpe distinguishable from zero after BH correction, and none beats simply holding BTC. Where a gross hourly effect shows up (cross-sectional momentum at 8-12h horizons, BTC Europe-hours drift), its fee break-even is about 3 bps/side or the pattern flips sign between IS and OOS, and it is negative at 5 bps/side. The weekend/weekday calendars survive costs only because they rarely trade, and they are just partial buy-and-hold with lower Sharpe.

## 6. Limitations and unanswered questions

- Full-universe hourly Top-30/Top-50 including delisted coins was not testable without downloading ~900 symbols of hourly bars. The 20 majors are the cheapest-to-trade subset, so this is unlikely to rescue a taker strategy, but maker-fee (about 2 bps/side) cross-sectional momentum on a broader hourly universe is untested.
- Funding payments are not charged. Funding on these majors averages under 1 bp per 8h, small relative to 10 bp/side fees, but it would slightly change hedged and long/short sleeves.
- Maker execution, queue position and intraday bid-ask spreads are not modeled. The 5 bp/side case stands in for maker-ish/VIP fees.
- Lead-lag uses a refresh rule for overlapping signals; a tranche-averaging implementation was not separately tested.

## 7. All sleeves

| Sleeve | IS Sharpe 10bp | OOS gross | OOS 5bp | OOS 10bp [95% CI] | BH q | ETF-period 10bp | OOS CAGR 10bp | MaxDD 10bp | Turnover/day | Break-even bps/side |
|---|---|---|---|---|---|---|---|---|---|---|
| LL_btc1h_thr1_hold1h_CONT_DIR | -3.97 | -0.29 | -1.84 | -3.30 [-4.21, -2.42] | 1.000 | -3.03 | -59.3% | -97.3% | 2.18 | -0.78 |
| LL_btc1h_thr1_hold1h_CONT_MNvsBTC | -11.13 | 0.28 | -4.33 | -7.79 [-9.21, -6.41] | 1.000 | -7.65 | -54.0% | -95.5% | 2.18 | 0.29 |
| LL_btc1h_thr1_hold1h_REV_DIR | -3.99 | 0.20 | -1.37 | -2.93 [-3.81, -2.08] | 1.000 | -3.25 | -53.9% | -95.5% | 2.18 | 0.78 |
| LL_btc1h_thr1_hold1h_REV_MNvsBTC | -9.82 | -0.29 | -4.83 | -8.18 [-9.34, -7.02] | 1.000 | -8.11 | -56.1% | -96.2% | 2.18 | -0.29 |
| LL_btc1h_thr1_hold1h_RESIDLAG_DIR | -3.29 | -0.46 | -2.17 | -3.77 [-4.68, -2.98] | 1.000 | -3.68 | -63.0% | -98.3% | 2.33 | -1.21 |
| LL_btc1h_thr1_hold1h_RESIDLAG_MNvsBTC | -9.77 | 0.02 | -4.68 | -8.06 [-9.05, -7.09] | 1.000 | -8.17 | -56.2% | -96.3% | 2.25 | 0.03 |
| LL_btc1h_thr1_hold2h_CONT_DIR | -3.77 | -0.12 | -1.30 | -2.44 [-3.36, -1.58] | 1.000 | -2.44 | -56.8% | -96.7% | 2.06 | -0.38 |
| LL_btc1h_thr1_hold2h_CONT_MNvsBTC | -9.74 | -0.27 | -3.93 | -6.91 [-8.01, -5.81] | 1.000 | -6.90 | -54.2% | -95.6% | 2.05 | -0.35 |
| LL_btc1h_thr1_hold2h_REV_DIR | -1.95 | 0.06 | -1.13 | -2.32 [-3.14, -1.39] | 1.000 | -2.37 | -54.2% | -95.6% | 2.05 | 0.38 |
| LL_btc1h_thr1_hold2h_REV_MNvsBTC | -6.67 | 0.26 | -3.49 | -6.68 [-7.66, -5.63] | 1.000 | -6.61 | -51.7% | -94.5% | 2.05 | 0.35 |
| LL_btc1h_thr1_hold2h_RESIDLAG_DIR | -3.45 | -0.19 | -1.54 | -2.84 [-3.72, -2.14] | 1.000 | -3.01 | -61.1% | -97.9% | 2.30 | -0.54 |
| LL_btc1h_thr1_hold2h_RESIDLAG_MNvsBTC | -9.01 | -0.35 | -4.12 | -7.09 [-8.03, -6.33] | 1.000 | -7.33 | -56.6% | -96.5% | 2.17 | -0.43 |
| LL_btc1h_thr1_hold4h_CONT_DIR | -2.74 | -0.40 | -1.31 | -2.18 [-3.00, -1.37] | 1.000 | -2.21 | -60.9% | -97.8% | 1.94 | -2.10 |
| LL_btc1h_thr1_hold4h_CONT_MNvsBTC | -7.58 | -0.43 | -3.37 | -5.93 [-6.91, -5.05] | 1.000 | -6.02 | -53.2% | -95.2% | 1.93 | -0.68 |
| LL_btc1h_thr1_hold4h_REV_DIR | -1.50 | 0.36 | -0.54 | -1.46 [-2.29, -0.59] | 1.000 | -1.42 | -47.2% | -92.3% | 1.93 | 2.11 |
| LL_btc1h_thr1_hold4h_REV_MNvsBTC | -5.27 | 0.41 | -2.62 | -5.42 [-6.27, -4.42] | 1.000 | -5.34 | -48.5% | -92.9% | 1.93 | 0.68 |
| LL_btc1h_thr1_hold4h_RESIDLAG_DIR | -2.62 | -0.53 | -1.59 | -2.62 [-3.36, -1.87] | 1.000 | -2.75 | -67.0% | -99.0% | 2.27 | -2.38 |
| LL_btc1h_thr1_hold4h_RESIDLAG_MNvsBTC | -7.04 | -0.59 | -3.55 | -6.09 [-6.94, -5.45] | 1.000 | -6.37 | -57.1% | -96.7% | 2.10 | -0.94 |
| LL_btc1h_thr2_hold1h_CONT_DIR | -2.05 | 0.20 | -0.30 | -0.80 [-2.26, 0.12] | 1.000 | -0.67 | -11.8% | -43.4% | 0.39 | 2.18 |
| LL_btc1h_thr2_hold1h_CONT_MNvsBTC | -5.48 | 0.32 | -1.15 | -2.45 [-4.18, -1.10] | 1.000 | -2.53 | -12.2% | -40.8% | 0.39 | 1.08 |
| LL_btc1h_thr2_hold1h_REV_DIR | -1.16 | -0.24 | -0.74 | -1.23 [-1.83, -0.37] | 1.000 | -1.37 | -17.2% | -53.3% | 0.39 | -2.19 |
| LL_btc1h_thr2_hold1h_REV_MNvsBTC | -4.29 | -0.33 | -1.77 | -3.00 [-3.99, -2.33] | 1.000 | -2.78 | -14.8% | -47.4% | 0.39 | -1.08 |
| LL_btc1h_thr2_hold1h_RESIDLAG_DIR | -1.45 | 0.13 | -0.41 | -0.95 [-2.26, -0.04] | 1.000 | -1.07 | -13.2% | -48.9% | 0.41 | 1.40 |
| LL_btc1h_thr2_hold1h_RESIDLAG_MNvsBTC | -4.36 | 0.22 | -1.31 | -2.62 [-3.82, -1.56] | 1.000 | -3.08 | -12.9% | -43.9% | 0.40 | 0.70 |
| LL_btc1h_thr2_hold2h_CONT_DIR | -1.26 | 0.52 | 0.10 | -0.31 [-1.46, 0.59] | 1.000 | -0.36 | -6.4% | -31.5% | 0.38 | 6.63 |
| LL_btc1h_thr2_hold2h_CONT_MNvsBTC | -4.20 | 0.25 | -1.01 | -2.16 [-3.67, -0.90] | 1.000 | -2.28 | -11.9% | -40.1% | 0.38 | 1.00 |
| LL_btc1h_thr2_hold2h_REV_DIR | -1.21 | -0.58 | -0.99 | -1.39 [-2.17, -0.46] | 1.000 | -1.42 | -22.1% | -63.1% | 0.38 | -6.65 |
| LL_btc1h_thr2_hold2h_REV_MNvsBTC | -3.32 | -0.26 | -1.50 | -2.62 [-3.49, -1.90] | 1.000 | -2.53 | -14.3% | -46.0% | 0.38 | -1.00 |
| LL_btc1h_thr2_hold2h_RESIDLAG_DIR | -0.45 | 0.61 | 0.16 | -0.30 [-1.46, 0.61] | 1.000 | -0.54 | -6.0% | -36.9% | 0.41 | 7.09 |
| LL_btc1h_thr2_hold2h_RESIDLAG_MNvsBTC | -2.83 | 0.38 | -0.95 | -2.17 [-3.34, -1.06] | 1.000 | -2.64 | -11.7% | -41.5% | 0.39 | 1.43 |
| LL_btc1h_thr2_hold4h_CONT_DIR | -1.16 | 0.21 | -0.12 | -0.45 [-1.52, 0.46] | 1.000 | -0.35 | -10.7% | -50.0% | 0.37 | 3.66 |
| LL_btc1h_thr2_hold4h_CONT_MNvsBTC | -2.77 | -0.28 | -1.33 | -2.28 [-3.42, -1.21] | 1.000 | -2.39 | -14.3% | -47.1% | 0.37 | -1.23 |
| LL_btc1h_thr2_hold4h_REV_DIR | -0.64 | -0.28 | -0.61 | -0.94 [-1.75, 0.04] | 1.000 | -1.04 | -19.1% | -58.7% | 0.37 | -3.69 |
| LL_btc1h_thr2_hold4h_REV_MNvsBTC | -2.29 | 0.25 | -0.83 | -1.89 [-2.61, -1.15] | 1.000 | -1.98 | -11.4% | -38.6% | 0.37 | 1.23 |
| LL_btc1h_thr2_hold4h_RESIDLAG_DIR | -0.42 | 0.35 | -0.02 | -0.38 [-1.34, 0.47] | 1.000 | -0.42 | -9.4% | -46.7% | 0.41 | 5.25 |
| LL_btc1h_thr2_hold4h_RESIDLAG_MNvsBTC | -1.56 | -0.04 | -1.11 | -2.08 [-3.06, -1.23] | 1.000 | -2.48 | -13.6% | -47.4% | 0.39 | -0.15 |
| LL_btc2h_thr1_hold1h_CONT_DIR | -5.96 | -0.56 | -2.29 | -3.93 [-5.07, -2.89] | 1.000 | -3.74 | -74.4% | -99.6% | 3.10 | -1.50 |
| LL_btc2h_thr1_hold1h_CONT_MNvsBTC | -13.90 | -0.95 | -6.29 | -10.27 [-11.67, -8.86] | 1.000 | -10.22 | -70.7% | -99.3% | 3.09 | -0.82 |
| LL_btc2h_thr1_hold1h_REV_DIR | -2.88 | 0.50 | -1.27 | -3.05 [-3.87, -2.02] | 1.000 | -3.25 | -63.9% | -98.3% | 3.09 | 1.51 |
| LL_btc2h_thr1_hold1h_REV_MNvsBTC | -9.51 | 0.93 | -4.75 | -9.42 [-10.71, -8.18] | 1.000 | -9.47 | -64.7% | -98.4% | 3.09 | 0.82 |
| LL_btc2h_thr1_hold1h_RESIDLAG_DIR | -6.26 | -0.45 | -2.68 | -4.81 [-5.93, -3.81] | 1.000 | -4.75 | -80.9% | -99.9% | 3.98 | -0.94 |
| LL_btc2h_thr1_hold1h_RESIDLAG_MNvsBTC | -13.47 | -0.75 | -6.54 | -10.71 [-11.79, -9.64] | 1.000 | -10.84 | -74.7% | -99.6% | 3.53 | -0.59 |
| LL_btc2h_thr1_hold2h_CONT_DIR | -4.51 | -0.44 | -1.77 | -3.05 [-4.23, -1.99] | 1.000 | -2.80 | -73.8% | -99.5% | 2.98 | -1.57 |
| LL_btc2h_thr1_hold2h_CONT_MNvsBTC | -11.13 | -0.95 | -5.29 | -8.84 [-10.30, -7.42] | 1.000 | -8.53 | -70.0% | -99.2% | 2.97 | -1.03 |
| LL_btc2h_thr1_hold2h_REV_DIR | -1.64 | 0.42 | -0.96 | -2.37 [-3.43, -1.37] | 1.000 | -2.58 | -63.1% | -98.1% | 2.97 | 1.58 |
| LL_btc2h_thr1_hold2h_REV_MNvsBTC | -7.40 | 0.94 | -3.65 | -7.77 [-9.06, -6.53] | 1.000 | -7.91 | -62.5% | -98.0% | 2.97 | 1.03 |
| LL_btc2h_thr1_hold2h_RESIDLAG_DIR | -4.75 | -0.44 | -2.22 | -3.94 [-5.11, -2.94] | 1.000 | -3.77 | -81.7% | -99.9% | 3.96 | -1.19 |
| LL_btc2h_thr1_hold2h_RESIDLAG_MNvsBTC | -10.36 | -0.91 | -5.71 | -9.50 [-10.73, -8.21] | 1.000 | -9.33 | -74.9% | -99.6% | 3.46 | -0.88 |
| LL_btc2h_thr1_hold4h_CONT_DIR | -4.13 | -0.57 | -1.64 | -2.68 [-3.84, -1.57] | 1.000 | -2.40 | -74.0% | -99.6% | 2.72 | -2.46 |
| LL_btc2h_thr1_hold4h_CONT_MNvsBTC | -9.28 | -0.71 | -4.27 | -7.40 [-8.71, -6.06] | 1.000 | -7.07 | -66.3% | -98.7% | 2.70 | -0.94 |
| LL_btc2h_thr1_hold4h_REV_DIR | -0.74 | 0.52 | -0.59 | -1.71 [-2.86, -0.61] | 1.000 | -1.99 | -57.5% | -96.9% | 2.70 | 2.47 |
| LL_btc2h_thr1_hold4h_REV_MNvsBTC | -5.80 | 0.68 | -3.00 | -6.47 [-7.60, -5.29] | 1.000 | -6.83 | -59.5% | -97.3% | 2.70 | 0.94 |
| LL_btc2h_thr1_hold4h_RESIDLAG_DIR | -4.24 | -0.48 | -2.01 | -3.50 [-4.55, -2.45] | 1.000 | -3.27 | -82.6% | -99.9% | 3.88 | -1.50 |
| LL_btc2h_thr1_hold4h_RESIDLAG_MNvsBTC | -8.29 | -0.55 | -4.56 | -8.01 [-9.14, -6.93] | 1.000 | -7.82 | -72.4% | -99.4% | 3.29 | -0.64 |
| LL_btc2h_thr2_hold1h_CONT_DIR | -3.04 | -0.73 | -1.50 | -2.23 [-3.37, -1.20] | 1.000 | -2.53 | -34.6% | -82.5% | 0.77 | -4.41 |
| LL_btc2h_thr2_hold1h_CONT_MNvsBTC | -7.60 | -0.34 | -2.54 | -4.40 [-5.87, -2.94] | 1.000 | -4.50 | -26.1% | -70.1% | 0.77 | -0.73 |
| LL_btc2h_thr2_hold1h_REV_DIR | -1.16 | 0.67 | -0.12 | -0.91 [-1.73, 0.10] | 1.000 | -0.76 | -16.2% | -50.5% | 0.76 | 4.43 |
| LL_btc2h_thr2_hold1h_REV_MNvsBTC | -5.23 | 0.33 | -1.92 | -3.87 [-4.88, -2.96] | 1.000 | -3.91 | -23.0% | -64.7% | 0.77 | 0.73 |
| LL_btc2h_thr2_hold1h_RESIDLAG_DIR | -2.57 | -0.49 | -1.40 | -2.27 [-3.36, -1.34] | 1.000 | -2.84 | -35.6% | -84.2% | 0.92 | -2.53 |
| LL_btc2h_thr2_hold1h_RESIDLAG_MNvsBTC | -6.65 | -0.02 | -2.39 | -4.38 [-5.57, -3.18] | 1.000 | -4.84 | -26.7% | -71.6% | 0.84 | -0.03 |
| LL_btc2h_thr2_hold2h_CONT_DIR | -2.45 | -0.67 | -1.28 | -1.86 [-2.82, -0.92] | 1.000 | -2.03 | -36.0% | -85.0% | 0.75 | -5.24 |
| LL_btc2h_thr2_hold2h_CONT_MNvsBTC | -6.20 | -0.73 | -2.65 | -4.28 [-5.42, -3.07] | 1.000 | -4.30 | -27.7% | -73.0% | 0.75 | -1.80 |
| LL_btc2h_thr2_hold2h_REV_DIR | -1.08 | 0.62 | 0.01 | -0.62 [-1.45, 0.36] | 1.000 | -0.52 | -14.7% | -52.4% | 0.75 | 5.26 |
| LL_btc2h_thr2_hold2h_REV_MNvsBTC | -4.12 | 0.71 | -1.29 | -3.15 [-3.93, -2.30] | 1.000 | -3.38 | -20.3% | -59.4% | 0.75 | 1.80 |
| LL_btc2h_thr2_hold2h_RESIDLAG_DIR | -2.14 | -0.44 | -1.16 | -1.86 [-2.75, -1.02] | 1.000 | -2.14 | -36.9% | -85.9% | 0.91 | -2.87 |
| LL_btc2h_thr2_hold2h_RESIDLAG_MNvsBTC | -5.36 | -0.35 | -2.37 | -4.10 [-5.10, -3.14] | 1.000 | -4.31 | -28.2% | -73.9% | 0.83 | -0.83 |
| LL_btc2h_thr2_hold4h_CONT_DIR | -2.41 | -0.72 | -1.18 | -1.63 [-2.50, -0.80] | 1.000 | -1.84 | -39.7% | -89.0% | 0.72 | -7.53 |
| LL_btc2h_thr2_hold4h_CONT_MNvsBTC | -4.89 | -0.98 | -2.49 | -3.82 [-4.83, -2.78] | 1.000 | -3.81 | -29.3% | -75.5% | 0.72 | -3.05 |
| LL_btc2h_thr2_hold4h_REV_DIR | -0.39 | 0.70 | 0.23 | -0.25 [-1.07, 0.70] | 1.000 | -0.05 | -10.1% | -47.7% | 0.72 | 7.58 |
| LL_btc2h_thr2_hold4h_REV_MNvsBTC | -3.30 | 0.96 | -0.63 | -2.19 [-2.88, -1.34] | 1.000 | -2.33 | -17.0% | -52.4% | 0.72 | 3.06 |
| LL_btc2h_thr2_hold4h_RESIDLAG_DIR | -2.11 | -0.59 | -1.15 | -1.70 [-2.57, -0.89] | 1.000 | -1.95 | -42.1% | -90.4% | 0.91 | -5.15 |
| LL_btc2h_thr2_hold4h_RESIDLAG_MNvsBTC | -4.12 | -0.74 | -2.32 | -3.72 [-4.57, -2.87] | 1.000 | -3.80 | -30.8% | -77.3% | 0.81 | -2.22 |
| SESS_BTC_US_LO | -1.68 | -0.32 | -1.17 | -2.02 [-2.95, -1.18] | 1.000 | -2.24 | -48.7% | -93.9% | 1.43 | -1.95 |
| SESS_BTC_US_LS | -1.76 | -1.20 | -2.32 | -3.43 [-4.27, -2.54] | 1.000 | -3.14 | -83.2% | -99.9% | 2.96 | -5.47 |
| SESS_BTC_ASIA_LO | -2.02 | 0.05 | -1.60 | -3.25 [-4.28, -2.39] | 1.000 | -3.19 | -52.4% | -95.3% | 2.00 | 0.21 |
| SESS_BTC_ASIA_LS | -2.32 | -0.83 | -2.51 | -4.20 [-5.03, -3.32] | 1.000 | -3.67 | -86.0% | -100.0% | 4.10 | -2.38 |
| SESS_BTC_EU_LO | -1.92 | 1.20 | -0.79 | -2.78 [-3.72, -1.89] | 1.000 | -2.93 | -41.0% | -88.1% | 2.00 | 3.00 |
| SESS_BTC_EU_LS | -1.89 | 0.11 | -1.48 | -3.08 [-4.08, -2.01] | 1.000 | -2.69 | -79.1% | -99.8% | 4.12 | 0.34 |
| SESS_BTC_WKND_LO | -0.24 | 0.85 | 0.52 | 0.19 [-0.81, 0.97] | 1.000 | -0.25 | +1.8% | -34.2% | 0.29 | 13.20 |
| SESS_BTC_WKDY_LO | -0.22 | 0.57 | 0.45 | 0.33 [-0.72, 1.35] | 1.000 | -0.06 | +5.1% | -69.8% | 0.29 | 23.91 |
| SESS_BTC_WKND_LS | -0.25 | -0.25 | -0.52 | -0.79 [-1.81, 0.27] | 1.000 | -0.56 | -37.8% | -90.9% | 0.69 | -4.41 |
| SESS_ETH_US_LO | -0.53 | -0.77 | -1.44 | -2.10 [-2.98, -1.28] | 1.000 | -2.30 | -59.3% | -97.7% | 1.43 | -5.92 |
| SESS_ETH_US_LS | -1.19 | -1.40 | -2.27 | -3.14 [-4.06, -2.18] | 1.000 | -3.02 | -88.5% | -100.0% | 2.99 | -8.04 |
| SESS_ETH_ASIA_LO | -1.58 | 0.40 | -0.83 | -2.05 [-3.02, -1.20] | 1.000 | -1.99 | -48.2% | -94.1% | 2.00 | 1.70 |
| SESS_ETH_ASIA_LS | -2.69 | -0.02 | -1.26 | -2.49 [-3.35, -1.66] | 1.000 | -2.11 | -81.9% | -99.9% | 4.13 | -0.08 |
| SESS_ETH_EU_LO | -1.50 | 0.73 | -0.85 | -2.42 [-3.24, -1.63] | 1.000 | -2.30 | -44.4% | -90.6% | 2.00 | 2.32 |
| SESS_ETH_EU_LS | -2.31 | 0.13 | -1.09 | -2.31 [-3.27, -1.26] | 1.000 | -1.87 | -80.4% | -99.9% | 4.16 | 0.52 |
| SESS_ETH_WKND_LO | 0.58 | 0.58 | 0.37 | 0.16 [-0.83, 1.01] | 1.000 | 0.01 | +0.9% | -38.3% | 0.29 | 13.94 |
| SESS_ETH_WKDY_LO | 0.32 | 0.21 | 0.12 | 0.03 [-1.07, 0.98] | 1.000 | -0.24 | -13.7% | -78.1% | 0.29 | 11.00 |
| SESS_ETH_WKND_LS | -0.32 | 0.06 | -0.15 | -0.37 [-1.28, 0.66] | 1.000 | -0.15 | -34.5% | -89.9% | 0.73 | 1.16 |
| SESS_ALT_US_LO | -0.73 | -0.61 | -1.26 | -1.91 [-2.76, -1.18] | 1.000 | -1.97 | -57.5% | -97.4% | 1.45 | -4.66 |
| SESS_ALT_US_LS | -1.46 | -1.10 | -1.89 | -2.68 [-3.67, -1.64] | 1.000 | -2.33 | -88.2% | -100.0% | 3.05 | -6.90 |
| SESS_ALT_ASIA_LO | -0.29 | 0.41 | -0.62 | -1.65 [-2.60, -0.88] | 1.000 | -1.74 | -48.2% | -94.4% | 2.02 | 2.12 |
| SESS_ALT_ASIA_LS | -1.69 | 0.03 | -1.07 | -2.17 [-2.89, -1.43] | 1.000 | -1.88 | -82.6% | -99.9% | 4.19 | 0.23 |
| SESS_ALT_EU_LO | -1.53 | 0.15 | -1.22 | -2.59 [-3.41, -1.76] | 1.000 | -2.66 | -51.9% | -94.7% | 2.01 | 0.57 |
| SESS_ALT_EU_LS | -2.69 | -0.27 | -1.36 | -2.44 [-3.37, -1.32] | 1.000 | -2.08 | -86.3% | -100.0% | 4.21 | -1.26 |
| SESS_ALT_WKND_LO | 0.71 | 0.44 | 0.25 | 0.06 [-0.91, 0.97] | 1.000 | -0.30 | -2.6% | -58.8% | 0.31 | 12.39 |
| SESS_ALT_WKDY_LO | 0.59 | 0.19 | 0.09 | -0.02 [-1.05, 0.84] | 1.000 | -0.27 | -17.3% | -77.2% | 0.34 | 11.05 |
| SESS_ALT_WKND_LS | -0.64 | -0.06 | -0.27 | -0.49 [-1.30, 0.38] | 1.000 | -0.41 | -41.8% | -91.6% | 0.79 | -0.02 |
| XS_reb1h_look1h_MOM | -40.12 | -0.54 | -29.81 | -57.14 [-62.15, -52.98] | 1.000 | -58.48 | -100.0% | -100.0% | 35.40 | -0.09 |
| XS_reb1h_look1h_REV | -33.29 | 0.53 | -31.30 | -66.15 [-72.63, -60.32] | 1.000 | -68.24 | -100.0% | -100.0% | 35.39 | 0.09 |
| XS_reb1h_look4h_MOM | -20.61 | 0.02 | -15.40 | -29.70 [-32.80, -27.01] | 1.000 | -30.04 | -99.9% | -100.0% | 18.33 | 0.01 |
| XS_reb1h_look4h_REV | -15.90 | -0.04 | -16.79 | -34.94 [-38.42, -32.07] | 1.000 | -35.27 | -99.9% | -100.0% | 18.32 | -0.01 |
| XS_reb1h_look8h_MOM | -14.39 | 0.61 | -9.92 | -19.68 [-21.90, -17.69] | 1.000 | -20.24 | -99.2% | -100.0% | 13.37 | 0.28 |
| XS_reb1h_look8h_REV | -13.15 | -0.61 | -12.03 | -24.30 [-26.90, -22.08] | 1.000 | -24.45 | -99.4% | -100.0% | 13.37 | -0.28 |
| XS_reb1h_look12h_MOM | -10.76 | 0.93 | -7.84 | -15.97 [-17.82, -14.22] | 1.000 | -15.81 | -97.9% | -100.0% | 11.13 | 0.51 |
| XS_reb1h_look12h_REV | -11.04 | -0.93 | -10.44 | -20.63 [-22.92, -18.65] | 1.000 | -20.17 | -98.6% | -100.0% | 11.13 | -0.51 |
| XS_reb1h_look24h_MOM | -7.40 | 0.79 | -5.40 | -11.19 [-12.85, -9.58] | 1.000 | -11.58 | -93.9% | -100.0% | 8.10 | 0.62 |
| XS_reb1h_look24h_REV | -9.22 | -0.78 | -7.43 | -14.44 [-16.29, -12.90] | 1.000 | -13.81 | -95.8% | -100.0% | 8.10 | -0.62 |
| XS_reb4h_look1h_MOM | -11.97 | -0.21 | -7.54 | -14.74 [-16.52, -13.26] | 1.000 | -15.41 | -96.4% | -100.0% | 8.90 | -0.15 |
| XS_reb4h_look1h_REV | -8.23 | 0.22 | -7.28 | -14.96 [-16.41, -13.58] | 1.000 | -15.38 | -96.0% | -100.0% | 8.89 | 0.15 |
| XS_reb4h_look4h_MOM | -9.25 | 0.12 | -7.68 | -15.21 [-16.84, -13.71] | 1.000 | -15.65 | -96.2% | -100.0% | 8.98 | 0.08 |
| XS_reb4h_look4h_REV | -7.95 | -0.14 | -8.25 | -16.70 [-18.49, -15.28] | 1.000 | -16.63 | -96.4% | -100.0% | 8.98 | -0.08 |
| XS_reb4h_look8h_MOM | -6.68 | 0.53 | -4.59 | -9.54 [-10.98, -8.17] | 1.000 | -9.47 | -89.4% | -100.0% | 6.41 | 0.50 |
| XS_reb4h_look8h_REV | -6.04 | -0.51 | -5.84 | -11.36 [-12.86, -10.14] | 1.000 | -11.19 | -91.6% | -100.0% | 6.41 | -0.50 |
| XS_reb4h_look12h_MOM | -4.42 | 0.75 | -3.55 | -7.70 [-9.05, -6.45] | 1.000 | -7.71 | -83.5% | -99.9% | 5.32 | 0.85 |
| XS_reb4h_look12h_REV | -6.02 | -0.74 | -5.22 | -9.87 [-11.07, -8.78] | 1.000 | -9.61 | -88.1% | -100.0% | 5.32 | -0.85 |
| XS_reb4h_look24h_MOM | -2.93 | 0.73 | -2.25 | -5.16 [-6.36, -4.13] | 1.000 | -5.69 | -71.7% | -99.4% | 3.85 | 1.20 |
| XS_reb4h_look24h_REV | -5.12 | -0.72 | -3.81 | -6.98 [-8.22, -5.96] | 1.000 | -6.45 | -79.8% | -99.8% | 3.85 | -1.20 |
| XS_reb8h_look1h_MOM | -4.91 | 0.33 | -3.56 | -7.40 [-8.68, -6.35] | 1.000 | -7.60 | -79.8% | -99.8% | 4.51 | 0.42 |
| XS_reb8h_look1h_REV | -4.76 | -0.33 | -4.26 | -8.24 [-9.22, -7.09] | 1.000 | -8.28 | -82.4% | -99.9% | 4.51 | -0.42 |
| XS_reb8h_look4h_MOM | -3.98 | 0.33 | -3.59 | -7.45 [-8.80, -6.31] | 1.000 | -7.64 | -80.1% | -99.8% | 4.55 | 0.42 |
| XS_reb8h_look4h_REV | -5.25 | -0.33 | -4.31 | -8.34 [-9.55, -7.07] | 1.000 | -8.32 | -82.7% | -99.9% | 4.55 | -0.42 |
| XS_reb8h_look8h_MOM | -3.50 | 0.61 | -3.00 | -6.55 [-7.81, -5.18] | 1.000 | -6.67 | -78.7% | -99.8% | 4.54 | 0.83 |
| XS_reb8h_look8h_REV | -6.40 | -0.60 | -4.32 | -8.14 [-9.29, -7.15] | 1.000 | -7.95 | -83.8% | -99.9% | 4.55 | -0.83 |
| XS_reb8h_look12h_MOM | -2.08 | 1.24 | -1.85 | -4.89 [-6.06, -3.73] | 1.000 | -4.95 | -67.2% | -98.9% | 3.73 | 1.99 |
| XS_reb8h_look12h_REV | -5.59 | -1.24 | -4.41 | -7.65 [-8.79, -6.73] | 1.000 | -7.20 | -80.9% | -99.9% | 3.73 | -1.99 |
| XS_reb8h_look24h_MOM | -1.15 | 0.60 | -1.51 | -3.59 [-4.61, -2.62] | 1.000 | -4.03 | -58.5% | -97.1% | 2.72 | 1.38 |
| XS_reb8h_look24h_REV | -4.84 | -0.58 | -2.74 | -4.94 [-5.98, -3.96] | 1.000 | -4.42 | -68.5% | -99.0% | 2.72 | -1.38 |
| XS_reb12h_look1h_MOM | -3.98 | 0.85 | -1.87 | -4.58 [-5.70, -3.51] | 1.000 | -4.21 | -61.9% | -97.9% | 3.06 | 1.57 |
| XS_reb12h_look1h_REV | -2.61 | -0.86 | -3.59 | -6.32 [-7.38, -5.32] | 1.000 | -6.87 | -73.2% | -99.5% | 3.06 | -1.57 |
| XS_reb12h_look4h_MOM | -2.98 | 1.35 | -1.37 | -4.07 [-5.24, -2.91] | 1.000 | -3.46 | -57.8% | -96.9% | 3.06 | 2.48 |
| XS_reb12h_look4h_REV | -2.98 | -1.36 | -4.11 | -6.89 [-7.88, -5.93] | 1.000 | -7.37 | -75.8% | -99.6% | 3.06 | -2.48 |
| XS_reb12h_look8h_MOM | -3.36 | 1.63 | -1.05 | -3.71 [-4.84, -2.51] | 1.000 | -3.26 | -55.1% | -96.1% | 3.06 | 3.04 |
| XS_reb12h_look8h_REV | -3.12 | -1.64 | -4.35 | -7.10 [-8.11, -6.20] | 1.000 | -7.62 | -77.3% | -99.7% | 3.07 | -3.04 |
| XS_reb12h_look12h_MOM | -1.75 | 1.21 | -1.37 | -3.93 [-5.02, -2.80] | 1.000 | -4.01 | -58.7% | -97.1% | 3.08 | 2.33 |
| XS_reb12h_look12h_REV | -4.57 | -1.21 | -3.84 | -6.51 [-7.65, -5.54] | 1.000 | -6.54 | -75.6% | -99.6% | 3.08 | -2.33 |
| XS_reb12h_look24h_MOM | -1.21 | 0.44 | -1.30 | -3.03 [-4.02, -2.13] | 1.000 | -3.17 | -52.3% | -95.1% | 2.24 | 1.24 |
| XS_reb12h_look24h_REV | -3.65 | -0.43 | -2.20 | -3.99 [-4.95, -2.97] | 1.000 | -3.75 | -61.0% | -97.7% | 2.24 | -1.24 |
