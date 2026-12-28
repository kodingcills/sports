# Scheduled Macro-Announcement Premia Falsification (FOMC, CPI, NFP)

**Verdict: NO-GO.** 0 of 222 pre-registered sleeves clear the OOS gate (excess-Sharpe 95% CI > 0 over T-bills and BH q < 0.05 at the primary cost, plus beating own buy-and-hold or a genuine announcement-minus-non-announcement spread with CI > 0). Only 1 sleeve has an OOS excess-Sharpe CI above 0: QQQ long from the T-1 close to the FOMC-day open, Sharpe 0.88 [0.28, 1.39], BH q = 0.111. It fails BH, fails the 10 bps/side stress (0.52 [-0.21, 1.11]), fades in 2023-2026 (0.47 [-0.54, 1.23]), and does not beat QQQ buy-and-hold with CI > 0 (+0.19 [-0.76, 1.05]). Smallest OOS BH q = 0.111. $0 live capital, $0 BigQuery, $0 paid APIs.

Script: `research/macro_announcement_premia_falsification.py`
Reproduce: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/macro_announcement_premia_falsification.py` (reads cached data and writes `data/spl139/results.json.gz`, gitignored).

## Design

- **Sample.** 2008-01-01 to 2026-12-24 on the SPY trading calendar (4,776 days). In-sample (IS) 2008-2019, held-out out-of-sample (OOS) 2020-2026, sub-period 2023-2026. BTC runs 2021-01-01 to 2026-12-24 (hourly bars start 2020-11); its "IS" is 2021-2022 and its OOS is 2021-2026.
- **Assets.** SPY, QQQ, IWM, TLT, IEF, HYG, GLD, UUP, BTC, and equal-weight SPY+TLT and SPY+GLD. Prices are Yahoo daily OHLCV with opens adjusted by the adjclose/close factor (cached in `data/spl130`, `spl117`, `spl127`, `spl126`). QQQ in `spl117` starts 2008-06-02, so 2008-01-02 to 2008-05-30 was pulled from the same Yahoo chart endpoint (13 KB, `data/spl139/yahoo_QQQ_early.json`); the overlap on 2008-06-02 matches to 1e-5. T-bills: FRED DGS3MO (`data/spl125`), ACT/365 over calendar days.
- **BTC clock.** Binance USDT-M BTCUSDT 1h bars (`data/spl133/hourly_1h_wide_delta.parquet`, delta-decoded by cumulative sum). BTC "close" = price at 16:00 ET, BTC "open" = price at 09:00 ET (hourly bars cannot give 09:30; 09:00 ET is after the 08:30 CPI/NFP print and before the equity open). Pure pre-FOMC = price at 14:00 ET on T-1 to price at 14:00 ET on T (the price at the release instant, before the statement). The brief's fixed-UTC variant (T-1 19:00 UTC to T 18:00 UTC) is also run; in summer 18:00 UTC is exactly 14:00 ET and 19:00 UTC is 15:00 ET on T-1.
- **Execution windows.** FOMC statements come out at 14:00 ET on day T; CPI and NFP at 08:30 ET on day T, before the open. Windows: `T-1c->Tc` (Lucca-Moench daily proxy for FOMC; Savor-Wilson macro day for CPI/NFP), `T-1c->To` (pure overnight; for FOMC this is 100% pre-statement, for CPI/NFP it contains the 08:30 print), `To->Tc` (FOMC day session including 14:00-16:00; post-print intraday for CPI/NFP), `Tc->T+1c` (post-announcement), `T+1o->T+2c` (post-FOMC).
- **Portfolios.** Idle cash earns DGS3MO. Each window is split into overnight and intraday segments; cash earns half the day's T-bill return per segment. Costs are charged per side on every position change. Long: position return plus T-bills on idle cash. Short (family 5): -asset + T-bills on collateral, 0% rebate on proceeds, 0 borrow fee.
- **Costs.** Primary 5 bps/side for ETFs and combos, 10 bps/side for BTC. Stress 10 bps/side for ETFs, 20 bps/side for BTC.
- **Statistics.** Event-level mean excess return vs T-bills net of round-trip cost, median, hit rate, event-date bootstrap 95% CI (4,000 draws), mean excluding the top 3 events. Calendar-time portfolios with stationary block bootstrap (mean block 21 days, 2,000 draws) 95% CIs on excess Sharpe over T-bills and Sharpe difference vs own buy-and-hold and vs SPY. One-sided bootstrap p-values, Benjamini-Hochberg FDR across all 222 OOS sleeves at primary cost. Announcement-day minus non-announcement-day mean daily excess close-to-close return, with bootstrap CI and two-sample permutation p (4,000 draws). Year-by-year OOS excess return, break-even bps/side, and OOS Sharpe with the top 3 days removed.

### Pre-registered sleeves (222)

| family | definition | sleeves |
|---|---|---:|
| F1 pre-FOMC / FOMC day | scheduled FOMC days; windows T-1c->Tc, T-1c->To, To->Tc, Tc->T+1c, T+1o->T+2c; 11 assets | 55 |
| F1 BTC pure pre-FOMC | BTC 14:00 ET T-1 to 14:00 ET T, plus fixed-UTC variant | 2 |
| F2 macro days | ALLMACRO (FOMC+CPI+NFP), CPI-only, NFP-only; windows T-1c->Tc, T-1c->To, To->Tc, Tc->T+1c; 11 assets | 132 |
| F3 avoid macro days | hold asset on non-macro days, T-bills on macro days; 11 assets | 11 |
| F4 FOMC cycle | long SPY/QQQ/IWM in even weeks (0, 2, 4, 6) and, as control, odd weeks | 6 |
| F5 gap continuation/reversal | CPI and NFP; SPY and TLT; sign or minus sign of the T-1c->To gap; windows To->Tc and Tc->T+1c | 16 |

The announcement vs non-announcement spread tests (family 3) are reported as spread tests, not as extra BH sleeves.

## Calendar sources and checks

- **FOMC.** Federal Reserve `fomchistorical2007.htm`..`fomchistorical2020.htm` (2007-2009 cached in `data/spl139`, 2010-2020 in `data/spl117`) and `fomccalendars.htm` (2021-2026, `data/spl117`). Kept only scheduled meetings; the announcement day is the last day of the meeting. Excluded: conference calls, unscheduled meetings (2013-10-16, 2019-10-04, 2020-03-02 with statement 2020-03-03, 2020-03-15), the cancelled 2020-03-17/18 meeting, and notation votes (2020-03-19/23/31, 2020-08-27, 2025-08-22). Count: 8 per year for 2008-2019 and 2021-2026, 7 in 2020. Total 151 scheduled announcements in 2008-2026.
- **CPI and NFP.** bls.gov returned HTTP 403 to direct download. Used the official BLS news-release archive pages (`bls.gov/bls/news-release/cpi.htm`, `empsit.htm`) from the Wayback Machine snapshots of 2026-12-22 and 2026-12-20; each archived release file name carries its release date, and pre-2008 releases listed under "history" carry theirs too. Every BLS date is also an ALFRED release date (`alfred.stlouisfed.org/release/downloaddates`, rid 10 and 50). ALFRED has extra dates that are not monthly releases (CPI mid-February seasonal/revision updates; Employment Situation 2012-12-12, 2013-05-06, 2020-05-11, 2024-01-10, 2024-08-21), so ALFRED alone would have added false events. The FRED release calendar confirms 2025 and 2026 dates. The November 2026 CPI (released 2026-12-10) is missing from the 2026-12-22 BLS archive listing; it was confirmed by the archived BLS release page `cpi_12102026.htm` (Wayback capture 2026-12-10) and the FRED release calendar.
- **Shutdowns and holidays captured.** CPI 2013-10-30 and NFP 2013-10-22 (2013 shutdown delays); October 2025 CPI and Employment Situation not published (2025 lapse in appropriations, stated on the BLS archive page); September 2025 Employment Situation released 2025-11-20, November 2025 CPI 2025-12-18, November 2025 Employment Situation 2025-12-16; NFP 2026-02-11 (Wednesday). NFP releases on Thursdays before July 4 (2008, 2009, 2014, 2015, 2020, 2025, 2026) are kept as published.
- **Counts.** CPI: 12 per year 2008-2024, 11 in 2025, 12 in 2026 (226). NFP: 12 per year except 11 in 2025 (227). Union of macro days: 591.
- **Market holidays.** Releases on Good Friday, when the stock market is closed, are moved to the next trading day: CPI 2017-04-14 and 2020-04-10; NFP 2010-04-02, 2012-04-06, 2015-04-03, 2021-04-02, 2023-04-07, 2026-04-03. No FOMC day falls on a market holiday.

Event-day activity check (median absolute close-to-close move and median volume relative to the prior 60-day median):

| asset / event | median abs move, event | median abs move, other | rel. volume, event | rel. volume, other |
|---|---:|---:|---:|---:|
| SPY FOMC | 63.9 bps | 51.7 bps | 1.18 | 0.97 |
| SPY CPI | 56.2 bps | 51.7 bps | 1.04 | 0.97 |
| SPY NFP | 64.9 bps | 51.5 bps | 1.07 | 0.97 |
| TLT FOMC | 71.4 bps | 57.1 bps | 1.35 | 1.00 |
| TLT CPI | 65.3 bps | 56.9 bps | 1.08 | 1.00 |
| TLT NFP | 77.4 bps | 56.4 bps | 1.18 | 1.00 |

SPY median absolute overnight gap: CPI 33.9 vs 30.6 bps other days; NFP 43.9 vs 30.2 bps. Ten random event dates:

| type | date | SPY c2c bps | SPY overnight bps | SPY rel. vol | TLT c2c bps | TLT overnight bps | TLT rel. vol | BTC release-hour bps |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FOMC | 2012-03-13 | 180.3 | 53.8 | 1.33 | -175.9 | -58.6 | 1.97 | |
| FOMC | 2025-01-29 | -44.8 | -13.2 | 0.83 | -20.4 | 27.2 | 0.74 | 43.4 (13:00-14:00 ET) |
| CPI | 2010-07-16 | -275.3 | -53.8 | 1.07 | 48.9 | 0.0 | 1.20 | |
| CPI | 2024-04-10 | -100.1 | -112.5 | 1.18 | -217.9 | -111.7 | 1.92 | -156.5 (08:00-09:00 ET) |
| CPI | 2026-08-12 | 25.0 | 53.9 | 0.67 | -9.7 | 31.6 | 0.85 | -18.3 |
| NFP | 2010-08-06 | -40.8 | -98.4 | 1.00 | 109.1 | 77.8 | 1.04 | |
| NFP | 2015-05-08 | 131.7 | 96.2 | 1.66 | 27.0 | 98.2 | 1.57 | |
| NFP | 2018-04-06 | -222.9 | -83.6 | 1.66 | 109.4 | 72.6 | 0.93 | |
| NFP | 2021-04-05 | 143.5 | 71.1 | 1.23 | -43.6 | -69.8 | 0.61 | 35.1 |
| NFP | 2023-06-02 | 144.6 | 63.5 | 1.06 | -109.6 | -11.6 | 0.90 | -12.5 |

NFP 2021-04-05 is the Good Friday 2021-04-02 release moved to Monday. The dates line up with larger moves and higher volume.

## Benchmarks (excess Sharpe over T-bills / annual return)

| asset | IS | OOS | 2023-2026 |
|---|---:|---:|---:|
| SPY | 0.51 / 10.5% | 0.62 / 15.4% | 0.93 / 19.1% |
| QQQ | 0.69 / 15.0% | 0.69 / 20.5% | 1.03 / 26.5% |
| IWM | 0.42 / 10.8% | 0.33 / 11.5% | 0.46 / 14.2% |
| TLT | 0.46 / 7.2% | -0.38 / -3.2% | -0.37 / -0.5% |
| IEF | 0.60 / 4.6% | -0.40 / 0.1% | -0.31 / 2.5% |
| HYG | 0.49 / 6.3% | 0.09 / 3.9% | 0.43 / 7.1% |
| GLD | 0.30 / 6.1% | 0.58 / 13.9% | 0.70 / 19.1% |
| UUP | 0.09 / 1.4% | 0.18 / 4.3% | 0.11 / 5.4% |
| BTC | -0.07 / -4.1% | 0.37 / 24.6% | 0.70 / 39.0% |
| SPY+TLT | 0.89 / 8.8% | 0.25 / 6.1% | 0.43 / 9.3% |
| SPY+GLD | 0.58 / 8.3% | 0.78 / 14.6% | 1.03 / 19.1% |
| T-bills | 0.61% | 3.02% | 4.68% |

BTC IS is 2021-2022; BTC OOS is 2021-2026.

## Results

### 1. Lucca-Moench pre-FOMC and FOMC-day long

Event-level mean excess return vs T-bills, net of primary round-trip cost, bps per event [95% event bootstrap CI]:

| sleeve | IS 2008-2019 | OOS 2020-2026 | 2023-2026 | OOS hit | OOS mean ex-top-3 | OOS portfolio Sharpe [CI] |
|---|---:|---:|---:|---:|---:|---:|
| SPY T-1c->Tc | 22.0 [-2.3, 46.4] | 0.0 [-33.3, 33.4] | -22.2 [-58.9, 10.1] | 0.44 | -15.3 | 0.00 [-0.75, 0.75] |
| SPY T-1c->To | 8.4 [-6.8, 24.3] | 11.7 [-1.5, 25.7] | -0.9 [-11.8, 10.9] | 0.53 | 3.1 | 0.62 [-0.09, 1.17] |
| SPY To->Tc | 3.6 [-15.7, 23.4] | -21.8 [-49.2, 7.1] | -31.3 [-63.7, -1.7] | 0.42 | -34.2 | -0.57 [-1.22, 0.18] |
| QQQ T-1c->Tc | 27.0 [2.3, 53.3] | 24.4 [-19.0, 67.9] | -3.6 [-51.5, 40.0] | 0.58 | 4.3 | 0.40 [-0.33, 1.10] |
| QQQ T-1c->To | 11.9 [-1.6, 25.0] | 23.5 [5.2, 43.1] | 8.8 [-8.3, 27.5] | 0.67 | 12.3 | 0.88 [0.28, 1.39] |
| QQQ To->Tc | 4.9 [-16.0, 26.1] | -9.3 [-45.5, 27.1] | -22.5 [-63.3, 13.7] | 0.49 | -25.2 | -0.19 [-0.87, 0.58] |
| IWM T-1c->Tc | 22.0 [-11.2, 56.0] | 10.9 [-34.4, 56.8] | -21.3 [-72.0, 28.2] | 0.55 | -9.9 | 0.17 [-0.56, 0.91] |
| IWM T-1c->To | 8.8 [-5.2, 22.7] | 13.4 [-4.8, 32.8] | 3.3 [-12.0, 23.3] | 0.47 | 0.4 | 0.51 [-0.26, 1.06] |
| TLT T-1c->Tc | -2.1 [-22.3, 20.6] | 8.4 [-15.6, 31.9] | 13.1 [-20.1, 44.6] | 0.53 | -2.8 | 0.26 [-0.52, 0.98] |
| IEF T-1c->Tc | -2.8 [-14.5, 10.0] | 3.7 [-10.0, 17.7] | 6.9 [-12.8, 26.4] | 0.49 | -3.6 | 0.19 [-0.63, 0.90] |
| HYG T-1c->Tc | 19.7 [3.1, 38.7] | 7.9 [-7.1, 23.8] | 1.0 [-15.3, 18.0] | 0.45 | -1.0 | 0.37 [-0.40, 0.96] |
| GLD T-1c->Tc | 2.5 [-21.4, 27.7] | 10.1 [-23.0, 42.6] | 3.8 [-47.4, 53.7] | 0.58 | -5.1 | 0.22 [-0.52, 0.93] |
| UUP T-1c->Tc | -23.3 [-38.1, -8.7] | -16.8 [-31.8, -1.6] | -10.1 [-29.5, 9.8] | 0.42 | -23.1 | -0.82 [-1.54, -0.06] |
| UUP T-1c->To | -16.6 [-24.7, -9.0] | -15.0 [-23.2, -6.7] | -12.7 [-23.9, -1.7] | 0.31 | -18.5 | -1.23 [-1.74, -0.55] |
| BTC T-1c->Tc | 146.9 [-12.2, 318.6] | 12.7 [-69.0, 95.6] | -54.4 [-140.8, 31.0] | 0.40 | -32.7 | 0.12 [-0.66, 0.81] |
| BTC pure pre 14:00 ET (IS = 2021-22) | 41.3 [-148.3, 196.2] | 18.3 [-57.7, 95.9] | 6.8 [-69.3, 85.4] | 0.60 | -17.3 | 0.19 [-0.54, 1.00] |
| BTC pure pre fixed UTC (IS = 2021-22) | 32.9 [-121.0, 163.0] | 11.4 [-57.2, 80.5] | 0.7 [-72.9, 75.6] | 0.50 | -20.4 | 0.13 [-0.60, 0.92] |
| SPY+TLT T-1c->To | 0.2 [-7.8, 10.5] | 9.3 [-0.8, 19.3] | 6.1 [-4.3, 17.7] | 0.58 | 4.4 | 0.67 [-0.03, 1.27] |
| SPY+GLD T-1c->To | -1.1 [-13.3, 10.3] | 4.6 [-8.0, 17.4] | -1.6 [-19.5, 15.1] | 0.51 | -1.1 | 0.27 [-0.45, 1.02] |

The classic SPY pre-FOMC drift is visible in-sample (+22.0 bps per FOMC day close-to-close, CI crosses 0) and gone out-of-sample (0.0 bps; -22.2 bps in 2023-2026). The FOMC-day session (open to close) is negative OOS for SPY, and significantly negative in 2023-2026. UUP loses on FOMC windows in both periods.

The one OOS CI above zero is QQQ overnight into the FOMC day (T-1 close to T open), 55 events, +23.5 bps [5.2, 43.1], hit rate 67%. Why it is not a GO:
- BH q = 0.111 across 222 sleeves.
- Stress at 10 bps/side: Sharpe 0.52 [-0.21, 1.11].
- 2023-2026: event mean +8.8 bps [-8.3, 27.5], -2.4 bps excluding the top 3 events; portfolio Sharpe 0.47 [-0.54, 1.23], -0.06 at 10 bps.
- Does not beat QQQ buy-and-hold with CI > 0: Sharpe difference +0.19 [-0.76, 1.05].
- Annual excess OOS: 2020 +6.1%, 2021 -1.8%, 2022 +5.8%, 2023 -0.3%, 2024 +1.8%, 2025 +0.5%, 2026 +0.9%. Portfolio Sharpe ex-top-3 days 0.59. Top 3 days: 2020-11-05, 2022-01-26, 2024-07-31.
- It earns about 1.85%/yr excess because it is invested only ~1.6% of the time. SPY on the same window is +11.7 bps [-1.5, 25.7].

### 2. Savor-Wilson macro-announcement days

| sleeve (T-1c->Tc) | IS event mean bps [CI] | OOS event mean bps [CI] | 2023-2026 | OOS Sharpe [CI] | OOS diff vs own B&H |
|---|---:|---:|---:|---:|---:|
| SPY all macro | 5.3 [-6.5, 17.0] | -12.3 [-30.4, 5.8] | -15.3 [-36.7, 4.7] | -0.51 [-1.17, 0.21] | -1.12 |
| SPY CPI | 4.8 [-15.0, 25.1] | -17.5 [-47.8, 13.9] | -4.1 [-36.5, 25.6] | -0.41 [-1.10, 0.32] | -1.03 |
| SPY NFP | 1.9 [-17.7, 20.9] | -15.0 [-42.6, 10.6] | -19.9 [-59.5, 17.2] | -0.41 [-1.07, 0.38] | -1.03 |
| QQQ all macro | 7.6 [-6.0, 20.6] | -5.6 [-28.3, 18.2] | -4.7 [-32.0, 22.5] | -0.17 [-0.82, 0.50] | -0.87 |
| QQQ CPI | 10.8 [-10.0, 32.6] | -2.1 [-40.8, 36.9] | 13.6 [-26.9, 52.0] | -0.04 [-0.77, 0.68] | -0.73 |
| QQQ NFP | -2.6 [-25.7, 19.3] | -26.0 [-61.5, 7.1] | -21.0 [-73.1, 28.2] | -0.54 [-1.18, 0.23] | -1.24 |
| TLT all macro | -12.4 [-22.8, -2.0] | -13.3 [-28.8, 1.9] | -15.8 [-35.9, 4.6] | -0.62 [-1.38, 0.09] | -0.24 |
| TLT CPI | -3.7 [-19.5, 12.1] | -14.3 [-40.7, 11.5] | -29.0 [-61.4, 3.6] | -0.41 [-1.15, 0.31] | -0.03 |
| TLT NFP | -21.6 [-38.7, -3.6] | -24.0 [-51.5, 4.2] | -20.6 [-54.2, 14.4] | -0.63 [-1.52, 0.14] | -0.25 |
| BTC all macro | 47.9 [-50.4, 146.8] | -0.8 [-46.0, 43.8] | -25.8 [-69.5, 21.6] | -0.01 [-0.78, 0.80] | -0.38 |
| BTC CPI | 13.6 [-171.6, 200.2] | 18.9 [-61.5, 100.6] | 21.6 [-51.2, 99.5] | 0.19 [-0.65, 0.98] | -0.18 |
| BTC NFP | 16.2 [-121.1, 167.8] | -29.8 [-101.4, 39.6] | -53.4 [-126.9, 18.2] | -0.34 [-1.09, 0.38] | -0.71 |

Macro-day longs lose money OOS on SPY, QQQ and TLT after 5 bps/side. Family 2 median OOS Sharpe is -0.55 (11 of 132 positive).

### 3. Announcement day vs non-announcement day spread

Mean daily excess close-to-close return, announcement days minus other days, bps [bootstrap 95% CI], permutation p.

| asset | event | IS diff [CI] (p) | OOS diff [CI] (p) |
|---|---|---:|---:|
| SPY | FOMC | 28.9 [5.0, 54.3] (0.012) | 5.3 [-28.7, 39.7] (0.385) |
| SPY | ALLMACRO | 13.0 [0.3, 25.8] (0.028) | -8.3 [-27.6, 10.4] (0.810) |
| SPY | CPI | 11.3 [-8.9, 31.3] (0.138) | -13.0 [-44.9, 18.6] (0.821) |
| SPY | NFP | 8.3 [-11.9, 27.6] (0.209) | -10.4 [-39.1, 16.8] (0.766) |
| QQQ | FOMC | 32.2 [6.9, 58.8] (0.008) | 28.3 [-16.0, 72.9] (0.089) |
| QQQ | ALLMACRO | 13.5 [-0.6, 27.4] (0.033) | -2.9 [-27.1, 21.5] (0.600) |
| QQQ | CPI | 15.8 [-5.4, 37.2] (0.073) | 1.0 [-38.2, 40.6] (0.478) |
| QQQ | NFP | 1.7 [-22.0, 23.9] (0.434) | -24.1 [-60.2, 11.0] (0.910) |
| IWM | FOMC | 28.9 [-4.3, 64.3] (0.036) | 18.1 [-29.5, 63.4] (0.203) |
| IWM | ALLMACRO | 15.4 [-1.3, 32.3] (0.030) | -7.5 [-32.5, 17.4] (0.745) |
| IWM | CPI | 19.1 [-8.6, 46.4] (0.071) | -30.5 [-73.5, 14.5] (0.953) |
| IWM | NFP | 10.5 [-15.5, 35.0] (0.209) | -1.4 [-37.6, 34.2] (0.539) |
| TLT | FOMC | 5.5 [-15.8, 27.4] (0.282) | 21.5 [-2.6, 45.5] (0.057) |
| TLT | ALLMACRO | -5.7 [-16.5, 5.0] (0.874) | -1.0 [-17.4, 15.1] (0.559) |
| TLT | CPI | 3.9 [-11.8, 19.8] (0.314) | -1.9 [-28.4, 23.4] (0.573) |
| TLT | NFP | -14.9 [-33.1, 2.7] (0.972) | -12.1 [-38.9, 17.8] (0.846) |
| IEF | FOMC | 5.8 [-6.1, 18.7] (0.095) | 15.3 [1.5, 29.6] (0.009) |
| IEF | ALLMACRO | -1.6 [-6.9, 3.9] (0.758) | 1.5 [-7.0, 9.7] (0.329) |
| IEF | CPI | 1.5 [-6.8, 10.2] (0.350) | 3.5 [-9.1, 16.4] (0.247) |
| IEF | NFP | -4.8 [-13.7, 3.8] (0.912) | -8.5 [-21.4, 5.7] (0.943) |
| HYG | FOMC | 28.4 [10.8, 46.9] (0.001) | 18.2 [3.0, 34.6] (0.015) |
| HYG | ALLMACRO | 9.1 [1.4, 16.9] (0.013) | 1.6 [-7.2, 10.4] (0.355) |
| HYG | CPI | 1.1 [-10.9, 12.9] (0.419) | -2.9 [-18.3, 13.6] (0.685) |
| HYG | NFP | 5.6 [-2.8, 14.0] (0.167) | -5.0 [-16.6, 6.4] (0.786) |
| GLD | FOMC | 10.7 [-14.1, 35.8] (0.182) | 16.3 [-16.9, 50.0] (0.155) |
| GLD | ALLMACRO | 4.2 [-7.9, 16.5] (0.263) | 5.4 [-12.9, 22.6] (0.274) |
| GLD | CPI | 4.8 [-14.3, 23.8] (0.314) | 9.4 [-16.7, 33.9] (0.240) |
| GLD | NFP | 4.4 [-15.8, 24.0] (0.330) | -5.2 [-32.1, 22.0] (0.651) |
| UUP | FOMC | -14.1 [-29.5, 0.6] (0.993) | -7.6 [-22.2, 7.4] (0.886) |
| UUP | ALLMACRO | -1.8 [-8.4, 4.5] (0.726) | -4.5 [-12.4, 3.6] (0.908) |
| UUP | CPI | -3.7 [-14.6, 6.7] (0.793) | -7.8 [-21.7, 5.5] (0.932) |
| UUP | NFP | 4.8 [-5.8, 14.6] (0.139) | 0.7 [-11.6, 12.0] (0.449) |
| BTC | FOMC | 174.5 [9.0, 352.3] (0.056) | 25.2 [-60.7, 116.0] (0.322) |
| BTC | ALLMACRO | 80.2 [-23.0, 191.1] (0.085) | 12.3 [-35.6, 62.0] (0.319) |
| BTC | CPI | 37.5 [-146.9, 222.6] (0.339) | 32.1 [-49.1, 114.1] (0.238) |
| BTC | NFP | 40.2 [-103.8, 195.8] (0.330) | -19.1 [-90.7, 54.6] (0.676) |
| SPY+TLT | FOMC | 17.3 [3.3, 32.9] (0.003) | 13.4 [-9.4, 35.8] (0.099) |
| SPY+TLT | ALLMACRO | 3.7 [-2.8, 10.1] (0.132) | -4.6 [-17.9, 8.1] (0.794) |
| SPY+TLT | CPI | 7.6 [-2.7, 18.3] (0.065) | -7.4 [-32.1, 17.1] (0.808) |
| SPY+TLT | NFP | -3.3 [-13.5, 6.6] (0.754) | -11.3 [-27.5, 6.1] (0.904) |
| SPY+GLD | FOMC | 19.9 [1.1, 39.0] (0.011) | 10.8 [-17.0, 38.8] (0.197) |
| SPY+GLD | ALLMACRO | 8.6 [-0.2, 17.2] (0.030) | -1.5 [-16.0, 13.1] (0.583) |
| SPY+GLD | CPI | 8.1 [-5.8, 21.9] (0.122) | -1.8 [-25.1, 20.6] (0.576) |
| SPY+GLD | NFP | 6.4 [-6.2, 18.9] (0.178) | -7.8 [-28.7, 12.4] (0.773) |
| SPY | even vs odd FOMC week | 9.4 [0.3, 18.3] (0.021) | -3.6 [-15.5, 7.9] (0.733) |
| QQQ | even vs odd FOMC week | 10.4 [1.0, 19.6] (0.016) | -3.3 [-18.3, 10.9] (0.683) |
| IWM | even vs odd FOMC week | 15.1 [4.3, 26.1] (0.002) | -0.4 [-15.8, 14.8] (0.527) |

In-sample, SPY FOMC days beat other days by +28.9 bps [5.0, 54.3] and all macro days by +13.0 [0.3, 25.8]. Out-of-sample the SPY FOMC spread is +5.3 [-28.7, 39.7], and the all-macro, CPI and NFP spreads are negative for SPY. No equity spread has an OOS CI above 0. Two OOS FOMC-day spreads do have CI > 0: IEF +15.3 [1.5, 29.6] (p = 0.009) and HYG +18.2 [3.0, 34.6] (p = 0.015). Neither is tradable as a long: IEF FOMC-day net event mean is +3.7 bps [-10.0, 17.7] and the sleeve Sharpe is 0.19 [-0.63, 0.90]; HYG is +7.9 bps [-7.1, 23.8], Sharpe 0.37 [-0.40, 0.96], and -0.10 at 10 bps. The IEF spread exists mostly because non-FOMC days were negative for IEF in 2020-2026 (-1.7 bps/day), and it was absent in-sample (+5.8 [-6.1, 18.7]). The HYG spread was present in-sample too (+28.4 [10.8, 46.9]), but the HYG FOMC-day net event mean still has a CI crossing 0, and HYG buy-and-hold is not beaten with CI > 0. These are 2 of 44 OOS spread tests and are not corrected for multiple testing.

Avoid-macro-days control: holding SPY only on non-macro days gives OOS Sharpe 0.54 [-0.03, 1.19], difference vs SPY buy-and-hold -0.08 [-0.39, 0.19]. QQQ 0.56 [-0.05, 1.20], difference -0.13 [-0.41, 0.13]. Skipping macro days does not improve on buy-and-hold.

### 4. FOMC cycle even weeks (Cieslak, Morse & Vissing-Jorgensen 2019)

Week 0 runs from day -1 to day +3 relative to the scheduled announcement day (day 0), week 1 from +4 to +8, and so on, in trading days. Even weeks are 0, 2, 4, 6 (and even-numbered later weeks in the long gap after the cancelled March 2020 meeting). Unscheduled meetings do not reset the cycle.

| sleeve | IS Sharpe [CI] | OOS Sharpe [CI] | OOS diff vs own B&H [CI] | 2023-2026 Sharpe [CI] | stress OOS Sharpe |
|---|---:|---:|---:|---:|---:|
| SPY even weeks | 0.61 [0.16, 1.10] | 0.13 [-0.42, 0.76] | -0.49 [-1.01, -0.00] | 0.17 [-0.63, 1.04] | -0.04 |
| SPY odd weeks | -0.27 [-0.80, 0.29] | 0.40 [-0.30, 1.12] | -0.21 [-0.72, 0.24] | 0.68 [-0.11, 1.53] | 0.22 |
| QQQ even weeks | 0.78 [0.30, 1.31] | 0.26 [-0.27, 0.86] | -0.43 [-0.95, 0.10] | 0.29 [-0.48, 1.14] | 0.12 |
| QQQ odd weeks | -0.12 [-0.69, 0.45] | 0.45 [-0.31, 1.16] | -0.25 [-0.73, 0.21] | 0.81 [-0.01, 1.71] | 0.30 |
| IWM even weeks | 0.70 [0.22, 1.17] | 0.09 [-0.52, 0.77] | -0.24 [-0.74, 0.23] | 0.13 [-0.76, 0.97] | -0.04 |
| IWM odd weeks | -0.43 [-0.96, 0.14] | 0.10 [-0.60, 0.84] | -0.23 [-0.79, 0.27] | 0.19 [-0.69, 1.10] | -0.05 |

The even-week pattern replicates in-sample: SPY even minus odd +9.4 bps/day [0.3, 18.3], QQQ +10.4 [1.0, 19.6], IWM +15.1 [4.3, 26.1]. Out-of-sample it reverses: SPY -3.6 [-15.5, 7.9], QQQ -3.3 [-18.3, 10.9], IWM -0.4 [-15.8, 14.8]; 2023-2026 SPY -5.5 [-17.6, 6.3]. Odd-week SPY beats even-week SPY OOS.

### 5. Post-CPI/NFP gap continuation and reversal

| sleeve | OOS Sharpe [CI] | OOS event mean bps [CI] |
|---|---:|---:|
| F5_CPI_CONT_To->Tc_SPY | -0.48 [-1.10, 0.18] | -13.7 [-34.7, 6.4] |
| F5_CPI_REV_To->Tc_SPY | -0.24 [-1.01, 0.41] | -7.2 [-27.2, 13.9] |
| F5_CPI_CONT_Tc->T+1c_SPY | -0.13 [-1.04, 0.50] | -6.8 [-38.9, 29.1] |
| F5_CPI_REV_Tc->T+1c_SPY | -0.31 [-0.96, 0.52] | -15.1 [-51.0, 17.0] |
| F5_CPI_CONT_To->Tc_TLT | -0.21 [-0.84, 0.61] | -6.7 [-30.2, 15.0] |
| F5_CPI_REV_To->Tc_TLT | -0.46 [-1.42, 0.24] | -14.2 [-35.8, 9.3] |
| F5_CPI_CONT_Tc->T+1c_TLT | -0.03 [-0.81, 0.73] | -1.2 [-20.9, 18.6] |
| F5_CPI_REV_Tc->T+1c_TLT | -0.76 [-1.48, 0.01] | -20.6 [-40.5, -1.2] |
| F5_NFP_CONT_To->Tc_SPY | -0.36 [-1.07, 0.30] | -9.6 [-28.8, 10.1] |
| F5_NFP_REV_To->Tc_SPY | -0.42 [-1.09, 0.30] | -11.4 [-31.0, 7.9] |
| F5_NFP_CONT_Tc->T+1c_SPY | 0.23 [-0.50, 0.86] | 9.5 [-22.4, 42.7] |
| F5_NFP_REV_Tc->T+1c_SPY | -0.73 [-1.47, -0.05] | -34.3 [-67.7, -2.5] |
| F5_NFP_CONT_To->Tc_TLT | -0.60 [-1.24, 0.12] | -13.0 [-29.3, 2.6] |
| F5_NFP_REV_To->Tc_TLT | -0.36 [-1.20, 0.32] | -7.9 [-23.6, 8.3] |
| F5_NFP_CONT_Tc->T+1c_TLT | -0.21 [-0.89, 0.49] | -7.7 [-30.1, 14.6] |
| F5_NFP_REV_Tc->T+1c_TLT | -0.56 [-1.29, 0.15] | -17.1 [-39.4, 5.5] |

Neither continuation nor reversal of the 08:30 gap is profitable OOS. The best is NFP continuation on SPY from the T close to the T+1 close, Sharpe 0.23 [-0.50, 0.86]. Two reversal sleeves are significantly negative: NFP reversal SPY Tc->T+1c (-0.73 [-1.47, -0.05]) and CPI reversal TLT Tc->T+1c (-0.76 [-1.48, 0.01]). Their mirror continuation sleeves are not significantly positive, so this is cost drag, not a reversal edge.

### Year-by-year OOS annual excess return (primary cost, %)

| sleeve | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F1_FOMC_T-1c->To_QQQ | 6.1 | -1.8 | 5.8 | -0.3 | 1.8 | 0.5 | 0.9 |
| F1_FOMC_T-1c->To_SPY | 4.4 | -1.4 | 3.8 | -0.6 | 1.1 | 0.0 | -0.9 |
| F1_FOMC_T-1c->Tc_SPY | 4.2 | -0.4 | 3.3 | -0.6 | -2.0 | 0.6 | -5.2 |
| F1_FOMC_T-1c->Tc_QQQ | 6.9 | 0.8 | 6.9 | 1.2 | -0.6 | 1.4 | -3.2 |
| F2_ALLMACRO_T-1c->Tc_SPY | -5.0 | 2.6 | -5.3 | 7.5 | -2.3 | -9.0 | -15.3 |
| F3_NONMACRO_ONLY_SPY | 21.2 | 17.0 | -20.2 | 5.4 | 13.9 | 17.1 | 15.8 |
| F4_EVENWEEK_SPY | -0.8 | 8.2 | -1.6 | 4.7 | 3.4 | 1.5 | -2.4 |
| F4_ODDWEEK_SPY | 17.8 | 12.8 | -22.7 | 9.2 | 9.5 | 7.5 | 4.4 |
| F1_FOMC_BTC_pure_pre_1400ET |  | -5.2 | 11.9 | 3.1 | -3.1 | -0.5 | 2.8 |

## Caveats and unanswered questions

- Daily bars cannot isolate the Lucca-Moench window (14:00 ET on T-1 to 14:00 ET on T) for ETFs. `T-1c->Tc` mixes the pre-2pm drift with the 14:00-16:00 reaction, and `T-1c->To` stops at the open, before the morning part of the pre-FOMC drift. Intraday ETF data would close that gap. BTC is tested on the exact 14:00 ET clock.
- BTC "open" is 09:00 ET, not 09:30 ET. BTC prices are Binance USDT-M perpetual futures, not spot.
- Costs assume fills at the official open and close. Opening auctions on CPI/NFP mornings can be wider than 5 bps for IWM, HYG and UUP.
- Taxes are not modeled. These sleeves hold for about one day at a time, so gains would be short-term.
- The IEF and HYG FOMC-day spreads are the only OOS spreads with CI > 0. They did not exist in-sample and do not survive costs as long-only trades. A short-non-FOMC-days version was not pre-registered and is not tested.

## Verdict

**NO-GO.** The pre-FOMC drift, the macro-announcement-day premium and the even-week FOMC cycle all show up in-sample for equities and disappear or reverse in 2020-2026. No sleeve passes BH q < 0.05. The single OOS CI above zero (QQQ overnight into FOMC) fails BH, fails 10 bps, fades after 2022, and does not beat QQQ buy-and-hold.

## All pre-registered sleeves

Sharpe figures are excess over T-bills. Primary cost 5 bps/side (BTC 10); stress 10 bps/side (BTC 20). Event means are net of round-trip primary cost.

| sleeve | IS Sharpe | OOS Sharpe [95% CI] | OOS ann. excess | OOS diff vs own B&H [CI] | OOS diff vs SPY | BH q | 2023-26 Sharpe [CI] | stress OOS Sharpe [CI] | break-even bps/side | OOS ex-top-3 Sharpe | OOS event mean excess bps [CI] (n) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| F1_FOMC_T-1c->Tc_SPY | 0.49 | 0.00 [-0.75, 0.75] | 0.00% | -0.61 [-1.65, 0.40] | - | 1.000 | -0.61 [-1.41, 0.33] | -0.22 [-0.98, 0.55] | 5.0 | -0.38 | 0.0 [-33.3, 33.4] (55) |
| F1_FOMC_T-1c->To_SPY | 0.31 | 0.62 [-0.09, 1.17] | 0.93% | 0.01 [-1.06, 0.89] | - | 0.999 | -0.08 [-1.31, 0.80] | 0.09 [-0.75, 0.77] | 10.9 | 0.23 | 11.7 [-1.5, 25.7] (55) |
| F1_FOMC_To->Tc_SPY | 0.10 | -0.57 [-1.22, 0.18] | -1.72% | -1.18 [-2.18, -0.17] | - | 1.000 | -0.94 [-1.66, -0.10] | -0.82 [-1.45, -0.11] | -5.9 | -0.95 | -21.8 [-49.2, 7.1] (55) |
| F1_FOMC_Tc->T+1c_SPY | -0.66 | -0.51 [-1.06, 0.21] | -2.05% | -1.12 [-1.94, -0.24] | - | 1.000 | 0.26 [-0.65, 1.27] | -0.70 [-1.22, -0.04] | -8.0 | -0.72 | -26.0 [-64.3, 9.1] (55) |
| F1_FOMC_T+1o->T+2c_SPY | -0.46 | -0.74 [-1.38, -0.02] | -3.05% | -1.35 [-2.23, -0.53] | - | 1.000 | -0.58 [-1.48, 0.39] | -0.92 [-1.54, -0.22] | -14.3 | -1.00 | -38.6 [-75.6, -2.6] (55) |
| F1_FOMC_T-1c->Tc_QQQ | 0.58 | 0.40 [-0.33, 1.10] | 1.92% | -0.29 [-1.27, 0.64] | -0.21 | 1.000 | -0.08 [-0.96, 0.84] | 0.24 [-0.50, 0.95] | 17.2 | 0.07 | 24.4 [-19.0, 67.9] (55) |
| F1_FOMC_T-1c->To_QQQ | 0.51 | 0.88 [0.28, 1.39] | 1.85% | 0.19 [-0.76, 1.05] | 0.26 | 0.111 | 0.47 [-0.54, 1.23] | 0.52 [-0.21, 1.11] | 16.7 | 0.59 | 23.5 [5.2, 43.1] (55) |
| F1_FOMC_To->Tc_QQQ | 0.13 | -0.19 [-0.87, 0.58] | -0.73% | -0.88 [-1.83, 0.09] | -0.80 | 1.000 | -0.56 [-1.36, 0.36] | -0.39 [-1.06, 0.37] | 0.4 | -0.54 | -9.3 [-45.5, 27.1] (55) |
| F1_FOMC_Tc->T+1c_QQQ | -0.49 | -0.43 [-1.09, 0.32] | -2.26% | -1.13 [-1.94, -0.34] | -1.05 | 1.000 | 0.40 [-0.59, 1.33] | -0.58 [-1.21, 0.15] | -9.3 | -0.75 | -28.6 [-76.4, 17.9] (55) |
| F1_FOMC_T+1o->T+2c_QQQ | -0.39 | -0.64 [-1.29, 0.06] | -3.47% | -1.34 [-2.17, -0.51] | -1.26 | 1.000 | -0.46 [-1.36, 0.54] | -0.79 [-1.43, -0.10] | -17.0 | -0.88 | -44.0 [-92.0, 4.3] (55) |
| F1_FOMC_T-1c->Tc_IWM | 0.36 | 0.17 [-0.56, 0.91] | 0.86% | -0.16 [-1.13, 0.78] | -0.44 | 1.000 | -0.41 [-1.29, 0.58] | 0.01 [-0.72, 0.75] | 10.4 | -0.18 | 10.9 [-34.4, 56.8] (55) |
| F1_FOMC_T-1c->To_IWM | 0.35 | 0.51 [-0.26, 1.06] | 1.06% | 0.18 [-0.89, 1.08] | -0.11 | 1.000 | 0.18 [-1.20, 0.84] | 0.13 [-0.74, 0.75] | 11.7 | 0.02 | 13.4 [-4.8, 32.8] (55) |
| F1_FOMC_To->Tc_IWM | 0.06 | -0.22 [-0.86, 0.51] | -0.99% | -0.55 [-1.50, 0.41] | -0.84 | 1.000 | -0.64 [-1.50, 0.32] | -0.40 [-1.03, 0.31] | -1.3 | -0.52 | -12.6 [-54.2, 28.6] (55) |
| F1_FOMC_Tc->T+1c_IWM | -0.48 | -0.51 [-1.13, 0.26] | -3.01% | -0.84 [-1.71, 0.12] | -1.13 | 1.000 | 0.63 [-0.28, 1.54] | -0.65 [-1.24, 0.12] | -14.0 | -0.74 | -38.1 [-94.3, 12.8] (55) |
| F1_FOMC_T+1o->T+2c_IWM | -0.14 | -0.88 [-1.50, -0.15] | -5.29% | -1.21 [-2.04, -0.34] | -1.50 | 1.000 | -0.58 [-1.48, 0.40] | -1.01 [-1.62, -0.29] | -28.5 | -1.15 | -67.1 [-120.7, -15.5] (55) |
| F1_FOMC_T-1c->Tc_TLT | -0.06 | 0.26 [-0.52, 0.98] | 0.66% | 0.64 [-0.30, 1.57] | -0.35 | 1.000 | 0.39 [-0.64, 1.31] | -0.05 [-0.85, 0.69] | 9.2 | -0.11 | 8.4 [-15.6, 31.9] (55) |
| F1_FOMC_T-1c->To_TLT | -0.34 | 0.41 [-0.32, 1.12] | 0.54% | 0.79 [-0.15, 1.75] | -0.21 | 1.000 | 0.80 [-0.18, 1.63] | -0.19 [-0.90, 0.55] | 8.4 | 0.09 | 6.8 [-5.9, 18.9] (55) |
| F1_FOMC_To->Tc_TLT | -0.12 | -0.33 [-1.05, 0.42] | -0.67% | 0.05 [-0.86, 1.03] | -0.95 | 1.000 | -0.41 [-1.49, 0.59] | -0.72 [-1.44, 0.04] | 0.8 | -0.76 | -8.5 [-27.7, 10.3] (55) |
| F1_FOMC_Tc->T+1c_TLT | 0.21 | -0.22 [-0.92, 0.53] | -0.72% | 0.16 [-0.62, 0.94] | -0.83 | 1.000 | 0.15 [-0.86, 1.12] | -0.45 [-1.14, 0.29] | 0.4 | -0.56 | -9.1 [-40.5, 21.0] (55) |
| F1_FOMC_T+1o->T+2c_TLT | 0.11 | -0.19 [-1.03, 0.56] | -0.67% | 0.19 [-0.68, 1.03] | -0.80 | 1.000 | -0.20 [-1.23, 0.78] | -0.41 [-1.26, 0.34] | 0.8 | -0.59 | -8.4 [-41.8, 27.2] (55) |
| F1_FOMC_T-1c->Tc_IEF | -0.13 | 0.19 [-0.63, 0.90] | 0.29% | 0.60 [-0.35, 1.50] | -0.42 | 1.000 | 0.33 [-0.76, 1.24] | -0.33 [-1.22, 0.43] | 6.8 | -0.24 | 3.7 [-10.0, 17.7] (55) |
| F1_FOMC_T-1c->To_IEF | -0.78 | -0.19 [-1.04, 0.53] | -0.13% | 0.21 [-0.83, 1.20] | -0.80 | 1.000 | 0.14 [-0.95, 1.07] | -1.23 [-1.93, -0.50] | 4.2 | -0.75 | -1.6 [-7.8, 4.9] (55) |
| F1_FOMC_To->Tc_IEF | -0.17 | -0.31 [-1.15, 0.45] | -0.37% | 0.10 [-0.85, 1.01] | -0.92 | 1.000 | -0.25 [-1.43, 0.71] | -0.93 [-1.83, -0.11] | 2.6 | -0.89 | -4.7 [-15.8, 7.0] (55) |
| F1_FOMC_Tc->T+1c_IEF | -0.14 | -0.39 [-1.07, 0.36] | -0.56% | 0.01 [-0.78, 0.86] | -1.01 | 1.000 | 0.08 [-0.87, 1.08] | -0.93 [-1.56, -0.25] | 1.4 | -0.69 | -7.1 [-20.7, 5.5] (55) |
| F1_FOMC_T+1o->T+2c_IEF | -0.05 | -0.23 [-1.05, 0.47] | -0.39% | 0.17 [-0.68, 1.00] | -0.85 | 1.000 | -0.27 [-1.28, 0.68] | -0.69 [-1.52, 0.04] | 2.5 | -0.71 | -4.9 [-21.0, 11.7] (55) |
| F1_FOMC_T-1c->Tc_HYG | 0.60 | 0.37 [-0.40, 0.96] | 0.63% | 0.28 [-0.77, 1.20] | -0.25 | 1.000 | 0.06 [-1.10, 0.93] | -0.10 [-0.96, 0.60] | 9.0 | -0.08 | 7.9 [-7.1, 23.8] (55) |
| F1_FOMC_T-1c->To_HYG | 0.02 | 0.00 [-0.89, 0.66] | 0.00% | -0.09 [-1.25, 0.87] | -0.61 | 1.000 | -0.76 [-2.06, 0.26] | -1.17 [-1.99, -0.40] | 5.0 | -0.61 | 0.0 [-5.4, 6.0] (55) |
| F1_FOMC_To->Tc_HYG | 0.36 | -0.12 [-0.93, 0.59] | -0.17% | -0.21 [-1.25, 0.78] | -0.73 | 1.000 | -0.30 [-1.44, 0.62] | -0.67 [-1.49, 0.07] | 3.9 | -0.54 | -2.1 [-15.3, 11.0] (55) |
| F1_FOMC_Tc->T+1c_HYG | -0.67 | -0.70 [-1.21, -0.01] | -1.25% | -0.79 [-1.61, 0.05] | -1.32 | 1.000 | -0.08 [-1.04, 0.82] | -1.12 [-1.62, -0.56] | -2.9 | -0.98 | -15.8 [-33.0, -0.9] (55) |
| F1_FOMC_T+1o->T+2c_HYG | -0.15 | -0.75 [-1.29, -0.15] | -1.35% | -0.84 [-1.62, -0.04] | -1.37 | 1.000 | -0.99 [-1.92, -0.15] | -1.17 [-1.71, -0.60] | -3.6 | -1.03 | -17.2 [-32.0, -3.0] (55) |
| F1_FOMC_T-1c->Tc_GLD | 0.06 | 0.22 [-0.52, 0.93] | 0.79% | -0.35 [-1.31, 0.55] | -0.39 | 1.000 | 0.08 [-0.94, 1.02] | 0.00 [-0.74, 0.70] | 10.0 | -0.13 | 10.1 [-23.0, 42.6] (55) |
| F1_FOMC_T-1c->To_GLD | -0.44 | -0.10 [-0.73, 0.69] | -0.20% | -0.68 [-1.62, 0.36] | -0.71 | 1.000 | -0.08 [-0.91, 0.99] | -0.49 [-1.09, 0.24] | 3.8 | -0.42 | -2.5 [-21.0, 15.5] (55) |
| F1_FOMC_To->Tc_GLD | 0.08 | 0.07 [-0.65, 0.78] | 0.20% | -0.51 [-1.42, 0.37] | -0.55 | 1.000 | -0.09 [-1.05, 0.85] | -0.21 [-0.90, 0.50] | 6.3 | -0.26 | 2.5 [-23.1, 28.7] (55) |
| F1_FOMC_Tc->T+1c_GLD | -0.36 | -0.52 [-1.11, 0.24] | -1.96% | -1.09 [-1.95, -0.16] | -1.13 | 1.000 | -0.36 [-1.15, 0.68] | -0.72 [-1.28, 0.01] | -7.4 | -0.74 | -24.8 [-62.4, 9.3] (55) |
| F1_FOMC_T+1o->T+2c_GLD | -0.21 | -0.81 [-1.28, -0.18] | -4.79% | -1.39 [-2.12, -0.61] | -1.43 | 1.000 | -1.01 [-1.60, -0.23] | -0.94 [-1.41, -0.36] | -25.4 | -1.00 | -60.3 [-123.1, -7.7] (55) |
| F1_FOMC_T-1c->Tc_UUP | -0.86 | -0.82 [-1.54, -0.06] | -1.33% | -0.99 [-1.87, -0.03] | -1.43 | 1.000 | -0.50 [-1.48, 0.54] | -1.26 [-1.92, -0.55] | -3.4 | -1.17 | -16.8 [-31.8, -1.6] (55) |
| F1_FOMC_T-1c->To_UUP | -1.11 | -1.23 [-1.74, -0.55] | -1.19% | -1.41 [-2.23, -0.49] | -1.85 | 1.000 | -1.03 [-1.77, -0.04] | -1.78 [-2.15, -1.31] | -2.5 | -1.51 | -15.0 [-23.2, -6.7] (55) |
| F1_FOMC_To->Tc_UUP | -0.72 | -0.74 [-1.44, -0.03] | -0.93% | -0.92 [-1.81, 0.08] | -1.36 | 1.000 | -0.47 [-1.38, 0.44] | -1.32 [-1.96, -0.65] | -0.9 | -1.16 | -11.8 [-23.1, -0.3] (55) |
| F1_FOMC_Tc->T+1c_UUP | 0.06 | -0.35 [-1.10, 0.35] | -0.58% | -0.53 [-1.51, 0.52] | -0.97 | 1.000 | -0.45 [-1.34, 0.55] | -0.82 [-1.54, -0.14] | 1.3 | -0.66 | -7.3 [-22.4, 8.0] (55) |
| F1_FOMC_T+1o->T+2c_UUP | 0.02 | 0.17 [-0.48, 0.85] | 0.35% | -0.00 [-0.87, 0.91] | -0.44 | 1.000 | 0.08 [-0.78, 1.02] | -0.22 [-0.86, 0.44] | 7.2 | -0.12 | 4.4 [-13.7, 22.0] (55) |
| F1_FOMC_T-1c->Tc_BTC | 1.13 | 0.12 [-0.66, 0.81] | 1.02% | -0.25 [-1.41, 0.85] | -0.51 | 1.000 | -0.61 [-1.53, 0.31] | -0.07 [-0.88, 0.64] | 16.4 | -0.38 | 12.7 [-69.0, 95.6] (48) |
| F1_FOMC_T-1c->To_BTC | 0.01 | -0.18 [-0.94, 0.56] | -0.99% | -0.55 [-1.73, 0.61] | -0.81 | 1.000 | -0.37 [-1.39, 0.54] | -0.46 [-1.22, 0.26] | 3.9 | -0.65 | -12.3 [-67.6, 41.0] (48) |
| F1_FOMC_To->Tc_BTC | 1.27 | 0.06 [-0.75, 0.83] | 0.42% | -0.31 [-1.43, 0.81] | -0.57 | 1.000 | -0.82 [-1.62, 0.04] | -0.19 [-1.01, 0.61] | 12.6 | -0.41 | 5.2 [-60.0, 70.0] (48) |
| F1_FOMC_Tc->T+1c_BTC | -1.18 | -0.62 [-1.37, 0.13] | -5.40% | -0.99 [-1.87, -0.14] | -1.25 | 1.000 | -0.27 [-1.27, 0.72] | -0.80 [-1.53, -0.05] | -23.6 | -1.05 | -67.2 [-151.7, 23.9] (48) |
| F1_FOMC_T+1o->T+2c_BTC | -0.36 | -0.32 [-1.16, 0.40] | -3.96% | -0.70 [-1.68, 0.20] | -0.96 | 1.000 | -0.30 [-1.48, 0.53] | -0.45 [-1.30, 0.27] | -14.6 | -0.85 | -49.0 [-172.5, 72.0] (48) |
| F1_FOMC_T-1c->Tc_SPY+TLT | 0.38 | 0.14 [-0.62, 0.86] | 0.33% | -0.12 [-1.11, 0.89] | -0.48 | 1.000 | -0.16 [-1.12, 0.83] | -0.19 [-0.95, 0.56] | 7.1 | -0.20 | 4.2 [-17.8, 25.5] (55) |
| F1_FOMC_T-1c->To_SPY+TLT | 0.01 | 0.67 [-0.03, 1.27] | 0.73% | 0.42 [-0.60, 1.39] | 0.06 | 0.999 | 0.54 [-0.54, 1.31] | -0.06 [-0.84, 0.67] | 9.6 | 0.36 | 9.3 [-0.8, 19.3] (55) |
| F1_FOMC_To->Tc_SPY+TLT | -0.01 | -0.61 [-1.29, 0.13] | -1.19% | -0.86 [-1.82, 0.17] | -1.22 | 1.000 | -0.86 [-1.72, 0.08] | -0.99 [-1.65, -0.27] | -2.6 | -1.02 | -15.1 [-33.0, 2.8] (55) |
| F1_FOMC_Tc->T+1c_SPY+TLT | -0.47 | -0.50 [-1.18, 0.29] | -1.39% | -0.76 [-1.61, 0.08] | -1.12 | 1.000 | 0.25 [-0.74, 1.22] | -0.78 [-1.42, -0.01] | -3.8 | -0.83 | -17.6 [-42.4, 7.5] (55) |
| F1_FOMC_T+1o->T+2c_SPY+TLT | -0.35 | -0.74 [-1.44, -0.04] | -1.85% | -1.00 [-1.91, -0.08] | -1.36 | 1.000 | -0.57 [-1.39, 0.31] | -1.05 [-1.73, -0.36] | -6.7 | -1.00 | -23.5 [-46.8, -0.3] (55) |
| F1_FOMC_T-1c->Tc_SPY+GLD | 0.36 | 0.13 [-0.63, 0.86] | 0.40% | -0.64 [-1.63, 0.30] | -0.48 | 1.000 | -0.25 [-1.19, 0.78] | -0.13 [-0.89, 0.59] | 7.5 | -0.17 | 5.0 [-23.0, 33.2] (55) |
| F1_FOMC_T-1c->To_SPY+GLD | -0.05 | 0.27 [-0.45, 1.02] | 0.37% | -0.51 [-1.50, 0.52] | -0.35 | 1.000 | -0.09 [-0.99, 0.92] | -0.31 [-0.99, 0.47] | 7.3 | -0.07 | 4.6 [-8.0, 17.4] (55) |
| F1_FOMC_To->Tc_SPY+GLD | 0.11 | -0.30 [-0.98, 0.43] | -0.76% | -1.08 [-2.01, -0.15] | -0.92 | 1.000 | -0.56 [-1.43, 0.42] | -0.61 [-1.26, 0.11] | 0.2 | -0.63 | -9.6 [-33.0, 13.6] (55) |
| F1_FOMC_Tc->T+1c_SPY+GLD | -0.73 | -0.63 [-1.22, 0.12] | -2.01% | -1.41 [-2.28, -0.52] | -1.25 | 1.000 | -0.12 [-0.95, 0.97] | -0.87 [-1.42, -0.17] | -7.7 | -0.88 | -25.4 [-55.2, 2.8] (55) |
| F1_FOMC_T+1o->T+2c_SPY+GLD | -0.51 | -1.02 [-1.53, -0.41] | -3.93% | -1.80 [-2.57, -1.02] | -1.64 | 1.000 | -1.08 [-1.68, -0.29] | -1.22 [-1.71, -0.65] | -19.9 | -1.24 | -49.6 [-87.8, -14.8] (55) |
| F2_ALLMACRO_T-1c->Tc_SPY | 0.27 | -0.51 [-1.17, 0.21] | -3.80% | -1.12 [-1.80, -0.51] | - | 1.000 | -0.71 [-1.46, 0.29] | -0.91 [-1.56, -0.22] | -1.2 | -0.76 | -12.3 [-30.4, 5.8] (219) |
| F2_ALLMACRO_T-1c->To_SPY | -0.19 | -0.14 [-0.90, 0.65] | -0.65% | -0.75 [-1.52, -0.05] | - | 1.000 | -0.11 [-0.99, 0.99] | -0.80 [-1.52, -0.03] | 4.0 | -0.42 | -2.1 [-13.6, 9.3] (219) |
| F2_ALLMACRO_To->Tc_SPY | -0.14 | -1.16 [-1.79, -0.50] | -6.39% | -1.77 [-2.66, -1.00] | - | 1.000 | -1.57 [-2.29, -0.68] | -1.71 [-2.34, -1.06] | -5.2 | -1.53 | -20.3 [-33.1, -7.2] (219) |
| F2_ALLMACRO_Tc->T+1c_SPY | -0.89 | -0.57 [-1.24, 0.20] | -4.73% | -1.18 [-1.88, -0.56] | - | 1.000 | 0.44 [-0.48, 1.52] | -0.93 [-1.58, -0.25] | -2.7 | -0.82 | -15.3 [-34.5, 3.8] (219) |
| F2_ALLMACRO_T-1c->Tc_QQQ | 0.34 | -0.17 [-0.82, 0.50] | -1.69% | -0.87 [-1.56, -0.26] | -0.79 | 1.000 | -0.16 [-0.96, 0.81] | -0.49 [-1.14, 0.15] | 2.3 | -0.43 | -5.6 [-28.3, 18.2] (219) |
| F2_ALLMACRO_T-1c->To_QQQ | 0.02 | 0.06 [-0.69, 0.79] | 0.34% | -0.64 [-1.46, 0.13] | -0.56 | 1.000 | 0.28 [-0.62, 1.32] | -0.46 [-1.18, 0.23] | 5.5 | -0.22 | 1.1 [-13.8, 15.6] (219) |
| F2_ALLMACRO_To->Tc_QQQ | -0.14 | -0.73 [-1.37, -0.08] | -5.28% | -1.42 [-2.23, -0.71] | -1.35 | 1.000 | -0.94 [-1.75, 0.01] | -1.16 [-1.79, -0.52] | -3.4 | -1.02 | -16.8 [-33.6, 0.4] (219) |
| F2_ALLMACRO_Tc->T+1c_QQQ | -0.64 | -0.45 [-1.20, 0.37] | -4.57% | -1.14 [-1.90, -0.44] | -1.06 | 1.000 | 0.81 [-0.19, 1.89] | -0.75 [-1.48, 0.03] | -2.4 | -0.70 | -14.7 [-39.2, 8.9] (219) |
| F2_ALLMACRO_T-1c->Tc_IWM | 0.28 | -0.40 [-1.17, 0.33] | -4.07% | -0.73 [-1.47, -0.05] | -1.02 | 1.000 | -0.49 [-1.51, 0.55] | -0.70 [-1.46, 0.02] | -1.6 | -0.68 | -13.2 [-36.3, 11.6] (219) |
| F2_ALLMACRO_T-1c->To_IWM | -0.17 | 0.20 [-0.61, 0.99] | 1.33% | -0.13 [-0.99, 0.68] | -0.41 | 1.000 | 0.19 [-0.84, 1.28] | -0.28 [-1.06, 0.52] | 7.1 | -0.05 | 4.2 [-11.4, 20.3] (219) |
| F2_ALLMACRO_To->Tc_IWM | -0.01 | -1.12 [-1.76, -0.42] | -8.61% | -1.45 [-2.29, -0.71] | -1.73 | 1.000 | -1.33 [-2.25, -0.30] | -1.52 [-2.14, -0.82] | -8.7 | -1.37 | -27.4 [-45.3, -9.3] (219) |
| F2_ALLMACRO_Tc->T+1c_IWM | -0.83 | -0.40 [-1.11, 0.43] | -4.52% | -0.73 [-1.39, -0.06] | -1.02 | 1.000 | 0.55 [-0.44, 1.56] | -0.68 [-1.34, 0.11] | -2.4 | -0.63 | -14.6 [-40.2, 11.4] (219) |
| F2_ALLMACRO_T-1c->Tc_TLT | -0.66 | -0.62 [-1.38, 0.09] | -4.11% | -0.24 [-0.96, 0.46] | -1.24 | 1.000 | -0.78 [-1.83, 0.24] | -1.08 [-1.89, -0.35] | -1.7 | -0.98 | -13.3 [-28.8, 1.9] (219) |
| F2_ALLMACRO_T-1c->To_TLT | -1.04 | -0.73 [-1.63, 0.02] | -3.61% | -0.36 [-1.14, 0.35] | -1.35 | 1.000 | -0.67 [-1.68, 0.31] | -1.35 [-2.28, -0.52] | -0.7 | -1.18 | -11.5 [-22.8, 0.0] (219) |
| F2_ALLMACRO_To->Tc_TLT | -0.68 | -0.76 [-1.54, 0.00] | -3.70% | -0.39 [-1.31, 0.58] | -1.38 | 1.000 | -1.25 [-2.35, -0.11] | -1.40 [-2.20, -0.64] | -0.9 | -1.04 | -11.8 [-23.7, -0.9] (219) |
| F2_ALLMACRO_Tc->T+1c_TLT | 0.19 | -0.77 [-1.56, 0.01] | -4.45% | -0.39 [-1.15, 0.36] | -1.39 | 1.000 | -0.20 [-1.16, 0.74] | -1.29 [-2.07, -0.53] | -2.2 | -1.00 | -14.4 [-27.9, -1.0] (219) |
| F2_ALLMACRO_T-1c->Tc_IEF | -1.02 | -0.90 [-1.65, -0.17] | -3.03% | -0.50 [-1.26, 0.24] | -1.51 | 1.000 | -0.85 [-1.94, 0.09] | -1.78 [-2.58, -1.01] | 0.1 | -1.21 | -9.9 [-17.4, -2.1] (219) |
| F2_ALLMACRO_T-1c->To_IEF | -1.66 | -1.11 [-1.86, -0.41] | -2.91% | -0.71 [-1.47, 0.01] | -1.73 | 1.000 | -0.82 [-1.78, 0.09] | -2.19 [-2.91, -1.49] | 0.4 | -1.43 | -9.3 [-15.3, -3.1] (219) |
| F2_ALLMACRO_To->Tc_IEF | -1.28 | -1.49 [-2.33, -0.69] | -3.33% | -1.09 [-2.00, -0.16] | -2.10 | 1.000 | -1.86 [-3.06, -0.69] | -2.80 [-3.65, -1.99] | -0.3 | -1.86 | -10.6 [-15.9, -5.5] (219) |
| F2_ALLMACRO_Tc->T+1c_IEF | -0.58 | -1.26 [-2.06, -0.50] | -3.46% | -0.86 [-1.69, -0.06] | -1.88 | 1.000 | -0.70 [-1.74, 0.33] | -2.32 [-3.12, -1.58] | -0.6 | -1.55 | -11.2 [-17.7, -4.9] (219) |
| F2_ALLMACRO_T-1c->Tc_HYG | 0.04 | -0.71 [-1.47, 0.07] | -2.52% | -0.80 [-1.59, -0.10] | -1.33 | 1.000 | -0.69 [-1.83, 0.44] | -1.56 [-2.39, -0.80] | 0.9 | -1.08 | -8.2 [-16.5, 0.5] (219) |
| F2_ALLMACRO_T-1c->To_HYG | -0.55 | -0.88 [-1.66, -0.13] | -2.36% | -0.97 [-1.85, -0.22] | -1.49 | 1.000 | -0.96 [-1.93, 0.10] | -1.96 [-2.75, -1.21] | 1.2 | -1.33 | -7.5 [-13.8, -1.0] (219) |
| F2_ALLMACRO_To->Tc_HYG | -0.61 | -1.43 [-2.23, -0.72] | -3.37% | -1.52 [-2.52, -0.69] | -2.04 | 1.000 | -1.84 [-3.13, -0.65] | -2.67 [-3.50, -1.91] | -0.4 | -1.81 | -10.7 [-16.3, -4.9] (219) |
| F2_ALLMACRO_Tc->T+1c_HYG | -1.00 | -1.45 [-2.07, -0.85] | -5.49% | -1.54 [-2.34, -0.91] | -2.06 | 1.000 | -0.99 [-2.01, -0.06] | -2.21 [-2.97, -1.69] | -3.9 | -1.71 | -17.7 [-26.5, -9.4] (219) |
| F2_ALLMACRO_T-1c->Tc_GLD | -0.18 | -0.03 [-0.74, 0.73] | -0.22% | -0.61 [-1.36, 0.15] | -0.65 | 1.000 | -0.41 [-1.33, 0.53] | -0.47 [-1.17, 0.28] | 4.6 | -0.25 | -0.9 [-17.4, 14.8] (219) |
| F2_ALLMACRO_T-1c->To_GLD | -0.59 | -0.11 [-0.87, 0.67] | -0.51% | -0.68 [-1.52, 0.13] | -0.72 | 1.000 | -0.30 [-1.30, 0.75] | -0.75 [-1.48, -0.00] | 4.2 | -0.31 | -1.6 [-12.9, 9.6] (219) |
| F2_ALLMACRO_To->Tc_GLD | -0.34 | -0.66 [-1.36, 0.07] | -2.95% | -1.24 [-2.08, -0.40] | -1.28 | 1.000 | -1.01 [-2.00, -0.00] | -1.35 [-2.04, -0.66] | 0.3 | -0.91 | -9.4 [-20.3, 1.0] (219) |
| F2_ALLMACRO_Tc->T+1c_GLD | -0.55 | -0.41 [-1.11, 0.30] | -2.94% | -0.99 [-1.76, -0.22] | -1.02 | 1.000 | 0.06 [-0.88, 1.06] | -0.84 [-1.54, -0.14] | 0.2 | -0.62 | -9.6 [-26.7, 7.2] (219) |
| F2_ALLMACRO_T-1c->Tc_UUP | -0.97 | -1.26 [-1.92, -0.53] | -4.16% | -1.43 [-2.06, -0.72] | -1.87 | 1.000 | -1.03 [-1.91, -0.12] | -2.15 [-2.77, -1.50] | -1.8 | -1.47 | -13.5 [-21.4, -5.8] (219) |
| F2_ALLMACRO_T-1c->To_UUP | -0.84 | -1.74 [-2.33, -1.10] | -4.33% | -1.91 [-2.61, -1.22] | -2.35 | 1.000 | -1.82 [-2.59, -1.01] | -2.78 [-3.28, -2.28] | -1.9 | -1.95 | -13.8 [-19.7, -8.2] (219) |
| F2_ALLMACRO_To->Tc_UUP | -1.65 | -1.53 [-2.22, -0.81] | -3.05% | -1.71 [-2.45, -0.92] | -2.15 | 1.000 | -1.08 [-2.02, -0.09] | -2.97 [-3.60, -2.32] | 0.1 | -1.79 | -9.7 [-14.5, -5.0] (219) |
| F2_ALLMACRO_Tc->T+1c_UUP | -0.47 | -0.92 [-1.62, -0.27] | -2.43% | -1.09 [-1.88, -0.32] | -1.53 | 1.000 | -1.52 [-2.33, -0.72] | -2.03 [-2.74, -1.40] | 1.0 | -1.13 | -8.0 [-14.3, -1.4] (219) |
| F2_ALLMACRO_T-1c->Tc_BTC | 0.68 | -0.01 [-0.78, 0.80] | -0.13% | -0.38 [-1.36, 0.52] | -0.64 | 1.000 | -0.54 [-1.44, 0.28] | -0.35 [-1.14, 0.47] | 9.8 | -0.34 | -0.8 [-46.0, 43.8] (189) |
| F2_ALLMACRO_T-1c->To_BTC | 0.19 | 0.16 [-0.58, 0.91] | 2.16% | -0.21 [-1.23, 0.79] | -0.47 | 1.000 | 0.15 [-0.68, 0.95] | -0.32 [-1.06, 0.42] | 13.4 | -0.10 | 6.8 [-27.6, 39.0] (189) |
| F2_ALLMACRO_To->Tc_BTC | 0.36 | -0.65 [-1.40, 0.11] | -8.62% | -1.02 [-2.00, -0.03] | -1.29 | 1.000 | -1.39 [-2.19, -0.50] | -1.13 [-1.88, -0.35] | -3.6 | -0.97 | -27.2 [-60.2, 5.1] (189) |
| F2_ALLMACRO_Tc->T+1c_BTC | -1.06 | -0.36 [-1.22, 0.45] | -9.70% | -0.74 [-1.54, 0.03] | -1.00 | 1.000 | 0.15 [-0.95, 1.11] | -0.59 [-1.46, 0.23] | -5.6 | -0.74 | -31.0 [-97.9, 40.7] (189) |
| F2_ALLMACRO_T-1c->Tc_SPY+TLT | -0.29 | -0.75 [-1.47, -0.02] | -3.96% | -1.01 [-1.79, -0.27] | -1.37 | 1.000 | -1.01 [-1.97, 0.06] | -1.33 [-2.05, -0.59] | -1.4 | -1.08 | -12.8 [-25.5, 0.1] (219) |
| F2_ALLMACRO_T-1c->To_SPY+TLT | -1.17 | -0.60 [-1.31, 0.08] | -2.13% | -0.85 [-1.73, -0.05] | -1.21 | 1.000 | -0.53 [-1.56, 0.48] | -1.45 [-2.16, -0.76] | 1.6 | -0.99 | -6.8 [-15.3, 1.7] (219) |
| F2_ALLMACRO_To->Tc_SPY+TLT | -0.63 | -1.28 [-2.01, -0.54] | -5.04% | -1.53 [-2.50, -0.64] | -1.89 | 1.000 | -1.86 [-2.81, -0.82] | -2.04 [-2.79, -1.28] | -3.0 | -1.62 | -16.0 [-25.5, -6.7] (219) |
| F2_ALLMACRO_Tc->T+1c_SPY+TLT | -0.84 | -0.92 [-1.64, -0.13] | -4.56% | -1.17 [-1.92, -0.44] | -1.53 | 1.000 | 0.15 [-0.76, 1.06] | -1.53 [-2.23, -0.79] | -2.4 | -1.18 | -14.7 [-26.6, -3.3] (219) |
| F2_ALLMACRO_T-1c->Tc_SPY+GLD | 0.06 | -0.35 [-1.04, 0.40] | -2.02% | -1.13 [-1.86, -0.41] | -0.97 | 1.000 | -0.70 [-1.50, 0.27] | -0.89 [-1.57, -0.15] | 1.7 | -0.60 | -6.7 [-20.4, 7.1] (219) |
| F2_ALLMACRO_T-1c->To_SPY+GLD | -0.58 | -0.15 [-0.94, 0.63] | -0.58% | -0.93 [-1.75, -0.16] | -0.77 | 1.000 | -0.28 [-1.30, 0.83] | -0.97 [-1.72, -0.20] | 4.1 | -0.45 | -1.8 [-11.0, 7.4] (219) |
| F2_ALLMACRO_To->Tc_SPY+GLD | -0.33 | -1.15 [-1.80, -0.48] | -4.67% | -1.93 [-2.80, -1.10] | -1.77 | 1.000 | -1.57 [-2.42, -0.63] | -1.90 [-2.54, -1.25] | -2.4 | -1.47 | -14.9 [-24.4, -5.4] (219) |
| F2_ALLMACRO_Tc->T+1c_SPY+GLD | -1.10 | -0.60 [-1.33, 0.20] | -3.83% | -1.38 [-2.12, -0.65] | -1.22 | 1.000 | 0.26 [-0.67, 1.34] | -1.08 [-1.79, -0.35] | -1.2 | -0.86 | -12.4 [-27.5, 2.2] (219) |
| F2_CPI_T-1c->Tc_SPY | 0.14 | -0.41 [-1.10, 0.32] | -2.08% | -1.03 [-1.92, -0.30] | - | 1.000 | -0.13 [-0.97, 0.99] | -0.65 [-1.32, 0.09] | -3.7 | -0.80 | -17.5 [-47.8, 13.9] (83) |
| F2_CPI_T-1c->To_SPY | -0.31 | -0.17 [-0.93, 0.58] | -0.58% | -0.78 [-1.68, -0.06] | - | 1.000 | 0.16 [-0.73, 1.31] | -0.51 [-1.23, 0.24] | 2.6 | -0.60 | -4.9 [-27.4, 16.6] (83) |
| F2_CPI_To->Tc_SPY | 0.04 | -0.80 [-1.61, -0.07] | -2.70% | -1.41 [-2.47, -0.57] | - | 1.000 | -1.00 [-1.72, -0.11] | -1.14 [-1.97, -0.37] | -6.3 | -1.43 | -22.7 [-42.6, -1.9] (83) |
| F2_CPI_Tc->T+1c_SPY | -0.49 | -0.23 [-0.77, 0.67] | -1.25% | -0.84 [-1.55, -0.07] | - | 1.000 | 1.06 [0.23, 1.81] | -0.44 [-0.94, 0.34] | -0.2 | -0.41 | -10.4 [-47.5, 20.0] (83) |
| F2_CPI_T-1c->Tc_QQQ | 0.29 | -0.04 [-0.77, 0.68] | -0.25% | -0.73 [-1.57, 0.01] | -0.66 | 1.000 | 0.34 [-0.59, 1.41] | -0.23 [-0.95, 0.48] | 3.9 | -0.38 | -2.1 [-40.8, 36.9] (83) |
| F2_CPI_T-1c->To_QQQ | -0.27 | 0.06 [-0.69, 0.77] | 0.27% | -0.63 [-1.54, 0.14] | -0.55 | 1.000 | 0.43 [-0.52, 1.51] | -0.21 [-0.95, 0.51] | 6.1 | -0.35 | 2.2 [-25.8, 29.8] (83) |
| F2_CPI_To->Tc_QQQ | 0.18 | -0.40 [-1.12, 0.28] | -1.72% | -1.09 [-2.00, -0.29] | -1.01 | 1.000 | -0.32 [-1.22, 0.68] | -0.67 [-1.41, 0.03] | -2.2 | -0.85 | -14.4 [-40.4, 13.3] (83) |
| F2_CPI_Tc->T+1c_QQQ | -0.39 | -0.05 [-0.64, 0.80] | -0.29% | -0.74 [-1.50, 0.09] | -0.66 | 1.000 | 1.14 [0.31, 1.86] | -0.24 [-0.82, 0.56] | 3.8 | -0.30 | -2.4 [-43.8, 35.1] (83) |
| F2_CPI_T-1c->Tc_IWM | 0.26 | -0.61 [-1.36, 0.16] | -4.25% | -0.94 [-1.93, -0.11] | -1.23 | 1.000 | -0.18 [-1.14, 0.78] | -0.78 [-1.52, -0.02] | -12.8 | -1.06 | -35.7 [-77.6, 6.9] (83) |
| F2_CPI_T-1c->To_IWM | -0.46 | 0.08 [-0.71, 0.82] | 0.36% | -0.25 [-1.26, 0.63] | -0.54 | 1.000 | 0.51 [-0.54, 1.56] | -0.18 [-0.95, 0.59] | 6.5 | -0.27 | 3.1 [-26.6, 33.3] (83) |
| F2_CPI_To->Tc_IWM | 0.27 | -1.17 [-1.82, -0.42] | -5.81% | -1.50 [-2.40, -0.61] | -1.78 | 1.000 | -1.23 [-2.13, -0.35] | -1.39 [-2.04, -0.66] | -19.4 | -1.58 | -48.8 [-78.3, -19.4] (83) |
| F2_CPI_Tc->T+1c_IWM | -0.53 | -0.06 [-0.69, 0.85] | -0.47% | -0.39 [-1.15, 0.44] | -0.68 | 1.000 | 0.78 [-0.12, 1.58] | -0.23 [-0.81, 0.62] | 3.0 | -0.27 | -3.9 [-52.2, 38.6] (83) |
| F2_CPI_T-1c->Tc_TLT | -0.13 | -0.41 [-1.15, 0.31] | -1.70% | -0.03 [-0.90, 0.90] | -1.02 | 1.000 | -0.88 [-1.70, 0.03] | -0.69 [-1.41, 0.01] | -2.1 | -0.76 | -14.3 [-40.7, 11.5] (83) |
| F2_CPI_T-1c->To_TLT | -0.23 | -0.23 [-1.00, 0.47] | -0.62% | 0.15 [-0.70, 0.96] | -0.84 | 1.000 | -0.41 [-1.53, 0.55] | -0.65 [-1.41, 0.05] | 2.4 | -0.68 | -5.2 [-21.8, 11.7] (83) |
| F2_CPI_To->Tc_TLT | -0.47 | -0.62 [-1.26, 0.09] | -2.25% | -0.24 [-1.12, 0.77] | -1.23 | 1.000 | -1.33 [-2.09, -0.39] | -0.93 [-1.57, -0.29] | -4.4 | -0.97 | -18.9 [-42.1, 3.0] (83) |
| F2_CPI_Tc->T+1c_TLT | 0.11 | 0.08 [-0.65, 0.82] | 0.24% | 0.45 [-0.39, 1.35] | -0.54 | 1.000 | 0.53 [-0.31, 1.29] | -0.30 [-1.01, 0.43] | 6.0 | -0.22 | 2.0 [-18.0, 21.6] (83) |
| F2_CPI_T-1c->Tc_IEF | -0.47 | -0.45 [-1.20, 0.23] | -0.93% | -0.05 [-0.94, 0.83] | -1.06 | 1.000 | -0.72 [-1.61, 0.20] | -1.01 [-1.75, -0.31] | 1.1 | -0.89 | -7.8 [-20.8, 5.2] (83) |
| F2_CPI_T-1c->To_IEF | -0.77 | -0.33 [-1.15, 0.40] | -0.54% | 0.08 [-0.85, 0.94] | -0.94 | 1.000 | -0.26 [-1.32, 0.75] | -1.01 [-1.78, -0.29] | 2.8 | -0.81 | -4.5 [-14.5, 5.9] (83) |
| F2_CPI_To->Tc_IEF | -0.78 | -1.05 [-1.70, -0.39] | -1.58% | -0.65 [-1.51, 0.27] | -1.67 | 1.000 | -1.79 [-2.52, -0.94] | -1.77 [-2.39, -1.16] | -1.6 | -1.41 | -13.3 [-22.9, -4.3] (83) |
| F2_CPI_Tc->T+1c_IEF | -0.46 | -0.37 [-1.09, 0.32] | -0.59% | 0.04 [-0.88, 0.91] | -0.98 | 1.000 | -0.03 [-0.96, 0.76] | -1.08 [-1.83, -0.40] | 2.5 | -0.82 | -5.0 [-15.0, 5.1] (83) |
| F2_CPI_T-1c->Tc_HYG | -0.32 | -0.59 [-1.33, 0.15] | -1.48% | -0.68 [-1.59, 0.07] | -1.20 | 1.000 | -0.47 [-1.34, 0.57] | -1.04 [-1.81, -0.31] | -1.2 | -1.06 | -12.5 [-28.4, 3.3] (83) |
| F2_CPI_T-1c->To_HYG | -0.57 | -0.41 [-1.20, 0.32] | -0.86% | -0.50 [-1.44, 0.25] | -1.02 | 1.000 | -0.15 [-1.15, 0.94] | -0.95 [-1.75, -0.19] | 1.4 | -0.98 | -7.2 [-20.2, 6.2] (83) |
| F2_CPI_To->Tc_HYG | -0.55 | -1.29 [-2.11, -0.53] | -1.82% | -1.38 [-2.42, -0.51] | -1.91 | 1.000 | -1.95 [-2.55, -1.28] | -2.03 [-2.85, -1.25] | -2.6 | -2.01 | -15.3 [-23.3, -6.5] (83) |
| F2_CPI_Tc->T+1c_HYG | -0.52 | -0.85 [-1.25, -0.29] | -2.14% | -0.94 [-1.70, -0.27] | -1.46 | 1.000 | -0.21 [-1.29, 0.60] | -1.29 [-1.75, -0.92] | -4.0 | -1.03 | -18.0 [-34.8, -4.0] (83) |
| F2_CPI_T-1c->Tc_GLD | -0.10 | 0.10 [-0.67, 0.95] | 0.39% | -0.48 [-1.31, 0.41] | -0.52 | 1.000 | -0.46 [-1.29, 0.55] | -0.20 [-0.92, 0.64] | 6.7 | -0.20 | 3.3 [-22.0, 27.6] (83) |
| F2_CPI_T-1c->To_GLD | -0.15 | 0.18 [-0.61, 1.00] | 0.55% | -0.40 [-1.27, 0.51] | -0.44 | 1.000 | -0.21 [-1.18, 0.85] | -0.21 [-0.96, 0.61] | 7.3 | -0.11 | 4.6 [-14.6, 23.4] (83) |
| F2_CPI_To->Tc_GLD | -0.36 | -0.55 [-1.24, 0.20] | -1.35% | -1.12 [-2.01, -0.22] | -1.16 | 1.000 | -1.12 [-1.80, -0.23] | -1.02 [-1.70, -0.31] | -0.7 | -0.92 | -11.3 [-26.9, 4.0] (83) |
| F2_CPI_Tc->T+1c_GLD | -0.17 | -0.09 [-0.82, 0.69] | -0.41% | -0.67 [-1.52, 0.21] | -0.71 | 1.000 | 0.25 [-0.71, 1.27] | -0.36 [-1.08, 0.41] | 3.3 | -0.41 | -3.5 [-31.8, 23.7] (83) |
| F2_CPI_T-1c->Tc_UUP | -0.70 | -0.92 [-1.54, -0.22] | -2.02% | -1.10 [-1.70, -0.40] | -1.54 | 1.000 | -0.96 [-1.74, -0.04] | -1.43 [-1.99, -0.79] | -3.5 | -1.23 | -16.9 [-30.2, -4.1] (83) |
| F2_CPI_T-1c->To_UUP | -0.64 | -1.29 [-1.79, -0.66] | -2.17% | -1.46 [-2.14, -0.72] | -1.90 | 1.000 | -1.48 [-2.14, -0.66] | -1.83 [-2.25, -1.35] | -4.1 | -1.50 | -18.2 [-28.4, -8.8] (83) |
| F2_CPI_To->Tc_UUP | -0.93 | -0.93 [-1.59, -0.24] | -1.04% | -1.11 [-1.76, -0.37] | -1.54 | 1.000 | -0.81 [-1.71, 0.12] | -1.89 [-2.48, -1.29] | 0.6 | -1.27 | -8.7 [-15.7, -2.1] (83) |
| F2_CPI_Tc->T+1c_UUP | -0.52 | -0.62 [-1.32, 0.12] | -1.03% | -0.80 [-1.64, 0.02] | -1.23 | 1.000 | -0.87 [-1.75, 0.05] | -1.30 [-1.99, -0.59] | 0.7 | -0.96 | -8.6 [-18.7, 2.0] (83) |
| F2_CPI_T-1c->Tc_BTC | 0.10 | 0.19 [-0.65, 0.98] | 2.26% | -0.18 [-1.30, 0.81] | -0.45 | 1.000 | 0.28 [-0.73, 1.09] | -0.01 [-0.88, 0.78] | 19.5 | -0.23 | 18.9 [-61.5, 100.6] (71) |
| F2_CPI_T-1c->To_BTC | 0.28 | 0.54 [-0.28, 1.33] | 5.07% | 0.16 [-0.91, 1.21] | -0.10 | 1.000 | 0.86 [-0.08, 1.64] | 0.29 [-0.52, 1.11] | 31.3 | 0.22 | 42.6 [-21.0, 106.6] (71) |
| F2_CPI_To->Tc_BTC | -0.48 | -0.66 [-1.44, 0.09] | -5.15% | -1.03 [-2.15, -0.00] | -1.30 | 1.000 | -0.80 [-1.74, 0.17] | -0.96 [-1.74, -0.20] | -11.6 | -1.07 | -43.2 [-94.6, 9.0] (71) |
| F2_CPI_Tc->T+1c_BTC | -0.83 | -0.00 [-0.71, 0.87] | -0.06% | -0.38 [-1.22, 0.55] | -0.64 | 1.000 | 0.84 [-0.07, 1.54] | -0.17 [-0.86, 0.68] | 9.7 | -0.29 | -0.5 [-104.0, 92.9] (71) |
| F2_CPI_T-1c->Tc_SPY+TLT | 0.03 | -0.49 [-1.20, 0.24] | -1.89% | -0.74 [-1.61, 0.04] | -1.10 | 1.000 | -0.61 [-1.38, 0.32] | -0.79 [-1.50, -0.09] | -2.9 | -0.94 | -15.8 [-40.2, 8.5] (83) |
| F2_CPI_T-1c->To_SPY+TLT | -0.46 | -0.22 [-0.99, 0.51] | -0.60% | -0.47 [-1.38, 0.35] | -0.84 | 1.000 | -0.14 [-1.10, 0.90] | -0.65 [-1.41, 0.08] | 2.5 | -0.73 | -5.1 [-22.1, 12.3] (83) |
| F2_CPI_To->Tc_SPY+TLT | -0.29 | -0.88 [-1.56, -0.18] | -2.48% | -1.14 [-2.09, -0.25] | -1.50 | 1.000 | -1.52 [-2.15, -0.78] | -1.29 [-1.99, -0.59] | -5.4 | -1.38 | -20.8 [-37.6, -3.4] (83) |
| F2_CPI_Tc->T+1c_SPY+TLT | -0.49 | -0.16 [-0.76, 0.70] | -0.51% | -0.42 [-1.21, 0.50] | -0.78 | 1.000 | 1.06 [0.27, 1.71] | -0.55 [-1.07, 0.18] | 2.9 | -0.40 | -4.2 [-25.1, 13.8] (83) |
| F2_CPI_T-1c->Tc_SPY+GLD | 0.03 | -0.24 [-0.97, 0.56] | -0.85% | -1.01 [-1.83, -0.25] | -0.85 | 1.000 | -0.39 [-1.19, 0.69] | -0.57 [-1.27, 0.20] | 1.4 | -0.58 | -7.1 [-30.2, 15.0] (83) |
| F2_CPI_T-1c->To_SPY+GLD | -0.32 | -0.01 [-0.78, 0.78] | -0.02% | -0.78 [-1.67, 0.04] | -0.62 | 1.000 | -0.06 [-1.00, 1.05] | -0.44 [-1.18, 0.34] | 4.9 | -0.40 | -0.2 [-17.5, 17.1] (83) |
| F2_CPI_To->Tc_SPY+GLD | -0.22 | -0.86 [-1.59, -0.11] | -2.02% | -1.64 [-2.63, -0.77] | -1.48 | 1.000 | -1.28 [-1.98, -0.53] | -1.34 [-2.09, -0.57] | -3.5 | -1.40 | -17.0 [-30.8, -2.7] (83) |
| F2_CPI_Tc->T+1c_SPY+GLD | -0.54 | -0.20 [-0.82, 0.66] | -0.83% | -0.97 [-1.75, -0.14] | -0.81 | 1.000 | 0.67 [-0.30, 1.58] | -0.48 [-1.08, 0.27] | 1.5 | -0.43 | -7.0 [-35.2, 16.8] (83) |
| F2_NFP_T-1c->Tc_SPY | 0.05 | -0.41 [-1.07, 0.38] | -1.78% | -1.03 [-1.82, -0.33] | - | 1.000 | -0.50 [-1.20, 0.48] | -0.68 [-1.33, 0.07] | -2.5 | -0.67 | -15.0 [-42.6, 10.6] (83) |
| F2_NFP_T-1c->To_SPY | -0.19 | -0.30 [-0.94, 0.50] | -0.87% | -0.92 [-1.66, -0.24] | - | 1.000 | -0.21 [-1.02, 0.70] | -0.70 [-1.30, 0.06] | 1.3 | -0.58 | -7.3 [-26.1, 10.0] (83) |
| F2_NFP_To->Tc_SPY | -0.16 | -0.67 [-1.27, 0.04] | -2.11% | -1.29 [-2.15, -0.47] | - | 1.000 | -0.87 [-1.54, 0.05] | -1.04 [-1.58, -0.39] | -3.8 | -0.93 | -17.7 [-37.5, 1.1] (83) |
| F2_NFP_Tc->T+1c_SPY | -0.50 | -0.44 [-1.08, 0.18] | -2.34% | -1.06 [-1.92, -0.36] | - | 1.000 | -0.44 [-1.20, 0.48] | -0.66 [-1.32, -0.06] | -4.8 | -0.85 | -19.6 [-52.8, 12.3] (83) |
| F2_NFP_T-1c->Tc_QQQ | -0.07 | -0.54 [-1.18, 0.23] | -3.10% | -1.24 [-1.98, -0.47] | -1.16 | 1.000 | -0.40 [-1.10, 0.55] | -0.75 [-1.37, -0.01] | -8.0 | -0.75 | -26.0 [-61.5, 7.1] (83) |
| F2_NFP_T-1c->To_QQQ | -0.13 | -0.44 [-1.05, 0.29] | -1.58% | -1.13 [-1.90, -0.34] | -1.06 | 1.000 | -0.15 [-0.98, 0.81] | -0.76 [-1.33, -0.07] | -1.6 | -0.69 | -13.3 [-36.7, 7.9] (83) |
| F2_NFP_To->Tc_QQQ | -0.30 | -0.64 [-1.28, 0.07] | -2.72% | -1.33 [-2.15, -0.51] | -1.26 | 1.000 | -0.68 [-1.39, 0.27] | -0.91 [-1.52, -0.24] | -6.4 | -0.89 | -22.8 [-49.3, 2.7] (83) |
| F2_NFP_Tc->T+1c_QQQ | -0.34 | -0.43 [-1.06, 0.22] | -2.75% | -1.13 [-1.93, -0.39] | -1.05 | 1.000 | -0.09 [-0.94, 0.86] | -0.62 [-1.25, 0.02] | -6.6 | -0.84 | -23.1 [-63.2, 15.6] (83) |
| F2_NFP_T-1c->Tc_IWM | 0.10 | -0.17 [-0.94, 0.61] | -0.95% | -0.50 [-1.32, 0.23] | -0.78 | 1.000 | -0.27 [-1.18, 0.79] | -0.38 [-1.14, 0.41] | 1.0 | -0.50 | -8.0 [-42.9, 27.8] (83) |
| F2_NFP_T-1c->To_IWM | -0.13 | 0.05 [-0.64, 0.84] | 0.23% | -0.28 [-1.07, 0.50] | -0.56 | 1.000 | -0.20 [-1.01, 0.81] | -0.22 [-0.91, 0.57] | 6.0 | -0.24 | 1.9 [-25.6, 28.8] (83) |
| F2_NFP_To->Tc_IWM | -0.08 | -0.59 [-1.25, 0.08] | -2.36% | -0.91 [-1.83, -0.07] | -1.20 | 1.000 | -0.51 [-1.36, 0.62] | -0.87 [-1.53, -0.21] | -4.9 | -0.87 | -19.8 [-44.7, 4.7] (83) |
| F2_NFP_Tc->T+1c_IWM | -0.49 | -0.35 [-0.99, 0.34] | -2.37% | -0.67 [-1.46, -0.01] | -0.96 | 1.000 | -0.52 [-1.34, 0.35] | -0.52 [-1.17, 0.14] | -5.0 | -0.74 | -19.9 [-61.7, 20.4] (83) |
| F2_NFP_T-1c->Tc_TLT | -0.68 | -0.63 [-1.52, 0.14] | -2.86% | -0.25 [-1.11, 0.53] | -1.25 | 1.000 | -0.58 [-1.62, 0.35] | -0.89 [-1.78, -0.09] | -7.0 | -1.23 | -24.0 [-51.5, 4.2] (83) |
| F2_NFP_T-1c->To_TLT | -0.83 | -0.85 [-1.76, -0.06] | -3.30% | -0.47 [-1.37, 0.32] | -1.46 | 1.000 | -0.79 [-1.66, 0.10] | -1.13 [-2.01, -0.31] | -8.8 | -1.48 | -27.7 [-49.9, -3.1] (83) |
| F2_NFP_To->Tc_TLT | -0.60 | -0.30 [-1.10, 0.42] | -0.75% | 0.08 [-0.91, 0.98] | -0.91 | 1.000 | -0.39 [-1.45, 0.60] | -0.76 [-1.60, -0.01] | 1.9 | -0.73 | -6.3 [-21.7, 9.1] (83) |
| F2_NFP_Tc->T+1c_TLT | -0.02 | -1.00 [-1.64, -0.34] | -3.58% | -0.62 [-1.42, 0.19] | -1.61 | 1.000 | -0.90 [-1.70, -0.02] | -1.31 [-1.93, -0.66] | -10.0 | -1.38 | -30.1 [-51.9, -8.1] (83) |
| F2_NFP_T-1c->Tc_IEF | -0.83 | -1.04 [-1.78, -0.31] | -2.30% | -0.63 [-1.46, 0.16] | -1.65 | 1.000 | -0.86 [-1.85, 0.06] | -1.53 [-2.25, -0.82] | -4.6 | -1.49 | -19.3 [-32.7, -5.7] (83) |
| F2_NFP_T-1c->To_IEF | -0.98 | -1.08 [-1.74, -0.38] | -2.12% | -0.68 [-1.45, 0.11] | -1.70 | 1.000 | -0.80 [-1.66, 0.07] | -1.59 [-2.17, -0.95] | -3.9 | -1.49 | -17.8 [-29.4, -6.4] (83) |
| F2_NFP_To->Tc_IEF | -1.25 | -1.19 [-2.03, -0.40] | -1.37% | -0.79 [-1.87, 0.16] | -1.81 | 1.000 | -1.31 [-2.38, -0.28] | -2.09 [-2.90, -1.33] | -0.8 | -1.77 | -11.5 [-18.7, -4.3] (83) |
| F2_NFP_Tc->T+1c_IEF | -0.51 | -1.32 [-1.94, -0.68] | -2.26% | -0.92 [-1.73, -0.11] | -1.94 | 1.000 | -1.12 [-1.96, -0.27] | -1.93 [-2.52, -1.32] | -4.5 | -1.74 | -19.0 [-29.0, -8.4] (83) |
| F2_NFP_T-1c->Tc_HYG | -0.17 | -0.96 [-1.62, -0.23] | -1.72% | -1.05 [-1.85, -0.35] | -1.57 | 1.000 | -0.74 [-1.69, 0.19] | -1.57 [-2.21, -0.90] | -2.2 | -1.32 | -14.5 [-25.7, -3.9] (83) |
| F2_NFP_T-1c->To_HYG | -0.30 | -0.92 [-1.47, -0.24] | -1.46% | -1.01 [-1.80, -0.29] | -1.53 | 1.000 | -0.84 [-1.50, -0.04] | -1.56 [-2.02, -1.01] | -1.1 | -1.22 | -12.2 [-22.3, -2.9] (83) |
| F2_NFP_To->Tc_HYG | -0.84 | -1.14 [-1.85, -0.56] | -1.46% | -1.23 [-2.23, -0.45] | -1.75 | 1.000 | -1.49 [-2.68, -0.41] | -1.96 [-2.80, -1.40] | -1.1 | -1.49 | -12.2 [-20.1, -5.1] (83) |
| F2_NFP_Tc->T+1c_HYG | -0.59 | -1.06 [-1.81, -0.53] | -2.58% | -1.15 [-2.21, -0.46] | -1.67 | 1.000 | -1.46 [-2.11, -0.68] | -1.51 [-2.43, -0.97] | -5.8 | -1.40 | -21.6 [-37.5, -8.0] (83) |
| F2_NFP_T-1c->Tc_GLD | -0.11 | -0.29 [-0.94, 0.42] | -1.27% | -0.86 [-1.65, 0.01] | -0.90 | 1.000 | -0.31 [-1.15, 0.64] | -0.55 [-1.19, 0.14] | -0.3 | -0.56 | -10.6 [-39.4, 16.9] (83) |
| F2_NFP_T-1c->To_GLD | -0.49 | -0.21 [-0.90, 0.50] | -0.66% | -0.79 [-1.60, 0.11] | -0.82 | 1.000 | -0.13 [-1.01, 0.79] | -0.58 [-1.23, 0.09] | 2.2 | -0.54 | -5.5 [-25.0, 13.8] (83) |
| F2_NFP_To->Tc_GLD | -0.04 | -0.74 [-1.43, -0.04] | -1.82% | -1.32 [-2.21, -0.42] | -1.35 | 1.000 | -0.81 [-1.69, 0.21] | -1.20 [-1.85, -0.54] | -2.6 | -1.06 | -15.3 [-30.7, 0.1] (83) |
| F2_NFP_Tc->T+1c_GLD | -0.21 | -0.21 [-0.88, 0.48] | -0.89% | -0.79 [-1.64, 0.09] | -0.83 | 1.000 | 0.12 [-0.75, 1.02] | -0.50 [-1.13, 0.19] | 1.3 | -0.53 | -7.4 [-33.8, 17.6] (83) |
| F2_NFP_T-1c->Tc_UUP | -0.29 | -0.55 [-1.17, 0.15] | -1.06% | -0.73 [-1.56, 0.16] | -1.17 | 1.000 | -0.40 [-1.25, 0.46] | -1.15 [-1.73, -0.53] | 0.6 | -0.86 | -8.9 [-20.6, 2.9] (83) |
| F2_NFP_T-1c->To_UUP | -0.08 | -0.72 [-1.33, -0.05] | -1.16% | -0.90 [-1.72, -0.03] | -1.33 | 1.000 | -0.79 [-1.53, 0.03] | -1.37 [-1.89, -0.80] | 0.1 | -1.01 | -9.8 [-19.5, -0.1] (83) |
| F2_NFP_To->Tc_UUP | -1.33 | -0.99 [-1.66, -0.28] | -1.08% | -1.17 [-2.10, -0.19] | -1.61 | 1.000 | -0.55 [-1.41, 0.39] | -1.96 [-2.61, -1.34] | 0.5 | -1.39 | -9.1 [-15.9, -2.4] (83) |
| F2_NFP_Tc->T+1c_UUP | -0.61 | -0.55 [-1.26, 0.19] | -0.73% | -0.73 [-1.68, 0.17] | -1.16 | 1.000 | -1.54 [-2.20, -0.82] | -1.40 [-2.07, -0.70] | 1.9 | -0.90 | -6.1 [-14.6, 1.9] (83) |
| F2_NFP_T-1c->Tc_BTC | 0.15 | -0.34 [-1.09, 0.38] | -3.55% | -0.71 [-1.64, 0.18] | -0.98 | 1.000 | -0.70 [-1.54, 0.30] | -0.57 [-1.32, 0.14] | -4.9 | -0.80 | -29.8 [-101.4, 39.6] (71) |
| F2_NFP_T-1c->To_BTC | -0.07 | -0.21 [-0.89, 0.54] | -1.49% | -0.58 [-1.56, 0.42] | -0.84 | 1.000 | -0.29 [-1.05, 0.67] | -0.53 [-1.20, 0.20] | 3.8 | -0.52 | -12.5 [-63.4, 34.6] (71) |
| F2_NFP_To->Tc_BTC | 0.02 | -0.51 [-1.26, 0.27] | -4.36% | -0.88 [-1.90, 0.16] | -1.14 | 1.000 | -0.88 [-1.60, 0.12] | -0.78 [-1.51, -0.02] | -8.3 | -0.95 | -36.6 [-95.7, 19.4] (71) |
| F2_NFP_Tc->T+1c_BTC | -0.28 | -0.22 [-0.98, 0.43] | -4.63% | -0.60 [-1.54, 0.27] | -0.86 | 1.000 | -0.19 [-1.25, 0.71] | -0.34 [-1.10, 0.32] | -9.4 | -0.74 | -38.9 [-174.6, 105.4] (71) |
| F2_NFP_T-1c->Tc_SPY+TLT | -0.55 | -0.86 [-1.57, -0.15] | -2.32% | -1.12 [-2.04, -0.28] | -1.48 | 1.000 | -0.90 [-1.67, -0.04] | -1.29 [-1.96, -0.58] | -4.7 | -1.23 | -19.5 [-36.1, -3.8] (83) |
| F2_NFP_T-1c->To_SPY+TLT | -1.10 | -1.03 [-1.61, -0.37] | -2.08% | -1.28 [-2.15, -0.41] | -1.64 | 1.000 | -0.81 [-1.57, 0.02] | -1.52 [-2.02, -0.95] | -3.7 | -1.36 | -17.5 [-30.0, -5.6] (83) |
| F2_NFP_To->Tc_SPY+TLT | -0.56 | -0.72 [-1.45, 0.03] | -1.43% | -0.97 [-1.99, -0.09] | -1.33 | 1.000 | -0.92 [-1.75, 0.00] | -1.29 [-2.01, -0.53] | -1.0 | -1.20 | -12.0 [-24.1, 0.1] (83) |
| F2_NFP_Tc->T+1c_SPY+TLT | -0.63 | -1.03 [-1.73, -0.37] | -2.93% | -1.28 [-2.14, -0.52] | -1.64 | 1.000 | -0.92 [-1.75, -0.03] | -1.42 [-2.12, -0.76] | -7.3 | -1.50 | -24.6 [-41.4, -6.9] (83) |
| F2_NFP_T-1c->Tc_SPY+GLD | -0.04 | -0.47 [-1.04, 0.20] | -1.53% | -1.25 [-2.01, -0.47] | -1.08 | 1.000 | -0.53 [-1.16, 0.39] | -0.83 [-1.40, -0.20] | -1.4 | -0.77 | -12.9 [-33.8, 6.6] (83) |
| F2_NFP_T-1c->To_SPY+GLD | -0.57 | -0.34 [-0.98, 0.36] | -0.76% | -1.11 [-1.91, -0.31] | -0.95 | 1.000 | -0.22 [-1.01, 0.72] | -0.84 [-1.43, -0.18] | 1.8 | -0.64 | -6.4 [-20.7, 7.6] (83) |
| F2_NFP_To->Tc_SPY+GLD | -0.15 | -0.92 [-1.49, -0.26] | -1.97% | -1.69 [-2.59, -0.80] | -1.53 | 1.000 | -1.05 [-1.76, -0.13] | -1.44 [-1.95, -0.85] | -3.2 | -1.20 | -16.5 [-29.8, -3.7] (83) |
| F2_NFP_Tc->T+1c_SPY+GLD | -0.55 | -0.43 [-1.11, 0.20] | -1.60% | -1.20 [-2.11, -0.43] | -1.04 | 1.000 | -0.15 [-0.90, 0.75] | -0.74 [-1.44, -0.10] | -1.7 | -0.85 | -13.5 [-37.2, 9.6] (83) |
| F3_NONMACRO_ONLY_SPY | 0.12 | 0.54 [-0.03, 1.19] | 10.03% | -0.08 [-0.39, 0.19] | - | 1.000 | 0.93 [0.12, 1.80] | 0.37 [-0.18, 1.01] | 21.3 | 0.34 |  |
| F3_NONMACRO_ONLY_QQQ | 0.30 | 0.56 [-0.05, 1.20] | 13.00% | -0.13 [-0.41, 0.13] | -0.06 | 1.000 | 0.88 [0.03, 1.75] | 0.43 [-0.18, 1.05] | 26.1 | 0.40 |  |
| F3_NONMACRO_ONLY_IWM | 0.08 | 0.27 [-0.36, 0.99] | 6.38% | -0.06 [-0.37, 0.24] | -0.35 | 1.000 | 0.43 [-0.47, 1.31] | 0.14 [-0.48, 0.85] | 15.4 | 0.12 |  |
| F3_NONMACRO_ONLY_TLT | 0.33 | -0.55 [-1.24, 0.05] | -8.23% | -0.17 [-0.46, 0.11] | -1.17 | 1.000 | -0.51 [-1.29, 0.25] | -0.76 [-1.46, -0.15] | -8.4 | -0.75 |  |
| F3_NONMACRO_ONLY_IEF | 0.16 | -0.93 [-1.65, -0.26] | -6.08% | -0.53 [-0.88, -0.21] | -1.54 | 1.000 | -0.88 [-1.72, -0.07] | -1.39 [-2.14, -0.72] | -4.9 | -1.13 |  |
| F3_NONMACRO_ONLY_HYG | -0.04 | -0.33 [-0.95, 0.32] | -2.80% | -0.42 [-0.88, -0.10] | -0.94 | 1.000 | -0.40 [-1.21, 0.43] | -0.68 [-1.35, -0.06] | 0.5 | -0.63 |  |
| F3_NONMACRO_ONLY_GLD | 0.04 | 0.28 [-0.36, 0.96] | 4.96% | -0.29 [-0.57, -0.02] | -0.33 | 1.000 | 0.60 [-0.23, 1.46] | 0.11 [-0.54, 0.78] | 13.1 | 0.16 |  |
| F3_NONMACRO_ONLY_UUP | -0.24 | -0.11 [-0.80, 0.52] | -0.69% | -0.28 [-0.66, 0.08] | -0.72 | 1.000 | -0.33 [-1.19, 0.48] | -0.57 [-1.28, 0.05] | 3.9 | -0.29 |  |
| F3_NONMACRO_ONLY_BTC | -0.51 | 0.16 [-0.65, 0.98] | 8.80% | -0.21 [-0.47, 0.03] | -0.47 | 1.000 | 0.64 [-0.32, 1.65] | 0.05 [-0.77, 0.87] | 24.1 | -0.03 |  |
| F3_NONMACRO_ONLY_SPY+TLT | 0.37 | 0.08 [-0.59, 0.78] | 0.92% | -0.17 [-0.51, 0.13] | -0.53 | 1.000 | 0.34 [-0.52, 1.14] | -0.19 [-0.87, 0.50] | 6.5 | -0.08 |  |
| F3_NONMACRO_ONLY_SPY+GLD | 0.11 | 0.54 [-0.11, 1.23] | 7.47% | -0.24 [-0.54, 0.05] | -0.07 | 1.000 | 0.95 [0.15, 1.77] | 0.32 [-0.33, 0.99] | 17.1 | 0.36 |  |
| F4_EVENWEEK_SPY | 0.61 | 0.13 [-0.42, 0.76] | 1.88% | -0.49 [-1.01, -0.00] | - | 1.000 | 0.17 [-0.63, 1.04] | -0.04 [-0.59, 0.56] | 8.8 | -0.07 |  |
| F4_ODDWEEK_SPY | -0.27 | 0.40 [-0.30, 1.12] | 5.53% | -0.21 [-0.72, 0.24] | - | 1.000 | 0.68 [-0.11, 1.53] | 0.22 [-0.48, 0.93] | 16.1 | 0.14 |  |
| F4_EVENWEEK_QQQ | 0.78 | 0.26 [-0.27, 0.86] | 4.74% | -0.43 [-0.95, 0.10] | -0.36 | 1.000 | 0.29 [-0.48, 1.14] | 0.12 [-0.42, 0.72] | 14.5 | 0.10 |  |
| F4_ODDWEEK_QQQ | -0.12 | 0.45 [-0.31, 1.16] | 7.74% | -0.25 [-0.73, 0.21] | -0.17 | 1.000 | 0.81 [-0.01, 1.71] | 0.30 [-0.45, 1.01] | 20.6 | 0.24 |  |
| F4_EVENWEEK_IWM | 0.70 | 0.09 [-0.52, 0.77] | 1.79% | -0.24 [-0.74, 0.23] | -0.52 | 1.000 | 0.13 [-0.76, 0.97] | -0.04 [-0.65, 0.63] | 8.6 | -0.05 |  |
| F4_ODDWEEK_IWM | -0.43 | 0.10 [-0.60, 0.84] | 1.70% | -0.23 [-0.79, 0.27] | -0.51 | 1.000 | 0.19 [-0.69, 1.10] | -0.05 [-0.75, 0.69] | 8.4 | -0.12 |  |
| F5_CPI_CONT_To->Tc_SPY | -0.19 | -0.48 [-1.10, 0.18] | -1.61% | -1.09 [-2.25, -0.00] | - | 1.000 | -0.50 [-1.55, 0.41] | -0.83 [-1.47, -0.22] | -1.8 | -0.82 | -13.7 [-34.7, 6.4] (83) |
| F5_CPI_REV_To->Tc_SPY | -0.52 | -0.24 [-1.01, 0.41] | -0.82% | -0.86 [-1.81, -0.09] | - | 1.000 | -0.68 [-1.45, 0.25] | -0.60 [-1.39, 0.11] | 1.6 | -0.82 | -7.2 [-27.2, 13.9] (83) |
| F5_CPI_CONT_Tc->T+1c_SPY | 0.22 | -0.13 [-1.04, 0.50] | -0.72% | -0.74 [-2.15, 0.31] | - | 1.000 | -1.08 [-1.99, -0.04] | -0.34 [-1.30, 0.32] | 2.0 | -0.80 | -6.8 [-38.9, 29.1] (83) |
| F5_CPI_REV_Tc->T+1c_SPY | -0.74 | -0.31 [-0.96, 0.52] | -1.69% | -0.92 [-1.83, -0.14] | - | 1.000 | 0.18 [-0.92, 1.18] | -0.52 [-1.22, 0.25] | -2.1 | -0.66 | -15.1 [-51.0, 17.0] (83) |
| F5_CPI_CONT_To->Tc_TLT | -0.12 | -0.21 [-0.84, 0.61] | -0.77% | 0.17 [-0.77, 1.35] | -0.83 | 1.000 | 0.38 [-0.61, 1.32] | -0.54 [-1.12, 0.21] | 1.8 | -0.46 | -6.7 [-30.2, 15.0] (83) |
| F5_CPI_REV_To->Tc_TLT | -0.89 | -0.46 [-1.42, 0.24] | -1.66% | -0.08 [-1.15, 0.81] | -1.07 | 1.000 | -1.28 [-2.13, -0.36] | -0.78 [-1.77, -0.04] | -2.0 | -1.16 | -14.2 [-35.8, 9.3] (83) |
| F5_CPI_CONT_Tc->T+1c_TLT | -0.16 | -0.03 [-0.81, 0.73] | -0.09% | 0.35 [-0.69, 1.43] | -0.64 | 1.000 | -0.79 [-1.65, 0.17] | -0.40 [-1.20, 0.36] | 4.6 | -0.42 | -1.2 [-20.9, 18.6] (83) |
| F5_CPI_REV_Tc->T+1c_TLT | -0.56 | -0.76 [-1.48, 0.01] | -2.45% | -0.38 [-1.31, 0.62] | -1.38 | 1.000 | -0.03 [-1.11, 0.93] | -1.12 [-1.83, -0.36] | -5.3 | -1.12 | -20.6 [-40.5, -1.2] (83) |
| F5_NFP_CONT_To->Tc_SPY | -0.26 | -0.36 [-1.07, 0.30] | -1.12% | -0.97 [-1.93, -0.08] | - | 1.000 | 0.01 [-0.96, 0.93] | -0.73 [-1.44, -0.06] | 0.3 | -0.79 | -9.6 [-28.8, 10.1] (83) |
| F5_NFP_REV_To->Tc_SPY | -0.44 | -0.42 [-1.09, 0.30] | -1.32% | -1.04 [-2.10, 0.01] | - | 1.000 | -0.71 [-1.66, 0.28] | -0.80 [-1.49, -0.08] | -0.5 | -0.83 | -11.4 [-31.0, 7.9] (83) |
| F5_NFP_CONT_Tc->T+1c_SPY | -0.71 | 0.23 [-0.50, 0.86] | 1.21% | -0.38 [-1.68, 0.71] | - | 1.000 | 0.33 [-0.72, 1.21] | 0.00 [-0.77, 0.62] | 10.1 | -0.20 | 9.5 [-22.4, 42.7] (83) |
| F5_NFP_REV_Tc->T+1c_SPY | 0.14 | -0.73 [-1.47, -0.05] | -3.90% | -1.35 [-2.34, -0.61] | - | 1.000 | -1.21 [-1.93, -0.34] | -0.95 [-1.75, -0.26] | -11.4 | -1.22 | -34.3 [-67.7, -2.5] (83) |
| F5_NFP_CONT_To->Tc_TLT | -0.45 | -0.60 [-1.24, 0.12] | -1.52% | -0.22 [-1.10, 0.76] | -1.21 | 1.000 | -0.65 [-1.59, 0.37] | -1.05 [-1.66, -0.39] | -1.4 | -0.89 | -13.0 [-29.3, 2.6] (83) |
| F5_NFP_REV_To->Tc_TLT | -0.62 | -0.36 [-1.20, 0.32] | -0.92% | 0.01 [-1.02, 1.00] | -0.98 | 1.000 | -0.33 [-1.46, 0.64] | -0.83 [-1.67, -0.11] | 1.1 | -0.81 | -7.9 [-23.6, 8.3] (83) |
| F5_NFP_CONT_Tc->T+1c_TLT | -0.86 | -0.21 [-0.89, 0.49] | -0.73% | 0.17 [-0.70, 1.03] | -0.82 | 1.000 | -0.31 [-1.20, 0.68] | -0.54 [-1.20, 0.15] | 1.9 | -0.52 | -7.7 [-30.1, 14.6] (83) |
| F5_NFP_REV_Tc->T+1c_TLT | 0.02 | -0.56 [-1.29, 0.15] | -2.03% | -0.18 [-1.26, 0.92] | -1.17 | 1.000 | -0.57 [-1.64, 0.35] | -0.87 [-1.62, -0.15] | -3.5 | -0.97 | -17.1 [-39.4, 5.5] (83) |
| F1_FOMC_BTC_pure_pre_1400ET | 0.33 | 0.19 [-0.54, 1.00] | 1.47% | -0.18 [-1.32, 0.93] | -0.45 | 1.000 | 0.09 [-0.88, 0.99] | -0.02 [-0.74, 0.80] | 19.1 | -0.20 | 18.3 [-57.7, 95.9] (48) |
| F1_FOMC_BTC_pure_pre_fixedUTC | 0.31 | 0.13 [-0.60, 0.92] | 0.92% | -0.24 [-1.38, 0.86] | -0.50 | 1.000 | 0.01 [-0.92, 0.89] | -0.10 [-0.82, 0.69] | 15.7 | -0.26 | 11.4 [-57.2, 80.5] (48) |
