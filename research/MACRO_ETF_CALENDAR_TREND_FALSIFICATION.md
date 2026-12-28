# Macro ETF calendar and trend falsification, and hard resolution of the IWM overnight premium

**Verdicts**

| Sleeve | Verdict | One-line reason |
|---|---|---|
| IWM overnight premium (CONDITIONAL lead from f14dfd8) | **NO-GO** | Under realistic intraday cash (0%), its OOS Sharpe beats SPY buy-and-hold only at exactly 0 bp/side (0.80 vs 0.64, difference CI [-0.60, +0.86]) and falls behind by about 0.43 bp/side; after short-term tax it loses to SPY buy-and-hold at **every** cost, including 0 bp. In 2010–2020 it loses to SPY on Sharpe above 0.45 bp/side and on after-tax CAGR at every cost. |
| Pre-FOMC drift (Lucca & Moench), SPY/QQQ/IWM/TLT/GLD | **NO-GO** | Classic close(t-1)-to-close(t) SPY drift is absent OOS (FOMC days +2.2 bp vs +6.5 bp other days). The overnight-into-announcement piece (close t-1 to open t) is positive for QQQ/SPY/TLT, but those sleeves are in cash ~97% of days, earn only +0.9% to +1.7%/yr over T-bills, and none survives BH FDR (best q = 0.47). |
| Turn-of-month and month-end bond drift | **NO-GO** | Classic TOM on SPY: OOS Sharpe 0.27 vs SPY 0.64. Month-end TLT/IEF windows beat T-bills by only +1.0% to +1.9%/yr OOS. Best TOM-family sleeve (SPY last-5-days, rebalancing rule) ties SPY's Sharpe at best, with CI spanning zero. |
| Multi-asset TSMOM (1m, 3m, 6m, 12m, 1/3/12m blend; long/short and long/cash) | **NO-GO** | Every TSMOM sleeve has **negative** OOS excess return over T-bills (-1.1% to -7.1%/yr) and OOS Sharpe between -0.62 and -0.04. |
| Risk parity / trend-filtered risk parity / 60/40 / trend-filtered 60/40 | **NO-GO** | Risk parity OOS Sharpe -0.24. Trend-filtered 60/40 is the best trend sleeve (Sharpe 0.58, excess +4.8%/yr) but still below SPY (0.64), difference -0.06 [-0.51, +0.36]. |

**Overall: NO-GO.** Nothing in this study is a proven net-of-cost, risk-adjusted edge over simply holding SPY. The IWM overnight CONDITIONAL lead is resolved to NO-GO.

Reproduce: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/macro_etf_calendar_trend_falsification.py (writes data/spl117/results.json, gitignored).

## Data and protocol

- **Prices:** Yahoo Finance public chart JSON, daily OHLCV + adjusted close + dividend events, 2009-01-02 to 2026-12-24 (Dec 25 holiday; Dec 26–27 weekend). 19 macro ETFs: equities SPY, QQQ, IWM, EFA, EEM; rates TLT, IEF, SHY, TIP; credit HYG, LQD; commodities GLD, SLV, DBC, USO; FX/real assets UUP, FXE, FXY, VNQ; plus BIL, SGOV, ^IRX. Zero missing cells across the 19. (1+overnight)x(1+intraday) - 1 matches adjusted close-to-close to 2e-16.
- **Cash hurdle:** FRED DGS3MO (3-month T-bill, previous close, /252), same as f14dfd8. Cross-check: BIL total return CAGR 1.39% (2010–2026) and 3.21% (2021–2026); SGOV 3.33% (2021–2026); DGS3MO 1.59% and 3.51%. BIL lags the bill rate by its expense ratio and by near-zero yields in 2010–2015.
- **Split:** IS 2010-01-04 to 2020-12-31; held-out OOS **2021-01-04 to 2026-12-24 (1,502 days)**. 2009 is lookback warmup.
- **Costs:** quoted **per side** on traded notional. The overnight strategy trades two sides every day (about 504 legs/yr).
- **Sharpe:** annualized mean daily excess return over DGS3MO divided by annualized standard deviation. 10-day circular block bootstrap, 95% CIs. One-sided p-values from a centered block bootstrap. Benjamini-Hochberg FDR across the 58 macro sleeves (FOMC trading sleeves, TOM rules, trend sleeves) at 2 bp/side.
- **Benchmarks, OOS 2021–2026:** SPY buy-and-hold CAGR 13.65%, Sharpe 0.64 [-0.05, 1.39], max DD -24.5%, after-tax (15% qualified dividends yearly, 15% LTCG at final liquidation) CAGR 11.62%. IWM buy-and-hold CAGR 6.67%, Sharpe 0.25, after-tax 5.54%. QQQ 14.56%, Sharpe 0.56. T-bill 3.51%.
- **Benchmarks, IS 2010–2020:** SPY CAGR 13.89%, Sharpe 0.81, after-tax 11.62%. IWM 12.56%, Sharpe 0.62, after-tax 10.73%. QQQ 20.35%, Sharpe 1.01. T-bill 0.56%.

## 1. IWM overnight premium: hard resolution -> NO-GO

Rule (no parameters): buy IWM at the close (MOC), sell at the next open (MOO), hold cash during the session. The earlier study reproduced exactly on its own convention (OOS, full-day T-bill credit to cash): 0 bp/day round trip CAGR 18.17% / Sharpe 1.06; 1 bp/day 15.23% / 0.87; 2 bp/day 12.37% / 0.68; 5 bp/day 4.19% / 0.12.

**Cash treatment.** The position is in IWM overnight and in cash only during the session. A retail or standard margin account is paid interest on settled cash based on balances, and intraday cash generally earns nothing unless it is in a sweep vehicle overnight. Three cases:
- **Optimistic (prior study):** cash earns a full day's T-bill accrual.
- **Middle:** cash earns the intraday fraction (6.5/24) of the daily accrual.
- **Realistic:** cash earns 0% intraday.

**Taxes.** The overnight strategy realizes every gain within a day, so all gains are short-term. Modeled as annual netting with loss carryforward at 24%, 32% and 37%. Buy-and-hold pays 15% on dividends each year and 15% LTCG on price gains only when liquidated at the end. After-tax dividends in buy-and-hold are held as cash, which slightly understates buy-and-hold, i.e. is generous to the strategy.

### OOS 2021–2026, IWM overnight

| bp/side | RT bp/day | Optimistic cash: CAGR / Sharpe / Sharpe - SPY [95% CI] | Realistic cash (0%): CAGR / Sharpe / Sharpe - SPY [95% CI] | Realistic, after-tax CAGR 24% / 37% |
|---|---|---|---|---|
| 0 | 0 | 18.17% / 1.06 / +0.42 [-0.33, +1.12] | 14.17% / 0.80 / +0.16 [-0.60, +0.86] | 10.91% / 9.12% |
| 0.5 | 1 | 15.23% / 0.87 / +0.23 [-0.53, +0.93] | 11.33% / 0.61 / -0.02 [-0.80, +0.67] | 8.73% / 7.29% |
| 1 | 2 | 12.37% / 0.68 / +0.04 [-0.73, +0.74] | 8.56% / 0.42 / -0.21 [-0.98, +0.48] | 6.59% / 5.50% |
| 1.5 | 3 | 9.57% / 0.49 / -0.14 [-0.91, +0.54] | 5.86% / 0.24 / -0.40 [-1.16, +0.29] | 4.51% / 3.77% |
| 2 | 4 | 6.85% / 0.30 / -0.33 [-1.09, +0.35] | 3.22% / 0.05 / -0.59 [-1.34, +0.10] | 2.43% / 1.98% |
| 3 | 6 | 1.59% / -0.07 / -0.71 [-1.46, -0.03] | -1.85% / -0.33 / -0.97 [-1.72, -0.28] | -2.44% / -2.76% |
| 5 | 10 | -8.15% / -0.83 / -1.46 [-2.22, -0.79] | -11.26% / -1.09 / -1.72 [-2.48, -1.03] | -11.46% / -11.57% |

SPY buy-and-hold OOS: CAGR 13.65%, Sharpe 0.64, after-tax 11.62%. IWM buy-and-hold: 6.67%, Sharpe 0.25, after-tax 5.54%. Each 1 bp/side costs about 2.6–2.9 percentage points of CAGR, matching the ~504 legs/yr arithmetic.

### Breakeven cost (bp/side) at which IWM overnight stops beating the benchmark

| Period | Cash | Sharpe = SPY | Sharpe = IWM B&H | Pre-tax CAGR = SPY | After-tax CAGR = SPY B&H, ST 24% / 32% / 37% | After-tax CAGR = IWM B&H, ST 24% |
|---|---|---|---|---|---|---|
| OOS 2021–2026 | optimistic | 1.12 | 2.15 | 0.77 | 0.52 / 0.22 / 0.00 | 1.93 |
| OOS 2021–2026 | middle | 0.62 | 1.66 | 0.28 | 0.02 / none / none | 1.44 |
| OOS 2021–2026 | realistic 0% | 0.43 | 1.47 | 0.09 | **none / none / none** | 1.25 |
| IS 2010–2020 | optimistic | 0.45 | 0.94 | none | none / none / none | none |
| IS 2010–2020 | realistic 0% | 0.34 | 0.83 | none | none / none / none | none |
| Full 2010–2026 | optimistic | 0.68 | 1.37 | 0.23 | none / none / none | 0.62 |
| Full 2010–2026 | realistic 0% | 0.37 | 1.06 | none | none / none / none | 0.30 |

"none" means the strategy is already below the benchmark at 0 bp/side. Under realistic cash, OOS after-tax CAGR at zero cost is 10.91% (24%) or 9.12% (37%), below SPY buy-and-hold's 11.62%. In 2010–2020, even optimistic cash at zero cost gives after-tax 10.36% (24%) vs SPY 11.62%.

### Yearly OOS returns

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 YTD |
|---|---|---|---|---|---|---|
| SPY buy-and-hold | 28.7% | -18.2% | 26.2% | 24.9% | 17.7% | 9.8% |
| IWM buy-and-hold | 14.5% | -20.5% | 16.8% | 11.4% | 12.7% | 10.1% |
| IWM overnight, optimistic, 0 bp | 36.3% | -6.6% | 16.5% | 38.4% | 8.1% | 21.9% |
| IWM overnight, optimistic, 1 bp/side | 29.6% | -11.2% | 10.8% | 31.6% | 2.9% | 16.0% |
| IWM overnight, realistic, 0 bp | 36.3% | -8.5% | 10.5% | 31.4% | 3.7% | 17.3% |
| IWM overnight, realistic, 1 bp/side | 29.6% | -13.0% | 5.1% | 25.0% | -1.3% | 11.7% |
| IWM overnight, realistic, 2 bp/side | 23.2% | -17.3% | -0.0% | 18.8% | -6.2% | 6.3% |

At realistic cash and 1 bp/side, the strategy trails SPY in 2021, 2023, 2024 and 2025 and beats it only in 2022 and 2026. The OOS gross premium is real (IWM overnight cumulative +120.3%, intraday -33.3%), but it is a small-cap overnight effect measured at official auction prints, and it does not survive realistic cash, realistic auction costs, and short-term taxes against SPY.

Other overnight variants OOS, realistic cash: SPY overnight 8.98% CAGR / Sharpe 0.56 at 0 bp, 3.62% / 0.06 at 1 bp/side. QQQ overnight 10.28% / 0.53 at 0 bp, 4.86% / 0.16 at 1 bp/side. Neither is better than IWM.

**Why NO-GO rather than CONDITIONAL:** the condition from f14dfd8 was "about 1 bp/day or less", which is 0.5 bp/side, and it assumed cash earns T-bill during the session and ignored taxes. With realistic intraday cash the OOS Sharpe edge over SPY disappears by about 0.43 bp/side, and after short-term tax the strategy loses to after-tax SPY buy-and-hold at zero cost. In 2010–2020 it loses to SPY on both Sharpe (above ~0.3–0.45 bp/side) and after-tax CAGR at any cost. No CI on the Sharpe difference ever excludes zero in the strategy's favor.

## 2. Pre-FOMC announcement drift -> NO-GO

**Dates:** 135 scheduled FOMC decision dates, 2010–2026 (87 IS, 48 OOS), transcribed from federalreserve.gov historical yearly pages (2010–2020) and the meeting calendar (2021–2026). The script re-parses the cached official pages and asserts an exact match (135/135). Excluded as not scheduled announcements: conference calls 2010-05-09, 2010-10-15, 2011-08-01, 2011-11-28; unscheduled 2020-03-02 and 2020-03-15; cancelled 2020-03-17/18; 2025-08-22 notation vote. All 135 dates are trading days.

Event means vs non-FOMC control windows of the same shape (controls exclude days within one day of an announcement):

| Asset / window | IS FOMC vs control (bp), diff, Welch t | OOS FOMC vs control (bp), diff, Welch t, bootstrap 95% CI of diff |
|---|---|---|
| SPY close t-1 -> close t | 17.1 vs 6.9, +10.2, t 0.91 | 2.2 vs 6.5, **-4.3**, t -0.23, [-41.4, +31.0] |
| SPY close t-2 -> close t | 21.6 vs 13.8, +7.8, t 0.59 | 2.9 vs 12.1, -9.2, t -0.38 |
| SPY close t-1 -> open t | 14.4 vs 3.7, +10.7, t 1.78 | 14.8 vs 3.0, +11.8, t 1.81, [-0.5, +24.7] |
| QQQ close t-1 -> close t | 23.2 vs 9.3, +13.9, t 1.12 | 24.4 vs 6.6, +17.8, t 0.72 |
| QQQ close t-1 -> open t | 24.0 vs 5.4, +18.6, t 2.51 | 24.6 vs 3.1, +21.4, t 2.22, [+3.9, +41.1] |
| IWM close t-1 -> open t | 17.6 vs 5.5, +12.1, t 1.62 | 15.4 vs 5.1, +10.3, t 1.12 |
| TLT close t-2 -> close t | 33.9 vs 4.6, +29.3, t 2.28 | 24.9 vs -6.8, +31.7, t 1.93, [+0.7, +65.2] |
| TLT close t-1 -> open t | -3.3 vs 1.1, -4.4, t -0.72 | 18.7 vs -5.4, +24.0, t 3.37 |
| GLD close t-1 -> close t | 17.7 vs 2.4, +15.3, t 1.22 | 10.6 vs 7.0, +3.6, t 0.19 |
| SPY close t -> close t+1 (post) | -27.5 vs 6.7, -34.2, t -2.48 | -2.6 vs 6.7, -9.3, t -0.50 |

Daily bars cannot isolate the original 2 pm-to-2 pm window; close-to-close includes the post-announcement afternoon.

Trading sleeves (hold only over the window, T-bills otherwise, 2 bp/side):

| Sleeve | IS CAGR / Sharpe | OOS CAGR / excess vs T-bill / Sharpe [95% CI] | OOS Sharpe - SPY [95% CI] | BH q (excess > 0) |
|---|---|---|---|---|
| QQQ close t-1 -> open t | 2.15% / 0.81 | 5.22% / +1.71% / 0.87 | +0.23 [-0.77, +1.10] | 0.47 |
| TLT close t-1 -> open t | -0.04% / -0.37 | 4.73% / +1.22% / 0.84 | +0.21 [-0.83, +1.12] | 0.47 |
| SPY close t-1 -> open t | 1.37% / 0.53 | 4.40% / +0.89% / 0.69 | +0.05 [-1.01, +0.97] | 0.47 |
| TLT close t-2 -> open t | 1.65% / 0.40 | 5.08% / +1.57% / 0.56 | -0.07 [-1.10, +0.91] | 0.47 |
| QQQ close t-1 -> close t | 2.02% / 0.47 | 4.99% / +1.48% / 0.32 | -0.32 [-1.33, +0.66] | 0.60 |
| SPY close t-1 -> close t | 1.54% / 0.35 | 3.18% / -0.33% / -0.07 | -0.71 [-1.77, +0.32] | >0.6 |

The overnight-into-announcement sleeves are invested about 3% of days, so a high Sharpe coexists with CAGR barely above T-bills (+0.9% to +1.7%/yr excess). TLT's overnight pre-FOMC effect is absent IS (Sharpe -0.37) and appears only OOS, which is the wrong order for a stable premium. QQQ's overnight piece is the most consistent (positive IS and OOS), but it earns ~1.7%/yr over cash and its Sharpe difference vs SPY CI spans zero. Yearly OOS for QQQ close t-1 to open t: 2021 -1.3%, 2022 +8.6%, 2023 +5.6%, 2024 +7.8%, 2025 +5.3%, 2026 +5.3%.

## 3. Turn-of-month and month-end bond drift -> NO-GO

All at 2 bp/side, idle cash in T-bills.

| Rule | IS CAGR / Sharpe | OOS CAGR / excess vs T-bill / Sharpe [95% CI] | OOS Sharpe - SPY [95% CI] |
|---|---|---|---|
| Classic TOM (last day + first 3), SPY | 3.89% / 0.48 | 5.26% / +1.76% / 0.27 | -0.37 [-1.22, +0.36] |
| Classic TOM, QQQ | 5.93% / 0.66 | 5.35% / +1.85% / 0.23 | -0.41 [-1.28, +0.38] |
| Classic TOM, IWM | 1.24% / 0.12 | 3.72% / +0.21% / 0.07 | -0.57 [-1.43, +0.23] |
| Last day + first 4, SPY | 4.62% / 0.51 | 3.28% / -0.22% / 0.02 | -0.62 [-1.34, +0.10] |
| Last 3 days, SPY | 1.87% / 0.26 | 5.05% / +1.55% / 0.27 | -0.37 [-1.25, +0.45] |
| Last 5 days, SPY | 2.55% / 0.29 | 7.97% / +4.47% / 0.58 | -0.06 [-0.86, +0.68] |
| Last 5 days, QQQ | 3.72% / 0.38 | 8.38% / +4.87% / 0.47 | -0.16 [-0.93, +0.55] |
| Last 3 days, TLT | 5.61% / 1.01 | 4.51% / +1.01% / 0.21 | -0.43 [-1.43, +0.49] |
| Last 3 days, IEF | 3.02% / 1.15 | 4.79% / +1.28% / 0.48 | -0.15 [-1.20, +0.78] |
| Last 5 days, TLT | 6.92% / 0.99 | 5.39% / +1.88% / 0.29 | -0.35 [-1.40, +0.59] |
| Last 5 days, IEF | 3.84% / 1.19 | 5.01% / +1.50% / 0.44 | -0.19 [-1.19, +0.68] |
| Rebalancing rule: SPY last 3 days only if SPY lagged TLT month-to-date | 2.35% / 0.41 | 6.31% / +2.80% / 0.60 | -0.04 [-1.03, +0.80] |

Day effect: SPY mean excess return on classic TOM days vs other days was 8.3 vs 4.9 bp IS and 5.0 vs 4.1 bp OOS. TLT last-3-day excess was 15.3 vs 1.3 bp IS but 4.4 vs -5.5 bp OOS. The rebalancing rule (pre-registered from the f14dfd8 diagnostic) is weak IS (Sharpe 0.41) and only matches SPY OOS; yearly OOS -2.5%, +10.9%, +12.0%, +7.1%, +4.9%, +6.0%. Last-5-day SPY was weak IS (0.29) and its OOS gain is not selectable. No TOM sleeve has a Sharpe above SPY with a CI above zero; minimum BH q is 0.47.

## 4. Multi-asset macro TSMOM, risk parity, trend-filtered 60/40 -> NO-GO

Design: 19-ETF universe. Signal = sign of trailing excess return over T-bills (blend = average of 1m, 3m, 12m signs). Each asset sized to 40% / EWMA vol (60-day center of mass), divided by 19, then the portfolio is scaled to 10% trailing 63-day realized vol (cap 5x), all using data through the decision close. Rebalance at month end; positions earn the next day. Long/short shorts negative-trend assets and pays 50 or 100 bp/yr borrow; long/cash holds cash instead. Gross exposure above 1x pays T-bill + 1.5%. Costs 2 bp/side (also 1 and 5). Carry is only present implicitly through excess-return signals and ETF distributions; no separate futures roll-yield carry was tested because ETF prices do not expose it.

| Sleeve (2 bp/side) | IS CAGR / excess / Sharpe | OOS CAGR / excess vs T-bill / Sharpe [95% CI] | OOS Sharpe - SPY [95% CI] | OOS max DD | OOS avg gross exposure |
|---|---|---|---|---|---|
| TSMOM 1m long/short, 50 bp borrow | -5.73% / -6.29% / -0.44 | -2.74% / -6.25% / -0.54 [-1.27, 0.14] | -1.17 [-2.31, -0.14] | -24.5% | 3.16 |
| TSMOM 1m long/cash | 0.87% / 0.32% / 0.09 | -0.54% / -4.05% / -0.29 [-1.00, 0.48] | -0.92 [-1.72, -0.21] | -29.4% | 2.03 |
| TSMOM 3m long/short, 50 bp | 0.14% / -0.42% / 0.03 | 0.70% / -2.81% / -0.19 [-0.94, 0.52] | -0.82 [-1.93, 0.22] | -20.8% | 3.41 |
| TSMOM 3m long/cash | 5.24% / 4.68% / 0.44 | 1.62% / -1.89% / -0.11 [-0.78, 0.65] | -0.74 [-1.52, 0.02] | -16.3% | 1.97 |
| TSMOM 6m long/short, 50 bp | 2.80% / 2.24% / 0.25 | 0.95% / -2.56% / -0.16 [-0.90, 0.53] | -0.80 [-1.89, 0.20] | -30.6% | 3.40 |
| TSMOM 6m long/cash | 6.05% / 5.49% / 0.50 | 1.39% / -2.12% / -0.14 [-0.83, 0.58] | -0.77 [-1.56, -0.03] | -13.5% | 1.89 |
| TSMOM 12m long/short, 50 bp | 3.70% / 3.14% / 0.33 | 2.43% / -1.08% / -0.04 [-0.79, 0.67] | -0.67 [-1.62, 0.24] | -17.9% | 3.47 |
| TSMOM 12m long/cash | 6.97% / 6.41% / 0.58 | 1.22% / -2.28% / -0.14 [-0.85, 0.61] | -0.78 [-1.54, -0.06] | -24.6% | 1.81 |
| TSMOM blend 1/3/12m long/short, 50 bp | 2.11% / 1.55% / 0.18 | 0.97% / -2.54% / -0.16 [-0.89, 0.56] | -0.80 [-1.86, 0.25] | -22.2% | 3.03 |
| TSMOM blend 1/3/12m long/cash | 4.45% / 3.89% / 0.36 | 1.89% / -1.61% / -0.08 [-0.80, 0.69] | -0.72 [-1.54, 0.10] | -18.9% | 1.76 |
| Risk parity, 19 ETFs | 4.58% / 4.02% / 0.46 | 0.44% / -3.07% / -0.24 [-0.98, 0.55] | -0.88 [-1.51, -0.30] | -25.0% | 2.33 |
| Risk parity + 12m trend filter | 5.40% / 4.84% / 0.66 | 4.08% / +0.57% / 0.11 [-0.57, 0.86] | -0.53 [-1.23, 0.15] | -11.9% | 1.27 |
| 60/40 SPY/IEF | 10.79% / 10.23% / 1.07 | 7.61% / +4.10% / 0.41 [-0.33, 1.23] | -0.22 [-0.44, -0.02] | -21.0% | 1.00 |
| 60/40 with 12m trend filter per leg | 8.13% / 7.57% / 0.84 | 8.34% / +4.84% / 0.58 [-0.07, 1.35] | -0.06 [-0.51, 0.36] | -11.4% | 0.58 |

At 100 bp borrow every long/short sleeve is worse (e.g. 12m long/short OOS Sharpe -0.12). Cost sensitivity is small: 12m long/cash OOS Sharpe is -0.14 at 2 bp/side and stays negative at 1 and 5 bp/side.

Yearly OOS returns: 12m long/short (50 bp) -6.2%, +18.7%, -6.4%, +3.5%, +2.1%, +4.7% (2021–2026). 12m long/cash +0.9%, -4.9%, -8.3%, +7.6%, +14.0%, -0.4%. Blend long/cash +0.7%, +1.5%, -3.9%, +0.7%, +14.6%, -1.3%. Trend-filtered 60/40 +13.9%, -6.0%, +8.6%, +15.8%, +11.8%, +7.0%. SPY +28.7%, -18.2%, +26.2%, +24.9%, +17.7%, +9.8%.

The long/short sleeves did make money in 2022 (+17% to +19%), the one year trend-following is supposed to shine, but gave it back across 2021 and 2023–2026. Trend-filtered 60/40 cuts the 2022 loss to -6.0% and drawdown to -11.4%, but gives up return in up years; it is a drawdown reducer, not an edge over SPY.

## Multiple testing

BH FDR across 58 macro sleeves at 2 bp/side, OOS. Smallest q for "excess over T-bill > 0" is **0.47** (QQQ/TLT/SPY overnight pre-FOMC, trend-filtered 60/40, rebalancing rule, SPY last-5-days). Smallest q for "Sharpe > SPY" is **0.997**. Nothing survives at 10% FDR.

## Blunt assessment

- The IWM overnight result was never statistically distinguishable from SPY, and the earlier CONDITIONAL label leaned on two generous assumptions (T-bill yield on intraday cash, no taxes). Removing them kills it. The remaining uncertainty, realized MOC/MOO slippage, only moves the result further negative.
- Pre-FOMC drift in the close-to-close form is gone OOS for SPY. The overnight-into-open form persists for QQQ, but harvesting ~8 events' worth of +20 bp per year cannot beat an asset that compounds all year.
- Calendar effects are small relative to the equity premium forgone while sitting in cash.
- Macro TSMOM on ETFs lost to T-bills OOS in every variant. This matches f14dfd8's TSMOM result on a smaller universe.

## What is still open

1. Realized auction slippage for MOC/MOO in IWM is still unmeasured, but it is no longer decision-relevant for the verdict.
2. Pre-FOMC drift in the exact 2 pm-to-2 pm window needs intraday data (futures or minute bars); daily bars only approximate it.
3. Futures-based TSMOM with true roll-yield carry and more instruments (including non-ETF futures) is untested; ETF trend is not the same as a diversified futures trend program.
4. Tax modeling ignores state taxes, NIIT (3.8%), and wash-sale interactions, and treats all ETF distributions in the overnight strategy as short-term.

## Cost and safety

$0 live capital, $0 BigQuery, $0 paid APIs. Public Yahoo chart JSON (22 files, gzip) , one FRED CSV, and official Fed calendar pages, cached under data/spl117/ (about 3.9 MB). No edits to src/.
