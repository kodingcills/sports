# Liquid US ETF systematic anomalies: falsification

**Verdict: NO-GO overall.** None of the four classic anomalies, with variants chosen only on 2015–2020, beats passive SPY on a risk-adjusted basis out of sample (2021–2026) by a margin distinguishable from zero. The overnight split on IWM is the only one that is even close, and only if the daily close-plus-open round trip costs about 1 bp or less. At 2 bp/day it ties SPY, and at 5 bp/day it is dead. Call that **CONDITIONAL**, and only on measured auction execution cost.

Reproduce with: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/liquid_etf_anomalies_falsification.py` (writes `data/spl101/results.json`, gitignored).

## Data and protocol

- **Universe (20 ETFs):** SPY, QQQ, IWM, TLT, IEF, SHY, GLD, HYG, LQD, EFA, EEM, XLK, XLF, XLE, XLV, XLI, XLP, XLU, XLY, XLB.
- **Prices:** Yahoo Finance public chart JSON, daily OHLCV plus adjusted close. Stooq returned a JavaScript challenge page, so it was not used. 3,013 trading days, **2015-01-02 to 2026-12-24** (Dec 25 was a market holiday). No missing cells. $0, no API keys.
- **Risk-free hurdle:** FRED DGS3MO (3-month T-bill, investment basis), previous close, divided by 252. Mean 0.96% in 2015–2020 and 3.45% in 2021–2026, so the hurdle moves with rates instead of being fixed.
- **Adjustment check:** adjusted open = open × adjclose/close. (1+overnight)×(1+intraday) − 1 matches the close-to-close adjusted return to 2e-16.
- **Split:** in-sample selection on 2016-01-04 to 2020-12-31 (2015 is lookback warmup), by net Sharpe at 2 bp round trip. Held-out OOS is **2021-01-04 to 2026-12-24 (1,502 days)**.
- **Causality:** every weight is set at the close of day t from data through t and earns day t+1. Calendar rules (turn of month) are known in advance. The volatility-scaling constant c is fit on in-sample data only.
- **Costs:** 2 and 5 bp round trip, charged as half per side on traded notional. Overnight/intraday also at 1 bp per daily round trip. Leverage above 1x pays T-bill + 1.5%/yr. Short ETF legs pay 30 bp/yr borrow. Idle cash earns the T-bill.
- **Uncertainty:** 10-day circular block bootstrap, 2,000 resamples, 95% CIs. Sharpe is excess over the T-bill. Alpha is the annualized intercept from regressing strategy excess returns on SPY excess returns.
- **Breakeven cost:** the round-trip bp at which OOS mean excess return over the T-bill is zero.

### Benchmarks, OOS 2021–2026

| | CAGR | Excess vs T-bill | Sharpe [95% CI] | Max DD | Vol |
|---|---|---|---|---|---|
| SPY buy & hold | 13.65% | +10.15% | 0.64 [−0.09, 1.40] | −24.5% | 16.9% |
| QQQ buy & hold | 14.56% | +11.05% | 0.56 [−0.16, 1.29] | −35.1% | 23.0% |
| IWM buy & hold | 6.67% | +3.16% | 0.25 | −31.9% | 22.4% |
| T-bill (DGS3MO) | 3.51% | 0 | n/a | 0 | n/a |

SPY's own Sharpe CI spans zero, so "Sharpe CI above zero" is not the bar. The bar is beating SPY's Sharpe or showing alpha versus SPY with a CI above zero.

## Headline: in-sample-selected variant of each strategy, OOS 2021–2026, net of 2 bp

| Strategy (IS-selected) | Net CAGR | Excess vs T-bill | Sharpe [95% CI] | Sortino | Max DD | Alpha vs SPY [95% CI] | Beta | One-way turnover/yr | Breakeven RT | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|
| A: vol-managed QQQ, 21d RV, weekly, 1.5x cap | 11.12% | +7.61% | 0.71 [−0.03, 1.48] | 0.98 | −11.1% | +2.79% [−3.28, +8.87] | 0.45 | 2.7x | 292 bp | NO-GO (risk cut, no alpha) |
| B: TSMOM 1-month, long-only, 10 assets | 2.76% | **−0.75%** | −0.13 [−0.85, 0.63] | −0.18 | −10.2% | −2.32% [−5.24, +0.61] | 0.16 | 3.0x | < 0 | NO-GO |
| C: IWM overnight only | 12.37% | +8.86% | 0.68 [−0.14, 1.54] | 0.98 | −20.4% | +4.76% [−4.38, +13.00] | 0.40 | 252x | 5.6 bp/day | CONDITIONAL (≤ ~1 bp/day) |
| D: QQQ last 4 trading days of month | 5.69% | +2.19% | 0.26 [−0.51, 1.00] | 0.38 | −13.0% | +0.14% [−6.91, +6.72] | 0.23 | 12.1x | 23.3 bp | NO-GO |

At 5 bp the same four are: A 11.03% / Sharpe 0.70; B 2.67% / −0.15; C 4.19% / 0.12; D 5.31% / 0.23.

## A. Volatility-managed equity and momentum (Moreira & Muir)

Grid: underlying {SPY, QQQ, top-3 sector momentum (12-1)} × RV window {21, 63} × rebalance {monthly, weekly} × cap {1.0x, 1.5x}. 24 variants. In-sample picked QQQ, 21d, weekly, 1.5x (IS Sharpe 1.03).

- OOS the selected variant has Sharpe 0.71 versus SPY 0.64. The difference is **+0.07 [−0.52, +0.63]**. Alpha is +2.8% with a CI spanning zero.
- Its max drawdown (−11.1% vs −24.5%) comes from holding about **55% average exposure**. It is a de-risked equity position, not extra return: CAGR 11.1% vs SPY 13.65%, and the active information ratio versus SPY is −0.26.
- Every one of the 24 variants has an OOS Sharpe between 0.28 and 0.71. The best SPY-based one (SPY, 63d, monthly, 1x) gets 0.62, below SPY. Sector-momentum variants range from 0.28 to 0.60. Unscaled sector momentum itself got Sharpe 0.75 OOS, but that was not selectable and its CI still spans zero.
- Costs barely matter (breakeven 65–1,159 bp) because turnover is low. The problem is that there is no risk-adjusted gain over buy-and-hold, not trading costs.
- The 1.5x cap did not help OOS in most pairs.

## B. Sector short-term reversal and multi-asset TSMOM

Grid: sector reversal lookback {5, 10, 21 days}, weekly, long-short (bottom 3 minus top 3) or long-only (bottom 3); TSMOM lookback {1m, 3m, 12m}, monthly, inverse-vol sized, long-short or long-only, across SPY, QQQ, IWM, EFA, EEM, TLT, IEF, LQD, HYG, GLD. 12 variants. In-sample picked **TSMOM 1m long-only** (IS Sharpe 1.04).

- That pick **lost to T-bills OOS**: CAGR 2.76% vs T-bill 3.51%, Sharpe −0.13, even at zero cost (breakeven −18.9 bp). Textbook in-sample winner, out-of-sample failure.
- All six TSMOM variants have OOS Sharpe between −0.40 and +0.33. None beats T-bills by a meaningful margin, and the best (12m long-short) has Sharpe 0.33 [−0.32, 1.05].
- Long-short sector reversal is flat to negative OOS (Sharpe −0.17, 0.24, 0.00 for 5, 10, 21 days) with 16–34x yearly turnover.
- Long-only sector reversal looks good OOS: 21-day 15.8% CAGR, Sharpe 0.71 [0.01, 1.43]; 10-day Sharpe 0.76. But beta to SPY is 0.92 and 0.89, alpha is +2.9% [−4.4, +10.2], and in-sample it was mediocre (Sharpe 0.54 and 0.49, alpha negative in-sample). It is a long-equity portfolio that happened to hold up, not a reversal premium, and it was not the in-sample pick. Not evidence of edge.

## C. Overnight vs intraday (SPY, QQQ, IWM)

No parameters. Buy at the close, sell at the next open, hold T-bills during the session. The in-sample pick among the three overnight versions is IWM (IS Sharpe 0.78 at 2 bp).

The overnight premium is real in the gross data. OOS cumulative gross returns:

| | Overnight | Intraday | Close-to-close |
|---|---|---|---|
| SPY | +66.9% | +28.5% | +114.4% |
| QQQ | +79.2% | +25.5% | +124.8% |
| IWM | **+120.3%** | **−33.3%** | +47.0% |

Net results depend almost entirely on the daily round-trip cost, because the strategy trades twice every day (252 round trips a year):

| Overnight | 0 bp/day | 1 bp/day | 2 bp/day | 5 bp/day | Breakeven vs T-bill |
|---|---|---|---|---|---|
| SPY | 12.8% / Sh 0.90 | 10.0% / 0.65 | 7.3% / 0.40 [−0.35, 1.18] | −0.6% / −0.34 | 3.6 bp |
| QQQ | 14.1% / 0.78 | 11.3% / 0.59 | 8.5% / 0.41 [−0.29, 1.11] | 0.6% / −0.13 | 4.3 bp |
| IWM | 18.2% / 1.06 | 15.2% / 0.87 [0.05, 1.73] | 12.4% / 0.68 [−0.14, 1.54] | 4.2% / 0.12 | 5.6 bp |

- IWM overnight at 1 bp/day: CAGR 15.2%, alpha vs SPY +7.3% [−1.9, +15.5], Sharpe difference vs SPY +0.23 [−0.51, +0.93]. At 2 bp/day: CAGR 12.4%, alpha +4.8% [−4.4, +13.0], Sharpe difference +0.04 [−0.69, +0.73]. Even at the friendliest cost, it is not distinguishable from just holding SPY.
- IWM overnight does clearly beat IWM buy-and-hold (Sharpe 0.25), but IWM was a weak asset OOS. The relevant passive alternative for a US investor is SPY.
- Intraday-only is bad everywhere. IWM intraday lost −8.0%/yr at 2 bp (Sharpe −0.54). SPY and QQQ intraday are about flat versus T-bills.
- Cost realism: the official open and close prints are achievable through MOO/MOC orders, but auction imbalance drift and the spread still cost something, and a retail order is not guaranteed the print in every broker setup. Nothing here measures that cost. Until the realized close-to-open round trip is measured at well under 2 bp, this is not tradeable evidence.
- Taxes: 252 round trips a year makes all gains short-term. Not modeled.

## D. Turn of month and month-end rebalancing

Grid: windows {last 1 + first 3, last 1 + first 4, last 4 only, first 3 only} × {SPY, QQQ}, otherwise T-bills. In-sample picked QQQ, last 4 trading days (IS Sharpe 0.90).

- Selected: OOS CAGR 5.69%, excess +2.19%, Sharpe 0.26 [−0.51, 1.00], alpha +0.1%, invested 19% of days. Sharpe difference vs SPY −0.37 [−1.24, +0.42].
- Classic TOM (last day + first 3), SPY: CAGR 5.52%, Sharpe 0.30 [−0.41, 1.05]. QQQ: 5.61%, Sharpe 0.25.
- The day effect itself has faded. Mean SPY excess return on TOM days vs other days: in-sample 8.5 vs 5.2 bp/day; **OOS 5.0 vs 4.1 bp/day**. QQQ: in-sample 13.7 vs 8.0; OOS 5.6 vs 4.9. TOM days are about 19% of days and carried about 22% of OOS excess return, close to their share of days.
- Month-end bond/equity rebalancing diagnostic: correlation between (SPY − TLT) return before the last 3 days and SPY's last-3-day return is −0.18 in-sample and −0.30 OOS. SPY's last 3 days averaged −7 bp after months when equities beat bonds, and +63 bp after months when equities lagged. The sign fits rebalancing pressure, but it is 72 months, it was not turned into a pre-registered trading rule, and it is not counted as a result.

## Blunt verdict

- **A, vol-managed: NO-GO.** Lower volatility and smaller drawdowns, roughly SPY's Sharpe, less return, no alpha.
- **B, reversal / TSMOM: NO-GO.** The in-sample winner lost to T-bills OOS. Long-only sector "reversal" is just equity beta.
- **C, overnight: CONDITIONAL, weak.** The gross overnight premium is real and large for IWM, but 252 round trips a year means breakeven is 5.6 bp/day for IWM and 3.6 bp/day for SPY. It only beats SPY on point estimates at about 1 bp/day, and never with a CI that excludes zero.
- **D, turn of month: NO-GO.** The effect is barely visible OOS, and sitting in T-bills 80% of the time gives up most of the equity premium.

**Overall: NO-GO.** Nothing here is a proven net-of-cost edge over passive SPY.

## What is still open

1. Realized MOC/MOO execution cost for IWM/SPY/QQQ (auction slippage versus the official print). This decides C, and it needs broker fill data or quote data around the auctions, not daily bars.
2. The month-end rebalancing reversal as a pre-registered rule, with costs. Small sample (about 72 OOS months).
3. Not tested: intraday (minute-level) ETF effects, leveraged/volatility ETFs, ETF premium/discount to NAV, and cross-asset carry. Daily bars cannot answer the first.
4. Taxes on high-turnover strategies (C trades daily) would lower every net number above.

## Cost and safety

$0 live capital, $0 BigQuery, $0 paid APIs. Public Yahoo chart JSON (20 files) and one FRED CSV, cached under `data/spl101/`. No edits to `src/`.
