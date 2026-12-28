# Crypto-Proxy Equities vs BTC: Lead-Lag, Overnight Catch-Up and Beta-Neutral Spread Falsification (2021-2026)

**Verdict: NO-GO.** 984 pre-registered sleeves were scored on the held-out OOS window (2024-01-11 to 2026-12-24, the spot-BTC-ETF era) at 10 bps/side with a 0% short-proceeds rebate. **0/984** pass. The smallest Benjamini-Hochberg q across all sleeves is **0.492**. Eight sleeves have an OOS excess-Sharpe CI above zero versus T-bills, but none survives BH, none beats BTC or SPY with a Sharpe-difference CI above zero, and each one is either a handful of trades, a parameter island, or both.

- Script: `research/crypto_proxy_equities_btc_falsification.py` (rerun: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_proxy_equities_btc_falsification.py`)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Yahoo daily OHLCV download about 390 KB gzipped. `data/spl142/` is about 0.76 MB.

## Data

- **BTC:** Binance USDT-M perpetual 1h opens and closes from `data/spl133/hourly_1h_wide_delta.parquet`, converted from UTC to America/New_York with DST handled.
- **Equities:** Yahoo Finance daily OHLCV for MSTR, COIN, MARA, RIOT, CLSK, HUT, HOOD, BITO, IBIT and SPY, stored in `data/spl142/yahoo_<T>.json.gz`. Opens are adjusted by the adjclose/close factor, so splits (MSTR 10:1 on 2024-08-08, HUT 1:5 on 2023-12-04, BITO 1:2 on 2026-11-19) and distributions (BITO, SPY) are handled consistently.
- **Listing dates respected, no backfill:** COIN starts 2021-04-14, HOOD 2021-07-29, BITO 2021-10-20, IBIT 2024-01-11. Baskets equal-weight only the members listed on that day.
- **T-bills:** FRED DGS3MO (`data/spl125/DGS3MO.csv`). Idle cash earns this rate.
- **Sample:** 1,502 US sessions from 2021-01-04 to 2026-12-24. In-sample is 2021-2023 (753 sessions). Held-out OOS is 2024-01-11 to 2026-12-24 (742 sessions). The sessions from 2024-01-02 to 2024-01-10 are in neither split.
- **Half days** (13:00 ET close) use the BTC bar closing at 13:00 ET: 2021-11-26, 2022-11-25, 2023-07-03, 2023-11-24, 2024-07-03, 2024-11-29, 2024-12-24, 2025-07-03, 2025-11-28, 2025-12-24, 2026-11-27, 2026-12-24.

## Timestamp alignment check

- BTC at the US equity close = close of the 15:00-16:00 ET bar. BTC before the open = close of the 08:00-09:00 ET bar (09:00 ET, 30 minutes before the 09:30 ET open).
- Overnight BTC move `r_btc_ovn` = BTC(09:00 ET today) / BTC(previous equity close) - 1. Correlation with the equity opening gap Open(t)/Close(t-1) - 1:

| Ticker | Full sample | OOS |
|---|---|---|
| MSTR | 0.867 (n=1501) | 0.882 |
| COIN | 0.696 (n=1432) | 0.815 |
| MARA | 0.832 | 0.789 |
| BITO | 0.983 | 0.986 |
| IBIT | 0.987 | 0.987 |
| SPY (control) | 0.412 | 0.506 |

COIN is below 0.75 over the full sample because its 2021-2022 correlation was weaker. It is 0.815 OOS. As a misalignment control, the MSTR gap versus the previous day's overnight BTC move correlates -0.047.

Ten random days (seed 142):

| Date | Day | BTC overnight | MSTR gap | COIN gap | IBIT gap |
|---|---|---|---|---|---|
| 2021-02-09 | Tue | +4.84% | +9.29% | n/a | n/a |
| 2021-02-24 | Wed | +3.45% | +6.19% | n/a | n/a |
| 2021-08-25 | Wed | -1.02% | -0.12% | -0.88% | n/a |
| 2021-12-20 | Mon | -1.01% | -3.28% | -2.79% | n/a |
| 2023-09-08 | Fri | -0.11% | -0.18% | -0.18% | n/a |
| 2024-02-26 | Mon | +0.32% | +0.07% | +1.61% | +0.62% |
| 2024-11-12 | Tue | -0.58% | -1.54% | -4.38% | -1.11% |
| 2024-11-25 | Mon | -1.66% | +4.47% | +1.43% | -1.91% |
| 2025-08-13 | Wed | +0.55% | +0.85% | +1.73% | +0.88% |
| 2026-09-30 | Wed | +2.03% | +4.02% | +2.88% | +1.90% |

The overnight BTC move is priced into the opening gap. What is left for the open-to-close session is close to zero: the OOS correlation of `r_btc_ovn` with the open-to-close return is -0.02 (MSTR), -0.03 (COIN), -0.07 (miners) and -0.06 (all proxies).

## Method

- **Sharpe** uses daily close-to-close returns in excess of T-bills, annualised with sqrt(252).
- **Confidence intervals** use a stationary block bootstrap with mean block 10 trading days and 2,000 resamples. They cover the excess Sharpe over T-bills and the Sharpe difference versus BTC buy-and-hold (BTC close-to-close on the equity-close clock) and versus SPY. The one-sided centred bootstrap p-value for excess Sharpe > 0 feeds BH across all 984 sleeves.
- **Costs:** 10 bps/side primary, 20 bps/side stress. Short equity legs get a 0% short-proceeds rebate, with hard-to-borrow fees of 0%, 5% and 10% per year charged on short equity or ETF notional. Short BTC perp legs are charged no borrow, and **perp funding is not modelled**.
- **Break-even** is the per-side fee at which the OOS mean daily net return is zero. Turnover is the sum of absolute weight changes per year.
- **Pass rule:** OOS excess-Sharpe CI > 0 and BH q < 0.05 at 10 bps/side, and the 5%/yr borrow CI > 0 if the sleeve shorts equity.
- **Benchmarks, OOS:** BTC buy-and-hold +2.5%/yr, Sharpe 0.20, MaxDD -65.1%. SPY +17.5%/yr, Sharpe 0.80, MaxDD -18.8%. MSTR +5.3%/yr, Sharpe 0.46. IBIT +1.8%/yr, Sharpe 0.19. T-bills +4.5%/yr. In-sample: BTC +10.4%/yr (Sharpe 0.43), SPY +10.5%/yr (Sharpe 0.51).
- **Benchmarks by OOS year:** BTC 2024 +102.8%, 2025 -6.3%, 2026 -43.4%. SPY 2024 +24.6%, 2025 +17.7%, 2026 +9.8%.

## Sleeve definitions

**Family 1a: overnight/weekend BTC to proxy open-to-close (96 sleeves).** The signal `r_btc_ovn` is known at 09:00 ET. The trade runs from the 09:30 ET open to the 16:00 ET close, then the sleeve is flat overnight in T-bills.
- Continuation: long if the signal is above +thr, short if below -thr. Fade: the opposite sign.
- Long-short and long-only versions. thr in {0%, 2%, 4%}. All days and Mondays only (the weekend BTC move).
- Assets: MSTR, COIN, equal-weight miners (MARA, RIOT, CLSK, HUT), equal-weight all proxies.

**Family 1b: opening-gap residual (96 sleeves).** `resid_gap` = equity opening gap - beta_60d * `r_btc_ovn`, with beta from close-to-close returns through t-1. Because the residual uses Open(t), entry is at **Close(t)** and exit at **Close(t+1)**. Same grid as 1a.

**Family 2: US-hours proxy excess to overnight BTC (12 sleeves).** At the close, excess = proxy open-to-close return - beta_60d * BTC(09:00 to close). BTC is entered at the **17:00 ET open** (a 1h lag) and exited at the next session's 09:00 ET close. Continuation and fade, thr in {0%, 2%, 4%}, on MSTR and the equal-weight proxy basket. OOS correlation of the excess with the following BTC overnight return: 0.011 (MSTR), 0.005 (basket).

**Family 3: multi-day beta-neutral spreads (720 sleeves).**
- Causal 60-day OLS beta of log close-to-close returns through t-1.
- Signals: the 20-day cumulative residual, and L-day excess returns for L in {1, 3, 5, 10, 20}, each turned into a rolling 60-day z-score. The 20-day cumulative residual and L=20 are the same series, so 130 of the 720 sleeves are exact duplicates. Keeping them makes BH slightly stricter.
- Entry at the t+1 open. |z| > 1.5 or 2.0. Exit when z crosses 0 (with a 60-day safety cap) or after a fixed hold of 3, 5, 10 or 20 days. Mean reversion and momentum.
- Stocks: MSTR, COIN, miners. Hedge: BTC, or IBIT (ETF era only, so those sleeves have no in-sample period).
- Weights: w_stock = dir / (1 + |beta|), w_hedge = -beta * w_stock, so gross exposure is 1.0x. The BTC hedge leg is priced at the 09:00 ET open, 30 minutes before the equity open.

**Family 3b: MSTR premium-blowout fade (60 sleeves).** Short MSTR and long BTC or IBIT, beta-neutral, only when the MSTR excess z > 2. Same signals and exits.

## Results (OOS 2024-01-11 to 2026-12-24, 10 bps/side, 0% borrow)

| Family | Sleeves | Median OOS Sharpe | OOS Sharpe > 0 | CI > 0 | Min BH q |
|---|---|---|---|---|---|
| F1a overnight BTC to open-to-close | 96 | -0.01 | 47 | 0 | 1.000 |
| F1b gap residual, close to close | 96 | -0.26 | 31 | 2 | 0.492 |
| F2 proxy excess to overnight BTC | 12 | -0.97 | 1 | 0 | 1.000 |
| F3 beta-neutral spreads | 720 | -0.22 | 214 | 6 | 0.984 |
| F3b MSTR blowout fade | 60 | -0.35 | 12 | 0 | 1.000 |

Top sleeves by OOS excess Sharpe in each family:

| Sleeve | IS Sharpe | OOS Sharpe [95% CI] | BH q | OOS CAGR | MaxDD | vs BTC [CI] | vs SPY [CI] | 20 bps | Borrow 5% / 10% | Sharpe 2024 / 2025 / 2026 | Turnover/yr | Break-even bps | Time active |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1\|MSTR\|mon\|cont\|lo\|thr0 | -0.22 | 0.84 [-0.30, 1.89] | 1.000 | 26.8% | -21.4% | 0.64 [-0.62, 1.86] | 0.03 [-1.28, 1.23] | 0.64 | n/a | 1.70 / -0.55 / 0.99 | 55 | 59.8 | 10.9% |
| F1\|MSTR\|mon\|fade\|lo\|thr2 | -0.25 | 0.79 [-0.31, 1.56] | 1.000 | 20.0% | -10.9% | 0.59 [-0.92, 2.02] | -0.01 [-1.40, 1.10] | 0.72 | n/a | 0.97 / 0.71 / 0.88 | 15 | 144.1 | 3.0% |
| F1\|COIN\|mon\|cont\|lo\|thr0 | 0.71 | 0.66 [-0.42, 1.66] | 1.000 | 17.4% | -21.7% | 0.46 [-0.87, 1.84] | -0.14 [-1.44, 1.09] | 0.40 | n/a | 1.55 / -1.06 / 1.11 | 55 | 43.1 | 10.9% |
| F1R\|ALLPROXY\|all\|fade\|ls\|thr4 | -0.43 | 1.11 [0.45, 1.65] | 0.492 | 15.9% | -0.7% | 0.91 [-0.52, 2.26] | 0.31 [-0.98, 1.37] | 1.08 | 1.11 / 1.11 | 1.52 / 0.75 / 1.00 | 4 | 383.3 | 0.8% |
| F1R\|ALLPROXY\|all\|fade\|lo\|thr4 | 0.02 | 0.71 [0.55, 1.19] | 0.984 | 9.9% | -0.1% | 0.51 [-0.76, 1.77] | -0.09 [-1.30, 0.97] | 0.70 | n/a | 1.01 / 0.97 / n/a | 1 | 721.2 | 0.3% |
| F1R\|MSTR\|all\|fade\|ls\|thr4 | 0.31 | 0.63 [-0.75, 1.61] | 1.000 | 19.3% | -29.0% | 0.43 [-1.27, 1.94] | -0.17 [-1.88, 1.15] | 0.58 | 0.63 / 0.63 | 1.05 / -1.35 / 0.47 | 14 | 155.5 | 3.1% |
| F2\|ALLPROXY\|fade\|thr4 | -0.78 | 0.39 [-0.69, 1.24] | 1.000 | 8.4% | -8.6% | 0.19 [-1.70, 2.02] | -0.41 [-2.11, 1.06] | 0.07 | n/a | -0.50 / -0.46 / 1.49 | 34 | 35.3 | 6.7% |
| F2\|MSTR\|cont\|thr4 | -0.30 | -0.33 [-1.25, 0.89] | 1.000 | -3.8% | -34.0% | -0.53 [-1.94, 1.03] | -1.13 [-2.46, 0.28] | -0.74 | n/a | 0.02 / 0.03 / -1.80 | 82 | 7.7 | 16.2% |
| F3\|MINERS\|IBIT\|cum20\|mom\|z2.0\|h5 | n/a | 1.16 [0.18, 2.04] | 0.984 | 16.9% | -8.6% | 0.96 [-0.68, 2.62] | 0.36 [-1.02, 1.68] | 1.05 | 1.13 / 1.10 | 0.89 / 1.15 / 1.39 | 11 | 152.0 | 15.2% |
| F3\|MINERS\|IBIT\|L10\|mom\|z1.5\|h10 | n/a | 1.11 [0.12, 2.09] | 1.000 | 21.5% | -14.3% | 0.91 [-0.79, 2.67] | 0.30 [-1.16, 1.67] | 1.02 | 1.06 / 1.01 | 1.22 / -0.16 / 2.25 | 13 | 165.4 | 31.7% |
| F3\|COIN\|IBIT\|L10\|mom\|z2.0\|h20 | n/a | 0.98 [0.22, 1.83] | 1.000 | 20.4% | -11.7% | 0.78 [-0.81, 2.35] | 0.17 [-1.20, 1.54] | 0.92 | 0.93 / 0.88 | 0.80 / 0.78 / 1.89 | 8 | 252.8 | 34.0% |
| F3B\|MSTR\|IBIT\|L1\|blowout\|z2.0\|h3 | n/a | 0.37 [-0.39, 1.16] | 1.000 | 7.7% | -9.4% | 0.17 [-1.30, 1.69] | -0.43 [-1.74, 0.85] | 0.24 | 0.36 / 0.34 | 0.73 / 0.85 / -0.58 | 12 | 74.8 | 9.7% |
| F3B\|MSTR\|BTC\|L10\|blowout\|z2.0\|h3 | -0.94 | 0.23 [-1.12, 0.98] | 1.000 | 6.3% | -10.5% | 0.03 [-1.69, 1.50] | -0.57 [-2.12, 0.56] | 0.14 | 0.22 / 0.20 | 0.26 / -0.88 / 1.31 | 8 | 89.7 | 8.0% |

### Why the eight CI > 0 sleeves fail

- **F1R ALLPROXY fade long-short, thr 4%** (OOS Sharpe 1.11 [0.45, 1.65], p = 0.0005, BH q = 0.492). It was active on only 11 OOS days (0.8% of the time) and lost in-sample (Sharpe -0.43). Removing its top 5 days turns the OOS Sharpe to -0.99. Its neighbours fail: thr 2% gives 0.10 [-0.93, 1.14], thr 0% gives -1.22, and MSTR, COIN and miners at thr 4% give 0.63, -0.23 and -0.20. Its CAGR is 15.9%, below SPY's 17.5%.
- **F1R ALLPROXY fade long-only, thr 4%** (0.71 [0.55, 1.19], q = 0.984). It was active on 4 OOS days, two of them in one February 2024 episode. CAGR is 9.9%.
- **Miners vs IBIT momentum, cum20/L20, z2.0, hold 5** (1.16 [0.18, 2.04], q = 0.984), with its hold-3 twin at 1.05 [0.14, 1.96]. It has no in-sample period because IBIT did not exist. The neighbourhood collapses: z1.5 with hold 5 gives -0.04, z2.0 with hold 10 gives 0.52, z2.0 with hold 20 gives -0.02, and L10 with z2.0 and hold 5 gives -0.06. The same trade hedged with BTC gives about 0.9 with a CI crossing zero.
- **Miners vs IBIT momentum, L10, z1.5, hold 10** (1.11 [0.12, 2.09]). Its 2025 Sharpe is -0.16, and neighbours L10 z2.0 hold 10 (-0.10) and L10 z1.5 hold 5 (0.55) are weak.
- **COIN vs IBIT momentum, L10, z2.0, hold 20** (0.98 [0.22, 1.83]). Neighbours: hold 10 gives 0.57, z1.5 hold 20 gives 0.52, L20 z2.0 hold 20 gives 0.14. The BTC-hedged version gives 0.46 [-0.41, 1.33].
- None of the eight has a Sharpe-difference CI above zero versus BTC or versus SPY.

### Other findings

- **Family 1a:** the best sleeve, MSTR Monday continuation long-only, has OOS Sharpe 0.84 but CI [-0.30, 1.89] and in-sample -0.22. It lost in 2025 (Sharpe -0.55). Median OOS Sharpe is -0.18 for continuation and +0.13 for fade, and -0.31 for long-short versus +0.25 for long-only. The long-only results mostly reflect equity beta earned on a few days.
- **Family 2:** 11 of 12 sleeves are negative OOS. Daily round trips in BTC overnight lose to costs, and the signal has no predictive correlation.
- **Family 3:** mean reversion (median -0.34) does worse than momentum (median -0.10). The best in-sample spread sleeves (miners vs BTC momentum, IS 1.36 and 1.26) fell to -0.12 and -0.33 OOS. The best in-sample gap-residual sleeves (MSTR Monday continuation long-only, IS 1.00 and 0.91) fell to -0.88 and -1.11 OOS.
- **MSTR blowout fade:** every sleeve has a CI crossing zero. The best BTC-hedged version is 0.23 [-1.12, 0.98], and it was negative in-sample (-0.94).

## Limitations

- BTC perp funding, equity borrow availability (MSTR and miners can be hard to borrow), opening and closing auction slippage beyond the flat bps cost, and taxes are not modelled.
- The BTC hedge leg in Family 3 is priced at 09:00 ET, 30 minutes before the equity open. This avoids lookahead but leaves a small timing mismatch.
- The universe is today's surviving proxies. That flatters long-only sleeves, which still fail.
- Pre-market trading (04:00-09:30 ET) was not tested. The open-to-close window starts after the gap has already absorbed the overnight BTC move.

## Verdict

**NO-GO.** 0/984 sleeves pass the OOS gate. The overnight BTC move shows up in the opening gap (correlations 0.79-0.99) and is gone by the open, leaving no exploitable open-to-close drift. Proxy excess moves do not predict overnight BTC. Beta-neutral spread sleeves that look good are parameter islands or IBIT-era momentum with no in-sample check, and none beats BTC or SPY with confidence.

