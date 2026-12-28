# G10 + Major FX Carry, FX Momentum and Vol-Filtered Carry Falsification

**Verdict: CONDITIONAL.** G10+EM dollar-neutral carry is the only family that survives the held-out period after costs and multiple-testing control. It is not a GO: in-sample it is weak, and out-of-sample it is essentially a static long MXN + BRL + ZAR versus short CHF / JPY / SEK / EUR position. Dropping BRL and MXN together cuts the OOS Sharpe from 0.94 to 0.41 (CI spans 0). G10-only carry, every momentum sleeve, and the G10 carry+trend combo fail.

- Script: \`research/fx_carry_momentum_falsification.py\`
- Reproduce: \`OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/fx_carry_momentum_falsification.py\` (writes \`data/spl125/results.json\`, not committed)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Public FRED CSVs only, plus cached SPY bars.

## Data and anti-leakage

**Spot FX (FRED H.10 daily noon buying rates).** Every series is converted to **USD per 1 unit of foreign currency**. \`DEXUSEU\`, \`DEXUSUK\`, \`DEXUSAL\`, \`DEXUSNZ\` are already USD per foreign unit. \`DEXJPUS\`, \`DEXCAUS\`, \`DEXSZUS\`, \`DEXNOUS\`, \`DEXSDUS\`, \`DEXMXUS\`, \`DEXBZUS\`, \`DEXSFUS\`, \`DEXKOUS\` are foreign units per USD and are inverted.

The latest H.10 observation on FRED is **2026-12-18**, so the sample is 2000-01-03 to 2026-12-18. IS is 2000–2020 and OOS is 2021-01-04 to 2026-12-18. US holidays (all currencies NaN) are dropped. The 149 partial-NaN rows are EUR before 1999-01-04, outside the evaluation window.

Spot sanity check, mean USD per 1 foreign unit:

| ccy | 2024-01 | 2026-12 | quoted on FRED as |
|---|---|---|---|
| EUR | 1.08989 | 1.07961 | USD per EUR |
| GBP | 1.27012 | 1.29235 | USD per GBP |
| AUD | 0.66364 | 0.65359 | USD per AUD |
| NZD | 0.61679 | 0.53834 | USD per NZD |
| JPY | 0.006837 | 0.006203 | JPY per USD (inverted) |
| CAD | 0.74502 | 0.69767 | CAD per USD (inverted) |
| CHF | 1.16409 | 1.16394 | CHF per USD (inverted) |
| NOK | 0.09603 | 0.10061 | NOK per USD (inverted) |
| SEK | 0.09654 | 0.09584 | SEK per USD (inverted) |
| MXN | 0.05851 | 0.05042 | MXN per USD (inverted) |
| BRL | 0.20333 | 0.17559 | BRL per USD (inverted) |
| ZAR | 0.05318 | 0.05710 | ZAR per USD (inverted) |
| KRW | 0.000754 | 0.000753 | KRW per USD (inverted) |

All levels are in the right range, so there is no inversion bug.

**Interest rates.** OECD 3-month interbank rates (\`IR3TIB01{US,EZ,JP,GB,CA,AU,CH,NZ,NO,SE,MX,ZA,KR}M156N\`), monthly. Each monthly value for month M is usable only from **month-end(M) + 45 days**. Gaps are forward-filled (US April 2020 is missing).

- **EUR, GBP:** OECD stops at January 2026. From 2026-03-18 (when the February 2026 value would have become usable) the series switches to daily €STR (\`ECBESTRVOLWGTTRMDMNRT\`) and SONIA (\`IUDSOIA\`), each lagged 1 day, plus the average OECD-minus-proxy spread over the prior 12 months (+0.164 pp EUR, +0.077 pp GBP).
- **JPY:** OECD 3-month starts April 2002. Before 2002-06-14 the series uses the OECD Japan immediate rate (\`IRSTCI01JPM156N\`) + 0.085 pp.
- **BRL:** \`IR3TIB01BRM156N\` does not exist on FRED (HTTP 404). Brazil uses the OECD immediate rate \`IRSTCI01BRM156N\` (through November 2026), with the same 45-day lag.
- All other OECD series run through November 2026, so with the lag they cover the sample end.

Rates in % as known on each date (after lag):

| date | USD | EUR | JPY | GBP | CHF | AUD | MXN | BRL | ZAR |
|---|---|---|---|---|---|---|---|---|---|
| 2000-06-30 | 6.15 | 3.93 | 0.11 | 6.30 | 2.81 | 6.04 | 15.10 | 18.50 | 9.88 |
| 2010-06-30 | 0.30 | 0.65 | 0.40 | 0.66 | 0.09 | 4.55 | 5.03 | 8.80 | 6.59 |
| 2021-06-30 | 0.11 | -0.54 | -0.07 | 0.09 | -0.73 | 0.04 | 4.25 | 2.75 | 3.78 |
| 2024-06-28 | 5.33 | 3.89 | 0.11 | 5.18 | 1.50 | 4.37 | 11.41 | 10.75 | 8.43 |
| 2026-12-18 | 4.12 | 2.61 | 1.75 | 4.06 | -0.04 | 4.80 | 6.81 | 13.75 | 7.09 |

**Total return** for long foreign currency c versus USD from t to t+1:

\`r(c,t+1) = S(t+1)/S(t) − 1 + (i_c(t) − i_usd(t)) × calendar_days/365\`, with S in USD per foreign unit.

Manual sign checks:

| check | spot | carry accrual | total |
|---|---|---|---|
| Long MXN 2023 (avg diff +6.28 pp) | +15.36% | +6.26% | **+22.81%** |
| Long JPY 2023 (avg diff −4.98 pp) | −6.46% | −4.95% | **−10.99%** |
| Long MXN / short JPY 2023 | | | **≈ +33.8%** |
| Long JPY / short USD 2022–2023 (avg diff −3.19 pp) | −18.27% | −6.34% | **−23.30%** |
| Long MXN 2022–2023 | +21.39% | +12.04% | +36.92% |

The signs are correct: positive carry plus appreciation gives a large gain, and negative carry plus depreciation gives a large loss.

## Pre-registered sleeves (34)

- **CS carry:** long top-3 / short bottom-3 by lagged short rate. Monthly and weekly rebalance, equal-weight and inverse-60d-vol weight, G10 and G10+EM: 8 sleeves.
- **Vol-filtered carry:** monthly EW carry, flattened when VIX (\`VIXCLS\`) or 20d G10 basket vol is at or above its causal expanding 75th / 90th percentile (min 252 obs). The filter uses the close-t value for the t→t+1 holding: 8 sleeves.
- **TSMOM:** sign of trailing 1m/3m/6m/12m total return, plus the average of the 1m, 3m and 12m signs. 10% per-currency vol target (60d vol, cap 3x), averaged across currencies, monthly: 10 sleeves.
- **CS momentum:** long top-3 / short bottom-3 by trailing 1m/3m/12m total return, monthly EW: 6 sleeves.
- **50/50 carry + TSMOM-multi composite:** monthly, weights netted before costs: 2 sleeves.

Positions are set at the close of the rebalance day and earn the next day's return. Weights drift between rebalances. Turnover is the sum of absolute weight changes, including drift and filter switches.

**Costs.** The one-way spot cost is charged per unit of notional traded. The financing haircut is charged per year on gross exposure (sum of |weights|, about 2.0 for the L/S sleeves).

- Institutional: 2 bps/turn + 0 or 25 bps/yr.
- Retail: 5 bps/turn + 50 or 100 bps/yr. The primary case is **5 bps + 50 bps/yr**.

Retail caveat: IBKR retail FX balances carry roughly a 50–150 bp borrow/lend spread, which the haircut covers. EM legs (BRL, ZAR, KRW) are wider, and BRL/KRW are often traded as NDFs. CME FX futures avoid the balance spread but add roll costs and need $50k–$125k notional per contract. There are no liquid CME contracts for BRL or KRW that a small account can use easily. The L/S book is self-financing, so returns are already excess over cash.

Statistics: 20-day circular block bootstrap (2,000 draws) for the Sharpe 95% CI and a one-sided p-value for mean > 0. Benjamini-Hochberg FDR is applied across all 34 sleeves on the OOS primary-cost p-values.

## Results (primary retail cost: 5 bps/turn + 50 bps/yr)

| sleeve | IS Sharpe | OOS Sharpe [95% CI] | OOS CAGR | OOS vol | OOS maxDD | OOS p | BH q | OOS Sharpe inst 2bp+25bp | OOS Sharpe retail 5bp+100bp | corr SPY OOS | Aug 2024 unwind ret / DD | 2022 ret |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| carry_G10_M_EW | 0.28 | 0.37 [-0.41, 1.17] | 1.94% | 5.6% | -11.5% | 0.177 | 0.480 | 0.48 | 0.19 | 0.24 | -4.2% / -6.6% | -5.4% |
| carry_G10_M_IV | 0.25 | 0.27 [-0.49, 1.00] | 1.32% | 5.4% | -13.3% | 0.247 | 0.525 | 0.38 | 0.08 | 0.24 | -3.6% / -6.1% | -6.8% |
| carry_G10_W_EW | 0.26 | 0.33 [-0.45, 1.10] | 1.68% | 5.6% | -12.8% | 0.210 | 0.511 | 0.43 | 0.15 | 0.24 | -4.3% / -6.6% | -7.1% |
| carry_G10_W_IV | 0.21 | 0.23 [-0.54, 1.02] | 1.13% | 5.4% | -14.2% | 0.281 | 0.530 | 0.35 | 0.05 | 0.24 | -4.0% / -6.4% | -7.9% |
| carryfilt_G10_vixQ75 | 0.36 | 0.17 [-0.56, 0.90] | 0.69% | 4.8% | -10.6% | 0.317 | 0.566 | 0.44 | -0.01 | 0.22 | -6.0% / -6.9% | -5.0% |
| carryfilt_G10_vixQ90 | 0.39 | 0.28 [-0.49, 1.06] | 1.36% | 5.2% | -12.5% | 0.235 | 0.525 | 0.48 | 0.10 | 0.24 | -4.6% / -6.7% | -8.4% |
| carryfilt_G10_bvolQ75 | 0.17 | 0.39 [-0.38, 1.15] | 1.74% | 4.8% | -10.6% | 0.181 | 0.480 | 0.58 | 0.22 | 0.23 | -4.2% / -6.6% | -0.1% |
| carryfilt_G10_bvolQ90 | 0.26 | 0.35 [-0.45, 1.16] | 1.72% | 5.2% | -10.0% | 0.183 | 0.480 | 0.49 | 0.17 | 0.25 | -4.2% / -6.6% | -4.6% |
| tsmom_G10_1m | -0.03 | -0.62 [-1.39, 0.11] | -4.47% | 6.9% | -27.2% | 0.952 | 0.998 | -0.50 | -0.72 | -0.07 | -1.0% / -1.7% | -4.4% |
| tsmom_G10_3m | 0.12 | -0.60 [-1.44, 0.22] | -3.95% | 6.4% | -25.8% | 0.934 | 0.998 | -0.50 | -0.69 | -0.15 | -0.9% / -1.8% | +1.1% |
| tsmom_G10_6m | 0.39 | -0.47 [-1.28, 0.34] | -3.32% | 6.6% | -33.0% | 0.872 | 0.998 | -0.39 | -0.57 | -0.12 | -0.5% / -2.9% | +4.7% |
| tsmom_G10_12m | 0.21 | -0.45 [-1.22, 0.34] | -3.08% | 6.5% | -25.5% | 0.858 | 0.998 | -0.37 | -0.55 | -0.11 | -1.0% / -2.8% | +7.2% |
| tsmom_G10_multi | 0.18 | -0.67 [-1.44, 0.09] | -3.46% | 5.0% | -21.4% | 0.959 | 0.998 | -0.57 | -0.76 | -0.14 | -0.9% / -1.0% | +1.5% |
| csmom_G10_1m | -0.48 | -1.13 [-1.91, -0.34] | -6.42% | 5.7% | -36.2% | 0.998 | 0.998 | -0.87 | -1.30 | -0.00 | -3.1% / -3.7% | -2.6% |
| csmom_G10_3m | -0.46 | -0.77 [-1.49, -0.03] | -4.42% | 5.7% | -30.9% | 0.979 | 0.998 | -0.57 | -0.94 | -0.06 | -4.4% / -4.1% | -8.8% |
| csmom_G10_12m | -0.20 | -0.21 [-0.94, 0.53] | -1.37% | 5.7% | -13.4% | 0.703 | 0.998 | -0.07 | -0.39 | 0.07 | -4.3% / -6.2% | -0.7% |
| combo_G10_carry_tsmom | 0.36 | -0.14 [-0.85, 0.55] | -0.58% | 3.8% | -12.4% | 0.664 | 0.998 | -0.01 | -0.30 | 0.08 | -2.5% / -3.4% | -1.7% |
| **carry_G10EM_M_EW** | 0.31 | **0.94 [0.24, 1.69]** | 8.65% | 9.3% | -15.7% | 0.002 | **0.041** | 1.00 | 0.83 | 0.20 | -4.3% / -10.3% | +14.8% |
| **carry_G10EM_M_IV** | 0.23 | **0.94 [0.21, 1.68]** | 8.42% | 9.1% | -15.6% | 0.005 | **0.041** | 1.00 | 0.82 | 0.21 | -3.8% / -9.8% | +14.4% |
| **carry_G10EM_W_EW** | 0.28 | **0.94 [0.19, 1.71]** | 8.71% | 9.3% | -15.5% | 0.006 | **0.041** | 1.01 | 0.84 | 0.20 | -4.3% / -10.2% | +14.5% |
| **carry_G10EM_W_IV** | 0.20 | **0.95 [0.27, 1.68]** | 8.57% | 9.0% | -15.4% | 0.004 | **0.041** | 1.02 | 0.84 | 0.21 | -3.8% / -9.6% | +14.3% |
| carryfilt_G10EM_vixQ75 | 0.41 | 0.58 [-0.16, 1.40] | 4.57% | 8.3% | -16.6% | 0.066 | 0.247 | 0.74 | 0.48 | 0.19 | -7.6% / -10.4% | +5.4% |
| carryfilt_G10EM_vixQ90 | 0.45 | 0.71 [-0.02, 1.47] | 6.17% | 9.0% | -14.0% | 0.030 | 0.146 | 0.82 | 0.60 | 0.20 | -5.9% / -10.4% | +5.0% |
| carryfilt_G10EM_bvolQ75 | 0.06 | 0.79 [0.04, 1.57] | 6.28% | 8.1% | -13.9% | 0.018 | 0.099 | 0.90 | 0.69 | 0.21 | -4.3% / -10.3% | +13.6% |
| **carryfilt_G10EM_bvolQ90** | 0.29 | **0.93 [0.21, 1.68]** | 8.16% | 8.9% | -13.9% | 0.005 | **0.041** | 1.01 | 0.82 | 0.23 | -4.3% / -10.3% | +15.3% |
| tsmom_G10EM_1m | 0.08 | -0.44 [-1.20, 0.31] | -2.70% | 5.8% | -18.0% | 0.876 | 0.998 | -0.31 | -0.54 | -0.06 | -0.5% / -1.5% | -1.8% |
| tsmom_G10EM_3m | 0.19 | -0.33 [-1.14, 0.44] | -1.96% | 5.5% | -16.6% | 0.795 | 0.998 | -0.23 | -0.44 | -0.10 | -0.4% / -0.9% | +2.7% |
| tsmom_G10EM_6m | 0.50 | -0.33 [-1.03, 0.45] | -1.90% | 5.4% | -21.3% | 0.786 | 0.998 | -0.23 | -0.43 | -0.05 | -0.2% / -2.3% | +2.9% |
| tsmom_G10EM_12m | 0.26 | -0.35 [-1.13, 0.47] | -1.91% | 5.2% | -19.3% | 0.799 | 0.998 | -0.26 | -0.46 | -0.05 | -0.7% / -2.4% | +6.8% |
| tsmom_G10EM_multi | 0.27 | -0.43 [-1.19, 0.29] | -1.87% | 4.2% | -12.5% | 0.875 | 0.998 | -0.33 | -0.53 | -0.09 | -0.5% / -1.0% | +2.8% |
| csmom_G10EM_1m | -0.42 | -0.34 [-1.10, 0.42] | -2.73% | 7.3% | -23.9% | 0.813 | 0.998 | -0.12 | -0.48 | -0.04 | -1.0% / -3.7% | -0.6% |
| csmom_G10EM_3m | -0.11 | 0.36 [-0.37, 1.14] | 2.42% | 7.5% | -12.0% | 0.168 | 0.480 | 0.50 | 0.22 | -0.02 | -2.1% / -4.3% | +7.9% |
| csmom_G10EM_12m | 0.07 | 0.25 [-0.58, 1.03] | 1.75% | 8.3% | -16.4% | 0.265 | 0.530 | 0.35 | 0.13 | 0.06 | -4.0% / -5.2% | +9.6% |
| combo_G10EM_carry_tsmom | 0.41 | 0.66 [-0.07, 1.40] | 3.42% | 5.3% | -9.7% | 0.037 | 0.159 | 0.75 | 0.54 | 0.14 | -2.4% / -5.1% | +8.8% |

Aug 2024 unwind window is 2024-07-15 to 2024-08-15. Five sleeves pass BH q ≤ 0.05, all of them G10+EM carry (four plain variants plus the basket-vol 90th-percentile filter, which is almost never flat).

### Yearly returns, OOS (primary retail cost)

| sleeve | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to 12-18) |
|---|---|---|---|---|---|---|
| carry_G10EM_M_EW | +4.1% | +14.8% | +11.8% | +0.6% | +11.7% | +8.8% |
| carry_G10EM_M_IV | +4.4% | +14.4% | +12.4% | +1.0% | +11.2% | +7.1% |
| carry_G10EM_W_EW | +4.5% | +14.5% | +12.0% | +0.8% | +11.4% | +9.0% |
| carry_G10EM_W_IV | +4.6% | +14.3% | +12.4% | +1.0% | +11.0% | +8.0% |
| carryfilt_G10EM_bvolQ90 | +4.1% | +15.3% | +11.1% | +0.6% | +8.9% | +8.8% |
| combo_G10EM_carry_tsmom | -1.0% | +8.8% | +3.9% | -0.6% | +5.9% | +3.5% |
| carry_G10_M_EW | +4.1% | -5.4% | +1.5% | +2.7% | +0.6% | +8.5% |
| tsmom_G10_multi | -7.8% | +1.5% | -5.7% | -4.5% | -1.0% | -2.6% |

The G10+EM carry years are all positive OOS, but 2024 is roughly flat because of the August JPY unwind.

### Concentration and stability of G10+EM monthly EW carry (primary retail cost)

Share of OOS months held: **long MXN 100%, BRL 100%, ZAR 100%**. Short CHF 100%, JPY 74%, SEK 58%, EUR 52%, KRW 17%. The "strategy" is a static EM carry basket.

Arithmetic contribution OOS: BRL +14.9%, JPY short +11.4%, MXN +11.2%, SEK +7.2%, EUR +6.6%, CHF +4.7%, ZAR +1.6%, KRW +1.1%. Split of OOS P&L: carry accrual +47.5%, spot +11.1% (arithmetic). Most of the return is the interest differential, not spot prediction.

| variant | OOS Sharpe [95% CI] | OOS CAGR | IS Sharpe | OOS p |
|---|---|---|---|---|
| base | 0.94 [0.24, 1.69] | 8.65% | 0.31 | 0.002 |
| ex-JPY | 0.80 | 7.0% | 0.23 | |
| ex-MXN | 0.76 | 6.0% | 0.38 | |
| ex-BRL | 0.75 [0.05, 1.46] | 5.5% | 0.26 | 0.018 |
| ex-ZAR | 0.96 | 7.8% | 0.38 | 0.005 |
| ex-KRW | 0.90 | 8.3% | 0.31 | 0.009 |
| ex-MXN and JPY | 0.59 [-0.10, 1.34] | 4.4% | 0.30 | 0.043 |
| **ex-BRL and MXN** | **0.41 [-0.34, 1.16]** | 2.5% | 0.28 | 0.134 |
| ex-all EM (= G10) | 0.37 [-0.41, 1.14] | 1.9% | 0.28 | 0.174 |

Single-currency drops survive, but removing the two dominant high-yielders (BRL and MXN) removes the significance. BRL is also the currency whose rate is an overnight proxy and whose retail access is worst.

Sub-periods, base sleeve:

| period | Sharpe | CAGR | maxDD |
|---|---|---|---|
| 2000–2005 | 0.80 | 8.4% | -20.8% |
| 2006–2010 | 0.24 | 2.5% | -28.8% |
| 2011–2015 | -0.16 | -2.3% | -20.1% |
| 2016–2020 | 0.31 | 3.1% | -23.6% |
| 2021–2026 | 0.94 | 8.6% | -15.7% |

IS 2000–2020: Sharpe 0.31, CAGR 3.1%, maxDD -28.8%. Crash windows: GFC (2008-08 to 2009-03) -19.1% (DD -27.4%), COVID (2020-02-15 to 2020-04-30) -20.2% (DD -21.7%). The in-sample bootstrap CI for IS Sharpe is [-0.11, 0.71], and the IS BH q is 0.25.

## Verdict: CONDITIONAL

What holds up:
- G10+EM carry is positive in every OOS year.
- It survives BH FDR (q = 0.041).
- It survives retail costs: OOS Sharpe 0.83 at 5 bps + 100 bp/yr.
- It survives dropping JPY or MXN alone.

Why it is not a GO:
1. **In-sample it is weak.** IS Sharpe is 0.31 with a CI spanning 0, it lost money over 2011–2015, and it had -27% to -29% drawdowns in 2008 and 2020. The OOS strength is a regime, not a stable premium.
2. **It is concentrated.** OOS the long book is MXN, BRL and ZAR in 100% of months. Without BRL and MXN the OOS Sharpe is 0.41 and not significant. G10-only carry has OOS Sharpe 0.23–0.37 with CIs spanning 0.
3. **Implementation is the weak point.** Most of the P&L is BRL/MXN carry. BRL and KRW exposure for a US retail account is restricted or NDF-based, with wider spreads and financing than the 5 bp / 50–100 bp assumptions. FRED noon buying rates are not executable prices. The Brazil rate is an overnight proxy.
4. **Crash exposure remains.** The Aug 2024 unwind cost -4.3% with a -10.3% window drawdown, and 2024 finished at +0.6%.

Other families:
- FX TSMOM is negative OOS in every horizon and universe (Sharpe -0.33 to -0.67).
- CS momentum is negative or insignificant.
- The 50/50 carry+trend combo does not pass FDR (G10+EM q = 0.159, G10 negative).
- VIX filters reduced OOS carry returns.

Not answered:
- Executable bid/ask and NDF pricing for BRL, ZAR and KRW.
- Whether a forward-implied carry (FX forward points) differs materially from the lagged interbank differential.
- A crash-conditioned EM carry sized by drawdown budget.

Possible next checks, all on data already on disk: a BRL-rate sensitivity using the Brazil T-bill series (\`INTGSTBRM193N\`), and an EM-cost stress at 15–25 bps/turn.

Capital: $0. Disk: \`data/spl125/\` is about 4.6 MB.

