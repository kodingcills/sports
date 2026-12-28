# Crypto Cross-Sectional Momentum, BTC-Residual Momentum & Multi-Coin Trend Following (2020–2026)

**Verdict: NO-GO.** None of the three strategies, using the variant picked on 2021–2022, beats BTC buy-and-hold out of sample (2023-01-01 to 2026-11-30). None has a Sharpe, alpha-vs-BTC, or Sharpe-difference confidence interval that clears zero in its favour.

- **Cross-sectional momentum (Test A):** the in-sample pick made **+10.5%/yr** net at 10 bps, Sharpe **0.38 [−0.67, +1.37]**. The same rule executed one day later lost **−3.7%/yr**, and at 20 bps it lost **−2.5%/yr**. Its edge is a few hours of timing plus low fees.
- **BTC-residual momentum (Test B):** the best of the three. **+17.6%/yr**, Sharpe **0.63 [−0.34, +1.64]**, and it beat 200 random-rank placebos (p = 0.005). But it still trailed BTC buy-and-hold (Sharpe 0.84, CAGR 38.7%), and it lost **−10.7%** in 2026.
- **Time-series trend (Test C):** the in-sample pick, a 50-day Donchian long/short, made **+5.8%/yr**, Sharpe **0.17 [−0.85, +1.17]**. It lost money in 2025 and 2026.

- Script: `research/crypto_momentum_trend_falsification.py` (rerun: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_momentum_trend_falsification.py`)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Public Binance archive files only.
- Scope: offline falsification only. No orders, no accounts.

## Data

- **Source:** `data.binance.vision` USDT-margined perpetual **daily klines** and **settled funding rates**, monthly files 2020-01 to 2026-11 plus daily kline files for 2026-12-01 to 2026-12-26. T-bill yield is FRED `DGS3MO`.
- **Window:** the evaluation ends **2026-11-30** because the archive's monthly funding files stop at November 2026. Signals warm up over 2020.
- **Universe: 51 USDT perpetuals.** AAVE, ADA, ALGO, APE, APT, ARB, ATOM, AVAX, AXS, BCH, BNB, BTC, COMP, CRV, DOGE, DOT, EOS, ETC, ETH, FIL, FTM, GALA, GRT, HBAR, ICP, INJ, LDO, LINK, LTC, MANA, MKR, NEAR, NEO, OMG, OP, RUNE, SAND, SEI, SNX, SOL, SUI, S, TIA, TRX, UNI, VET, WAVES, WLD, XLM, XMR, XRP.
  - Decliners and delistings are included on purpose: EOS (last bar 2025-05-21), WAVES (dead from 2024-06-12), FTM (dead from 2025-01-07, later relaunched as S, which is kept as a separate coin), OMG (dead from 2025-02-01) and MKR (dead from 2025-09-09). NEO, ICP and APE are also in.
  - After delisting or during a halt the archive keeps writing flat zero-volume bars. Those rows are dropped, and a held coin that never trades again is closed at its last traded price.
  - Average active coins (at least 60 days of history): **39.3** in-sample, **47.3** out of sample.
- **Archive gaps fixed:** 16 coins were missing daily bars for 2022-02-26 to 02-28 and 2022-04-01 to 04-02 in the monthly files. Those bars were filled from the daily archive files. ICP has a real halt from 2022-06-11 to 2022-09-26. It also has no funding history before 2022-09 (396 traded days), so its funding is set to 0 there. That only affects the warm-up and in-sample periods.
- **Survivorship caveat:** the universe was picked in December 2026 from coins that were liquid at some point. It includes the named decliners, but not every perpetual that was listed and later died (for example LUNA or FTT). Cross-sectional short legs in particular may look better than they would have in real time. This bias works in favour of the strategies, and they still fail.

## Method

- **Causality:** every signal is computed from the daily close of day t (00:00 UTC on t+1).
  - **open(t+1) execution:** the position is held from open(t+1) to the next rebalance. On Binance the daily open(t+1) is essentially the close(t) price: the median absolute gap is 0.5 bp. So this is execution right at the signal close, with no delay.
  - **close(t+1) execution:** the position is held from close(t+1), a full extra day of delay.
  - No same-bar lookahead.
- **Selection:** parameters were picked by in-sample Sharpe on **2021-01-01 to 2022-12-31** (bull then bear), net of 10 bps. They were then scored on held-out **2023-01-01 to 2026-11-30** (1,430 days).
- **Portfolio accounting:**
  - Weights drift between rebalances.
  - Costs are charged on traded notional: 10 or 20 bps round trip means 5 or 10 bps per side.
  - **Actual settled funding** is applied to every leg. A long pays when funding is positive, and a short receives it.
  - Cross-sectional books are gross 1.0, with 0.5 long and 0.5 short.
- **Idle capital:** in Test C cash mode, gross exposure below 1 earns the T-bill rate. This is generous, because idle margin on an exchange usually earns nothing.
- **Sharpe:** computed on returns in excess of T-bills, annualised with √365.
- **Bootstrap:** 10-day block bootstrap, 2,000 resamples, for the Sharpe, the alpha vs BTC, and the Sharpe difference vs BTC.
- **BTC benchmark:** BTC perpetual buy-and-hold price return, with no funding. BTC buy-and-hold out of sample: CAGR **38.7%**, Sharpe **0.84**, max DD **−53.0%**. Net of funding it is 29.1%/yr, Sharpe 0.68. T-bills returned 4.65%/yr.
- **BTC by year:** 2023 +155.9%, 2024 +121.1%, 2025 −6.4%, 2026 (to Nov 30) −32.0%.

## Test A: cross-sectional momentum (long top quintile / short bottom quintile)

Grid: 72 variants.
- Signal: 7d, 14d or 30d return, each plain, skip-1d, or divided by 30d volatility.
- Rebalance: weekly (Sunday signal) or daily.
- Weighting: equal or inverse-volatility.
- Execution: open(t+1) or close(t+1).

**In-sample pick: 7d vol-adjusted return, daily rebalance, inverse-vol weights, open(t+1) execution.** In-sample Sharpe 2.27, CAGR 102%.

| Variant (OOS 2023–Nov 2026) | Net CAGR 10 bps | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Sharpe diff vs BTC [95% CI] | Max DD | Turnover/yr | Funding/yr | Breakeven RT fee | Net CAGR 20 bps |
|---|---|---|---|---|---|---|---|---|---|
| **Selected: 7d voladj, daily, inv-vol, open** | **+10.5%** | **0.38 [−0.67, +1.37]** | **+8.5% [−11.0, +27.8]** | **−0.46 [−1.84, +0.95]** | −26.9% | 250x | −0.2% | 19.5 bps | **−2.5%** |
| Same, close(t+1) execution | −3.7% | −0.34 [−1.39, +0.73] | −4.9% [−25.1, +15.7] | −1.18 [−2.64, +0.29] | −28.7% | 250x | +0.0% | 8.5 bps | −15.0% |
| Same signal, weekly, inv-vol, open | +21.1% | 0.83 [−0.17, +1.83] | +17.8% [−2.1, +37.9] | −0.01 [−1.43, +1.39] | −31.9% | 83x | +0.4% | 60.7 bps | +16.2% |
| Same signal, weekly, inv-vol, close | +17.8% | 0.69 [−0.22, +1.67] | +15.4% [−2.6, +35.1] | −0.14 [−1.52, +1.24] | −21.8% | 83x | +0.4% | 54.3 bps | +13.0% |

Year by year, net at 10 bps:

| Variant | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|
| Selected (daily, open) | −11.5% | +43.5% | +9.3% | +6.6% |
| Selected signal, daily, close | −5.2% | +15.0% | +5.7% | −25.2% |
| Selected signal, weekly, open | +60.6% | +47.0% | +25.1% | −28.3% |
| Selected signal, weekly, close | +38.6% | +37.5% | +18.8% | −16.1% |
| BTC buy-and-hold | +155.9% | +121.1% | −6.4% | −32.0% |

- **Costs:** the selected daily book turns over about 250x per year, so fees cost 12.5%/yr at 10 bps. Its breakeven round-trip fee is 19.5 bps.
- **Execution delay:** moving from open(t+1) to close(t+1) turns +10.5% into −3.7%. The 7d signal's information decays within a day.
- **Breadth:** 62 of the 72 variants have positive OOS CAGR at 10 bps, so there is a weak cross-sectional momentum tilt. Only 3 of 72 beat BTC's Sharpe, and all 3 are **14d skip-1d weekly** variants that ranked at the bottom in sample (IS Sharpe −0.01 to +0.31). The best of them, inverse-vol with open execution, made +27.9%/yr, Sharpe 1.00 [+0.16, +1.91], alpha +24.7% [+5.4, +46.5]. But its Sharpe difference vs BTC is +0.16 [−1.14, +1.59], and 2026 is −0.0%. Picking it after looking at OOS would be data snooping.
- **Random-rank placebo (200 runs):** the selected variant beat every placebo (p = 0.005). The daily placebos average a Sharpe of about −2.5 because random ranks churn, so this mostly shows the ranking beats noise after costs. It does not show the ranking beats BTC. The weekly versions of the selected signal also beat their placebos (p = 0.005 to 0.015).

## Test B: BTC-residual momentum (beta-neutral long/short)

Each coin's trailing 30 daily returns are regressed on BTC. Coins are ranked by the intercept (alpha), which is equivalent to ranking by cumulative beta-adjusted residual return. The long and short quintiles are then hedged with BTC so the ex-ante beta is zero. Grid: 8 beta-neutral variants (weekly/daily × equal/inverse-vol × open/close), plus 8 dollar-neutral versions without the hedge for comparison.

**In-sample pick: residual 30d, beta-neutral, daily, equal-weight, close(t+1).** In-sample Sharpe 1.15.

| Variant (OOS) | Net CAGR 10 bps | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Sharpe diff vs BTC [95% CI] | Max DD | Turnover/yr | Funding/yr | Breakeven RT fee | Net CAGR 20 bps |
|---|---|---|---|---|---|---|---|---|---|
| **Selected: beta-neutral, daily, EW, close** | **+17.6%** | **0.63 [−0.34, +1.64]** | **+13.6% [−7.2, +36.4]** | **−0.21 [−1.48, +1.13]** | −20.8% | 139x | +1.0% | 37.0 bps | +9.7% |
| Same, open(t+1) | +21.1% | 0.76 [−0.25, +1.77] | +16.6% [−5.4, +39.2] | −0.08 [−1.41, +1.29] | −21.7% | 139x | +1.2% | 41.1 bps | +12.9% |
| Dollar-neutral (no BTC hedge), daily, EW, close | +16.6% | 0.61 [−0.23, +1.51] | +14.6% [−3.1, +34.5] | −0.23 [−1.47, +1.22] | −17.7% | 122x | +1.5% | 39.2 bps | +9.8% |

Year by year, net at 10 bps:

| Variant | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|
| Selected | +8.2% | +65.3% | +18.2% | −10.7% |
| Same, open | +13.5% | +80.0% | +22.4% | −15.5% |

- All 16 Test B variants are positive OOS at 10 bps, with Sharpe between 0.34 and 0.76. None beats BTC's 0.84.
- The selected variant's realised beta to BTC is +0.02, so the hedge worked.
- Placebo: the selected variant beat all 200 random-rank placebos (p = 0.005). The weekly beta-neutral variants have p = 0.010 to 0.020.
- Funding was a small credit (+1.0%/yr).

## Test C: multi-coin volatility-targeted time-series trend (TSMOM)

Grid: 16 variants.
- Signal: close vs 20d or 50d moving average, or 20d or 50d Donchian breakout.
- Below the signal: short, or cash.
- Sizing: inverse 30d volatility across active coins. The book is then scaled to 20% annual volatility using trailing 60d realised volatility, lagged, with leverage capped at 3x.
- Execution: open(t+1) or close(t+1).
- Signals update daily.

**In-sample pick: Donchian 50d, long/short, close(t+1).** In-sample Sharpe 1.25.

| Variant (OOS) | Net CAGR 10 bps | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Sharpe diff vs BTC [95% CI] | Max DD | Calmar | Funding/yr | Net CAGR 20 bps |
|---|---|---|---|---|---|---|---|---|
| **Selected: Donchian 50, long/short, close** | **+5.8%** | **0.17 [−0.85, +1.17]** | **+6.9% [−16.1, +32.4]** | **−0.67 [−2.13, +0.81]** | −32.3% | 0.18 | −1.3% | +5.0% |
| Same, open | +8.4% | 0.27 [−0.70, +1.21] | +9.0% [−13.3, +32.7] | −0.57 [−2.05, +0.89] | −30.5% | 0.27 | −1.4% | +7.6% |
| MA50 long/short, close | +19.8% | 0.72 [−0.23, +1.70] | +20.1% [−0.9, +42.5] | −0.12 [−1.60, +1.42] | −22.9% | 0.86 | −1.4% | +18.0% |
| MA50 long/short, open | +25.6% | 0.93 [−0.03, +1.92] | +24.9% [+2.7, +47.9] | +0.09 [−1.35, +1.57] | −18.8% | 1.36 | −1.5% | +23.8% |
| MA50 long/cash, open | +31.4% | 0.92 [−0.28, +1.97] | +14.7% [−12.9, +43.4] | +0.08 [−0.90, +1.07] | −34.8% | 0.90 | −2.2% | +29.3% |
| BTC buy-and-hold | +38.7% | 0.84 | — | — | −53.0% | 0.73 | — | — |

Year by year, net at 10 bps:

| Variant | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|
| Selected | +17.1% | +30.5% | −12.5% | −6.8% |
| MA50 long/short, open | +44.4% | +24.7% | +3.8% | +30.6% |
| MA50 long/cash, open | +123.3% | +19.0% | +1.4% | +8.3% |

- All 16 variants are positive OOS at 10 bps. Only 3 have a Sharpe above BTC's 0.84, and none has a Sharpe-difference CI above zero.
- The best OOS variant, MA50 long/short with open execution, has an alpha CI above zero. But it was not the in-sample pick, and its Sharpe difference vs BTC is +0.09 [−1.35, +1.57].
- Trend did cut drawdowns relative to BTC (−19% to −37% vs −53%). It did not produce a better risk-adjusted return with any confidence.
- Turnover is low (12–45x per year), so fees barely matter. Breakeven fees are 86–380 bps. Funding cost longs about 1.3–2.2%/yr.

## Verdict

**NO-GO** for all three as a standalone edge over simply holding BTC.

- The in-sample picks earn less per unit of risk than BTC out of sample, and every Sharpe-difference CI spans zero.
- Cross-sectional momentum's best in-sample rule depends on trading at the signal close and on fees of 10 bps or less.
- BTC-residual momentum is the most consistent signal: positive in all variants, and it beats random ranks. It is still not statistically distinguishable from zero, it trails BTC, and it lost money in 2026.
- Trend-following lowers drawdowns but does not beat BTC on Sharpe.

Nothing here supports putting capital behind these rules.

## Unanswered questions / what remains

- **Execution timing inside the day.** Daily bars cannot show whether trading 1–4 hours after the close keeps the open(t+1) result. Hourly klines are free on the same archive and would settle it.
- **Broader universe.** A point-in-time universe of every USDT perpetual ever listed, including all delistings, would remove the remaining survivorship bias.
- **Other signals not tested here:**
  - momentum combined with funding or open-interest filters
  - liquidity-weighted or cap-weighted universes
  - intraday or multi-week (60–90d) horizons
  - cross-sectional reversal at 1–3 days, which the negative next-day rank IC hints at
- **Maker execution.** Lower fees (maker rebates or VIP tiers) would help the high-turnover daily books, but queue position and adverse selection are not modelled.
