# Crypto 1–3d Cross-Sectional Reversal, Funding-Conditioned Momentum & 60–90d Composite (2020–Nov 2026)

**Verdict: NO-GO** for all three pre-specified sleeves. None of the variants picked on 2021–2022 beats BTC buy-and-hold out of sample (2023-01-01 to 2026-11-30), and none has a Sharpe, alpha-vs-BTC or Sharpe-difference confidence interval that clears zero in its favour.

- **Test A, 1–3d reversal:** all **24 of 24** variants lose money out of sample at 10 bps. The in-sample pick lost **−28.5%/yr**, Sharpe **−1.73 [−2.71, −0.76]**. It also loses before fees (−12.1%/yr at 0 bps).
- **Test B, funding-conditioned BTC-residual momentum:** the in-sample pick made **+19.4%/yr**, Sharpe **0.73 [−0.27, +1.66]**. Plain 30d residual momentum with the same execution made **+21.1%/yr**, Sharpe 0.76. Adding the funding penalty did not improve the momentum sleeve, and the pick still trails BTC (Sharpe 0.84).
- **Test C, 60–90d residual momentum and composite:** the in-sample pick (90d, dollar-neutral, daily, open) made **+1.6%/yr**, Sharpe **−0.03 [−0.98, +0.99]**. The equal-vol composite of the selected A and B sleeves lost **−10.3%/yr**, Sharpe **−0.43 [−1.50, +0.57]**, because the reversal leg bleeds.
- **Side finding, not pre-specified: cross-sectional funding carry.** Longing the lowest trailing-7d-funding quintile and shorting the highest is the strongest thing in this run. It is **CONDITIONAL**, not a GO. Details are below.

- Script: \`research/crypto_reversal_funding_composite_falsification.py\` (rerun: \`OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_reversal_funding_composite_falsification.py\`)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. It reuses the cached files only.
- Scope: offline falsification only. No orders, no accounts.

## Data and method

- **Data:** the 51 Binance USDT perpetual daily klines and settled funding rates cached in \`data/spl108/\`, plus FRED \`DGS3MO\` from \`data/spl101/\`. Nothing was downloaded.
- **Universe:** the same 51 coins as the earlier momentum/trend study, including the decliners and delistings (EOS, WAVES, FTM, OMG, MKR, and others). The same survivorship caveat applies: not every perpetual that was ever listed and later died is included.
- **Accounting:** period returns, funding, weight drift, costs, metrics and the bootstrap are imported unchanged from \`research/crypto_momentum_trend_falsification.py\`. As a check, the plain 30d beta-neutral residual momentum books reproduce that study exactly: daily close **+17.6%/yr, Sharpe 0.63**, and daily open **+21.1%/yr, Sharpe 0.76**.
- **Causality:** signals use the close of day t.
  - **open(t+1)** execution is effectively trading at the signal close, because the median open/close gap is 0.5 bp.
  - **close(t+1)** execution adds a full extra day of delay.
- **Split:** variants were picked by in-sample Sharpe on **2021-01-01 to 2022-12-31**, net of 10 bps. They were then scored on held-out **2023-01-01 to 2026-11-30** (1,430 days).
- **Costs:** 10 and 20 bps round trip (5 and 10 bps per side), plus actual settled funding on every leg.
- **Books:** gross 1.0, with 0.5 long and 0.5 short, equal-weighted quintiles. Beta-neutral books hedge with BTC using each coin's trailing 30d beta.
- **Sharpe:** excess over T-bills, annualised with √365.
- **Bootstrap:** 10-day blocks, 2,000 resamples.
- **Placebo:** 200 random-rank runs with the same construction.
- **BTC buy-and-hold, OOS:** CAGR **38.7%**, Sharpe **0.84**, max DD −53.0%. T-bills returned 4.65%/yr.
- **BTC by year:** 2023 +155.9%, 2024 +121.1%, 2025 −6.4%, 2026 (to Nov 30) −32.0%.

## Test A: short-term cross-sectional reversal (long bottom quintile / short top quintile)

Grid: 24 variants.
- Lookback: 1d, 2d or 3d trailing return, either plain or BTC-residual (cumulative beta-adjusted residual return).
- Neutrality: dollar-neutral or beta-neutral.
- Execution: open(t+1) or close(t+1).
- Rebalance: daily.

**In-sample pick: 2d plain, dollar-neutral, close(t+1).** Its in-sample Sharpe was **−0.26**, and every one of the 24 variants had a negative in-sample Sharpe (range −0.26 to −1.90). Reversal already failed in 2021–2022.

| Variant (OOS 2023–Nov 2026) | Net CAGR 10 bps | Excess vs T-bill | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Sharpe diff vs BTC [95% CI] | Max DD | Beta | Turnover/yr | Funding/yr | Breakeven RT fee | Net CAGR 20 bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Selected: rev2 plain, dollarN, close** | **−28.5%** | −33.2% | **−1.73 [−2.71, −0.76]** | **−37.4% [−57.0, −16.9]** | **−2.56 [−3.93, −1.24]** | −74.2% | 0.04 | 412x | +0.3% | −5.2 bps | −41.8% |
| rev2 plain, dollarN, open | −16.8% | −21.5% | −0.93 [−1.90, −0.00] | −22.1% [−42.8, −1.1] | −1.77 [−3.09, −0.37] | −64.0% | 0.04 | 412x | +0.1% | 2.2 bps | −32.3% |
| rev1 plain, betaN, close | −17.1% | −21.8% | −1.04 [−2.05, −0.12] | −21.8% [−42.5, −2.6] | −1.88 [−3.24, −0.60] | −56.8% | 0.01 | 651x | +0.3% | 4.9 bps | −40.2% |
| rev1 plain, dollarN, open | −22.6% | −27.2% | −1.23 [−2.10, −0.35] | −28.8% [−47.4, −9.2] | −2.07 [−3.38, −0.69] | −73.0% | 0.03 | 568x | +0.2% | 1.9 bps | −41.7% |

Year by year, net at 10 bps:

| Variant | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|
| Selected | −37.4% | −34.5% | −6.1% | −30.1% |
| rev2 plain, dollarN, open | +0.4% | −34.2% | −1.5% | −25.3% |
| rev1 plain, betaN, close | −13.6% | −31.2% | −1.9% | −17.9% |

- **Placebo:** the selected variant's Sharpe of −1.73 beat random ranks (mean −2.40) only at p = 0.090. Both it and the random books lose heavily to costs.
- **The reversal does exist in the ranks, but it is too small and too fast to trade.** The OOS Spearman rank IC of the trailing 1d return against the next day's close-to-close return is **−0.035 (t = −5.6)**. By the following day it is −0.013 (t = −2.2), and by day 3 it is gone (−0.001). The 3d signal behaves the same way (−0.034 at k = 1, t = −5.5).
- **Where the gross reversal sits:** a 1d reversal restricted to the less liquid half of the universe (trailing 30d median quote volume) made **+16.0%/yr gross** (Sharpe 0.49) but **−13.4%/yr** at 10 bps. The liquid half lost money even gross (−6.0%/yr). Daily turnover of 340–650x means even a few bps of edge is eaten.
- **Verdict for Test A: NO-GO.**

## Test B: funding-conditioned BTC-residual momentum

Coins are ranked by 30d, 60d or 90d BTC-residual momentum, beta-neutral. Three ways of adding funding were tested:
- **fz0.5:** score = z(momentum) − 0.5 × z(trailing 7d funding).
- **fz1.0:** score = z(momentum) − 1.0 × z(trailing 7d funding).
- **filtCrowd:** the top momentum quintile is taken excluding coins whose funding z is in the top quintile (crowded longs), and the bottom momentum quintile excluding coins whose funding z is in the bottom quintile (crowded shorts).

Each was run with daily or weekly rebalancing and open or close execution. That gives 36 funding-conditioned variants. The 12 plain momentum variants are baselines and were not eligible for selection.

**In-sample pick: 30d, fz1.0, beta-neutral, daily, open(t+1).** In-sample Sharpe 2.31.

| Variant (OOS) | Net CAGR 10 bps | Excess vs T-bill | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Sharpe diff vs BTC [95% CI] | Max DD | Beta | Turnover/yr | Funding/yr | Breakeven RT fee | Net CAGR 20 bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Selected: 30d fz1.0, daily, open** | **+19.4%** | +14.8% | **0.73 [−0.27, +1.66]** | **+15.4% [−5.0, +35.6]** | **−0.11 [−1.46, +1.19]** | −22.5% | 0.00 | 136x | **+7.6%** | 39.4 bps | +11.6% |
| Same, close(t+1) | +8.7% | +4.1% | 0.29 [−0.70, +1.22] | +6.0% [−13.3, +25.6] | −0.55 [−1.88, +0.78] | −23.4% | 0.00 | 136x | +7.0% | 25.5 bps | +1.6% |
| Plain 30d residual, daily, open | +21.1% | +16.4% | 0.76 [−0.25, +1.77] | +16.6% [−5.4, +39.2] | −0.08 [−1.41, +1.29] | −21.7% | 0.01 | 139x | +1.2% | 41.1 bps | +12.9% |
| Plain 30d residual, daily, close (prior study's pick) | +17.6% | +13.0% | 0.63 [−0.34, +1.64] | +13.6% [−7.2, +36.4] | −0.21 [−1.48, +1.13] | −20.8% | 0.02 | 139x | +1.0% | 37.0 bps | +9.7% |
| 30d filtCrowd, weekly, close (not selected) | +23.8% | +19.1% | 0.90 [−0.09, +1.90] | +19.0% [−1.7, +40.5] | +0.06 [−1.30, +1.45] | −18.1% | 0.00 | 53x | +2.9% | 98.6 bps | +20.5% |

Year by year, net at 10 bps:

| Variant | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|
| Selected | −3.8% | +62.8% | +26.1% | +1.4% |
| Same, close | −15.6% | +57.4% | +4.4% | −0.0% |
| Plain 30d, daily, open | +13.5% | +80.0% | +22.4% | −15.5% |
| Plain 30d, daily, close | +8.2% | +65.3% | +18.2% | −10.7% |
| 30d filtCrowd, weekly, close | +22.2% | +45.8% | +24.1% | +4.3% |

- **Placebo:** the selected variant beat all 200 random-rank placebos (p = 0.005). As in the prior study, daily random books lose about 2.4 Sharpe to churn, so this shows the ranking beats noise after costs. It does not show the ranking beats BTC.
- **What the funding penalty did:** it raised the funding credit from about +1.2%/yr to **+7.6%/yr** and turned 2026 from −15.5% to **+1.4%**. But it gave back price return (gross price P&L +19.1%/yr vs +27.4%/yr), so net CAGR and Sharpe ended slightly lower than plain momentum with the same execution.
- **Execution delay hurts:** the same rule at close(t+1) drops to +8.7%/yr, Sharpe 0.29.
- **Longer momentum horizons:** 60d and 90d funding-conditioned variants are weak OOS. Most are between −6% and +14%/yr.
- **Not selected, so not evidence:** the crowd-filtered 30d weekly close variant made +23.8%/yr, Sharpe 0.90, and was positive in every OOS year including 2026 (+4.3%). It ranked 25th of 36 in sample (IS Sharpe 0.74). Its Sharpe-difference CI vs BTC is +0.06 [−1.30, +1.45]. Picking it after seeing OOS would be snooping.
- **Verdict for Test B: NO-GO** as an improvement on 30d residual momentum or as an edge over BTC.

## Test C: 60d/90d BTC-residual momentum and equal-vol composite

Grid: 16 variants of 60d and 90d residual momentum (beta-neutral or dollar-neutral × daily or weekly × open or close). The 30d books are shown for reference.

**In-sample pick: 90d, dollar-neutral, daily, open(t+1).** In-sample Sharpe 1.11. The best beta-neutral 60/90d variant in sample was 90d daily open (IS Sharpe 0.68), which made −3.1%/yr OOS.

| Variant (OOS) | Net CAGR 10 bps | Excess vs T-bill | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Sharpe diff vs BTC [95% CI] | Max DD | Beta | Turnover/yr | Funding/yr | Breakeven RT fee | Net CAGR 20 bps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Selected: 90d dollarN, daily, open** | **+1.6%** | −3.1% | **−0.03 [−0.98, +0.99]** | **+1.0% [−20.2, +23.4]** | **−0.87 [−2.36, +0.75]** | −30.6% | −0.04 | 76x | +1.7% | 20.5 bps | −2.2% |
| 90d betaN, daily, open | −3.1% | −7.7% | −0.25 [−1.23, +0.79] | −5.1% [−25.6, +17.0] | −1.09 [−2.56, +0.48] | −38.1% | −0.01 | 88x | +1.4% | 8.2 bps | −7.2% |
| 60d betaN, daily, close | +3.1% | −1.6% | 0.04 [−0.94, +1.00] | +0.3% [−20.5, +20.8] | −0.80 [−2.20, +0.63] | −33.6% | 0.01 | 104x | +1.4% | 20.2 bps | −2.2% |
| 30d betaN, daily, close (reference) | +17.6% | +13.0% | 0.63 [−0.34, +1.64] | +13.6% [−7.2, +36.4] | −0.21 [−1.48, +1.13] | −20.8% | 0.02 | 139x | +1.0% | 37.0 bps | +9.7% |
| **Equal-vol composite (selected A + selected B)** | **−10.3%** | −15.0% | **−0.43 [−1.50, +0.57]** | **−13.0% [−41.3, +13.8]** | **−1.27 [−2.62, +0.06]** | −53.7% | 0.03 | 585x | +8.8% | 7.5 bps | −33.1% |
| Composite, unscaled 50/50 | −6.3% | −10.9% | −0.81 [−1.85, +0.18] | −11.0% [−23.5, +1.1] | −1.65 [−2.96, −0.33] | −31.0% | 0.02 | 274x | +3.9% | 5.8 bps | — |

Year by year, net at 10 bps:

| Variant | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|
| Selected 90d | +37.8% | −4.1% | +5.2% | −23.4% |
| 60d betaN, daily, close | +28.5% | +6.3% | +13.0% | −27.0% |
| Composite | −40.2% | +16.5% | +27.9% | −26.7% |

- **Longer horizons did not help.** 10 of the 16 60/90d variants are positive OOS at 10 bps, but the best is only about +6.5%/yr. All of them lose money in 2026 (−17% to −34%). Lower turnover (27–104x) did not make up for a weaker signal. The OOS next-day rank IC of 60d and 90d residual momentum is negative (−0.020 and −0.017).
- **Composite construction:** each sleeve is scaled to the average of the two sleeves' in-sample volatilities (41.6%/yr) using trailing 60d realised volatility, lagged, with leverage capped at 3x. The scaled sleeves are then combined 50/50. The sleeves' net returns are negatively correlated (−0.27 OOS), but the reversal sleeve loses too much for that to help. Before fees the composite made +20.1%/yr (Sharpe 0.64). Its breakeven fee is 7.5 bps.
- **Placebo:** composite p = 0.005 against random-rank versions of both sleeves. That only says it beats random churn.
- **Verdict for Test C: NO-GO.**

## Side finding: cross-sectional funding carry (not pre-specified)

While checking what the funding penalty in Test B was doing, I ran the funding leg on its own. The book is beta-neutral: long the quintile with the lowest trailing-7d funding and short the quintile with the highest. This is a different trade from the earlier delta-neutral cash-and-carry study, which hedged spot against perp.

| Variant (OOS) | Net CAGR 10 bps | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Sharpe diff vs BTC [95% CI] | Max DD | Turnover/yr | Funding/yr | Breakeven RT fee | Net CAGR 20 bps | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **IS pick: daily, close** (IS Sharpe 1.98) | +16.6% | 0.72 [−0.41, +1.70] | +12.9% [−6.3, +30.0] | −0.12 [−1.58, +1.28] | −37.1% | 124x | +9.9% | 37.1 bps | +9.6% | −11.5% | +23.3% | +30.0% | +28.5% |
| Daily, open | +29.2% | 1.26 [+0.09, +2.28] | +23.2% [+1.9, +42.2] | +0.42 [−1.04, +1.80] | −38.5% | 124x | +10.8% | 54.1 bps | +21.5% | −14.3% | +42.8% | +55.4% | +43.6% |
| Weekly, open | +24.8% | 1.10 [−0.03, +2.10] | +19.6% [+0.2, +37.4] | +0.26 [−1.18, +1.58] | −28.5% | 53x | +9.1% | 98.8 bps | +21.5% | −7.3% | +39.1% | +23.5% | +49.8% |
| Weekly, close | +16.9% | 0.72 [−0.38, +1.71] | +13.1% [−5.9, +31.2] | −0.12 [−1.54, +1.21] | −34.0% | 53x | +8.6% | 74.5 bps | +13.8% | −15.6% | +31.3% | +21.1% | +37.4% |

- All four variants beat their 200 random-rank placebos (p = 0.005).
- In sample the IS pick made +76.6%/yr, Sharpe 1.98 [0.65, 3.31] (2021 +133%, 2022 +34%).
- **Why it is only CONDITIONAL:**
  - The variant picked in sample (daily, close) has a Sharpe CI that spans zero, and its Sharpe difference vs BTC is negative.
  - The stronger open-execution variants were not the in-sample pick. Their Sharpe-difference CIs vs BTC still span zero.
  - Every variant lost money in 2023.
  - The best 10 OOS days account for 68% of the IS pick's OOS log growth. Without them it made +5.0%/yr. For daily open the figure is 46%, and +14.9%/yr without them.
  - In the liquid half of the universe, daily open made +17.9%/yr, Sharpe 0.60 [−0.44, +1.53], and +9.2% at 20 bps.
  - The funding spread being harvested has narrowed. The top-minus-bottom quintile 7d funding spread averaged 117 bps in 2021, 84 in 2022, 54 in 2023, 45 in 2024 and 38 in 2025, then 67 in 2026.
  - Short-leg exposure to coins that squeeze or collapse is not fully represented, because of the survivorship caveat.
- A diagnostic equal-vol composite of this carry sleeve and the selected funding-momentum sleeve made +47.0%/yr, Sharpe 1.23 [0.18, 2.13], with a Sharpe difference vs BTC of +0.39 [−0.97, +1.74]. The two sleeves are correlated +0.40. This composite was built after seeing these results, so it is not evidence of an edge.

## Verdict

**NO-GO** for 1–3d reversal, funding-conditioned residual momentum, 60–90d residual momentum, and the pre-specified reversal + funding-momentum composite.

- Reversal is real in the cross-sectional ranks for about one day, but it sits in less liquid coins and is far smaller than daily-rebalance costs.
- Conditioning 30d residual momentum on funding changes where the return comes from (more funding carry, better 2026) but does not raise net Sharpe.
- Stretching residual momentum to 60–90d weakens it.
- The composite inherits the reversal losses.

**CONDITIONAL lead:** cross-sectional funding carry. It needs a pre-registered follow-up before it can be judged:
- Fix the rule (weekly, open or delayed execution) before looking at any further data.
- Test liquidity and capacity limits.
- Use a point-in-time universe that includes every delisted perpetual.
- Use hourly execution timing.

## Unanswered questions / what remains

- Whether cross-sectional funding carry survives a pre-registered, liquidity-filtered, delisting-complete test, and whether it adds anything beyond the funding-conditioned momentum sleeve.
- Whether the crowd-filtered weekly 30d momentum variant holds up on new data. It cannot be validated on data already seen.
- Intraday execution between the close and the next day's close, using free hourly klines.
- Maker fees or rebates for the high-turnover daily books. Queue position and adverse selection are not modelled.
