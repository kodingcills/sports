# VIX term structure and volatility risk premium (VRP) timing: post-Volmageddon falsification

**Verdict: NO-GO.** Across 46 pre-registered sleeves, using the −0.5x SVXY that small US retail can actually hold, with signals from day-t closes and trades at the **t+1 open**, and 10 bp/side costs, **no sleeve has a held-out OOS (2023-01-03 to 2026-12-24) excess-Sharpe 95% CI above zero**. None beats SPY buy-and-hold on Sharpe, even as a point estimate. None adds Sharpe to SPY with a CI above zero. The smallest Benjamini-Hochberg q-value is 0.65. The in-sample winners (2018-03 to 2022-12) were the beta-matched curve pairs, with IS Sharpe 1.18 and 1.15. OOS they fell to −0.28 and −0.45. Because nothing cleared the gate, the 20/25 bp and neighborhood follow-ups were not required. The 20 and 25 bp results are still shown in T1, and they are worse.

Reproduce: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/vix_vrp_term_structure_falsification.py` (writes `data/spl136/results.json`, gitignored). Runtime is about 18 s.

## 1. What was tested

Can a small US retail account earn a net-of-cost edge over T-bills, and over SPY or SVXY buy-and-hold, by timing the equity volatility risk premium with the VIX term structure? The test covers only the regime after Volmageddon. SVXY targeted −1x short VIX futures through the Feb 27, 2018 close and −0.5x from Feb 28, 2018. XIV was terminated.

- **Primary regime:** 2018-03-01 to 2026-12-24.
- **In-sample (IS):** 2018-03-01 to 2022-12-30, 1,219 sessions.
- **Held-out OOS:** 2023-01-03 to 2026-12-24, 999 sessions. This window contains the Aug 5, 2024 yen-carry VIX spike and the April 2025 tariff shock.
- **Secondary diagnostic:** 2012-01-03 to 2026-12-24. It is split into the SVXY −1x era (to 2018-02-27) and the −0.5x era (from 2018-02-28). The two leverage regimes are never pooled for an SVXY verdict.

## 2. Data and sanity checks

- **Source:** Yahoo Finance public chart JSON, daily OHLCV plus adjusted close, 2011-01-03 to 2026-12-24, on the SPY calendar (4,019 sessions). FRED DGS3MO was reused from `data/spl101/`. Cash earns the previous published yield / 252. This run made 0 new downloads because the files were already cached, gzipped, under `data/spl136/` (2.0 MB total). $0, no keys.
- **Available:** `^VIX`, `^VIX3M`, `^VIX6M`, `^VIX9D`, `^VVIX`, `^SKEW`, SVXY (from 2011-10-04), VIXY, VIXM, UVXY, SPY, SHY, BIL, VXX (from 2018-01-25, the relaunched series) and SVIX (from 2022-03-30).
- **Missing:** `^VXV` returns no rows, so `^VIX3M` is used.
- **Gaps filled causally from the prior close:** `^VIX9D` 1 session, `^VVIX` 8, `^SKEW` 62.
- **Not used in any pre-registered sleeve:** `^SKEW`, `^VIX6M`, UVXY, VXX and SVIX. They were pulled for availability only.
- **SVXY splits:** 2:1 on 2012-10-05, 2014-01-24, 2017-07-17 and 2024-04-11, and 1:4 on 2018-09-18. Yahoo prices are already split-adjusted. The adjusted-close change on each split day is an ordinary daily move (+1.3%, −9.0%, +2.6%, −0.2%, +0.9%). SVXY paid no distributions.
- **SVXY daily beta to VIXY:** −0.996 from 2012 to 2018-02-05 (**−1x**), −0.71 during the Feb 6–27, 2018 transition, and **−0.501 from 2018-03-01 to 2026-12-24 (−0.5x)**. By year it is −0.50 to −0.51 in every year from 2019 to 2026.
- **Cash proxy:** the DGS3MO accrual is 1.31%/yr IS and 4.76%/yr OOS. BIL total return is 1.08% and 4.52%. SHY total return is 0.72% and 3.67%.
- **Simulator check:** buy-and-hold SVXY, SPY and VIXM reproduce close-to-close total returns exactly in both IS and OOS. An independent close-to-close implementation of the monthly rebalanced short-VIXY / long-VIXM 50/50 pair, with 0% rebate and 5% borrow, matches the simulator to within 0.3 percentage points of cumulative return, with daily correlation 1.000.

## 3. Protocol

- **Signal:** computed from day-t closes only. The inputs are VIX/VIX3M (raw, 2-day and 5-day means), VIX9D/VIX, the VIX level, VRP = VIX − 21-day SPY realized volatility, and VVIX.
- **Primary execution, t+1 open:** the position decided at close t is put on at the open of t+1. The overnight leg into t+1 is still held by the old position.
- **Sensitivity, t+1 close:** the position decided at close t is put on at the close of t+1.
- **Holdings:** dollar accounting with drifting weights. Single-asset sleeves trade only when the target changes. Multi-asset sleeves (blends and pairs) also rebalance to target at the first execution of each month.
- **Costs:** 10 bp/side primary, 20 and 25 bp/side stress, and the exact break-even bp/side against T-bills.
- **Short ETP legs:** 0% short-proceeds rebate. Own cash earns T-bills. A borrow fee of 5%/yr or 10%/yr is charged on the short market value.
- **Bootstrap:** stationary block bootstrap, mean block 10 sessions, 2,000 resamples, with common draws across sleeves. It gives 95% CIs on excess Sharpe over T-bills, on the Sharpe difference vs SPY, and on the Sharpe difference vs SVXY. p-values are centered one-sided bootstrap p-values.
- **FDR:** Benjamini-Hochberg across all 46 pre-registered sleeves, on the OOS excess-Sharpe p-values.
- **Pre-registered sleeves (46):**
  - **F1 (23):** long-only SVXY, otherwise T-bills.
    - VIX/VIX3M < {0.85, 0.90, 0.95, 1.00}, raw, 2-day and 5-day smoothed (12 sleeves).
    - VIX9D/VIX < {0.90, 0.95, 1.00} (3).
    - VIX < {15, 20, 25} and ratio < 0.95 (3).
    - VRP > {0, 2, 4} and ratio < 0.95 (3).
    - ratio < 0.95 and VVIX < {110, 100} (2).
  - **F2 (4):** SVXY when ratio < 1.00. Long VIXM or long VIXY when ratio > 1.00, or when ratio > 1.05 (T-bills in between).
  - **F3 (7):**
    - SPY when ratio < {0.90, 0.95, 1.00, 1.05}, otherwise T-bills (4).
    - 80% SPY + 20% SVXY gated at ratio < {0.90, 0.95, 1.00} (3).
  - **F4 (12):** curve-slope pairs, each always-on and contango-only (ratio < 1).
    - Long-only: 50/50 SVXY+VIXM, and beta-matched SVXY+VIXM using a trailing 63-day beta.
    - Short VIXY / long VIXM: 50/50 and beta-matched, each at 5% and 10% borrow.
  - The 5%/10% borrow variants are counted as separate sleeves, which is conservative for FDR.

## 4. Results

### Benchmarks, t+1 open, 10 bp/side

| | IS CAGR | IS Sharpe | OOS CAGR | OOS Sharpe [95% CI] | OOS MaxDD |
|---|---|---|---|---|---|
| SPY buy-and-hold | 9.24% | 0.46 | 19.64% | 0.94 [0.06, 1.89] | −18.8% |
| SVXY buy-and-hold (−0.5x) | 3.83% | 0.26 | 17.92% | 0.52 [−0.29, 1.52] | −46.4% |
| T-bill | 1.31% | | 4.76% | | |

### Headline OOS (2023–2026)

- **Gate:** 0 of 46 sleeves have an OOS excess-Sharpe CI above 0. 0 of 46 have a Sharpe-difference-vs-SPY CI above 0. 0 of 46 have a point Sharpe above SPY's 0.94. Minimum BH q = 0.648.
- **Significantly worse than SPY:** 23 of 46 sleeves have a Sharpe-difference-vs-SPY CI entirely below 0.
- **Best OOS Sharpe:** SPY held when VIX/VIX3M < 1.05, otherwise T-bills. Sharpe 0.79 [−0.17, 1.82], CAGR 15.61%, difference vs SPY −0.14 [−0.40, +0.08], MaxDD −17.6%.
- **Next best:** the 80/20 SPY + gated SVXY blends. The ratio < 1.00 blend has Sharpe 0.79, CAGR 18.17% and difference vs SPY −0.15 [−0.44, +0.12]. The blend does not add Sharpe to SPY.
- **Best short-vol sleeve:** short VIXY / long VIXM 50/50, always on, 5% borrow. CAGR 18.77%, Sharpe 0.60 [−0.10, 1.45], difference vs SPY −0.34. It needs a short leg, a 0% rebate and borrow, and it still trails SPY. At 10% borrow its CAGR is 15.89%.
- **Plain contango SVXY (ratio < 1.00):** CAGR 9.98%, Sharpe 0.32, MaxDD −44.1%. It trails both SPY (19.64%) and buy-and-hold SVXY (17.92%).
- **Tighter gates lose money OOS:** ratio < 0.90 has CAGR −3.20%, and ratio < 0.85 has −1.60%. Both have negative break-even costs.
- **F2 switchers fail OOS:** SVXY in contango and long VIXY in backwardation has CAGR −11.47% with MaxDD −74.7%. The VIXM version has CAGR +2.43%.
- **IS selection fails:** the best IS sleeve, beta-matched long SVXY + long VIXM, had IS Sharpe 1.18 [0.41, 2.00] and IS CAGR 11.91%. OOS it had Sharpe −0.28 and CAGR 2.57%, below T-bills. The beta-matched short VIXY / long VIXM pair went from IS Sharpe 1.15 to OOS −0.45.
- **Execution sensitivity:** t+1 close changes OOS CAGRs by a few points in both directions, for example F1 ratio<0.90 goes from −3.20% to +2.29%. No conclusion changes.

### Why it fails

- **The carry is real but small relative to crash risk at −0.5x, and timing does not separate the crashes.** In Aug 2024 the curve was still in contango before the overnight spike. Plain ratio < 1.00 lost 23.0% from Aug 1 to Aug 15, with a −30.8% drawdown. Buy-and-hold SVXY lost 9.5% over the same window. The tight filters were out, but they also sat out the calm carry, and OOS they trail T-bills.
- **Backwardation is followed by SVXY rebounds OOS.** The mean SVXY return two sessions later, by VIX/VIX3M bucket, was +57 bp for (1.00, 1.05] and +149 bp for > 1.05. In IS the > 1.05 bucket was −95 bp. Exiting or flipping long volatility in backwardation therefore sold the rebound OOS. This is why the F2 switchers and the tight F1 gates broke down.
- **The curve pairs' IS edge came from 2018–2022, which included the COVID volatility spike and its aftermath.** It did not persist.

### Tail events (T2)

- **Aug 1–15, 2024:**
  - Buy-and-hold SVXY: −9.5% (window drawdown −30.7%). SPY: +0.4%.
  - F1 ratio < 1.00: −23.0%. F2 SVXY/VIXY > 1.00: −46.8%.
  - Short VIXY / long VIXM 50/50, contango-only: −28.8%.
  - Tight gates (ratio < 0.90, VRP, VVIX) were in T-bills: about +0.2% to +0.8%.
- **Apr 1–15, 2025:**
  - Buy-and-hold SVXY: −19.8% (drawdown −26.5%). SPY: −3.9%.
  - F1 ratio < 1.00: −5.2%. F3 SPY if ratio < 1.05: −6.8%.
  - Most tight F1 gates and SPY timing at < 0.95 were in T-bills.
- **Feb 19–Mar 23, 2020 (IS):**
  - Buy-and-hold SVXY: −54.9% (drawdown −61.2%). SPY: −33.4%.
  - F2 switchers made money by holding long VIXY or VIXM in backwardation: +63.8% to +278.9%. This is the IS pattern that reversed OOS.
- **Feb 1–9, 2018 (SVXY −1x era, shown only as a warning):** buy-and-hold SVXY −90.8%.

## 5. Secondary full-history diagnostic (2012–2026)

- **SPY timing over 2012–2026:** SPY if ratio < 1.05 has Sharpe 0.81 vs SPY 0.80, difference +0.02 [−0.22, +0.30]. SPY if ratio < 1.00 has difference −0.06. The 80/20 blends have differences of +0.02 to +0.07, with CIs spanning zero. There is no reliable improvement over SPY.
- **Short VIXY / long VIXM 50/50, always on, 5% borrow, 2012–2026:** CAGR 14.07%, Sharpe 0.56, difference vs SPY −0.24 [−0.55, +0.09], MaxDD −62.6%. It does not beat SPY, and it needs shorting.
- **SVXY −1x era (2012 to 2018-02-27), not tradable today:** contango-gated SVXY shows CAGRs of 40–54% and Sharpe near 1.0–1.2. Buy-and-hold SVXY had MaxDD −93.1%. Those returns belong to a leverage regime that ended in Feb 2018 and must not be pooled with the −0.5x era.
- **SVXY −0.5x era (2018-02-28 to 2026-12-24):** buy-and-hold SVXY CAGR 9.79%, Sharpe 0.37, vs SPY CAGR 13.67%, Sharpe 0.62. No F2, F3 or F4 sleeve beats SPY with a CI above zero.

## 6. Six-item summary

1. **Test completed:** falsification of VIX term-structure and VRP timing. It covered 46 pre-registered sleeves in four families, on the post-Volmageddon −0.5x SVXY regime, with IS 2018-03 to 2022-12 and OOS 2023-01 to 2026-12-24, plus a 2012–2026 diagnostic split by SVXY leverage.
2. **What it tested:** whether contango gates, VIX9D, VIX-level, VRP and VVIX filters, SVXY/long-vol switchers, SPY timing, SPY+SVXY blends, and long-only or short curve pairs beat T-bills, SPY and SVXY buy-and-hold after 10 bp/side costs, with strict t+1 open execution.
3. **Results:** NO-GO. No OOS excess-Sharpe CI is above 0, no sleeve beats SPY on Sharpe, and minimum BH q = 0.648. The best OOS sleeve is SPY timed at ratio < 1.05: Sharpe 0.79 vs SPY 0.94. The IS winners (beta-matched curve pairs, IS Sharpe about 1.15–1.18) turned negative OOS.
4. **Capital and profitability:** $0 deployed. This is an offline backtest only, with $0 live capital, $0 BigQuery and $0 paid APIs. Hypothetical OOS profitability at 10 bp/side: SPY 19.64%/yr, SVXY 17.92%/yr, T-bills 4.76%/yr. The best timed sleeve made 15.61%/yr, and the best short-vol sleeve made 18.77%/yr while requiring a short leg.
5. **Unanswered questions:**
   - Whether option-based VRP (SPX variance or delta-hedged straddles) behaves differently. That needs option chains, which are not free at this scale.
   - Whether intraday execution or VIX futures themselves, rather than ETPs, change the result.
   - Taxes on short-term gains from frequent switching are not modeled.
   - `^SKEW` and `^VIX6M` were not used as signals. They were not pre-registered, and adding them after seeing OOS would be data snooping.
6. **Tests left:** none required for this hypothesis, because no sleeve cleared the gate. The honest next step is not another threshold grid on the same VIX term-structure signals. Any follow-up should be a separately pre-registered hypothesis on a different instrument or data source.

## 7. Critique and limitations

- Yahoo daily opens for thin sessions can be noisy. The t+1 close sensitivity is reported for that reason.
- Monthly rebalancing of pairs is a modeling choice. Daily rebalancing would add turnover and cost.
- Retail borrow availability and fees for VIXY vary over time. The 5% and 10% stresses are assumptions, not historical borrow quotes.
- The OOS window is only about 4 years. The CIs are wide, so "no edge" means no demonstrated edge, not proof that a small edge is impossible.
- An earlier study, `research/VIX_VRP_FALSIFICATION.md` (commit 347da44), reached NO-GO on 2015–2020 selection and 2021–2026 OOS. This study uses a post-Volmageddon IS window, so selection is not driven by the −1x product. It reaches the same verdict.

## 8. Cost and safety

$0 live capital, $0 BigQuery, $0 paid APIs. No edits to `src/`. Scratch data is only under `data/spl136/` (gitignored).

## Appendix: full tables


### T1. Held-out OOS 2023-01-03 to 2026-12-24, t+1 open execution, 10 bp/side

| Sleeve | CAGR | Excess vs T-bill | Sharpe ex-T-bill [95% CI] | Sharpe diff vs SPY [95% CI] | Sharpe diff vs SVXY [95% CI] | MaxDD | Turnover/yr | Break-even bp/side | BH q (excess) | IS Sharpe | CAGR 20bp | CAGR 25bp | CAGR t+1 close |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_ratio<0.85 | -1.60% | -6.36% | -0.55 [-1.41, 0.41] | -1.49 [-2.73, -0.35] | -1.07 [-2.23, -0.05] | -22.9% | 16.8x | -7 | 0.931 | -0.71 | -4.85% | -6.44% | -2.58% |
| F1_ratio<0.90 | -3.20% | -7.96% | -0.31 [-1.26, 0.78] | -1.24 [-2.28, -0.19] | -0.82 [-1.74, 0.07] | -41.1% | 13.4x | -12 | 0.931 | 0.05 | -5.76% | -7.01% | 2.29% |
| F1_ratio<0.95 | 5.02% | +0.26% | 0.14 [-0.83, 1.18] | -0.80 [-1.56, -0.03] | -0.38 [-0.99, 0.26] | -37.5% | 9.3x | 29 | 0.900 | 0.09 | 3.07% | 2.11% | 6.39% |
| F1_ratio<1.00 | 9.98% | +5.22% | 0.32 [-0.56, 1.41] | -0.62 [-1.39, 0.14] | -0.20 [-0.61, 0.25] | -44.1% | 5.3x | 105 | 0.900 | 0.48 | 8.82% | 8.24% | 4.44% |
| F1_ratio2d<0.85 | -0.68% | -5.43% | -0.48 [-1.34, 0.45] | -1.41 [-2.54, -0.33] | -0.99 [-2.13, 0.00] | -14.5% | 12.0x | -10 | 0.931 | -0.62 | -3.04% | -4.20% | 5.59% |
| F1_ratio2d<0.90 | 3.36% | -1.40% | 0.02 [-0.88, 0.98] | -0.91 [-1.93, 0.12] | -0.49 [-1.42, 0.41] | -38.6% | 11.1x | 12 | 0.900 | 0.02 | 1.08% | -0.03% | 3.67% |
| F1_ratio2d<0.95 | 5.99% | +1.24% | 0.18 [-0.79, 1.22] | -0.76 [-1.54, 0.05] | -0.34 [-0.98, 0.32] | -34.2% | 7.1x | 41 | 0.900 | -0.10 | 4.50% | 3.77% | 12.60% |
| F1_ratio2d<1.00 | 12.13% | +7.38% | 0.38 [-0.50, 1.47] | -0.56 [-1.28, 0.22] | -0.14 [-0.53, 0.37] | -47.1% | 3.0x | 206 | 0.900 | 0.49 | 11.46% | 11.13% | 13.26% |
| F1_ratio5d<0.85 | 5.06% | +0.31% | 0.08 [-0.75, 1.02] | -0.85 [-1.99, 0.23] | -0.43 [-1.50, 0.56] | -15.3% | 5.5x | 19 | 0.900 | -0.31 | 3.90% | 3.33% | 6.45% |
| F1_ratio5d<0.90 | 7.02% | +2.26% | 0.21 [-0.70, 1.18] | -0.73 [-1.78, 0.32] | -0.31 [-1.24, 0.63] | -38.8% | 6.8x | 39 | 0.900 | 0.09 | 5.57% | 4.85% | 9.68% |
| F1_ratio5d<0.95 | 3.90% | -0.85% | 0.10 [-0.81, 1.12] | -0.83 [-1.60, -0.01] | -0.41 [-1.05, 0.22] | -38.1% | 4.8x | 38 | 0.900 | 0.03 | 2.91% | 2.41% | 7.46% |
| F1_ratio5d<1.00 | 10.65% | +5.89% | 0.34 [-0.54, 1.44] | -0.60 [-1.25, 0.11] | -0.18 [-0.47, 0.11] | -49.5% | 2.0x | 285 | 0.900 | 0.48 | 10.20% | 9.98% | 3.78% |
| F1_vix9d/vix<0.90 | -0.22% | -4.98% | -0.26 [-1.09, 0.67] | -1.20 [-2.26, -0.15] | -0.78 [-1.78, 0.16] | -29.9% | 22.1x | 1 | 0.931 | -0.24 | -4.53% | -6.61% | -0.56% |
| F1_vix9d/vix<0.95 | -3.70% | -8.45% | -0.31 [-1.17, 0.71] | -1.24 [-2.17, -0.25] | -0.82 [-1.63, 0.07] | -44.6% | 20.6x | -5 | 0.931 | -0.23 | -7.58% | -9.47% | 0.85% |
| F1_vix9d/vix<1.00 | 11.44% | +6.68% | 0.37 [-0.60, 1.41] | -0.56 [-1.43, 0.25] | -0.14 [-0.91, 0.61] | -30.2% | 16.1x | 39 | 0.900 | 0.20 | 7.90% | 6.17% | 15.29% |
| F1_vix<15&ratio<0.95 | 4.14% | -0.62% | -0.01 [-0.93, 1.04] | -0.94 [-2.05, 0.14] | -0.52 [-1.61, 0.57] | -16.5% | 9.6x | 10 | 0.900 | 0.16 | 2.16% | 1.18% | -0.58% |
| F1_vix<20&ratio<0.95 | -2.58% | -7.33% | -0.19 [-1.14, 0.84] | -1.13 [-1.98, -0.28] | -0.71 [-1.44, -0.02] | -41.0% | 12.0x | -9 | 0.931 | -0.44 | -4.89% | -6.02% | 2.20% |
| F1_vix<25&ratio<0.95 | 2.78% | -1.97% | 0.05 [-0.92, 1.13] | -0.88 [-1.63, -0.11] | -0.46 [-1.08, 0.18] | -39.7% | 9.8x | 17 | 0.900 | -0.16 | 0.77% | -0.22% | 6.09% |
| F1_vrp>0&ratio<0.95 | 5.60% | +0.84% | 0.15 [-0.74, 1.13] | -0.78 [-1.60, 0.04] | -0.36 [-1.06, 0.34] | -24.7% | 10.8x | 27 | 0.900 | 0.31 | 3.32% | 2.20% | 10.73% |
| F1_vrp>2&ratio<0.95 | 7.62% | +2.86% | 0.23 [-0.66, 1.23] | -0.70 [-1.56, 0.21] | -0.28 [-1.04, 0.50] | -25.8% | 17.9x | 25 | 0.900 | 0.38 | 3.83% | 1.98% | 10.57% |
| F1_vrp>4&ratio<0.95 | -2.50% | -7.26% | -0.27 [-1.10, 0.69] | -1.21 [-2.11, -0.27] | -0.79 [-1.62, 0.09] | -32.4% | 16.4x | -6 | 0.931 | 0.16 | -5.65% | -7.19% | -0.50% |
| F1_ratio<0.95&vvix<110 | -0.95% | -5.71% | -0.11 [-1.11, 0.99] | -1.04 [-1.86, -0.21] | -0.62 [-1.35, 0.07] | -49.0% | 12.1x | -1 | 0.931 | -0.29 | -3.33% | -4.50% | 6.38% |
| F1_ratio<0.95&vvix<100 | -1.46% | -6.22% | -0.17 [-1.20, 0.99] | -1.11 [-2.04, -0.16] | -0.69 [-1.50, 0.09] | -49.6% | 16.6x | -1 | 0.931 | -0.28 | -4.70% | -6.28% | 5.09% |
| F2_svxy<1.00/VIXM>1.00 | 2.43% | -2.33% | 0.11 [-0.79, 1.17] | -0.83 [-1.77, 0.08] | -0.41 [-1.06, 0.31] | -55.3% | 10.3x | 28 | 0.900 | 0.69 | 0.32% | -0.71% | -9.38% |
| F2_svxy<1.00/VIXM>1.05 | 4.43% | -0.32% | 0.16 [-0.75, 1.25] | -0.77 [-1.61, 0.06] | -0.35 [-0.87, 0.18] | -53.4% | 8.1x | 44 | 0.900 | 0.93 | 2.76% | 1.93% | -1.48% |
| F2_svxy<1.00/VIXY>1.00 | -11.47% | -16.23% | -0.13 [-1.13, 0.87] | -1.07 [-2.24, 0.03] | -0.65 [-1.59, 0.33] | -74.7% | 10.3x | -20 | 0.931 | 0.56 | -13.30% | -14.21% | -24.65% |
| F2_svxy<1.00/VIXY>1.05 | -4.55% | -9.31% | -0.03 [-0.94, 1.03] | -0.96 [-1.92, -0.06] | -0.54 [-1.24, 0.16] | -65.9% | 8.1x | 3 | 0.928 | 0.99 | -6.09% | -6.85% | -13.15% |
| F3_spy_if_ratio<0.90 | 4.23% | -0.53% | -0.01 [-1.06, 1.04] | -0.95 [-1.86, -0.04] | -0.53 [-1.65, 0.54] | -11.0% | 13.4x | 10 | 0.900 | 0.17 | 1.48% | 0.13% | 5.22% |
| F3_spy_if_ratio<0.95 | 11.81% | +7.05% | 0.63 [-0.39, 1.64] | -0.30 [-0.88, 0.22] | 0.12 [-0.74, 0.90] | -13.8% | 9.3x | 48 | 0.701 | 0.29 | 9.74% | 8.71% | 12.97% |
| F3_spy_if_ratio<1.00 | 14.37% | +9.61% | 0.74 [-0.20, 1.76] | -0.19 [-0.62, 0.23] | 0.23 [-0.50, 0.89] | -13.9% | 5.3x | 101 | 0.648 | 0.39 | 13.16% | 12.56% | 14.53% |
| F3_spy_if_ratio<1.05 | 15.61% | +10.85% | 0.79 [-0.17, 1.82] | -0.14 [-0.40, 0.08] | 0.28 [-0.36, 0.85] | -17.6% | 2.8x | 204 | 0.648 | 0.62 | 14.97% | 14.65% | 14.49% |
| F3_80spy+20svxy_ratio<0.90 | 14.90% | +10.14% | 0.71 [-0.16, 1.71] | -0.22 [-0.52, 0.04] | 0.20 [-0.37, 0.72] | -17.5% | 2.7x | 198 | 0.648 | 0.42 | 14.27% | 13.96% | 16.16% |
| F3_80spy+20svxy_ratio<0.95 | 16.83% | +12.07% | 0.77 [-0.14, 1.74] | -0.17 [-0.43, 0.07] | 0.25 [-0.27, 0.74] | -17.3% | 1.9x | 326 | 0.648 | 0.40 | 16.38% | 16.16% | 17.14% |
| F3_80spy+20svxy_ratio<1.00 | 18.17% | +13.41% | 0.79 [-0.09, 1.79] | -0.15 [-0.44, 0.12] | 0.27 [-0.15, 0.66] | -18.3% | 1.1x | 609 | 0.648 | 0.50 | 17.90% | 17.77% | 16.91% |
| F4_50svxy+50vixm_always | 0.63% | -4.12% | -0.45 [-1.11, 0.33] | -1.39 [-2.35, -0.51] | -0.97 [-1.92, -0.11] | -13.5% | 0.3x | -566 | 0.931 | 0.81 | 0.57% | 0.54% | 0.55% |
| F4_betamatched_svxy+vixm_always | 2.57% | -2.18% | -0.28 [-1.08, 0.59] | -1.21 [-2.29, -0.18] | -0.79 [-1.92, 0.19] | -7.8% | 1.8x | -41 | 0.931 | 1.18 | 2.20% | 2.01% | 2.16% |
| F4_shortVIXY+longVIXM_50/50_always_borrow5 | 18.77% | +14.01% | 0.60 [-0.10, 1.45] | -0.34 [-0.95, 0.28] | 0.08 [-0.27, 0.40] | -31.2% | 0.6x | 1349 | 0.648 | 0.52 | 18.63% | 18.55% | 18.58% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow5 | 0.54% | -4.22% | -0.45 [-1.37, 0.49] | -1.39 [-2.78, -0.10] | -0.97 [-2.48, 0.30] | -12.7% | 2.2x | -76 | 0.931 | 1.15 | 0.10% | -0.12% | 1.06% |
| F4_shortVIXY+longVIXM_50/50_always_borrow10 | 15.89% | +11.13% | 0.51 [-0.18, 1.36] | -0.43 [-1.05, 0.18] | -0.01 [-0.38, 0.32] | -31.4% | 0.6x | 1151 | 0.701 | 0.45 | 15.75% | 15.68% | 15.72% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow10 | -0.85% | -5.61% | -0.62 [-1.54, 0.32] | -1.56 [-2.96, -0.27] | -1.14 [-2.67, 0.14] | -15.1% | 2.2x | -108 | 0.931 | 1.02 | -1.29% | -1.50% | -0.34% |
| F4_50svxy+50vixm_contango | 1.26% | -3.50% | -0.48 [-1.33, 0.44] | -1.42 [-2.46, -0.47] | -1.00 [-1.98, -0.08] | -8.2% | 5.6x | -19 | 0.931 | 0.53 | 0.14% | -0.42% | 1.76% |
| F4_betamatched_svxy+vixm_contango | 1.28% | -3.48% | -0.52 [-1.44, 0.48] | -1.45 [-2.59, -0.30] | -1.03 [-2.17, -0.00] | -9.7% | 6.8x | -13 | 0.931 | 0.61 | -0.09% | -0.77% | 1.55% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow5 | 2.50% | -2.26% | 0.03 [-0.80, 1.20] | -0.91 [-1.77, 0.04] | -0.49 [-1.05, 0.21] | -38.8% | 6.2x | 15 | 0.900 | 0.75 | 1.21% | 0.57% | 3.99% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow5 | -0.15% | -4.91% | -0.62 [-1.61, 0.40] | -1.56 [-2.99, -0.20] | -1.14 [-2.64, 0.16] | -12.6% | 7.2x | -22 | 0.931 | 0.69 | -1.58% | -2.28% | 1.63% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow10 | 0.22% | -4.54% | -0.07 [-0.88, 1.07] | -1.01 [-1.86, -0.08] | -0.59 [-1.14, 0.08] | -39.4% | 6.2x | -3 | 0.931 | 0.65 | -1.04% | -1.66% | 1.66% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow10 | -1.46% | -6.22% | -0.80 [-1.80, 0.21] | -1.74 [-3.17, -0.39] | -1.32 [-2.82, -0.02] | -14.6% | 7.2x | -31 | 0.942 | 0.53 | -2.86% | -3.56% | 0.30% |
| BH_SVXY | 17.92% | +13.16% | 0.52 [-0.29, 1.52] | -0.42 [-0.97, 0.17] | 0.00 [0.00, 0.00] | -46.4% | 0.0x | n/a | bench | 0.26 | 17.92% | 17.92% | 17.92% |
| BH_SPY | 19.64% | +14.89% | 0.94 [0.06, 1.89] | 0.00 [0.00, 0.00] | 0.42 [-0.17, 0.97] | -18.8% | 0.0x | n/a | bench | 0.46 | 19.64% | 19.64% | 19.64% |
| BH_VIXM | -18.60% | -23.36% | -0.65 [-1.72, 0.20] | -1.59 [-3.44, -0.00] | -1.17 [-3.17, 0.43] | -57.6% | 0.0x | n/a | bench | 0.25 | -18.60% | -18.60% | -18.60% |

### T2. Tail-event audit, t+1 open, 10 bp/side: window return / max drawdown inside window

| Sleeve | Aug 1-15 2024 yen carry | Apr 1-15 2025 tariffs | Feb 19-Mar 23 2020 COVID (IS) | Feb 1-9 2018 Volmageddon (SVXY -1x era) |
|---|---|---|---|---|
| T-bill | +0.23% / 0.0% | +0.19% / 0.0% | +0.08% / 0.0% | +0.04% / 0.0% |
| F1_ratio<0.85 | +0.2% / +0.0% | +0.2% / +0.0% | +0.1% / +0.0% | +0.0% / +0.0% |
| F1_ratio<0.90 | +0.8% / +0.0% | +0.2% / +0.0% | +1.0% / +0.0% | +0.0% / +0.0% |
| F1_ratio<0.95 | +4.4% / +0.0% | +0.2% / +0.0% | -11.4% / -12.2% | -15.4% / -17.9% |
| F1_ratio<1.00 | -23.0% / -30.8% | -5.2% / -7.8% | -11.2% / -13.9% | -15.4% / -17.9% |
| F1_ratio2d<0.85 | +0.2% / +0.0% | +0.2% / +0.0% | +0.1% / +0.0% | +0.0% / +0.0% |
| F1_ratio2d<0.90 | +0.8% / +0.0% | +0.2% / +0.0% | +1.0% / +0.0% | +0.0% / +0.0% |
| F1_ratio2d<0.95 | +4.4% / +0.0% | +0.2% / +0.0% | -11.4% / -12.2% | -15.4% / -17.9% |
| F1_ratio2d<1.00 | -22.7% / -30.7% | -1.9% / -1.9% | -11.2% / -13.9% | -90.2% / -90.4% |
| F1_ratio5d<0.85 | +0.2% / +0.0% | +0.2% / +0.0% | +0.1% / +0.0% | +0.0% / +0.0% |
| F1_ratio5d<0.90 | +0.2% / +0.0% | +0.2% / +0.0% | +0.1% / +0.0% | -0.2% / -3.1% |
| F1_ratio5d<0.95 | +0.8% / +0.0% | -0.6% / +0.0% | -11.2% / -13.9% | -90.2% / -90.4% |
| F1_ratio5d<1.00 | -23.3% / -30.7% | -16.3% / -17.6% | -15.6% / -17.8% | -90.2% / -90.4% |
| F1_vix9d/vix<0.90 | +0.2% / +0.0% | +0.2% / +0.0% | -11.4% / -12.2% | +0.0% / +0.0% |
| F1_vix9d/vix<0.95 | +0.2% / +0.0% | +0.2% / +0.0% | -11.2% / -13.9% | +0.0% / +0.0% |
| F1_vix9d/vix<1.00 | +8.0% / -0.2% | +0.2% / +0.0% | -11.2% / -13.9% | +0.0% / +0.0% |
| F1_vix<15&ratio<0.95 | +0.2% / +0.0% | +0.2% / +0.0% | -2.5% / -3.4% | -15.4% / -17.9% |
| F1_vix<20&ratio<0.95 | +4.4% / +0.0% | +0.2% / +0.0% | -11.4% / -12.2% | -15.4% / -17.9% |
| F1_vix<25&ratio<0.95 | +4.4% / +0.0% | +0.2% / +0.0% | -11.4% / -12.2% | -15.4% / -17.9% |
| F1_vrp>0&ratio<0.95 | +0.2% / +0.0% | +0.2% / +0.0% | -11.4% / -12.2% | -15.4% / -17.9% |
| F1_vrp>2&ratio<0.95 | +0.2% / +0.0% | +0.2% / +0.0% | -9.2% / -9.3% | -15.4% / -17.9% |
| F1_vrp>4&ratio<0.95 | +0.2% / +0.0% | +0.2% / +0.0% | +0.1% / +0.0% | -15.4% / -17.9% |
| F1_ratio<0.95&vvix<110 | +0.8% / +0.0% | +0.2% / +0.0% | -11.4% / -12.2% | -14.8% / -17.9% |
| F1_ratio<0.95&vvix<100 | +0.2% / +0.0% | +0.2% / +0.0% | -11.2% / -12.1% | +0.0% / +0.0% |
| F2_svxy<1.00/VIXM>1.00 | -32.1% / -38.8% | +3.7% / -9.2% | +63.8% / -14.7% | -0.9% / -13.2% |
| F2_svxy<1.00/VIXM>1.05 | -30.0% / -37.1% | -6.1% / -16.3% | +97.7% / -13.9% | -18.1% / -25.1% |
| F2_svxy<1.00/VIXY>1.00 | -46.8% / -51.5% | +14.2% / -20.9% | +166.9% / -25.1% | +22.0% / -13.2% |
| F2_svxy<1.00/VIXY>1.05 | -38.9% / -45.0% | -7.3% / -20.9% | +278.9% / -13.9% | -22.4% / -35.5% |
| F3_spy_if_ratio<0.90 | +0.8% / +0.0% | +0.2% / +0.0% | +0.3% / +0.0% | +0.0% / +0.0% |
| F3_spy_if_ratio<0.95 | +2.0% / +0.0% | +0.2% / +0.0% | -4.1% / -4.6% | -3.1% / -3.0% |
| F3_spy_if_ratio<1.00 | -3.1% / -5.9% | -2.3% / -3.5% | -3.8% / -4.7% | -3.1% / -3.0% |
| F3_spy_if_ratio<1.05 | -1.5% / -6.3% | -6.8% / -7.7% | -10.0% / -10.4% | -7.9% / -7.8% |
| F3_80spy+20svxy_ratio<0.90 | +0.5% / -3.8% | -3.1% / -9.7% | -27.0% / -27.4% | -5.8% / -6.8% |
| F3_80spy+20svxy_ratio<0.95 | +1.2% / -3.8% | -3.1% / -9.7% | -28.9% / -29.3% | -8.8% / -10.3% |
| F3_80spy+20svxy_ratio<1.00 | -3.9% / -9.9% | -4.2% / -11.1% | -28.9% / -29.3% | -8.8% / -10.3% |
| F4_50svxy+50vixm_always | -5.2% / -8.2% | -2.7% / -5.8% | +9.2% / -8.6% | -34.5% / -37.9% |
| F4_betamatched_svxy+vixm_always | -0.9% / -4.0% | -1.0% / -4.4% | +11.9% / -2.8% | -20.8% / -21.1% |
| F4_shortVIXY+longVIXM_50/50_always_borrow5 | +0.5% / -25.5% | -8.8% / -23.8% | -43.0% / -62.2% | -22.2% / -28.3% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow5 | -0.0% / -5.2% | -1.1% / -6.4% | +15.3% / -2.5% | -2.5% / -2.3% |
| F4_shortVIXY+longVIXM_50/50_always_borrow10 | +0.4% / -25.6% | -8.9% / -23.9% | -43.4% / -62.5% | -22.2% / -28.3% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow10 | -0.1% / -5.2% | -1.2% / -6.4% | +15.2% / -2.6% | -2.6% / -2.3% |
| F4_50svxy+50vixm_contango | -0.9% / -2.3% | -0.6% / -0.8% | -2.5% / -3.5% | -5.6% / -6.3% |
| F4_betamatched_svxy+vixm_contango | -3.0% / -4.1% | -0.5% / -0.6% | -1.6% / -2.5% | -2.8% / -2.9% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow5 | -28.8% / -31.8% | -2.6% / -3.8% | -7.6% / -9.7% | -5.8% / -6.4% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow5 | -1.6% / -3.4% | +0.1% / -0.2% | -1.5% / -2.2% | -1.9% / -1.7% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow10 | -28.8% / -31.8% | -2.7% / -3.8% | -7.6% / -9.7% | -5.8% / -6.4% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow10 | -1.6% / -3.4% | +0.0% / -0.2% | -1.5% / -2.2% | -1.9% / -1.7% |
| BH_SVXY | -9.5% / -30.7% | -19.8% / -26.5% | -54.9% / -61.2% | -90.8% / -92.1% |
| BH_SPY | +0.4% / -4.7% | -3.9% / -12.1% | -33.4% / -33.7% | -7.2% / -8.5% |
| BH_VIXM | -0.9% / -28.3% | +14.6% / -9.2% | +97.2% / -14.7% | +22.3% / -4.7% |

### T3. Calendar-year returns, t+1 open, 10 bp/side

| Sleeve | 2023 | 2024 | 2025 | 2026 (to Dec 24) |
|---|---|---|---|---|
| F1_ratio<0.85 | +13.7% | -13.9% | +2.9% | -6.9% |
| F1_ratio<0.90 | +38.7% | -22.0% | -0.6% | -18.3% |
| F1_ratio<0.95 | +54.3% | -10.6% | +16.5% | -24.4% |
| F1_ratio<1.00 | +76.2% | -19.6% | +13.4% | -9.2% |
| F1_ratio2d<0.85 | +0.8% | -8.1% | +3.7% | +1.3% |
| F1_ratio2d<0.90 | +36.0% | -18.0% | -1.9% | +4.1% |
| F1_ratio2d<0.95 | +51.8% | -12.2% | +15.6% | -18.3% |
| F1_ratio2d<1.00 | +76.2% | -26.3% | +25.0% | -3.1% |
| F1_ratio5d<0.85 | +14.0% | -10.8% | +13.9% | +5.0% |
| F1_ratio5d<0.90 | +47.2% | -26.1% | +8.7% | +10.6% |
| F1_ratio5d<0.95 | +47.6% | -14.4% | +10.8% | -16.9% |
| F1_ratio5d<1.00 | +76.2% | -18.4% | +13.9% | -8.8% |
| F1_vix9d/vix<0.90 | +18.5% | -10.7% | -10.5% | +4.7% |
| F1_vix9d/vix<0.95 | +41.5% | -15.4% | -7.4% | -22.3% |
| F1_vix9d/vix<1.00 | +62.0% | +0.6% | +21.5% | -22.4% |
| F1_vix<15&ratio<0.95 | +24.0% | -9.9% | +3.8% | +1.2% |
| F1_vix<20&ratio<0.95 | +26.2% | -10.5% | +4.7% | -23.8% |
| F1_vix<25&ratio<0.95 | +46.9% | -10.6% | +16.5% | -27.1% |
| F1_vrp>0&ratio<0.95 | +36.9% | -5.1% | +20.8% | -20.9% |
| F1_vrp>2&ratio<0.95 | +34.0% | -2.9% | +30.0% | -20.9% |
| F1_vrp>4&ratio<0.95 | +15.5% | -9.2% | +16.6% | -26.1% |
| F1_ratio<0.95&vvix<110 | +49.9% | -16.8% | +9.7% | -29.6% |
| F1_ratio<0.95&vvix<100 | +48.5% | -17.8% | -9.2% | -14.8% |
| F2_svxy<1.00/VIXM>1.00 | +76.2% | -31.4% | +9.1% | -16.7% |
| F2_svxy<1.00/VIXM>1.05 | +76.2% | -23.3% | +4.7% | -16.1% |
| F2_svxy<1.00/VIXY>1.00 | +76.2% | -48.0% | -2.3% | -31.1% |
| F2_svxy<1.00/VIXY>1.05 | +76.2% | -28.1% | -2.8% | -32.4% |
| F3_spy_if_ratio<0.90 | +13.3% | +5.8% | +0.7% | -2.4% |
| F3_spy_if_ratio<0.95 | +23.4% | +18.6% | +13.5% | -6.2% |
| F3_spy_if_ratio<1.00 | +26.2% | +16.1% | +14.7% | +1.4% |
| F3_spy_if_ratio<1.05 | +26.2% | +23.9% | +10.8% | +2.6% |
| F3_80spy+20svxy_ratio<0.90 | +28.8% | +13.9% | +14.1% | +3.7% |
| F3_80spy+20svxy_ratio<0.95 | +31.7% | +17.0% | +17.7% | +2.1% |
| F3_80spy+20svxy_ratio<1.00 | +35.2% | +15.7% | +17.1% | +5.9% |
| F4_50svxy+50vixm_always | +3.0% | -6.7% | +10.5% | -3.5% |
| F4_betamatched_svxy+vixm_always | +5.3% | -2.2% | +12.1% | -4.2% |
| F4_shortVIXY+longVIXM_50/50_always_borrow5 | +34.7% | +5.1% | +28.9% | +8.4% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow5 | -1.6% | -4.4% | +12.8% | -3.7% |
| F4_shortVIXY+longVIXM_50/50_always_borrow10 | +31.6% | +2.5% | +25.8% | +5.8% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow10 | -3.1% | -5.9% | +11.2% | -4.7% |
| F4_50svxy+50vixm_contango | +3.0% | -3.1% | +12.3% | -6.2% |
| F4_betamatched_svxy+vixm_contango | +5.3% | -5.3% | +12.1% | -6.0% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow5 | +34.7% | -26.9% | +19.4% | -6.2% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow5 | -1.6% | -6.5% | +14.3% | -5.5% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow10 | +31.6% | -28.6% | +17.0% | -8.2% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow10 | -3.1% | -7.9% | +12.9% | -6.4% |
| BH_SVXY | +76.2% | -3.2% | +10.6% | +1.8% |
| BH_SPY | +26.2% | +24.9% | +17.7% | +9.8% |
| BH_VIXM | -44.8% | -13.7% | +5.6% | -12.1% |
| T-bill | +5.4% | +5.3% | +4.3% | +3.9% |

### 2012-01-03 to 2026-12-24, ALL sleeves (SVXY legs mix -1x and -0.5x: diagnostic only)

| Sleeve | CAGR | Sharpe ex-T-bill [95% CI] | Sharpe diff vs SPY [95% CI] | MaxDD |
|---|---|---|---|---|
| F1_ratio<0.85 | 0.03% | 0.02 [-0.50, 0.55] | -0.77 [-1.43, -0.09] | -61.1% |
| F1_ratio<0.90 | 13.94% | 0.52 [0.02, 1.02] | -0.27 [-0.86, 0.33] | -41.1% |
| F1_ratio<0.95 | 19.06% | 0.60 [0.11, 1.09] | -0.20 [-0.71, 0.29] | -51.5% |
| F1_ratio<1.00 | 27.16% | 0.74 [0.27, 1.20] | -0.06 [-0.53, 0.39] | -55.9% |
| F1_ratio2d<0.85 | 3.61% | 0.19 [-0.33, 0.73] | -0.60 [-1.23, 0.07] | -51.2% |
| F1_ratio2d<0.90 | 19.00% | 0.66 [0.16, 1.14] | -0.13 [-0.74, 0.46] | -41.9% |
| F1_ratio2d<0.95 | 14.98% | 0.51 [0.01, 0.99] | -0.28 [-0.80, 0.22] | -60.1% |
| F1_ratio2d<1.00 | 5.29% | 0.41 [-0.13, 1.04] | -0.38 [-0.95, 0.22] | -93.2% |
| F1_ratio5d<0.85 | 6.83% | 0.33 [-0.16, 0.83] | -0.46 [-1.08, 0.17] | -35.9% |
| F1_ratio5d<0.90 | 20.21% | 0.68 [0.17, 1.17] | -0.12 [-0.69, 0.46] | -53.4% |
| F1_ratio5d<0.95 | -4.78% | 0.19 [-0.34, 0.82] | -0.60 [-1.16, 0.03] | -94.3% |
| F1_ratio5d<1.00 | 9.56% | 0.49 [-0.06, 1.09] | -0.31 [-0.87, 0.29] | -92.9% |
| F1_vix9d/vix<0.90 | 2.85% | 0.16 [-0.33, 0.68] | -0.64 [-1.24, -0.03] | -46.2% |
| F1_vix9d/vix<0.95 | 2.45% | 0.17 [-0.32, 0.69] | -0.63 [-1.20, -0.06] | -52.1% |
| F1_vix9d/vix<1.00 | 15.14% | 0.53 [0.05, 1.05] | -0.27 [-0.78, 0.26] | -61.8% |
| F1_vix<15&ratio<0.95 | 2.15% | 0.14 [-0.34, 0.68] | -0.65 [-1.27, -0.01] | -53.8% |
| F1_vix<20&ratio<0.95 | 7.03% | 0.32 [-0.17, 0.79] | -0.47 [-1.03, 0.06] | -62.6% |
| F1_vix<25&ratio<0.95 | 14.82% | 0.51 [0.02, 1.00] | -0.28 [-0.82, 0.22] | -54.8% |
| F1_vrp>0&ratio<0.95 | 17.18% | 0.57 [0.08, 1.06] | -0.22 [-0.76, 0.30] | -46.0% |
| F1_vrp>2&ratio<0.95 | 11.79% | 0.45 [-0.01, 0.89] | -0.35 [-0.89, 0.16] | -51.9% |
| F1_vrp>4&ratio<0.95 | 0.82% | 0.12 [-0.30, 0.59] | -0.67 [-1.24, -0.13] | -64.7% |
| F1_ratio<0.95&vvix<110 | 11.09% | 0.43 [-0.09, 0.94] | -0.37 [-0.92, 0.15] | -59.1% |
| F1_ratio<0.95&vvix<100 | 7.71% | 0.34 [-0.16, 0.86] | -0.45 [-1.04, 0.11] | -49.6% |
| F2_svxy<1.00/VIXM>1.00 | 28.84% | 0.74 [0.27, 1.20] | -0.05 [-0.63, 0.53] | -55.3% |
| F2_svxy<1.00/VIXM>1.05 | 31.69% | 0.80 [0.32, 1.30] | 0.00 [-0.54, 0.59] | -56.0% |
| F2_svxy<1.00/VIXY>1.00 | 19.60% | 0.57 [0.09, 1.04] | -0.23 [-0.88, 0.43] | -74.7% |
| F2_svxy<1.00/VIXY>1.05 | 28.76% | 0.72 [0.21, 1.23] | -0.08 [-0.69, 0.59] | -65.9% |
| F3_spy_if_ratio<0.90 | 3.84% | 0.28 [-0.22, 0.79] | -0.51 [-1.02, -0.01] | -16.9% |
| F3_spy_if_ratio<0.95 | 8.49% | 0.61 [0.10, 1.13] | -0.18 [-0.56, 0.19] | -25.6% |
| F3_spy_if_ratio<1.00 | 11.15% | 0.74 [0.24, 1.24] | -0.06 [-0.36, 0.27] | -30.5% |
| F3_spy_if_ratio<1.05 | 13.10% | 0.81 [0.33, 1.31] | 0.02 [-0.22, 0.30] | -24.5% |
| F3_80spy+20svxy_ratio<0.90 | 15.20% | 0.83 [0.38, 1.31] | 0.04 [-0.16, 0.22] | -27.4% |
| F3_80spy+20svxy_ratio<0.95 | 16.51% | 0.82 [0.35, 1.31] | 0.02 [-0.18, 0.21] | -29.5% |
| F3_80spy+20svxy_ratio<1.00 | 18.17% | 0.86 [0.40, 1.35] | 0.07 [-0.14, 0.25] | -29.3% |
| F4_50svxy+50vixm_always | 5.31% | 0.29 [-0.24, 0.86] | -0.50 [-1.12, 0.17] | -42.8% |
| F4_betamatched_svxy+vixm_always | 1.25% | -0.01 [-0.48, 0.56] | -0.80 [-1.46, -0.07] | -45.4% |
| F4_shortVIXY+longVIXM_50/50_always_borrow5 | 14.07% | 0.56 [0.09, 1.08] | -0.24 [-0.55, 0.09] | -62.6% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow5 | 1.29% | -0.01 [-0.52, 0.48] | -0.80 [-1.58, -0.09] | -45.6% |
| F4_shortVIXY+longVIXM_50/50_always_borrow10 | 11.31% | 0.47 [0.02, 0.98] | -0.33 [-0.64, -0.01] | -63.9% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow10 | -0.16% | -0.16 [-0.69, 0.32] | -0.96 [-1.74, -0.24] | -50.9% |
| F4_50svxy+50vixm_contango | 5.48% | 0.35 [-0.14, 0.83] | -0.45 [-1.00, 0.09] | -26.8% |
| F4_betamatched_svxy+vixm_contango | -1.07% | -0.34 [-0.85, 0.17] | -1.14 [-1.78, -0.50] | -49.7% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow5 | 9.39% | 0.47 [-0.01, 1.00] | -0.32 [-0.84, 0.17] | -38.8% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow5 | -2.21% | -0.48 [-1.01, 0.02] | -1.28 [-1.99, -0.59] | -57.7% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow10 | 7.02% | 0.36 [-0.11, 0.88] | -0.44 [-0.95, 0.05] | -39.4% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow10 | -3.51% | -0.66 [-1.19, -0.15] | -1.45 [-2.17, -0.76] | -61.5% |
| BH_SVXY | 10.27% | 0.50 [-0.05, 1.09] | -0.29 [-0.78, 0.21] | -95.2% |
| BH_SPY | 14.57% | 0.80 [0.32, 1.29] | 0.00 [0.00, 0.00] | -33.7% |
| BH_VIXM | -18.70% | -0.55 [-1.09, -0.04] | -1.34 [-2.29, -0.43] | -95.6% |

### SVXY -1x era, 2012-01-03 to 2018-02-27 (diagnostic only, NOT tradable today)

| Sleeve | CAGR | Sharpe ex-T-bill [95% CI] | Sharpe diff vs SPY [95% CI] | MaxDD |
|---|---|---|---|---|
| F1_ratio<0.85 | 9.18% | 0.44 [-0.38, 1.33] | -0.80 [-1.73, 0.07] | -61.1% |
| F1_ratio<0.90 | 40.24% | 1.02 [0.27, 1.85] | -0.22 [-1.03, 0.54] | -40.1% |
| F1_ratio<0.95 | 47.96% | 1.02 [0.29, 1.83] | -0.22 [-0.86, 0.38] | -51.5% |
| F1_ratio<1.00 | 54.40% | 1.07 [0.37, 1.83] | -0.17 [-0.74, 0.39] | -55.9% |
| F1_ratio2d<0.85 | 17.08% | 0.68 [-0.15, 1.54] | -0.55 [-1.52, 0.34] | -46.5% |
| F1_ratio2d<0.90 | 50.30% | 1.19 [0.45, 2.01] | -0.05 [-0.83, 0.68] | -41.9% |
| F1_ratio2d<0.95 | 41.05% | 0.93 [0.16, 1.74] | -0.31 [-0.97, 0.31] | -60.1% |
| F1_ratio2d<1.00 | -3.99% | 0.44 [-0.38, 1.47] | -0.79 [-1.48, -0.05] | -91.9% |
| F1_ratio5d<0.85 | 18.45% | 0.72 [-0.04, 1.55] | -0.52 [-1.41, 0.36] | -31.3% |
| F1_ratio5d<0.90 | 48.98% | 1.13 [0.36, 1.97] | -0.11 [-0.84, 0.57] | -53.4% |
| F1_ratio5d<0.95 | -11.74% | 0.30 [-0.53, 1.37] | -0.94 [-1.64, -0.11] | -91.6% |
| F1_ratio5d<1.00 | 7.06% | 0.60 [-0.22, 1.64] | -0.64 [-1.37, 0.12] | -92.3% |
| F1_vix9d/vix<0.90 | 11.28% | 0.54 [-0.22, 1.39] | -0.70 [-1.56, 0.15] | -35.2% |
| F1_vix9d/vix<0.95 | 14.54% | 0.55 [-0.26, 1.42] | -0.69 [-1.43, 0.07] | -52.1% |
| F1_vix9d/vix<1.00 | 28.86% | 0.79 [-0.00, 1.64] | -0.45 [-1.12, 0.25] | -61.8% |
| F1_vix<15&ratio<0.95 | 0.60% | 0.19 [-0.58, 1.09] | -1.05 [-1.94, -0.19] | -53.8% |
| F1_vix<20&ratio<0.95 | 29.01% | 0.77 [0.05, 1.59] | -0.47 [-1.14, 0.18] | -55.6% |
| F1_vix<25&ratio<0.95 | 43.56% | 0.96 [0.21, 1.78] | -0.28 [-0.90, 0.33] | -51.5% |
| F1_vrp>0&ratio<0.95 | 35.54% | 0.87 [0.13, 1.67] | -0.37 [-1.07, 0.28] | -46.0% |
| F1_vrp>2&ratio<0.95 | 17.76% | 0.59 [-0.12, 1.35] | -0.65 [-1.38, 0.01] | -51.9% |
| F1_vrp>4&ratio<0.95 | 1.85% | 0.24 [-0.47, 0.99] | -1.00 [-1.80, -0.26] | -59.7% |
| F1_ratio<0.95&vvix<110 | 36.32% | 0.87 [0.13, 1.69] | -0.37 [-1.00, 0.24] | -48.2% |
| F1_ratio<0.95&vvix<100 | 25.09% | 0.72 [-0.05, 1.56] | -0.52 [-1.25, 0.20] | -47.5% |
| F2_svxy<1.00/VIXM>1.00 | 54.83% | 1.06 [0.39, 1.80] | -0.18 [-0.85, 0.48] | -53.3% |
| F2_svxy<1.00/VIXM>1.05 | 50.87% | 1.02 [0.33, 1.78] | -0.22 [-0.82, 0.37] | -56.0% |
| F2_svxy<1.00/VIXY>1.00 | 45.86% | 0.92 [0.25, 1.64] | -0.32 [-1.13, 0.47] | -55.6% |
| F2_svxy<1.00/VIXY>1.05 | 42.10% | 0.90 [0.19, 1.67] | -0.34 [-0.96, 0.25] | -62.4% |
| F3_spy_if_ratio<0.90 | 4.72% | 0.61 [-0.18, 1.45] | -0.63 [-1.35, 0.01] | -16.9% |
| F3_spy_if_ratio<0.95 | 9.65% | 0.95 [0.17, 1.77] | -0.29 [-0.70, 0.11] | -14.3% |
| F3_spy_if_ratio<1.00 | 13.13% | 1.17 [0.46, 1.91] | -0.07 [-0.37, 0.23] | -15.1% |
| F3_spy_if_ratio<1.05 | 13.30% | 1.09 [0.29, 1.93] | -0.15 [-0.39, 0.02] | -19.5% |
| F3_80spy+20svxy_ratio<0.90 | 21.79% | 1.31 [0.59, 2.12] | 0.07 [-0.31, 0.43] | -16.6% |
| F3_80spy+20svxy_ratio<0.95 | 23.81% | 1.23 [0.49, 2.00] | -0.01 [-0.35, 0.30] | -21.6% |
| F3_80spy+20svxy_ratio<1.00 | 24.99% | 1.23 [0.53, 1.99] | -0.01 [-0.33, 0.30] | -22.9% |
| F4_50svxy+50vixm_always | 3.51% | 0.26 [-0.46, 1.22] | -0.98 [-1.66, -0.23] | -42.8% |
| F4_betamatched_svxy+vixm_always | -7.35% | -0.62 [-1.25, 0.23] | -1.86 [-2.73, -0.90] | -44.6% |
| F4_shortVIXY+longVIXM_50/50_always_borrow5 | 11.94% | 0.62 [-0.12, 1.48] | -0.62 [-1.14, -0.05] | -31.8% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow5 | -7.52% | -0.95 [-1.72, -0.13] | -2.19 [-3.32, -1.12] | -42.6% |
| F4_shortVIXY+longVIXM_50/50_always_borrow10 | 9.27% | 0.51 [-0.23, 1.35] | -0.73 [-1.25, -0.17] | -32.8% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow10 | -8.88% | -1.13 [-1.91, -0.31] | -2.37 [-3.50, -1.30] | -47.4% |
| F4_50svxy+50vixm_contango | 8.60% | 0.54 [-0.16, 1.32] | -0.70 [-1.36, -0.06] | -26.8% |
| F4_betamatched_svxy+vixm_contango | -7.56% | -0.93 [-1.71, -0.09] | -2.17 [-3.12, -1.25] | -45.0% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow5 | 9.49% | 0.62 [-0.09, 1.38] | -0.62 [-1.30, -0.01] | -22.0% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow5 | -9.99% | -1.39 [-2.24, -0.52] | -2.63 [-3.78, -1.53] | -51.4% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow10 | 7.07% | 0.48 [-0.22, 1.23] | -0.76 [-1.43, -0.15] | -25.9% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow10 | -11.25% | -1.57 [-2.42, -0.71] | -2.81 [-3.96, -1.72] | -55.3% |
| BH_SVXY | 10.98% | 0.65 [-0.18, 1.70] | -0.59 [-1.25, 0.12] | -93.1% |
| BH_SPY | 15.87% | 1.24 [0.52, 2.03] | 0.00 [0.00, 0.00] | -13.0% |
| BH_VIXM | -33.45% | -1.25 [-2.09, -0.49] | -2.49 [-4.07, -1.12] | -93.1% |

### SVXY -0.5x era, 2018-02-28 to 2026-12-24

| Sleeve | CAGR | Sharpe ex-T-bill [95% CI] | Sharpe diff vs SPY [95% CI] | MaxDD |
|---|---|---|---|---|
| F1_ratio<0.85 | -5.89% | -0.64 [-1.22, -0.05] | -1.26 [-2.06, -0.52] | -46.8% |
| F1_ratio<0.90 | -1.44% | -0.10 [-0.68, 0.53] | -0.72 [-1.48, 0.01] | -41.1% |
| F1_ratio<0.95 | 2.31% | 0.12 [-0.45, 0.77] | -0.50 [-1.06, 0.07] | -37.5% |
| F1_ratio<1.00 | 11.05% | 0.40 [-0.18, 1.04] | -0.22 [-0.76, 0.32] | -44.1% |
| F1_ratio2d<0.85 | -4.86% | -0.56 [-1.11, -0.02] | -1.18 [-1.96, -0.48] | -43.7% |
| F1_ratio2d<0.90 | 1.11% | 0.02 [-0.53, 0.61] | -0.60 [-1.31, 0.11] | -38.6% |
| F1_ratio2d<0.95 | -0.30% | 0.03 [-0.56, 0.72] | -0.59 [-1.19, 0.01] | -45.1% |
| F1_ratio2d<1.00 | 12.29% | 0.44 [-0.14, 1.08] | -0.18 [-0.73, 0.35] | -47.1% |
| F1_ratio5d<0.85 | -0.59% | -0.16 [-0.65, 0.32] | -0.78 [-1.54, -0.09] | -27.9% |
| F1_ratio5d<0.90 | 3.50% | 0.14 [-0.43, 0.76] | -0.48 [-1.20, 0.22] | -38.8% |
| F1_ratio5d<0.95 | 0.39% | 0.06 [-0.50, 0.70] | -0.56 [-1.16, 0.01] | -38.1% |
| F1_ratio5d<1.00 | 11.33% | 0.41 [-0.17, 1.05] | -0.21 [-0.74, 0.31] | -49.5% |
| F1_vix9d/vix<0.90 | -2.65% | -0.25 [-0.80, 0.34] | -0.87 [-1.60, -0.15] | -46.2% |
| F1_vix9d/vix<0.95 | -5.22% | -0.26 [-0.82, 0.37] | -0.88 [-1.56, -0.24] | -45.1% |
| F1_vix9d/vix<1.00 | 6.44% | 0.27 [-0.32, 0.88] | -0.35 [-0.95, 0.27] | -30.2% |
| F1_vix<15&ratio<0.95 | 3.25% | 0.09 [-0.48, 0.72] | -0.53 [-1.28, 0.19] | -16.5% |
| F1_vix<20&ratio<0.95 | -6.05% | -0.31 [-0.88, 0.32] | -0.93 [-1.57, -0.28] | -51.9% |
| F1_vix<25&ratio<0.95 | -1.75% | -0.05 [-0.63, 0.62] | -0.67 [-1.28, -0.07] | -42.0% |
| F1_vrp>0&ratio<0.95 | 5.87% | 0.24 [-0.31, 0.84] | -0.38 [-1.00, 0.23] | -27.9% |
| F1_vrp>2&ratio<0.95 | 7.80% | 0.32 [-0.24, 0.95] | -0.30 [-0.93, 0.34] | -25.8% |
| F1_vrp>4&ratio<0.95 | 0.12% | -0.01 [-0.51, 0.55] | -0.63 [-1.30, 0.05] | -32.4% |
| F1_ratio<0.95&vvix<110 | -3.69% | -0.18 [-0.82, 0.54] | -0.80 [-1.41, -0.18] | -49.0% |
| F1_ratio<0.95&vvix<100 | -2.96% | -0.22 [-0.91, 0.56] | -0.84 [-1.57, -0.13] | -49.6% |
| F2_svxy<1.00/VIXM>1.00 | 13.35% | 0.45 [-0.15, 1.06] | -0.17 [-0.91, 0.62] | -55.3% |
| F2_svxy<1.00/VIXM>1.05 | 19.78% | 0.60 [-0.05, 1.29] | -0.01 [-0.78, 0.85] | -53.4% |
| F2_svxy<1.00/VIXY>1.00 | 4.14% | 0.27 [-0.38, 0.91] | -0.35 [-1.29, 0.58] | -74.7% |
| F2_svxy<1.00/VIXY>1.05 | 20.20% | 0.57 [-0.16, 1.28] | -0.05 [-0.99, 0.96] | -65.9% |
| F3_spy_if_ratio<0.90 | 3.24% | 0.09 [-0.56, 0.76] | -0.53 [-1.21, 0.11] | -12.8% |
| F3_spy_if_ratio<0.95 | 7.69% | 0.43 [-0.23, 1.15] | -0.19 [-0.68, 0.30] | -25.6% |
| F3_spy_if_ratio<1.00 | 9.78% | 0.52 [-0.13, 1.21] | -0.10 [-0.50, 0.32] | -30.5% |
| F3_spy_if_ratio<1.05 | 12.96% | 0.68 [0.07, 1.35] | 0.06 [-0.24, 0.43] | -24.5% |
| F3_80spy+20svxy_ratio<0.90 | 10.81% | 0.52 [-0.08, 1.19] | -0.10 [-0.27, 0.05] | -27.4% |
| F3_80spy+20svxy_ratio<0.95 | 11.68% | 0.54 [-0.08, 1.20] | -0.08 [-0.25, 0.07] | -29.5% |
| F3_80spy+20svxy_ratio<1.00 | 13.63% | 0.61 [-0.01, 1.27] | -0.01 [-0.19, 0.14] | -29.3% |
| F4_50svxy+50vixm_always | 6.59% | 0.38 [-0.14, 0.92] | -0.24 [-1.02, 0.48] | -17.4% |
| F4_betamatched_svxy+vixm_always | 7.71% | 0.62 [-0.01, 1.21] | 0.00 [-0.88, 0.84] | -7.8% |
| F4_shortVIXY+longVIXM_50/50_always_borrow5 | 15.58% | 0.54 [-0.04, 1.23] | -0.08 [-0.47, 0.33] | -62.6% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow5 | 7.92% | 0.53 [-0.12, 1.11] | -0.09 [-1.07, 0.80] | -12.7% |
| F4_shortVIXY+longVIXM_50/50_always_borrow10 | 12.76% | 0.46 [-0.11, 1.14] | -0.16 [-0.55, 0.25] | -62.9% |
| F4_shortVIXY+longVIXM_betamatched_always_borrow10 | 6.42% | 0.39 [-0.26, 0.96] | -0.23 [-1.22, 0.66] | -15.1% |
| F4_50svxy+50vixm_contango | 3.35% | 0.11 [-0.51, 0.72] | -0.51 [-1.22, 0.13] | -9.0% |
| F4_betamatched_svxy+vixm_contango | 3.73% | 0.16 [-0.47, 0.79] | -0.46 [-1.29, 0.27] | -12.2% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow5 | 9.32% | 0.40 [-0.22, 1.11] | -0.22 [-0.85, 0.39] | -38.8% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow5 | 3.61% | 0.13 [-0.52, 0.76] | -0.49 [-1.44, 0.35] | -15.8% |
| F4_shortVIXY+longVIXM_50/50_contango_borrow10 | 6.98% | 0.30 [-0.31, 0.99] | -0.32 [-0.93, 0.28] | -39.4% |
| F4_shortVIXY+longVIXM_betamatched_contango_borrow10 | 2.29% | -0.03 [-0.68, 0.60] | -0.65 [-1.61, 0.18] | -16.7% |
| BH_SVXY | 9.79% | 0.37 [-0.28, 1.04] | -0.25 [-0.62, 0.12] | -62.2% |
| BH_SPY | 13.67% | 0.62 [-0.00, 1.30] | 0.00 [0.00, 0.00] | -33.7% |
| BH_VIXM | -6.52% | -0.12 [-0.81, 0.53] | -0.74 [-2.04, 0.43] | -72.8% |
