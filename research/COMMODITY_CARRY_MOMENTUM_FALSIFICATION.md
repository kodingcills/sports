# Commodity ETF Roll-Yield Spreads, Cross-Commodity TSMOM and Cross-Sectional Momentum: Falsification

**Verdict: NO-GO.** None of the 41 pre-registered sleeves clears held-out OOS (2021-01-04 to 2026-12-24) excess-Sharpe CI > 0 with Benjamini-Hochberg q < 0.05. The smallest OOS q is **0.524**. Every roll-yield / contango pair has a **negative** OOS excess Sharpe.

Script: `research/commodity_carry_momentum_falsification.py`
Reproduce: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/commodity_carry_momentum_falsification.py`

Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Yahoo chart JSONs cached in `data/spl127/` (gitignored, 2.2 MB). `DGS3MO` reused from `data/spl117/`.

## Data audit

All 19 commodity ETFs plus SPY were pulled from the Yahoo v8 chart endpoint with `events=div,split` and `adjclose`.

| Ticker | First date | Last date | Splits (Yahoo) | Distributions |
|---|---|---|---|---|
| USO | 2006-04-10 | 2026-12-24 | 1:8 reverse, 2020-04-29 | none |
| USL | 2007-12-06 | 2026-12-24 | none | none |
| BNO | 2010-06-02 | 2026-12-24 | 2:1, 2013-08-29 | none |
| UNG | 2007-04-18 | 2026-12-24 | 1:2 (2011), 1:4 (2012, 2018, 2024) | none |
| UGA | 2008-02-28 | 2026-12-24 | none | none |
| GLD | 2004-11-18 | 2026-12-24 | none | none |
| SLV | 2006-04-28 | 2026-12-24 | 10:1, 2008-07-24 | none |
| PPLT | 2010-01-08 | 2026-12-24 | 10:1, 2026-05-18 | none |
| PALL | 2010-01-08 | 2026-12-24 | 5:1, 2026-05-18 | none |
| CPER | 2011-11-15 | 2026-12-24 | none | none |
| DBB | 2007-01-05 | 2026-12-24 | none | 8 |
| DBA | 2007-01-05 | 2026-12-24 | none | 8 |
| CORN | 2010-06-09 | 2026-12-24 | none | none |
| WEAT | 2011-09-19 | 2026-12-24 | 1:5 reverse, 2025-11-25 | none |
| SOYB | 2011-09-19 | 2026-12-24 | none | none |
| CANE | 2011-09-19 | 2026-12-24 | none | none |
| DBC | 2006-02-06 | 2026-12-24 | none | 9 |
| PDBC | 2014-11-07 | 2026-12-24 | none | 13 |
| GSG | 2006-07-21 | 2026-12-24 | none | none |

- Yahoo `close` is already split-adjusted, and there is no discontinuity at any split date (checked USO 2020-04-29, PPLT 2026-05-18, WEAT 2025-11-25). `adjclose` adds the distributions for DBB, DBA, DBC and PDBC, so it is the total-return series.
- No ETF is missing a session on the SPY trading calendar after its inception. No duplicate timestamps, no NaN closes.
- **Two bad CPER prints**: 2014-12-04 (19.52 -> 13.05 -> 19.56) and 2015-02-02 (16.68 -> 11.90 -> 17.34). Each is a one-day drop of more than 25% that fully reverses the next day. Each bad close was replaced with the prior close. The remaining moves above 25% are real: USO 2020-03-09 and 2020-04-21, SLV 2026-01-30.
- The cached `data/spl117/yahoo_USO.json.gz` matches the fresh pull exactly on the overlap, but it only starts in 2008-06, so the fresh full-history pulls were used for every commodity ETF.

## Method

- Returns are daily `adjclose` total returns. A position decided at the close of day t earns the return from t to t+1. Holdings drift between rebalances.
- Cash: idle cash and short-sale proceeds earn DGS3MO (prior close, ACT/365). Long notional above equity is financed at DGS3MO. Cost is 5 bps per unit of turnover. Short legs pay 50, 100 or 200 bps/yr borrow. **Primary = 5 bps + 100 bps/yr.**
- Sharpe is excess over DGS3MO. The 95% CI is a 20-day circular block bootstrap (2,000 draws). The one-sided p-value is the bootstrap share of mean excess returns <= 0. BH is applied across all 41 sleeves on the primary OOS p-values.
- Staggered inceptions are handled causally: an ETF enters a sleeve only once it has the full lookback plus one observation of its own history.
- Pairs: dollar-neutral is +1 long / -1 short. Beta-neutral is +1 long / -beta short, with beta from a trailing 252-day regression, clipped to [0, 3], reset monthly or daily. The contango filter holds the pair only when the trailing 60-day cumulative (long minus short) return is positive at the decision close; otherwise it sits in T-bills.
- TSMOM universe: 15 single-commodity / sub-sector ETFs (USO, BNO, UNG, UGA, GLD, SLV, PPLT, PALL, CPER, CORN, WEAT, SOYB, CANE, DBB, DBA). Weights are inverse 60-day vol. L/S is scaled to gross 2; long-only is scaled to 1 when anything is long, otherwise T-bills. Multi-horizon is the average sign of 1m, 3m and 12m.
- Cross-sectional: long top 3 / short bottom 3, +1 / -1, equal-weight or inverse-vol, monthly. 12-1m skips the most recent 21 days.
- Composite: 50/50 of the roll pair with the best **IS** excess Sharpe (selected on IS only: `pair_USL_USO_beta_M`, IS 0.56) plus monthly multi-horizon L/S TSMOM. A diagnostic composite using the classic dollar-neutral USL/USO pair is reported separately and is not in the BH family.

## Results (primary: 5 bps/turn + 100 bps/yr borrow)

Sharpe = excess over DGS3MO. OOS T-bill CAGR is about 3.5%/yr. SPY OOS CAGR is 13.7% with excess Sharpe 0.64.

| Sleeve | Start | IS Sharpe | OOS Sharpe [95% CI] | OOS p | BH q | OOS CAGR | OOS vol | OOS MaxDD | Corr SPY | OOS Sh 50bp | OOS Sh 200bp | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pair_USL_USO_dollar_M` | 2008-01-02 | 0.55 | -0.59 [-1.14, 0.06] | 0.963 | 1.000 | -6.1% | 14.7% | -41.9% | 0.10 | -0.55 | -0.66 | -3.3% | -1.0% | +7.6% | -1.0% | -2.3% | -30.9% |
| `pair_USL_USO_beta_M` | 2008-06-02 | 0.56 | -0.34 [-0.89, 0.33] | 0.847 | 1.000 | -0.2% | 9.3% | -26.2% | 0.10 | -0.30 | -0.43 | +10.2% | +0.3% | +6.7% | -0.3% | -4.2% | -12.2% |
| `pair_USL_USO_beta_daily` | 2008-06-02 | 0.50 | -0.35 [-0.93, 0.34] | 0.851 | 1.000 | 0.5% | 7.7% | -21.2% | 0.09 | -0.29 | -0.45 | +9.1% | -0.7% | +6.5% | -0.7% | -5.2% | -5.2% |
| `pair_USL_USO_dollar_cond60_M` | 2008-04-01 | 0.38 | -0.58 [-1.32, 0.08] | 0.963 | 1.000 | -1.1% | 7.5% | -21.0% | 0.04 | -0.55 | -0.62 | -3.7% | +0.2% | +6.9% | -2.6% | +0.6% | -7.6% |
| `pair_DBC_GSG_dollar_M` | 2006-08-01 | 0.48 | -0.64 [-1.28, 0.07] | 0.960 | 1.000 | -0.9% | 6.5% | -13.4% | 0.04 | -0.56 | -0.80 | +0.4% | -3.7% | +3.0% | -2.0% | +5.2% | -7.9% |
| `pair_DBC_GSG_beta_M` | 2007-02-01 | 0.33 | -0.39 [-1.13, 0.41] | 0.830 | 1.000 | 1.2% | 5.5% | -10.0% | 0.13 | -0.31 | -0.54 | +10.7% | -2.8% | +0.9% | -1.1% | +5.6% | -5.5% |
| `pair_DBC_GSG_beta_daily` | 2007-01-16 | 0.26 | -0.45 [-1.21, 0.32] | 0.860 | 1.000 | 1.1% | 5.0% | -8.4% | 0.12 | -0.37 | -0.61 | +9.8% | -3.6% | +0.8% | -1.2% | +5.5% | -4.2% |
| `pair_DBC_GSG_dollar_cond60_M` | 2006-11-01 | 0.29 | -1.23 [-1.83, -0.55] | 1.000 | 1.000 | -1.2% | 3.7% | -10.9% | -0.00 | -1.18 | -1.34 | -0.6% | -4.6% | +3.3% | -1.0% | +4.3% | -7.8% |
| `pair_PDBC_GSG_dollar_M` | 2014-12-01 | 0.38 | -0.61 [-1.28, 0.07] | 0.959 | 1.000 | -0.6% | 6.4% | -13.0% | 0.04 | -0.53 | -0.76 | +0.6% | -3.7% | +3.0% | -2.1% | +3.1% | -4.4% |
| `pair_PDBC_GSG_beta_M` | 2015-06-01 | 0.35 | -0.31 [-1.12, 0.46] | 0.788 | 1.000 | 1.7% | 5.4% | -9.2% | 0.15 | -0.23 | -0.46 | +11.9% | -2.7% | +0.9% | -1.3% | +3.5% | -1.7% |
| `pair_PDBC_GSG_beta_daily` | 2015-05-05 | 0.25 | -0.37 [-1.19, 0.47] | 0.817 | 1.000 | 1.5% | 4.9% | -7.7% | 0.13 | -0.29 | -0.54 | +10.9% | -3.5% | +0.9% | -1.4% | +3.3% | -0.6% |
| `pair_PDBC_GSG_dollar_cond60_M` | 2015-03-02 | 0.27 | -1.20 [-1.80, -0.54] | 1.000 | 1.000 | -1.0% | 3.7% | -10.1% | 0.00 | -1.15 | -1.31 | -0.2% | -4.7% | +2.9% | -0.6% | +3.6% | -6.7% |
| `tsmom_ls_1m_M` | 2006-07-03 | 0.41 | 0.72 [-0.04, 1.49] | 0.032 | 0.524 | 17.6% | 20.9% | -19.1% | -0.06 | 0.74 | 0.67 | +2.6% | +18.0% | +8.6% | +26.1% | +12.1% | +41.6% |
| `tsmom_ls_3m_M` | 2006-08-01 | 0.31 | 0.25 [-0.50, 0.96] | 0.247 | 0.528 | 6.8% | 21.6% | -37.2% | -0.01 | 0.27 | 0.21 | +47.7% | +7.4% | -2.1% | -7.4% | +14.5% | -10.4% |
| `tsmom_ls_6m_M` | 2006-11-01 | 0.63 | 0.54 [-0.17, 1.33] | 0.075 | 0.524 | 13.3% | 21.0% | -27.3% | -0.00 | 0.55 | 0.50 | +41.1% | -4.4% | -0.1% | +15.5% | +11.6% | +21.3% |
| `tsmom_ls_12m_M` | 2007-06-01 | 0.30 | 0.20 [-0.63, 1.00] | 0.311 | 0.608 | 5.6% | 20.5% | -34.6% | 0.08 | 0.22 | 0.17 | +12.8% | +12.3% | -13.5% | +11.9% | +23.8% | -8.8% |
| `tsmom_ls_multi_M` | 2007-06-01 | 0.37 | 0.52 [-0.23, 1.25] | 0.088 | 0.524 | 14.2% | 25.0% | -28.7% | 0.00 | 0.54 | 0.49 | +39.3% | +16.6% | -7.5% | +12.2% | +22.0% | +7.5% |
| `tsmom_lo_3m_M` | 2006-08-01 | 0.08 | 0.28 [-0.45, 1.04] | 0.246 | 0.528 | 7.2% | 18.3% | -35.0% | 0.21 | 0.28 | 0.28 | +34.2% | -11.8% | -4.4% | +5.6% | +26.4% | +0.2% |
| `tsmom_lo_6m_M` | 2006-11-01 | 0.13 | 0.38 [-0.43, 1.20] | 0.172 | 0.528 | 9.1% | 18.2% | -40.2% | 0.20 | 0.38 | 0.38 | +25.4% | -10.9% | -0.2% | +8.9% | +20.7% | +14.8% |
| `tsmom_lo_12m_M` | 2007-06-01 | 0.26 | 0.47 [-0.35, 1.26] | 0.125 | 0.524 | 10.1% | 16.0% | -23.3% | 0.23 | 0.47 | 0.47 | +18.9% | +5.3% | -5.6% | +9.5% | +23.8% | +10.9% |
| `tsmom_lo_multi_M` | 2007-06-01 | 0.04 | 0.41 [-0.38, 1.18] | 0.153 | 0.524 | 9.4% | 17.0% | -32.4% | 0.21 | 0.41 | 0.41 | +33.5% | -7.4% | -6.4% | +12.0% | +24.3% | +6.0% |
| `tsmom_ls_1m_W` | 2006-07-03 | 0.22 | 0.25 [-0.52, 1.02] | 0.258 | 0.528 | 6.7% | 20.7% | -39.6% | -0.18 | 0.27 | 0.21 | +6.4% | +11.0% | -15.4% | +0.3% | -0.4% | +47.4% |
| `tsmom_ls_3m_W` | 2006-08-07 | 0.34 | -0.63 [-1.47, 0.17] | 0.942 | 1.000 | -11.2% | 20.9% | -68.4% | -0.08 | -0.61 | -0.67 | +20.0% | -14.1% | -26.7% | -19.7% | -10.5% | -9.3% |
| `tsmom_ls_6m_W` | 2006-10-30 | 0.25 | 0.45 [-0.29, 1.18] | 0.111 | 0.524 | 11.2% | 20.2% | -34.3% | -0.04 | 0.47 | 0.42 | +39.7% | -13.7% | -0.6% | +5.3% | +9.9% | +35.4% |
| `tsmom_ls_12m_W` | 2007-05-07 | 0.30 | 0.15 [-0.66, 0.96] | 0.358 | 0.638 | 4.6% | 19.5% | -30.5% | 0.05 | 0.17 | 0.12 | +12.3% | +8.7% | -5.8% | +8.9% | +10.6% | -5.2% |
| `tsmom_ls_multi_W` | 2007-05-07 | 0.32 | -0.08 [-0.89, 0.69] | 0.600 | 0.945 | -1.1% | 23.4% | -60.3% | -0.09 | -0.06 | -0.11 | +21.4% | -1.2% | -27.1% | -3.8% | -2.4% | +14.0% |
| `tsmom_lo_3m_W` | 2006-08-07 | -0.08 | -0.30 [-1.10, 0.59] | 0.731 | 1.000 | -3.6% | 18.1% | -50.2% | 0.18 | -0.30 | -0.30 | +23.5% | -28.0% | -8.8% | -2.4% | +24.9% | -18.6% |
| `tsmom_lo_6m_W` | 2006-10-30 | 0.09 | 0.49 [-0.28, 1.24] | 0.100 | 0.524 | 10.8% | 16.6% | -27.8% | 0.23 | 0.49 | 0.49 | +25.4% | -6.9% | -0.3% | +4.5% | +27.9% | +18.5% |
| `tsmom_lo_12m_W` | 2007-05-07 | 0.18 | 0.58 [-0.18, 1.34] | 0.072 | 0.524 | 12.1% | 15.8% | -22.5% | 0.24 | 0.58 | 0.58 | +20.1% | +5.8% | -2.7% | +11.9% | +28.1% | +11.3% |
| `tsmom_lo_multi_W` | 2007-05-07 | -0.10 | 0.11 [-0.73, 0.94] | 0.400 | 0.682 | 3.9% | 16.6% | -38.9% | 0.17 | 0.11 | 0.11 | +25.9% | -13.2% | -9.4% | +3.9% | +28.3% | -4.6% |
| `xsmom_1m_EW_M` | 2010-03-01 | 0.30 | 0.16 [-0.61, 0.92] | 0.342 | 0.637 | 2.2% | 37.7% | -50.3% | -0.10 | 0.17 | 0.13 | +15.2% | -18.9% | +8.3% | -11.5% | +12.1% | +13.3% |
| `xsmom_3m_EW_M` | 2010-05-03 | -0.16 | -0.13 [-0.85, 0.60] | 0.622 | 0.945 | -9.7% | 41.0% | -70.1% | -0.05 | -0.11 | -0.15 | +13.4% | -36.6% | +0.2% | -27.9% | +63.7% | -36.1% |
| `xsmom_6m_EW_M` | 2010-08-02 | 0.10 | 0.39 [-0.31, 1.12] | 0.150 | 0.524 | 11.5% | 40.8% | -53.4% | -0.05 | 0.40 | 0.37 | +11.2% | +6.9% | +15.9% | -8.8% | +63.0% | -6.5% |
| `xsmom_12m_EW_M` | 2011-02-01 | 0.26 | 0.34 [-0.36, 1.14] | 0.189 | 0.528 | 9.3% | 36.6% | -52.8% | 0.01 | 0.35 | 0.31 | -15.6% | +9.1% | +28.1% | +6.2% | +58.3% | -14.4% |
| `xsmom_12-1m_EW_M` | 2011-02-01 | 0.13 | 0.30 [-0.42, 1.03] | 0.220 | 0.528 | 7.8% | 37.1% | -48.3% | 0.03 | 0.31 | 0.27 | -30.0% | +19.4% | +10.6% | +2.9% | +73.6% | -5.2% |
| `xsmom_1m_IV_M` | 2010-04-01 | 0.28 | 0.30 [-0.39, 1.10] | 0.226 | 0.528 | 7.9% | 33.7% | -38.4% | -0.10 | 0.31 | 0.27 | +1.0% | -5.5% | +5.6% | -8.3% | +23.1% | +38.6% |
| `xsmom_3m_IV_M` | 2010-05-03 | -0.09 | -0.08 [-0.77, 0.64] | 0.606 | 0.945 | -6.6% | 37.9% | -60.6% | -0.06 | -0.07 | -0.11 | +11.1% | -28.4% | +2.8% | -24.5% | +61.1% | -33.3% |
| `xsmom_6m_IV_M` | 2010-08-02 | 0.11 | 0.52 [-0.12, 1.18] | 0.059 | 0.524 | 17.0% | 37.3% | -50.6% | -0.07 | 0.53 | 0.49 | +17.8% | +10.3% | +12.1% | +1.1% | +75.1% | -0.9% |
| `xsmom_12m_IV_M` | 2011-02-01 | 0.25 | 0.43 [-0.31, 1.19] | 0.144 | 0.524 | 12.9% | 33.7% | -50.8% | -0.01 | 0.45 | 0.40 | -15.9% | +13.4% | +22.6% | +11.5% | +78.3% | -11.2% |
| `xsmom_12-1m_IV_M` | 2011-02-01 | 0.08 | 0.30 [-0.46, 1.09] | 0.210 | 0.528 | 8.0% | 33.9% | -45.9% | 0.02 | 0.31 | 0.27 | -26.4% | +19.4% | +13.4% | +8.8% | +76.4% | -17.4% |
| `combo50_pair_USL_USO_beta_M+tsmom_ls_multi_M` | 2007-06-01 | 0.54 | 0.36 [-0.33, 1.04] | 0.149 | 0.524 | 7.6% | 13.2% | -16.0% | 0.03 | 0.39 | 0.30 | +24.7% | +8.8% | -0.3% | +6.1% | +8.6% | -0.6% |

Diagnostic composite, 50/50 dollar-neutral USL/USO + monthly multi TSMOM (not in BH): IS Sharpe 0.55, OOS 0.16 [-0.52, 0.88], OOS CAGR 4.8%, 2026 -10.0%.

## Findings

**1. Roll-yield / contango pairs reversed OOS.** All 12 pair sleeves have negative OOS excess Sharpe (-0.31 to -1.23).
- USL/USO dollar-neutral, excess Sharpe by regime: 2008-2019 **0.46**, calendar 2020 **1.21** (+52% in the COVID contango), pre-April-2020 **0.55**, post-April-2020 **-0.46**, OOS 2021-2026 **-0.59**. The in-sample record leaned heavily on 2020.
- Raw USL minus USO spread by year: 2021 -1.9%, 2022 -3.0%, 2023 +3.1%, 2024 -5.7%, 2025 -6.3%, **2026 -26.3%**. In 2026 USO roughly doubled (69.16 -> 136.02) while USL rose about 63% (33.32 -> 54.22), which is front-month backwardation in the oil spike. The dollar-neutral pair lost **-30.9%** in 2026 and had an OOS MaxDD of -41.9%.
- DBC-GSG spread by year: 2022 -5.6%, 2024 -6.1%, 2026 -9.7%. PDBC-GSG is similar.
- The contango filter made things worse, not better: DBC/GSG and PDBC/GSG filtered OOS Sharpe -1.23 and -1.20, with CIs entirely below 0. The filter was on about 50-55% of months and kept buying the spread after contango had already paid.
- Beta-neutral versions lost less (OOS -0.31 to -0.45) but are still negative.

**2. Commodity TSMOM is positive OOS but not significant, and it is inconsistent.**
- Best: monthly 1m L/S TSMOM, OOS Sharpe **0.72 [-0.04, 1.49]**, unadjusted p 0.032, **BH q 0.524**, OOS CAGR 17.6%, MaxDD -19.1%. Its IS Sharpe is only 0.41 [-0.06, 0.86]. The same signal rebalanced weekly drops to OOS 0.25, so the result depends on the rebalance calendar.
- About 40% of its OOS compounded gain comes from 2026 (+41.6%).
- Monthly 6m L/S: IS 0.63 [0.16, 1.11], OOS 0.54 [-0.17, 1.33]. This is the most consistent TSMOM sleeve, and it still fails.
- Long-only TSMOM (no borrow) peaks at weekly 12m, OOS 0.58 [-0.18, 1.34], with IS only 0.18. Long-only sleeves have SPY correlation about 0.2.

**3. Cross-sectional momentum is noisy and concentrated in one year.** The best is 6m inverse-vol, OOS 0.52 [-0.12, 1.18], IS 0.11, OOS vol 37%, MaxDD -50.6%. It made **+75% in 2025** and was flat to negative in 2026. The 3m variants are negative IS and OOS.

**4. Composite.** IS 0.54 [0.04, 0.98], OOS 0.36 [-0.33, 1.04]. The failing pair leg drags the trend leg down.

## Adversarial checks on the top OOS sleeves (no sleeve formally survived; run anyway)

| Check (OOS excess Sharpe) | tsmom_ls_1m_M | tsmom_lo_12m_W | tsmom_ls_6m_M |
|---|---|---|---|
| Primary | 0.72 [-0.04, 1.49] | 0.58 [-0.18, 1.34] | 0.54 [-0.17, 1.33] |
| Drop UNG | 0.74 | 0.61 | 0.58 |
| Drop GLD+SLV | 0.61 | 0.49 | 0.51 |
| Drop UNG+GLD+SLV | 0.63 | 0.53 | 0.56 |
| Drop USO | 0.72 | 0.57 | 0.54 |
| Borrow 0 / 200 / 400 bps/yr | 0.76 / 0.67 / 0.59 | 0.58 / 0.58 / 0.58 | 0.57 / 0.50 / 0.42 |

- No single ETF carries these sleeves. Leave-one-out OOS Sharpe stays between 0.61 and 0.76 for monthly 1m L/S, and between 0.46 and 0.63 for weekly 12m long-only (lowest when CANE is dropped).
- Borrow cost is not the binding constraint. Even at 0 borrow, monthly 1m L/S has CI [-0.06, 1.53].
- The binding problem is statistical power plus IS/OOS and rebalance-frequency instability, not concentration or costs.

## Buy-and-hold reference (adjclose CAGR)

| ETF | IS CAGR | OOS CAGR | OOS excess Sharpe |
|---|---|---|---|
| USO | -17.3% | 26.8% | 0.73 |
| USL | -8.0% | 21.3% | 0.68 |
| UNG | -31.5% | -19.5% | -0.11 |
| GLD | 9.0% | 11.0% | 0.47 |
| DBC | -2.7% | 14.3% | 0.61 |
| GSG | -9.1% | 17.2% | 0.67 |
| SPY | 10.0% | 13.7% | 0.64 |

OOS 2021-2026 was a strong commodity bull market led by energy. Long-only trend captured part of it, but buy-and-hold USO, BNO and UGA did as well or better on raw CAGR, with higher drawdowns.

## Caveats and open questions

- ETF total returns embed each fund's own roll schedule, fees and collateral yield. That is the point of using real ETFs, but it means these results do not directly test futures-curve carry built from contract-level prices. A contract-level curve signal would need futures settlement data, which is not on disk.
- Borrow fees are modeled as flat. Hard-to-borrow spikes in UNG, USO or WEAT are not modeled, but the 0-400 bps sweep shows borrow is not what decides the verdict.
- The 60-day spread filter is only a proxy for contango. It is not an observed futures curve slope.
- Six OOS years is short for Sharpe inference. CIs of roughly +/-0.75 are expected, so a true Sharpe near 0.5 cannot be confirmed on this window alone. Even so, nothing here is close to clearing after multiple-testing correction, and the pairs are clearly negative.

## Verdict

**NO-GO** for commodity ETF roll-yield pairs, cross-commodity TSMOM, cross-sectional commodity momentum and the curve+trend composite as standalone net-of-cost edges on real US-listed ETF returns.
