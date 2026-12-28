# S&P 500 Index Reconstitution Forced-Flow Falsification

**Verdict: NO-GO.** 0 of 31 pre-registered sleeves clear the OOS gate (excess-Sharpe 95% CI > 0 and BH q < 0.05 at 10 bps/side, plus beating SPY with CI > 0 for long-only). Smallest OOS BH q = 0.534. $0 live capital, $0 BigQuery, $0 paid APIs.

Script: research/sp500_reconstitution_falsification.py
Reproduce: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sp500_reconstitution_falsification.py (reads the compact cache in data/spl138/, gitignored).

## Design

- **Events.** Wikipedia "Historical components of the S&P 500" changes table (the "Selected changes" table now lives on that page; the main list page links to it). 365 change rows with effective dates from 2010-02-26 to 2026-12-21. 341 rows have a removed ticker.
- **Sample.** 2010-01-01 to 2026-12-24. In-sample (IS) 2010-2019, held-out out-of-sample (OOS) 2020-2026, sub-period 2023-2026.
- **Removal classification** (from the reason text, with manual overrides where the reason describes the other leg of the change):

| class | rows | treatment |
|---|---:|---|
| market capitalization changes | 130 | non-M&A demotion |
| blank reason, not acquired (THC 2016-04-18, CNX 2016-03-04) | 2 | non-M&A demotion |
| displaced by an unrelated spin-off (e.g. AAP removed when Kenvue was added; FLR, BHF, AN, GNW, JCP, LXK) | 17 | non-M&A demotion (broad set) |
| public float below threshold (SHLD 2012, S 2013) | 2 | non-M&A demotion (broad set) |
| too small after own spin-off (DF 2013) | 1 | non-M&A demotion (broad set) |
| acquired / merged / purchased | 163 | excluded |
| removed in its own spin-off / split (AIV, ARNC, JEF, EQT, WYN, TGNA, AA, CSC, SLM, SLE, ITT, FTI, ATI) | 13 | excluded |
| ticker change / rename / share class | 9 | excluded |
| bankruptcy / FDIC receivership (PCG, FRC, SBNY, SIVB) | 4 | excluded |

  Broad non-M&A deletions: **152**. Strict "Market capitalization changes" set (plus the two blank demotions): **132**. Overrides: PCP and BRCM (blank reason, both acquired in early 2016) -> M&A; HCBK (M&T acquisition) -> M&A; FTI and ATI -> own spin-off; SWN and DV -> displaced demotion; S -> float demotion; ATVI -> M&A.
- **Additions.** 331 additions after dropping ticker-symbol changes/renames and extra share classes. Spin-off additions are kept.
- **Timing.** Changes take effect before the open of the listed effective date T_eff, so index funds trade at the close of T_eff-1. The volume check confirms this (below). Every tradable sleeve enters at the **open of T_eff+1**. Sensitivities: close of T_eff and close of T_eff+1 (event study only). Exit at the open H trading days after entry. Windows before T_eff are diagnostics only.
- **Prices.** Yahoo Finance daily OHLCV with adjusted close. Renamed tickers were recovered from the successor symbol where Yahoo keeps the history: FBHS->FBIN, GPS->GAP, HFC->DINO, ADS->BFH, JDSU->VIAV, FLT->CPAY, RE->EG, WLTW->WTW, KORS->CPRI, DLPH->APTV, DWDP->DD, and SAI->LDOS (old SAIC continued as Leidos). A ticker whose Yahoo history belongs to a different company (e.g. CPWR is now Ocean Thermal Energy, SHLD is an ETF, S is SentinelOne) or starts after the event counts as missing. Benchmarks: SPY, IWM, IJH (MDY downloaded, IJH used as the S&P 400 proxy). T-bills: DGS3MO.
- **Event study.** Abnormal return vs SPY, IWM and IJH; 95% CIs from a bootstrap clustered by effective date (4,000 draws); mean, median, hit rate, mean excluding the top 5 events.
- **Calendar-time portfolios.** Daily, overlapping, equal-weighted, 15% max per name, idle cash in T-bills, 0% rebate on short proceeds. 10 bps/side primary, 20 bps/side stress. Stationary block bootstrap (mean block 21 days, 2,000 draws) for the OOS excess Sharpe over T-bills and the Sharpe difference vs SPY and IWM. BH FDR across the 31 primary sleeves.

Primary sleeves (31): long non-M&A deletions H in {5,10,20,40,60,120} (6); same with pre-effective return < 0 (6) and < -5% (6), where the pre-return is close(T_eff-11) to close(T_eff-1); short additions H in {5,10,20,40,60} (5); dollar-neutral long deletion / short addition H in {5,10,20,40,60,120} (6); long additions H in {20,60} as control (2). The strict market-cap deletion set is reported as a sensitivity and is not in the BH family.

## Survivorship audit for non-M&A deletions

| set | total | kept | coverage |
|---|---:|---:|---:|
| broad non-M&A deletions, full 2010-2026 | 152 | 100 | 65.8% |
| broad non-M&A deletions, IS 2010-2019 | 74 | 31 | 41.9% |
| broad non-M&A deletions, OOS 2020-2026 | 78 | 69 | 88.5% |
| broad non-M&A deletions, 2023-2026 | 50 | 44 | 88.0% |
| strict market-cap deletions, full | 132 | 94 | 71.2% |
| additions, full | 331 | 260 | 78.5% |
| additions, OOS | 126 | 111 | 88.1% |

Of the 52 missing broad deletions, 40 have no Yahoo history, and 12 are ticker reuse or a history that starts after the event. Missing OOS deletions (9): MKTX 2025, QRVO 2024, CMA 2024, SEE 2023, OGN 2023, DISH 2023, LEG 2021, HBI 2021, JWN 2020. Several of these were acquired or taken private after deletion, and Yahoo dropped the history. IS coverage is poor (2011 and 2012 have 0 of 14 kept), so IS event results are survivor-heavy and are not used for the verdict.

Worst-case event-level stress, assigning every missing deletion a -50% or -100% stock return over the holding window (OOS, abnormal vs SPY):

| H | kept mean | with missing at -50% | with missing at -100% |
|---:|---:|---:|---:|
| 5 | -0.92% | -6.74% | -12.66% |
| 10 | -1.34% | -7.22% | -13.14% |
| 20 | -1.72% | -7.59% | -13.52% |
| 40 | +0.04% | -6.15% | -12.07% |
| 60 | -0.63% | -6.87% | -12.87% |
| 120 | +6.69% | -0.90% | -7.15% |

Portfolio-level stress, injecting each missing deletion as a synthetic position that loses 50% or 100% at the end of its holding window (OOS, 10 bps/side):

| H | base Sharpe | missing at -50% | missing at -100% |
|---:|---:|---:|---:|
| 5 | -0.41 | -1.11 | -1.10 |
| 20 | -0.05 | -0.78 | -0.95 |
| 40 | 0.43 | -0.25 | -0.59 |
| 60 | 0.03 | -0.48 | -0.75 |
| 120 | 0.51 | 0.10 | -0.23 |

The survivorship stress makes the deletion results worse, not better. The kept-only sample is the optimistic case, and even that fails.

## Trading-day alignment check

Median volume relative to the median of T_eff-70..T_eff-11:

| offset | -5 | -3 | -2 | -1 | 0 (T_eff) | +1 |
|---|---:|---:|---:|---:|---:|---:|
| non-M&A deletions (n=96) | 1.26 | 1.29 | 1.36 | **13.2** | 1.61 | 1.24 |
| additions (n=244) | 1.35 | 1.78 | 2.26 | **21.2** | 2.39 | 1.77 |

The volume peak falls on T_eff-1 for 94% of deletions and 83% of additions. This confirms that the listed date is the effective date and that the forced flow trades at the close of T_eff-1. Three change rows have effective dates that are not trading days; they are mapped to the next trading day.

Ten random events (relative volume at offsets -3..+2, peak offset):

| side | ticker | Wikipedia date | T_eff-1 | reason | rel. volume -3,-2,-1,0,+1,+2 | peak |
|---|---|---|---|---|---|---|
| deletion | HRB | 2020-09-21 | 2020-09-18 | Market capitalization changes | 1.6, 1.7, 14.3, 2.8, 2.8, 1.6 | -1 |
| deletion | NOV | 2021-09-20 | 2021-09-17 | Market capitalization changes | 1.6, 1.1, 21.7, 1.6, 1.4, 1.3 | -1 |
| deletion | SIG | 2018-03-19 | 2018-03-16 | Market capitalization changes | 15.3, 5.3, 9.6, 2.2, 1.7, 1.9 | -3 |
| deletion | AAP | 2023-08-25 | 2023-08-24 | Kenvue split-off exchange (AAP displaced) | 1.6, 2.7, 8.1, 2.4, 1.1, 0.8 | -1 |
| deletion | TRIP | 2019-12-23 | 2019-12-20 | Market capitalization changes | 1.9, 2.3, 15.6, 2.7, 0.6, 2.2 | -1 |
| addition | SMCI | 2024-03-18 | 2024-03-15 | Market capitalization changes | 1.0, 1.1, 2.9, 2.0, 1.8, 1.3 | -1 |
| addition | AOS | 2017-07-26 | 2017-07-25 | Market capitalization changes | 1.7, 2.2, 44.0, 4.0, 2.3, 2.2 | -1 |
| addition | INCY | 2017-02-28 | 2017-02-27 | Spectra acquired by Enbridge | 1.4, 8.1, 29.2, 3.4, 2.6, 1.7 | -1 |
| addition | KORS | 2013-11-13 | 2013-11-12 | ICE acquired NYSE Euronext | 1.4, 2.4, 14.9, 2.4, 1.3, 1.3 | -1 |
| addition | FSLR | 2022-12-19 | 2022-12-16 | Market capitalization changes | 1.0, 1.0, 8.1, 1.0, 0.8, 0.9 | -1 |

## Pre-effective diagnostic (not tradable)

Abnormal return vs SPY, close to close:

| window | deletions IS | deletions OOS | additions IS | additions OOS |
|---|---:|---:|---:|---:|
| T-20 to T-1 | +3.09% [-2.47, +11.83] | -1.51% [-4.21, +0.62] | +1.48% [+0.37, +2.67] | **+8.00% [+4.95, +11.11]** |
| T-10 to T-1 | +3.29% | -1.90% [-3.77, +0.06] | +0.00% | +4.13% [+2.44, +5.91] |
| T-5 to T-1 | +0.92% | -0.56% | +0.12% | +2.08% [+0.59, +3.60] |
| T-1 to T | +0.10% | -0.42% | +0.01% | +0.30% |

In OOS, additions ran up about 8% vs SPY over the 20 sessions before the effective date, which fits announcement-to-effective buying. Deletions drifted down about 1.5-1.9%. Announcement dates were not verified event by event, so none of this is treated as a tradable signal.

## Event study, entry at T_eff+1 open (abnormal vs SPY)

| sleeve | period | H | n | mean | 95% CI | median | hit | ex-top-5 mean |
|---|---|---:|---:|---:|---|---:|---:|---:|
| long non-M&A deletions | IS | 5 | 31 | +1.00% | [-0.35, +2.23] | +1.59% | 61% | +0.07% |
| long non-M&A deletions | IS | 10 | 31 | +1.36% | [-0.86, +3.67] | +1.31% | 55% | -0.35% |
| long non-M&A deletions | OOS | 5 | 67 | -0.92% | [-2.40, +0.47] | -0.59% | 49% | -1.68% |
| long non-M&A deletions | OOS | 10 | 67 | -1.34% | [-3.65, +1.16] | -1.93% | 40% | -3.08% |
| long non-M&A deletions | OOS | 20 | 67 | -1.72% | [-4.95, +1.40] | -2.48% | 45% | -3.48% |
| long non-M&A deletions | OOS | 40 | 67 | +0.04% | [-4.72, +5.07] | -1.29% | 46% | -2.97% |
| long non-M&A deletions | OOS | 60 | 66 | -0.63% | [-6.66, +6.72] | -4.27% | 38% | -5.61% |
| long non-M&A deletions | OOS | 120 | 63 | +6.69% | [-5.45, +22.02] | +2.17% | 52% | -1.91% |
| long non-M&A deletions | 2023-26 | 10 | 42 | -2.37% | [-4.50, -0.35] | -1.79% | 40% | -3.74% |
| long non-M&A deletions | 2023-26 | 120 | 38 | -1.29% | [-11.59, +8.53] | -0.92% | 50% | -8.93% |
| short additions (sign flipped) | IS | 5 | 149 | +0.74% | [+0.14, +1.36] | +0.21% | 55% | +0.37% |
| short additions (sign flipped) | OOS | 5 | 109 | +0.53% | [-0.96, +2.03] | +0.43% | 54% | -0.31% |
| short additions (sign flipped) | OOS | 20 | 107 | +1.51% | [-0.84, +3.94] | +1.60% | 56% | +0.11% |
| short additions (sign flipped) | OOS | 60 | 105 | -1.88% | [-7.53, +3.08] | +0.63% | 52% | -4.17% |

Vs IWM the deletion numbers are similar: OOS H5 -0.71%, H20 -2.05%, H120 +6.75% [-3.18, +17.49].

Entry sensitivities for OOS deletions vs SPY: from the T_eff close, H5 -0.69%, H20 -1.32%, H120 +6.95% [-5.24, +22.45]; from the T_eff+1 close, H5 -1.08%, H120 +7.22% [-5.34, +22.24]. No entry timing rescues the short-horizon rebound.

Paired long deletion minus addition (abnormal vs SPY): IS H5 +1.74% [+0.30, +3.19], but OOS H5 -0.40% [-2.64, +1.60], H20 -0.21%, H60 -2.51%, H120 +1.85% [-16.98, +19.49]. The IS pair effect does not carry into OOS.

The OOS H120 deletion mean of +6.7% comes from a few names: the median is +2.2%, the mean excluding the top 5 is -1.9%, and the CI is wide.

## Calendar-time portfolios, OOS 2020-2026, 10 bps/side

Benchmarks OOS: SPY Sharpe 0.62 (CAGR 14.3%), IWM Sharpe 0.33 (CAGR 8.5%), IJH Sharpe 0.40, T-bills CAGR 3.0%.

| sleeve | Sharpe excess [95% CI] | diff vs SPY [CI] | diff vs IWM [CI] | CAGR | avg gross exposure | BH q | 20 bps Sharpe | 2023-26 Sharpe |
|---|---|---|---|---:|---:|---:|---:|---:|
| LDEL H5 | -0.41 [-0.96, +0.17] | -1.03 [-1.87, -0.24] | -0.74 [-1.65, +0.11] | 1.2% | 0.03 | 0.956 | -0.49 | -0.40 |
| LDEL H10 | -0.32 [-1.01, +0.46] | -0.94 [-1.80, -0.12] | -0.65 [-1.49, +0.15] | 0.8% | 0.06 | 0.956 | -0.37 | -0.76 |
| LDEL H20 | -0.05 [-0.72, +0.66] | -0.67 [-1.62, +0.11] | -0.39 [-1.24, +0.38] | 2.1% | 0.12 | 0.956 | -0.10 | -0.35 |
| LDEL H40 | 0.43 [-0.24, +1.12] | -0.19 [-1.01, +0.53] | 0.10 [-0.63, +0.78] | 8.1% | 0.24 | 0.654 | 0.40 | 0.16 |
| LDEL H60 | 0.03 [-0.77, +0.86] | -0.59 [-1.30, +0.09] | -0.30 [-0.91, +0.28] | 2.0% | 0.36 | 0.956 | -0.00 | 0.01 |
| LDEL H120 | 0.51 [-0.22, +1.24] | -0.11 [-0.78, +0.50] | 0.18 [-0.38, +0.70] | 14.0% | 0.68 | 0.654 | 0.49 | 0.33 |
| LDEL pre<0 H120 | 0.60 [-0.09, +1.32] | -0.02 [-0.71, +0.62] | 0.27 [-0.31, +0.83] | 12.9% | 0.36 | 0.609 | 0.58 | 0.52 |
| LDEL pre<-5% H40 | 0.54 [-0.17, +1.14] | -0.08 [-1.00, +0.65] | 0.21 [-0.62, +0.90] | 6.4% | 0.06 | 0.534 | 0.52 | 0.05 |
| LDEL pre<-5% H120 | 0.67 [-0.01, +1.36] | 0.05 [-0.77, +0.74] | 0.34 [-0.39, +1.02] | 10.4% | 0.19 | 0.534 | 0.65 | 0.30 |
| PAIR H5 | -0.30 [-1.11, +0.35] | -0.92 [-1.97, -0.10] | -0.63 [-1.73, +0.21] | 1.4% | 0.05 | 0.956 | -0.42 | -0.51 |
| PAIR H20 | -0.16 [-0.84, +0.50] | -0.78 [-1.84, +0.07] | -0.50 [-1.51, +0.35] | 0.9% | 0.21 | 0.956 | -0.25 | -0.13 |
| PAIR H60 | -0.54 [-1.25, +0.12] | -1.16 [-2.07, -0.35] | -0.87 [-1.73, -0.09] | -8.5% | 0.67 | 0.956 | -0.62 | -0.70 |
| PAIR H120 | -0.07 [-0.82, +0.59] | -0.69 [-1.70, +0.15] | -0.40 [-1.34, +0.40] | -3.8% | 1.35 | 0.956 | -0.14 | -0.30 |
| SADD H5 | 0.11 [-0.58, +0.65] | -0.51 [-1.60, +0.37] | -0.22 [-1.30, +0.67] | 3.5% | 0.05 | 0.956 | 0.02 | -0.17 |
| SADD H20 | -0.23 [-0.96, +0.45] | -0.85 [-2.11, +0.18] | -0.56 [-1.84, +0.50] | -0.3% | 0.19 | 0.956 | -0.29 | -0.05 |
| SADD H60 | -0.51 [-1.27, +0.14] | -1.13 [-2.47, -0.02] | -0.84 [-2.17, +0.28] | -11.8% | 0.57 | 0.956 | -0.56 | -0.67 |
| LADD H20 (control) | 0.06 [-0.62, +0.78] | -0.56 [-1.35, +0.18] | -0.27 [-1.03, +0.45] | 3.1% | 0.19 | 0.956 | 0.01 | -0.13 |
| LADD H60 (control) | 0.36 [-0.28, +1.08] | -0.26 [-0.90, +0.31] | 0.03 [-0.60, +0.61] | 9.1% | 0.57 | 0.719 | 0.33 | 0.48 |

The strict market-cap deletion set is close to the broad set (OOS Sharpe H5 -0.44, H40 0.48, H120 0.51).

Year by year, OOS, 10 bps/side, total return:

| sleeve | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LDEL H120 | +34.6% | +15.3% | +10.0% | +3.3% | +16.1% | -14.7% | +43.1% |
| LDEL pre<-5% H120 | +26.6% | +10.4% | +8.5% | -4.0% | +10.0% | +6.8% | +16.7% |
| LDEL H40 | +22.9% | +0.8% | +10.4% | +1.1% | +7.3% | -7.6% | +25.7% |
| SPY | +18.3% | +28.7% | -18.2% | +26.2% | +24.9% | +17.7% | +9.8% |
| IWM | +20.0% | +14.5% | -20.5% | +16.8% | +11.4% | +12.7% | +10.1% |

Turnover (one-way per year, OOS): LDEL H120 3.5, LDEL pre<-5% H120 1.1, PAIR H120 10.4. Break-even cost per side is not meaningful for sleeves with low exposure, because idle cash earns T-bills. For LDEL H120 it is 207 bps, but its Sharpe CI still includes 0 and it trails SPY.

Concentration: for LDEL H120 the top 5 names (COTY, KSS, CPRI, CNX, SIG) contribute 38% of gross P&L. For LDEL pre<-5% H120 the top 5 contribute 62%.

## Interpretation

- The flagship post-effective deletion rebound is absent OOS. At H5-H20, kept deletions underperform SPY by 0.9-1.7% on average, with negative medians. The IS hint (+1.0% to +1.4% at H5-H10, 31 survivor events) did not repeat.
- The only positive deletion numbers are at H120, and they are concentrated in a few names, have CIs spanning zero, trail SPY, and turn negative once missing deletions are penalized.
- Additions did underperform slightly after the effective date in OOS at H5-H20 (short-addition event means +0.5% to +1.5%), but not significantly, and the short-addition portfolios lose money at longer holds. The long-addition control is not better than SPY.
- The paired long-deletion/short-addition book is negative OOS at every horizon.

## Limitations

- Deletion coverage is 65.8% overall and only 41.9% in IS. Yahoo drops most delisted, acquired, and bankrupt names, especially before 2017. The worst-case stresses bound this, and they make results worse.
- Announcement dates were not verified per event, so no pre-effective sleeve was traded.
- Execution is modeled at the daily open or close plus a fixed bps cost. No opening-auction imbalance data.
- Short borrow fees beyond the 0% rebate are not modeled. That would only hurt the short-addition and paired sleeves.

## Verdict

**NO-GO.** 0/31 primary sleeves pass. No sleeve has an OOS excess-Sharpe CI above 0 (best lower bound -0.01, LDEL pre<-5% H120), the smallest BH q is 0.534, and no long-only sleeve beats SPY with CI > 0.
