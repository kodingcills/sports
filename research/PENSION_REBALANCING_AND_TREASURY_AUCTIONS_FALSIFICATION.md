# Pension/Target-Date Month-End Rebalancing and Treasury 10Y/30Y Auction Cycle: Falsification

**Verdict: NO-GO.** 0 of 424 pre-registered primary sleeves pass the held-out gate. 19 have an OOS (2020-2026) excess-Sharpe 95% CI above 0 at 5 bps/side, but the smallest Benjamini-Hochberg q across the 424 is 0.353 (0.874 at 10 bps/side). No sleeve beats SPY buy-and-hold with a Sharpe-difference CI above 0.

Script: `research/pension_rebalancing_and_treasury_auctions_falsification.py`. $0 live capital, $0 BigQuery, $0 paid APIs. `src/` untouched.

## Data

- ETF daily OHLCV already cached: SPY, TLT, IEF, AGG from `data/spl130/`; QQQ from `data/spl117/yahoo_QQQ.json.gz` plus `data/spl139/yahoo_QQQ_early.json`. Adjusted opens and closes (adjclose/close factor). DGS3MO T-bill yield from `data/spl125/`.
- QQQ cache starts **2008-01-02**, so QQQ-vs-TLT sleeves start in 2008 (in-sample 2008-2019). AGG starts 2003-09-29. No new price downloads.
- Treasury auctions: official Fiscal Data `auctions_query`, compacted to `data/spl144/auctions_10y_30y.json` (210 KB). 573 rows of 10Y/30Y securities including reopenings (9-Year 10/11-Month, 29-Year 10/11-Month); **476 nominal** auctions kept after dropping TIPS (`inflation_index_security = Yes`): 261 10-Year, 215 30-Year, 2003-02-12 to 2026-10-08. OOS: 82 10Y + 82 30Y = 164; refunding months (Feb/May/Aug/Nov): 54 OOS.
- **Auction-day field check.** `auction_date` is the auction day. `issue_date` equals `record_date` and falls 1-10 days after `auction_date`. Median TLT volume relative to its trailing 60-day median, by offset from the candidate field (offsets -5..+5):
  - `auction_date`: 1.13, 1.15, 1.01, 0.92, 0.97, **1.09**, 1.08, 0.92, 0.92, 1.02, 1.08. Range ratio peaks at the auction day (1.09), and higher still for 30Y auctions alone (TLT 1.20).
  - `issue_date`: 0.95 to 1.05, no spike at offset 0 (1.02).
  - All 476 auction dates fall on trading days. 10 random auctions are listed in `results` output; most show relative volume above 1 on the auction day or the day after.
- Sample: 2003-01-01 to 2026-12-24. In-sample 2003-2019, held-out OOS 2020-2026, sub-period 2023-2026. December 2026 is incomplete (data ends 2026-12-24), so it is not treated as a month-end.
- Benchmarks, excess Sharpe over T-bills: SPY OOS 0.62 (15.4%/yr), TLT OOS -0.38 (-3.2%/yr); SPY 2023-26 0.93; SPY IS 0.55, TLT IS 0.42.

## Design

Execution uses open/close segments (close-to-open, open-to-close). Idle cash earns DGS3MO. Costs are charged per side per leg: **5 bps/side primary, 10 bps/side stress**. Short legs get collateral T-bill interest and **0% short rebate**. A dollar-neutral L/S book earns r_long - r_short while on.

**Family 1 (352 primary sleeves).** Pairs: SPY-TLT, SPY-IEF, SPY-AGG, QQQ-TLT. Signal at the close K trading days before month-end, K in {5, 4, 3}. MTD spread = stock minus bond return from the prior month-end close through the signal close; quarter-end sleeves use the QTD spread from the prior quarter-end close. Thresholds 0%, 2%, 4%, 6%. Primary entry at the next open, exit at the month-end close. Sensitivities (not in the FDR family): signal-close entry, and exit at the month-end+1 open.
- L/S rebalancing: long bond / short stock when spread > +thr; long stock / short bond when spread < -thr. All month-ends and quarter-ends only.
- Long-only switching: hold the bond or the stock as above, T-bills otherwise.
- Momentum control: the opposite sign of the L/S rebalancing trade.
- New-month reversal: signal is the completed month's stock-minus-bond return at the month-end close; trade the reversal (long stock / short bond after stocks beat bonds) from the next open through the close of the 3rd trading day of the new month. L/S and long-only.

**Family 2 (72 primary sleeves).** TLT and IEF; sets: 10Y, 30Y, combined 10Y+30Y, refunding months.
- Post-auction rebound, long-only: primary entry T+1 open, hold H in {1, 3, 5, 10} to the T+H close. Sensitivity: entry at the T close.
- Pre-auction concession, short-only: T-5 or T-3 open to T open or T close.
- Full cycle: short T-5 open to T close, then long T+1 open to T+5 close (sensitivity: long from T close).
- Overlapping windows in combined sets are netted, not dropped.

**Statistics.** Stationary block bootstrap (block 10 trading days, 2,000 draws) for OOS excess Sharpe over T-bills and Sharpe differences vs SPY and TLT. Event-clustered bootstrap (4,000 draws) on per-event net returns. BH FDR across all 424 primary sleeves on the one-sided OOS bootstrap p-value for Sharpe > 0, separately at 5 and 10 bps/side.

## Results

| Sleeve | IS Sharpe | OOS Sharpe [95% CI] | OOS BH q | 2023-26 Sharpe | OOS diff vs SPY [CI] | OOS events | OOS event bps [CI] | ex-top-3 OOS Sharpe | BE bps/side OOS | 10bp OOS Sharpe | sides/yr | MaxDD OOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `F1_LS_SPY-TLT_Mend_K5_thr0` | 0.37 | 0.21 [-0.49, 0.86] | 0.994 | -0.30 | -0.41 [-1.51, 0.60] | 83 | 23.3 [-35.6, 85.8] | -0.13 | 9.5 | -0.02 | 48.0 | -14.8% |
| `F1_LS_SPY-TLT_Mend_K5_thr4` | 0.50 | 0.42 [-0.19, 1.05] | 0.745 | 0.61 | -0.19 [-1.18, 0.76] | 32 | 70.1 [-19.0, 152.4] | 0.15 | 21.2 | 0.29 | 18.7 | -9.9% |
| `F1_LS_SPY-IEF_Mend_K5_thr0` | 0.41 | -0.13 [-0.85, 0.58] | 1.000 | -0.73 | -0.74 [-1.88, 0.37] | 83 | -4.2 [-52.2, 48.0] | -0.48 | 2.7 | -0.40 | 48.0 | -12.2% |
| `F1_LS_SPY-AGG_Mend_K5_thr0` | 0.38 | -0.15 [-0.86, 0.56] | 1.000 | -0.75 | -0.76 [-1.90, 0.35] | 83 | -5.2 [-51.5, 42.7] | -0.49 | 2.5 | -0.44 | 48.0 | -11.6% |
| `F1_LS_QQQ-TLT_Mend_K5_thr0` | 0.25 | -0.01 [-0.67, 0.62] | 1.000 | -0.72 | -0.63 [-1.68, 0.37] | 83 | 3.3 [-66.8, 72.1] | -0.32 | 4.6 | -0.21 | 48.0 | -23.6% |
| `F1_LS_SPY-TLT_Qend_K5_thr0` | 0.10 | -0.68 [-1.50, -0.08] | 1.000 | -0.98 | -1.30 [-2.37, -0.37] | 27 | -100.3 [-184.1, -12.7] | -1.16 | -20.8 | -0.81 | 15.8 | -18.2% |
| `F1_LS_SPY-TLT_Qend_K5_thr4` | 0.18 | -0.71 [-1.61, -0.08] | 1.000 | -1.25 | -1.32 [-2.47, -0.41] | 20 | -126.1 [-232.9, -12.6] | -1.36 | -27.0 | -0.81 | 11.8 | -16.6% |
| `F1_LO_SPY-IEF_Mend_K5_thr4` | 0.53 | 0.93 [0.40, 1.53] | 0.353 | 1.21 | 0.32 [-0.55, 1.17] | 24 | 118.1 [45.3, 195.9] | 0.67 | 61.8 | 0.85 | 6.9 | -3.3% |
| `F1_LO_QQQ-TLT_Mend_K5_thr4` | 0.64 | 0.85 [0.26, 1.46] | 0.353 | 0.73 | 0.24 [-0.70, 1.10] | 38 | 105.3 [33.7, 181.2] | 0.49 | 54.9 | 0.77 | 11.1 | -8.4% |
| `F1_LO_SPY-TLT_Mend_K5_thr2` | 0.81 | 0.69 [0.08, 1.25] | 0.353 | 0.61 | 0.07 [-0.86, 0.93] | 58 | 57.6 [10.8, 103.7] | 0.44 | 31.2 | 0.56 | 16.8 | -6.5% |
| `F1_LO_SPY-TLT_Qend_K5_thr0` | 0.26 | -0.37 [-1.10, 0.25] | 1.000 | -0.62 | -0.99 [-2.01, -0.11] | 27 | -41.9 [-113.2, 33.7] | -0.86 | -17.7 | -0.45 | 7.9 | -8.9% |
| `F1_MOM_SPY-TLT_Mend_K5_thr0` | -0.83 | -0.79 [-1.44, -0.12] | 1.000 | -0.62 | -1.40 [-2.26, -0.57] | 83 | -63.2 [-122.3, -3.8] | -1.01 | -12.2 | -1.01 | 48.0 | -42.3% |
| `F1_MOM_QQQ-TLT_Qend_K5_thr6` | -0.29 | 0.65 [0.05, 1.37] | 0.511 | 0.87 | 0.03 [-0.88, 1.02] | 19 | 148.8 [24.5, 280.4] | 0.23 | 39.4 | 0.55 | 11.2 | -9.7% |
| `F1_REV_LS_SPY-TLT_Mend_thr0` | -0.19 | 0.27 [-0.44, 1.00] | 0.919 | 0.72 | -0.35 [-1.30, 0.57] | 83 | 25.1 [-28.1, 79.6] | -0.05 | 10.0 | -0.00 | 48.2 | -13.3% |
| `F1_REV_LO_SPY-TLT_Mend_thr0` | -0.25 | 0.54 [-0.19, 1.32] | 0.745 | 1.00 | -0.07 [-0.96, 0.82] | 83 | 29.1 [-8.2, 64.8] | 0.26 | 17.8 | 0.33 | 24.1 | -8.2% |
| `F2_POST_TLT_10Y_T1_open_H5` | 0.34 | -0.43 [-1.03, 0.25] | 1.000 | -0.35 | -1.04 [-1.92, -0.22] | 82 | -24.9 [-78.8, 24.7] | -0.69 | -10.1 | -0.57 | 23.5 | -24.2% |
| `F2_POST_TLT_30Y_T1_open_H5` | 0.21 | -0.63 [-1.21, -0.04] | 1.000 | -0.74 | -1.24 [-2.20, -0.36] | 82 | -36.7 [-78.6, 2.3] | -0.84 | -15.7 | -0.78 | 23.5 | -29.1% |
| `F2_POST_TLT_10Y30Y_T1_open_H5` | 0.43 | -0.47 [-1.07, 0.19] | 1.000 | -0.60 | -1.08 [-1.98, -0.24] | 164 | -30.8 [-62.7, 0.8] | -0.71 | -12.7 | -0.60 | 23.5 | -28.1% |
| `F2_POST_IEF_10Y30Y_T1_open_H5` | 0.15 | -0.83 [-1.45, -0.18] | 1.000 | -0.83 | -1.44 [-2.36, -0.55] | 164 | -22.9 [-37.4, -7.5] | -1.10 | -9.2 | -1.11 | 23.5 | -15.6% |
| `F2_POST_TLT_Refunding_T1_open_H5` | 0.47 | -0.36 [-1.11, 0.39] | 1.000 | -0.78 | -0.97 [-2.00, 0.06] | 54 | -35.4 [-84.5, 16.9] | -0.60 | -14.7 | -0.44 | 7.8 | -10.8% |
| `F2_PRESHORT_TLT_10Y_Tm3_open_T_close` | -0.16 | 0.65 [-0.02, 1.30] | 0.511 | 0.32 | 0.04 [-1.07, 1.00] | 82 | 41.4 [3.9, 79.8] | 0.38 | 22.9 | 0.47 | 23.5 | -10.0% |
| `F2_PRESHORT_TLT_10Y30Y_Tm5_open_T_close` | 0.19 | 0.12 [-0.50, 0.76] | 1.000 | -0.24 | -0.50 [-1.52, 0.45] | 164 | 26.5 [-4.0, 57.9] | -0.11 | 9.9 | -0.00 | 23.4 | -16.7% |
| `F2_PRESHORT_IEF_10Y30Y_Tm5_open_T_close` | -0.45 | -0.24 [-0.90, 0.44] | 1.000 | -0.79 | -0.85 [-1.92, 0.12] | 164 | 4.7 [-10.1, 19.9] | -0.42 | 0.8 | -0.51 | 23.4 | -8.7% |
| `F2_CYCLE_TLT_10Y30Y_shortTm5open-Tclose_longT1_open-T5close` | 0.46 | -0.24 [-0.84, 0.43] | 1.000 | -0.60 | -0.85 [-1.80, 0.03] | 164 | -4.5 [-47.7, 38.9] | -0.37 | -1.2 | -0.43 | 47.0 | -30.8% |
| `F2_CYCLE_IEF_10Y30Y_shortTm5open-Tclose_longT1_open-T5close` | -0.23 | -0.76 [-1.38, -0.11] | 1.000 | -1.19 | -1.38 [-2.38, -0.50] | 164 | -18.3 [-37.9, 1.5] | -0.97 | -4.0 | -1.18 | 47.0 | -19.0% |

Sharpe = excess over T-bills. BE = break-even cost per side where mean OOS excess return is zero.

### By family (primary sleeves, 5 bps/side, OOS)

| Group | Sleeves | Median IS Sharpe | Median OOS Sharpe | OOS CI > 0 |
|---|---|---|---|---|
| F1 L/S rebalancing | 96 | 0.20 | -0.24 | 0 |
| F1 long-only switching | 96 | 0.34 | 0.05 | 16 |
| F1 momentum control | 96 | -0.46 | -0.17 | 2 |
| F1 new-month reversal L/S | 32 | -0.15 | -0.07 | 0 |
| F1 new-month reversal long-only | 32 | 0.04 | -0.03 | 0 |
| F2 post-auction long | 32 | 0.12 | -0.65 | 0 |
| F2 pre-auction short | 32 | -0.28 | 0.16 | 1 |
| F2 full cycle | 8 | 0.02 | -0.39 | 0 |

### Year by year, OOS (total return / excess Sharpe, 5 bps/side)

- `F1_LO_SPY-IEF_Mend_K5_thr4`: 2020 +8.8% / 1.04; 2021 -0.2% / -0.12; 2022 +11.6% / 1.46; 2023 +8.1% / 0.96; 2024 +7.3% / 1.36; 2025 +9.2% / 2.19; 2026 +5.0% / 0.54. About 7%/yr, invested 7% of days.
- `F1_LS_SPY-TLT_Mend_K5_thr0`: 2020 +5.8%; 2021 +2.0%; 2022 +17.3%; 2023 +2.1%; 2024 +18.9%; 2025 -2.8%; 2026 -7.4%.
- `F2_PRESHORT_TLT_10Y_Tm3_open_T_close`: 2020 +18.4%; 2021 -0.4%; 2022 +7.7%; 2023 -7.1%; 2024 +12.1%; 2025 +14.4%; 2026 +7.9%.
- `F2_POST_TLT_10Y30Y_T1_open_H5`: 2020 +5.9%; 2021 -3.6%; 2022 -12.3%; 2023 -6.2%; 2024 -3.3%; 2025 +2.7%; 2026 +7.8%.

### Why the long-only sleeves with CI > 0 are not an edge

- 16 of the 19 CI > 0 sleeves are long-only month-end switchers. Their Sharpe is high because they sit in T-bills about 85-95% of the time, so volatility is tiny; annual return is only about 5-9%/yr versus SPY 15.4%/yr. Best: `F1_LO_SPY-IEF_Mend_K5_thr4`, OOS Sharpe 0.93 [0.40, 1.53], but diff vs SPY +0.32 [-0.55, 1.17], BH q 0.353.
- Window diagnostic, OOS, same entry-to-month-end windows: unconditional SPY +41.2 bps, unconditional IEF +23.0 bps. When the rule held SPY (9 windows) SPY made +295 bps; when it held IEF (15 windows) IEF made +27.8 bps. So the gain is concentrated in a handful of equity windows after bonds had outperformed, not a stable bond bid.
- Quarter-end long-only sleeves, where pension rebalancing should be strongest, are negative OOS (e.g. SPY-TLT Qend K5 thr0: -0.37, diff vs SPY -0.99 [-2.01, -0.11]).
- The dollar-neutral L/S version, which isolates the stock-bond relative move, has no OOS CI > 0 (median -0.24). It was positive in-sample (SPY-TLT K5 thr0: event +39.9 bps [1.4, 79.0]) and faded OOS (+23.3 bps [-35.6, 85.8]); ex-top-3 events -5.6 bps.
- The momentum control loses at month-ends (SPY-TLT K5 thr0: -0.79 OOS), consistent with some month-end reversal in-sample, but the reversal is not tradable net of costs OOS. The two momentum sleeves with OOS CI > 0 are quarter-end QQQ-TLT, negative in-sample (-0.26, -0.29), q 0.51.
- New-month reversal: no CI > 0; in-sample negative for L/S.

### Auction-cycle event sanity check (close-to-close, event-clustered 95% CI)

| Asset / period | Pre (T-5 close to T-1 close) | Auction day | Post (T close to T+5 close) | Non-window day mean |
|---|---|---|---|---|
| TLT IS | -15.8 bps [-34.5, 2.8] | -7.0 | +33.6 bps [13.1, 53.8] | +4.3 bps/day |
| TLT OOS | -39.3 bps [-66.8, -12.9] | -0.6 | -22.6 bps [-55.4, 9.7] | +4.0 bps/day |
| IEF IS | +0.6 bps [-8.4, 9.5] | -0.0 | +15.5 bps [5.8, 24.7] | +2.1 bps/day |
| IEF OOS | -18.1 bps [-30.2, -6.8] | +1.7 | -10.1 bps [-25.6, 5.5] | +2.8 bps/day |

The Lou-Yan-Zhang pattern (concession before, rebound after) shows up in-sample for the post-auction leg, but OOS the post-auction window is negative: bonds kept falling after auctions in 2020-2026. The pre-auction decline is present OOS, and the best pre-auction short (TLT, 10Y, T-3 open to T close) has OOS Sharpe 0.65 [-0.02, 1.30], negative in-sample (-0.16), q 0.51, and 2023-26 Sharpe 0.32. Not tradable evidence.

Sensitivities (968 non-primary variants: close entries, month-end+1 exits, T-close post entries): 90 have OOS CI > 0, none has a Sharpe-difference vs SPY CI > 0. They are not part of the FDR family.

## Caveats

- Daily bars cannot isolate the 13:00 ET auction time; T close is the first close after the auction and T open is before it.
- QQQ history starts 2008; AGG starts 2003-09.
- Pension rebalancing is proxied by ETF prices; actual fund rebalance calendars and sizes are not observed.
- Ex-top-3 replaces the affected days with T-bills at day level.
- Short borrow fees beyond the 0% rebate, and taxes, are not modeled.

## Disk

`data/spl144/` holds the compacted auction JSON (210 KB). Full results JSON is regenerated by the script and removed afterwards to stay under 1 MB.
