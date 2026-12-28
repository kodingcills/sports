# Polymarket Systematic NO-Bias and Pre-Close Tail Favorite-Longshot Bias Falsification

**Verdict: NO-GO**

Buying NO on non-sports Polymarket markets priced as longshots, and buying pre-close tail favorites, does **not** show a verified net-of-friction edge. On a stratified sample of **1,760 resolved binary Yes/No markets** (volume >= $10k; 1,460 non-sports across 2024, 2025 and 2026 plus a 300-market sports diagnostic) drawn from **172,245** cataloged resolved binary markets, the broad systematic NO-bias sleeves lose money after a 1c half-spread: non-sports NO on `p_yes in [0.05, 0.50]` is **-5.61c/share** at T-7d, **-1.84c** at T-48h and **-3.62c** at T-24h in held-out 2026, and every event-clustered 95% CI includes zero or is negative. Twelve of 78 sleeves have an OOS event-clustered CI above zero at 1c (BH `q = 0.003`), but **every one of them had a 100% hit rate in the OOS sample**. A bootstrap cannot generate a loss that never occurred, so those intervals only describe the win margin (about `1 - cost`) and say nothing about loss frequency. Tested against the market's own prices, none of those sleeves won more often than the price implied by a margin that survives multiple testing: the best non-sports case, buying NO at T-48h when `p_yes in [0.02, 0.10]`, went 58/58 in 2026 (54.8 expected if prices were fair, simulation `p = 0.037` before multiplicity), but the same sleeve went 142/151 in 2024-2025 against 143.7 expected and lost **-1.12c/share** at 1c. Pooled 2024-2026 it is 200 wins vs 198.5 expected (`p = 0.39`).

---

## 1. Data, sample and execution assumptions

- **Universe:** resolved binary `Yes`/`No` markets with `volumeNum >= $10,000` and a decisive final outcome, `closedTime` from 2024-01-01 through 2026-12-27. Catalog sources already on disk plus two gap fills: the 2024-2026-01 catalog (57,702 markets), the 2026 targeted event-window pull (98,312), a backward `closedTime` walk covering 2026-11-19..2026-12-27 (12,686) and a parallel event-`endDate` window pull that filled 2026-11-01..2026-11-23 (7,978). After deduplication by `market_id`: **172,245** markets. Every month of 2024-03..2026-12 is represented; non-sports counts by close month run from 33 (2024-03) to 10,414 (2026-04), with 4,575 / 5,483 / 3,674 in 2026-10 / 2026-11 / 2026-12.
- **Sample (seed 135):** stratified by non-sports vs sports and close year, allocated proportionally by category within each stratum: non-sports 2024 = 420, 2025 = 480, 2026 = 560; sports 60 / 110 / 130. Total **1,760**. Because 2024 is oversampled relative to 2026, every mean, CI and ROI below is weighted by the inverse sampling fraction of its category-year cell (`N_cell / n_cell`). Unweighted means are stored in `results.json` and are close to the weighted ones for the broad sleeves.
- **Prices:** `data-api.polymarket.com/v2/prices-history` on the Yes token (`clob.polymarket.com/prices-history` is retired, HTTP 410). One window per market, `[T_resolve - 10d, min(closedTime + 60s, T_resolve + 1d)]`, inside the API's 15-day explicit-window cap. `outcomePrices` is used only as the final Yes/No label.
- **Resolution anchor:** `T_resolve = min(closedTime, umaEndDate, endDate)`. Entries are `T_resolve - 7d`, `- 48h`, `- 24h`, `- 6h`.
- **No post-resolution leakage:** the settlement point (`resolution_seconds == 0`, the on-chain payout) is dropped. Bucket timestamps are bucket starts, so a bucket is treated as observable only at `timestamp + max(resolution_seconds, median bucket spacing)`; the last bucket observable at or before the entry time is used. A quote whose observation window ends more than 36h before entry is treated as missing. Checked observations: **5,080**, violations: **0**.
- **Already decided:** an entry with `p_yes < 0.01` or `> 0.99` is excluded from every sleeve.
- **Friction:** half-spread added to the purchase price: 0c diagnostic, **1c primary**, 2c and 3c stress. Buy NO costs `1 - p_yes + h`; buy YES costs `p_yes + h`. Break-even half-spread is the gross edge per share in cents. Polymarket taker fees, where enabled on a market, are not modeled separately; they would reduce every net number.
- **Returns:** cents per share; ROI on capital risked (PnL / cost per share); capital-weighted annualized return on locked capital (`sum PnL / sum(cost x hold days) x 365`), with hold days equal to the horizon; and excess ROI over T-bills at 4.5%/yr over the lock.
- **Inference:** 2,000-draw bootstrap clustered by `event_id` and, separately, by close month; one-sided event-clustered p-values; Benjamini-Hochberg across all 78 sleeves. IS = close year 2024-2025, held-out OOS = 2026.
- **Cost:** $0 live capital, $0 BigQuery, $0 paid APIs. Public Gamma and Data API v2 only.

Pre-close price coverage over the 1,760 sampled markets (41 had no usable history at all):

| Horizon | Markets with a usable pre-close price | Of which already decided (<0.01 or >0.99) |
| :--- | ---: | ---: |
| T-7d | 681 | 143 |
| T-48h | 1309 | 291 |
| T-24h | 1505 | 393 |
| T-6h | 1585 | 499 |

T-7d coverage is low because many markets (daily crypto thresholds, weather, short-dated politics) open less than a week before they resolve. Most histories are served at 12-hour spacing (1,370 markets), 139 at 3-hour and 146 at 30-minute spacing, so a T-6h price on older markets is typically a quote from 6-18h before resolution. That is conservative on leakage but coarse.

### Sanity check: 10 random resolved markets (seed 7)

Historical Yes prices are shown with the end of the observation window used, which is always at or before the entry time. Settlement points (`resolution_seconds == 0`) were dropped before any price was selected.

| Question | closedTime (UTC) | T_resolve (UTC) | Outcome | Yes T-7d | Yes T-48h | Yes T-24h | Yes T-6h | Observation-window end T-48h / T-24h / T-6h |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| Will Kamala lead in RCP by 1-1.4 on Sept 27? | 2024-09-27 19:29 | 2024-09-27 12:00 | No | 0.054 | 0.031 | 0.026 | 0.024 | 2024-09-25 12:00 / 2024-09-26 12:00 / 2024-09-27 00:00 |
| Will Trump nominate Thomas Massie for Agriculture Secretary? | 2024-11-24 00:47 | 2024-11-24 00:47 | No | 0.360 | 0.165 | 0.175 | 0.023 | 2024-11-22 00:00 / 2024-11-23 00:00 / 2024-11-23 12:00 |
| Will inflation increase by 2.6% in November? | 2024-12-11 16:52 | 2024-12-11 12:00 | No | 0.150 | 0.190 | 0.085 | 0.155 | 2024-12-09 12:00 / 2024-12-10 12:00 / 2024-12-11 00:00 |
| Will Trump get 68-70m votes in the 2024 U.S. Presidential Election? | 2024-12-18 00:27 | 2024-11-05 12:00 | No | NA | 0.037 | 0.042 | 0.045 | 2024-11-03 12:00 / 2024-11-04 12:00 / 2024-11-05 00:00 |
| Will the highest temperature in NYC be 57°F or higher on March 24? | 2025-03-25 08:29 | 2025-03-24 12:00 | No | NA | 0.070 | 0.089 | 0.090 | 2025-03-22 12:00 / 2025-03-23 12:00 / 2025-03-24 00:00 |
| Will Borussia Dortmund win on 2025-08-23? | 2025-08-23 21:38 | 2025-08-23 16:30 | No | 0.560 | 0.560 | 0.575 | 0.560 | 2025-08-21 12:00 / 2025-08-22 12:00 / 2025-08-23 00:00 |
| Will the September 2025 unemployment rate be 4.2%? | 2025-11-07 22:58 | 2025-10-03 00:00 | No | 0.077 | 0.249 | 0.198 | 0.129 | 2025-10-01 00:00 / 2025-10-02 00:00 / 2025-10-02 12:00 |
| Will the price of XRP be between $1.80 and $1.90 on January 5? | 2026-01-05 20:34 | 2026-01-05 17:00 | No | NA | 0.080 | 0.055 | 0.020 | 2026-01-03 12:00 / 2026-01-04 12:00 / 2026-01-05 00:00 |
| Will Tottenham Hotspur FC win on 2026-11-07? | 2026-11-07 14:43 | 2026-11-07 12:30 | No | 0.350 | 0.355 | 0.375 | 0.375 | 2026-11-05 12:30 / 2026-11-06 12:30 / 2026-11-07 06:30 |
| Will Solana dip to $40 in November? | 2026-12-01 05:11 | 2026-12-01 05:00 | No | 0.014 | 0.005 | 0.004 | 0.001 | 2026-11-29 05:00 / 2026-11-30 05:00 / 2026-11-30 23:00 |

The prices move over the horizons and are not settlement values; for example "Will Solana dip to $40 in November?" drifts from 0.014 to 0.001 and is excluded from sleeves at the horizons where it is already below 0.01. Example: "Will Trump nominate Thomas Massie for Agriculture Secretary?" resolved No, with Yes at 0.36 (T-7d), 0.165 (T-48h), 0.175 (T-24h) and 0.023 (T-6h). All ten random draws happened to resolve No; that is chance, not filtering.

One anchor caveat: `min(closedTime, umaEndDate, endDate)` can sit well before `closedTime` when `endDate` is a scheduled date and resolution came later (for example "Will the September 2025 unemployment rate be 4.2%?", `endDate` 2025-10-03, `closedTime` 2025-11-07). That moves the entry earlier, which is safe against leakage but means some horizons are measured earlier than "before close".

## 2. Systematic NO-bias ("nothing ever happens"): buy NO

Held-out 2026, primary 1c half-spread. Cents are per share; CI is the event-clustered 95% bootstrap.

| Sleeve | OOS n | Hit | 0c | 1c (primary) | Event CI 1c | Month CI 1c | 2c | 3c | ROI 1c | Ann. locked 1c | IS n | IS 1c | IS event CI | BH q (OOS) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| NOBIAS|all_nonsports|0.05-0.15|T-7d | 25 | 0.92 | -0.06 | -1.06 | [-13.30, +7.37] | [-12.16, +7.77] | -2.06 | -3.06 | -1.0% | -59% | 59 | +2.61 | [-4.66, +7.37] | 1.000 |
| NOBIAS|all_nonsports|0.05-0.15|T-48h | 52 | 0.92 | +1.23 | +0.23 | [-7.31, +6.23] | [-7.14, +7.27] | -0.77 | -1.77 | +0.0% | +46% | 91 | -3.27 | [-10.95, +3.26] | 1.000 |
| NOBIAS|all_nonsports|0.05-0.15|T-24h | 53 | 0.91 | +0.08 | -0.92 | [-9.81, +5.94] | [-5.10, +3.90] | -1.92 | -2.92 | -1.1% | -369% | 115 | -3.30 | [-9.97, +2.90] | 1.000 |
| NOBIAS|all_nonsports|0.15-0.30|T-7d | 18 | 0.61 | -15.98 | -16.98 | [-39.40, +5.53] | [-39.87, -0.61] | -17.98 | -18.98 | -21.1% | -1134% | 36 | +8.95 | [-3.34, +16.96] | 1.000 |
| NOBIAS|all_nonsports|0.15-0.30|T-48h | 58 | 0.79 | +1.94 | +0.94 | [-9.73, +11.03] | [-9.79, +10.05] | -0.06 | -1.06 | +1.1% | +218% | 95 | +6.55 | [-1.41, +13.86] | 1.000 |
| NOBIAS|all_nonsports|0.15-0.30|T-24h | 68 | 0.85 | +8.09 | +7.09 | [-1.95, +14.74] | [-0.40, +13.79] | +6.09 | +5.09 | +9.0% | +3311% | 72 | +1.64 | [-10.26, +11.66] | 0.208 |
| NOBIAS|all_nonsports|0.30-0.50|T-7d | 11 | 0.64 | +3.66 | +2.66 | [-27.02, +31.46] | [-21.81, +26.75] | +1.66 | +0.66 | +7.0% | +228% | 41 | -19.39 | [-36.74, -0.97] | 1.000 |
| NOBIAS|all_nonsports|0.30-0.50|T-48h | 52 | 0.56 | -6.12 | -7.12 | [-21.08, +6.33] | [-18.03, +2.50] | -8.12 | -9.12 | -12.2% | -2065% | 56 | -8.57 | [-24.04, +8.55] | 1.000 |
| NOBIAS|all_nonsports|0.30-0.50|T-24h | 70 | 0.47 | -14.57 | -15.57 | [-27.14, -4.23] | [-21.98, -8.78] | -16.57 | -17.57 | -26.7% | -9061% | 64 | -11.01 | [-25.28, +2.47] | 1.000 |
| NOBIAS|all_nonsports|0.05-0.50|T-7d | 54 | 0.76 | -4.61 | -5.61 | [-16.79, +4.96] | [-16.73, +4.38] | -6.61 | -7.61 | -6.1% | -359% | 133 | -2.61 | [-10.49, +4.64] | 1.000 |
| NOBIAS|all_nonsports|0.05-0.50|T-48h | 158 | 0.76 | -0.84 | -1.84 | [-8.32, +4.36] | [-7.38, +3.47] | -2.84 | -3.84 | -3.5% | -431% | 235 | -0.68 | [-6.36, +4.35] | 1.000 |
| NOBIAS|all_nonsports|0.05-0.50|T-24h | 189 | 0.72 | -2.62 | -3.62 | [-9.38, +2.07] | [-8.56, +1.70] | -4.62 | -5.62 | -7.1% | -1737% | 247 | -3.65 | [-9.02, +1.77] | 1.000 |
| NOBIAS|politics|0.05-0.15|T-7d | 17 | 0.88 | -4.05 | -5.05 | [-22.84, +7.18] | [-25.42, +7.57] | -6.05 | -7.05 | -5.3% | -282% | 34 | +6.27 | [+3.16, +8.12] | 1.000 |
| NOBIAS|politics|0.05-0.15|T-48h | 15 | 0.87 | -4.15 | -5.15 | [-22.46, +9.03] | [-24.29, +8.88] | -6.15 | -7.15 | -5.8% | -1024% | 34 | -5.86 | [-21.81, +3.95] | 1.000 |
| NOBIAS|politics|0.05-0.15|T-24h | 12 | 0.92 | +0.45 | -0.55 | [-18.03, +9.08] | [-15.70, +8.16] | -1.55 | -2.55 | -0.5% | -218% | 47 | -6.52 | [-20.17, +5.07] | 1.000 |
| NOBIAS|politics|0.15-0.30|T-7d | 8 | 0.75 | -2.44 | -3.44 | [-40.13, +22.44] | [-35.14, +21.17] | -4.44 | -5.44 | -4.2% | -229% | 19 | +3.16 | [-18.70, +17.65] | 1.000 |
| NOBIAS|politics|0.15-0.30|T-48h | 11 | 0.91 | +12.35 | +11.35 | [-7.59, +22.22] | [-11.06, +22.04] | +10.35 | +9.35 | +14.5% | +2605% | 42 | +2.78 | [-13.42, +15.41] | 0.087 |
| NOBIAS|politics|0.15-0.30|T-24h | 11 | 0.82 | +3.64 | +2.64 | [-25.48, +22.13] | [-20.19, +22.53] | +1.64 | +0.64 | +4.3% | +1217% | 37 | -5.11 | [-25.71, +11.92] | 1.000 |
| NOBIAS|politics|0.30-0.50|T-7d | 6 | 0.67 | +6.67 | +5.67 | [-31.42, +39.92] | [-31.42, +40.67] | +4.67 | +3.67 | +10.8% | +484% | 24 | -6.02 | [-31.24, +20.55] | 1.000 |
| NOBIAS|politics|0.30-0.50|T-48h | 9 | 0.44 | -15.67 | -16.67 | [-47.89, +15.33] | [-39.90, +11.50] | -17.67 | -18.67 | -30.6% | -4977% | 27 | -11.48 | [-33.57, +11.11] | 1.000 |
| NOBIAS|politics|0.30-0.50|T-24h | 10 | 0.30 | -28.20 | -29.20 | [-57.35, +1.30] | [-49.85, -5.50] | -30.20 | -31.20 | -50.0% | -18003% | 28 | -19.80 | [-40.94, +3.63] | 1.000 |
| NOBIAS|politics|0.05-0.50|T-7d | 31 | 0.81 | -1.56 | -2.56 | [-17.44, +10.78] | [-20.01, +12.59] | -3.56 | -4.56 | -1.9% | -160% | 77 | +1.88 | [-8.41, +10.66] | 1.000 |
| NOBIAS|politics|0.05-0.50|T-48h | 34 | 0.76 | -2.42 | -3.42 | [-16.35, +9.25] | [-12.85, +7.51] | -4.42 | -5.42 | -6.4% | -782% | 102 | -4.98 | [-15.34, +4.20] | 1.000 |
| NOBIAS|politics|0.05-0.50|T-24h | 33 | 0.70 | -7.17 | -8.17 | [-22.84, +4.84] | [-20.70, +6.58] | -9.17 | -10.17 | -13.9% | -3829% | 112 | -10.19 | [-20.72, -0.70] | 1.000 |
| NOBIAS|crypto|0.05-0.15|T-7d | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 9 | -0.16 | [-22.85, +9.00] | NA |
| NOBIAS|crypto|0.05-0.15|T-48h | 16 | 0.94 | +2.05 | +1.05 | [-11.45, +8.05] | [-19.28, +7.71] | +0.05 | -0.95 | +0.9% | +207% | 36 | -4.09 | [-15.77, +6.14] | 1.000 |
| NOBIAS|crypto|0.05-0.15|T-24h | 10 | 0.90 | -0.63 | -1.63 | [-22.10, +9.74] | [-28.78, +9.64] | -2.63 | -3.63 | -1.7% | -649% | 33 | -6.95 | [-20.67, +4.74] | 1.000 |
| NOBIAS|crypto|0.15-0.30|T-7d | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 2 | -80.25 | [NA, NA] | NA |
| NOBIAS|crypto|0.15-0.30|T-48h | 11 | 0.64 | -14.96 | -15.96 | [-44.09, +11.76] | [-45.23, +12.16] | -16.96 | -17.96 | -19.6% | -3659% | 36 | +6.05 | [-7.23, +16.49] | 1.000 |
| NOBIAS|crypto|0.15-0.30|T-24h | 6 | 0.83 | +6.38 | +5.38 | [-27.03, +22.94] | [-74.50, +22.16] | +4.38 | +3.38 | +6.1% | +2521% | 16 | +2.24 | [-22.16, +20.05] | 1.000 |
| NOBIAS|crypto|0.30-0.50|T-7d | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 8 | -38.19 | [-62.06, -0.89] | NA |
| NOBIAS|crypto|0.30-0.50|T-48h | 8 | 0.62 | +0.50 | -0.50 | [-37.25, +28.44] | [-47.64, +37.56] | -1.50 | -2.50 | -0.2% | -145% | 12 | -9.52 | [-40.09, +23.12] | 1.000 |
| NOBIAS|crypto|0.30-0.50|T-24h | 12 | 0.50 | -12.47 | -13.47 | [-40.39, +13.22] | [-49.68, +0.62] | -14.47 | -15.47 | -21.0% | -7745% | 15 | -1.80 | [-30.20, +22.78] | 1.000 |
| NOBIAS|crypto|0.05-0.50|T-7d | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 18 | -26.15 | [-49.20, -0.78] | NA |
| NOBIAS|crypto|0.05-0.50|T-48h | 34 | 0.79 | -1.70 | -2.70 | [-16.59, +9.40] | [-20.14, +11.42] | -3.70 | -4.70 | -3.0% | -600% | 78 | -0.08 | [-9.48, +8.17] | 1.000 |
| NOBIAS|crypto|0.05-0.50|T-24h | 28 | 0.71 | -4.20 | -5.20 | [-20.50, +9.67] | [-28.48, +8.68] | -6.20 | -7.20 | -8.3% | -2477% | 61 | -2.33 | [-12.74, +7.34] | 1.000 |
| NOBIAS|macro|0.05-0.15|T-7d | 4 | 1.00 | +8.31 | +7.31 | [+4.33, +10.30] | [+4.33, +10.30] | +6.31 | +5.31 | +8.0% | +411% | 4 | +9.07 | [+7.05, +11.83] | 0.003 |
| NOBIAS|macro|0.05-0.15|T-48h | 6 | 1.00 | +7.82 | +6.82 | [+5.46, +8.19] | [+5.22, +8.00] | +5.82 | +4.82 | +7.4% | +1337% | 1 | +11.50 | [NA, NA] | 0.003 |
| NOBIAS|macro|0.05-0.15|T-24h | 4 | 1.00 | +10.74 | +9.74 | [+7.22, +12.49] | [+7.95, +14.00] | +8.74 | +7.74 | +10.9% | +3938% | 5 | +6.97 | [+4.87, +9.43] | 0.003 |
| NOBIAS|macro|0.15-0.30|T-7d | 5 | 0.60 | -18.90 | -19.90 | [-60.70, +20.90] | [-55.88, +19.00] | -20.90 | -21.90 | -24.8% | -1299% | 4 | +20.62 | [+16.49, +24.41] | 1.000 |
| NOBIAS|macro|0.15-0.30|T-48h | 5 | 0.60 | -18.00 | -19.00 | [-61.20, +22.52] | [-83.00, +19.00] | -20.00 | -21.00 | -22.5% | -4389% | 4 | +21.57 | [+18.00, +23.73] | 1.000 |
| NOBIAS|macro|0.15-0.30|T-24h | 6 | 0.83 | +5.67 | +4.67 | [-29.83, +24.17] | [-39.00, +24.56] | +3.67 | +2.67 | +6.3% | +2165% | 4 | +17.49 | [+16.70, +18.62] | 1.000 |
| NOBIAS|macro|0.30-0.50|T-7d | 4 | 0.50 | -11.31 | -12.31 | [-63.12, +38.50] | [-57.25, +2.67] | -13.31 | -14.31 | -17.1% | -1030% | 5 | -56.13 | [-67.92, -28.56] | 1.000 |
| NOBIAS|macro|0.30-0.50|T-48h | 3 | 0.67 | +10.58 | +9.58 | [-52.75, +42.00] | [-52.75, +42.00] | +8.58 | +7.58 | +12.6% | +3064% | 5 | +4.78 | [-54.87, +43.69] | 1.000 |
| NOBIAS|macro|0.30-0.50|T-24h | 1 | 0.00 | -50.50 | -51.50 | [NA, NA] | [NA, NA] | -52.50 | -53.50 | -100.0% | -36500% | 4 | -20.79 | [-64.17, +30.75] | 1.000 |
| NOBIAS|macro|0.05-0.50|T-7d | 13 | 0.69 | -8.19 | -9.19 | [-32.91, +12.84] | [-30.82, +6.95] | -10.19 | -11.19 | -12.3% | -611% | 12 | -12.06 | [-37.93, +11.88] | 1.000 |
| NOBIAS|macro|0.05-0.50|T-48h | 14 | 0.79 | -0.81 | -1.81 | [-22.22, +16.19] | [-22.39, +12.70] | -2.81 | -3.81 | -2.2% | -410% | 10 | +12.73 | [-14.57, +31.35] | 1.000 |
| NOBIAS|macro|0.05-0.50|T-24h | 10 | 0.80 | +1.14 | +0.14 | [-24.16, +17.95] | [-33.22, +17.38] | -0.86 | -1.86 | -3.5% | +66% | 13 | +3.29 | [-16.42, +17.55] | 1.000 |
| NOBIAS|sports|0.05-0.15|T-7d | 10 | 1.00 | +8.10 | +7.10 | [+5.95, +8.25] | [+6.28, +8.56] | +6.10 | +5.10 | +7.7% | +399% | 6 | +8.79 | [+5.70, +11.85] | 0.003 |
| NOBIAS|sports|0.05-0.15|T-48h | 18 | 1.00 | +9.82 | +8.82 | [+7.59, +10.07] | [+7.68, +10.09] | +7.82 | +6.82 | +9.8% | +1766% | 17 | +8.55 | [+7.03, +10.32] | 0.003 |
| NOBIAS|sports|0.05-0.15|T-24h | 18 | 1.00 | +9.24 | +8.24 | [+7.29, +9.22] | [+7.34, +9.41] | +7.24 | +6.24 | +9.0% | +3276% | 14 | +9.60 | [+7.57, +11.67] | 0.003 |
| NOBIAS|sports|0.15-0.30|T-7d | 29 | 0.76 | -0.36 | -1.36 | [-18.53, +13.31] | [-27.29, +13.33] | -2.36 | -3.36 | -1.8% | -92% | 13 | +0.56 | [-23.89, +19.24] | 1.000 |
| NOBIAS|sports|0.15-0.30|T-48h | 38 | 0.82 | +5.12 | +4.12 | [-8.96, +16.50] | [-12.05, +15.77] | +3.12 | +2.12 | +5.9% | +971% | 21 | -12.31 | [-32.60, +6.83] | 1.000 |
| NOBIAS|sports|0.15-0.30|T-24h | 35 | 0.80 | +2.76 | +1.76 | [-12.83, +14.21] | [-15.37, +14.24] | +0.76 | -0.24 | +3.1% | +822% | 25 | -8.82 | [-27.79, +7.62] | 1.000 |
| NOBIAS|sports|0.30-0.50|T-7d | 33 | 0.76 | +15.30 | +14.30 | [-1.53, +28.73] | [+6.82, +22.52] | +13.30 | +12.30 | +25.3% | +1214% | 25 | +9.07 | [-8.88, +24.89] | 0.150 |
| NOBIAS|sports|0.30-0.50|T-48h | 35 | 0.60 | +1.11 | +0.11 | [-17.60, +16.18] | [-15.05, +12.53] | -0.89 | -1.89 | +1.2% | +32% | 32 | +10.54 | [-6.21, +25.99] | 1.000 |
| NOBIAS|sports|0.30-0.50|T-24h | 33 | 0.64 | +3.03 | +2.03 | [-14.52, +18.15] | [-15.90, +18.08] | +1.03 | +0.03 | +3.7% | +1203% | 32 | +7.73 | [-8.41, +22.50] | 1.000 |
| NOBIAS|sports|0.05-0.50|T-7d | 70 | 0.79 | +7.36 | +6.36 | [-3.36, +15.81] | [-3.16, +14.64] | +5.36 | +4.36 | +11.1% | +460% | 44 | +6.68 | [-4.97, +17.82] | 0.451 |
| NOBIAS|sports|0.05-0.50|T-48h | 89 | 0.76 | +4.10 | +3.10 | [-4.63, +11.24] | [-5.85, +10.45] | +2.10 | +1.10 | +4.3% | +773% | 70 | +2.26 | [-8.61, +12.38] | 1.000 |
| NOBIAS|sports|0.05-0.50|T-24h | 86 | 0.78 | +4.22 | +3.22 | [-5.87, +11.32] | [-5.83, +10.53] | +2.22 | +1.22 | +4.5% | +1574% | 71 | +1.69 | [-9.37, +11.71] | 0.983 |

Reading:
- **All non-sports, `p_yes in [0.05, 0.50]`:** negative at 1c at every horizon OOS (-5.61c T-7d, -1.84c T-48h, -3.62c T-24h) and negative IS as well (-2.61c, -0.68c, -3.65c). The "nothing ever happens" trade does not pay after a 1c half-spread.
- **`[0.30, 0.50]` NO** is the worst band: -15.57c at T-24h OOS, event CI [-27.14, -4.23], and -14.65c pooled.
- **`[0.15, 0.30]` at T-24h** is the best broad non-sports NO sleeve: +7.09c OOS, but event CI [-1.95, +14.74], BH `q = 0.208`, and IS only +1.64c [-10.26, +11.66].
- **Politics:** mostly negative OOS; politics `[0.05, 0.50]` T-24h is -8.17c, and IS -10.19c [-20.72, -0.70].
- **Crypto:** negative or indistinguishable from zero in every band with a usable sample; T-7d has almost no coverage because daily crypto markets are short-lived.
- **Macro `[0.05, 0.15]`:** positive with CI > 0, but only 4-6 OOS trades, all winners. See Section 4.
- **Sports diagnostic `[0.05, 0.15]`:** positive with CI > 0 and 100% hits IS and OOS (35/35 pooled). See Section 4.

## 3. Pre-close tail favorite-longshot bias

| Sleeve | OOS n | Hit | 0c | 1c (primary) | Event CI 1c | Month CI 1c | 2c | 3c | ROI 1c | Ann. locked 1c | IS n | IS hit | IS 1c | IS event CI | BH q (OOS) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| FLB|all_nonsports|YES0.85-0.95|T-48h | 14 | 0.93 | +1.45 | +0.45 | [-14.63, +8.66] | [-13.86, +8.65] | -0.55 | -1.55 | +0.7% | +89% | 25 | 0.90 | -1.43 | [-15.85, +8.86] | 1.000 |
| FLB|all_nonsports|YES0.85-0.95|T-24h | 11 | 1.00 | +7.61 | +6.61 | [+5.43, +7.95] | [+5.22, +8.11] | +5.61 | +4.61 | +7.1% | +2585% | 39 | 0.91 | -0.34 | [-12.31, +8.20] | 0.003 |
| FLB|all_nonsports|YES0.85-0.95|T-6h | 14 | 0.93 | +2.49 | +1.49 | [-13.22, +9.65] | [-11.04, +10.15] | +0.49 | -0.51 | +1.5% | +2376% | 35 | 0.89 | -3.62 | [-17.76, +6.74] | 1.000 |
| FLB|all_nonsports|YES0.90-0.98|T-48h | 22 | 0.95 | +0.11 | -0.89 | [-10.13, +4.25] | [-9.62, +3.74] | -1.89 | -3.72 | -1.0% | -168% | 32 | 1.00 | +3.85 | [+2.88, +4.87] | 1.000 |
| FLB|all_nonsports|YES0.90-0.98|T-24h | 20 | 1.00 | +5.01 | +4.01 | [+3.16, +4.91] | [+3.48, +4.64] | +3.01 | +2.65 | +4.2% | +1524% | 40 | 0.97 | +0.41 | [-7.42, +4.43] | 0.003 |
| FLB|all_nonsports|YES0.90-0.98|T-6h | 22 | 1.00 | +5.24 | +4.24 | [+3.25, +5.39] | [+3.35, +5.46] | +3.24 | +3.18 | +4.5% | +6462% | 40 | 0.96 | +0.45 | [-7.57, +4.48] | 0.003 |
| FLB|all_nonsports|NO@YES0.02-0.10|T-48h | 58 | 1.00 | +5.52 | +4.52 | [+3.92, +5.08] | [+3.99, +4.93] | +3.65 | +3.09 | +4.8% | +864% | 151 | 0.95 | -1.12 | [-5.53, +2.55] | 0.003 |
| FLB|all_nonsports|NO@YES0.02-0.10|T-24h | 78 | 0.97 | +2.75 | +1.75 | [-2.20, +4.48] | [-2.73, +4.36] | +0.77 | -0.14 | +1.8% | +667% | 167 | 0.96 | +0.24 | [-3.07, +3.17] | 0.663 |
| FLB|all_nonsports|NO@YES0.02-0.10|T-6h | 78 | 0.96 | +0.95 | -0.05 | [-4.94, +3.66] | [-3.26, +3.33] | -1.07 | -0.94 | -0.1% | -83% | 152 | 0.94 | -1.63 | [-6.06, +2.20] | 1.000 |
| FLB|sports|YES0.85-0.95|T-48h | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 1 | NA | +12.50 | [NA, NA] | NA |
| FLB|sports|YES0.85-0.95|T-24h | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 1 | NA | +14.00 | [NA, NA] | NA |
| FLB|sports|YES0.85-0.95|T-6h | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 1 | NA | +7.50 | [NA, NA] | NA |
| FLB|sports|YES0.90-0.98|T-48h | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0 | NA | NA | NA | NA |
| FLB|sports|YES0.90-0.98|T-24h | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 0 | NA | NA | NA | NA |
| FLB|sports|YES0.90-0.98|T-6h | 0 | NA | NA | NA | NA | NA | NA | NA | NA | NA | 1 | NA | +7.50 | [NA, NA] | NA |
| FLB|sports|NO@YES0.02-0.10|T-48h | 19 | 1.00 | +6.17 | +5.17 | [+3.87, +6.26] | [+4.35, +6.29] | +4.17 | +3.88 | +5.5% | +994% | 14 | 1.00 | +4.14 | [+3.04, +5.30] | 0.003 |
| FLB|sports|NO@YES0.02-0.10|T-24h | 18 | 1.00 | +6.99 | +5.99 | [+4.93, +6.93] | [+5.38, +6.68] | +4.99 | +3.99 | +6.4% | +2324% | 10 | 1.00 | +3.24 | [+2.22, +4.28] | 0.003 |
| FLB|sports|NO@YES0.02-0.10|T-6h | 23 | 0.96 | +2.99 | +1.99 | [-6.88, +6.91] | [-8.30, +6.56] | +0.99 | -0.01 | +2.1% | +3108% | 10 | 1.00 | +2.43 | [+1.74, +3.42] | 1.000 |

The sports tail-favorite YES sleeves have no OOS trades: in the 300-market sports slice only 1 sports market sat in `[0.85, 0.98]` at these horizons (about 35-47 were already decided at `< 0.01` or `> 0.99`, and most of the rest were priced between 0.10 and 0.85). Sports NO on longshots is shown.

## 4. Why the OOS CI > 0 sleeves are not an edge

All twelve sleeves with an OOS event-clustered lower bound above zero at 1c had **zero losing trades in 2026**. For a strategy that wins small and loses the whole stake, a bootstrap resampled from an all-win sample never contains a loss, so its CI is roughly the distribution of `1 - cost` and is mechanically positive. The right question is whether the win rate beat the price. Simulation p-values below compare observed wins with the wins expected if each market's own pre-close price were the true probability (20,000 draws, unweighted).

| Sleeve | OOS wins/n | OOS expected wins if fair | OOS sim p | IS wins/n | IS expected | IS 1c | Pooled wins / expected | Pooled sim p |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| FLB non-sports YES [0.85,0.95] T-24h | 11/11 | 10.16 | 0.420 | 36/39 | 34.99 | -0.34c | 47 / 45.16 | 0.270 |
| FLB non-sports YES [0.90,0.98] T-24h | 20/20 | 19.00 | 0.354 | 39/40 | 38.10 | +0.41c | 59 / 57.10 | 0.204 |
| FLB non-sports YES [0.90,0.98] T-6h | 22/22 | 20.85 | 0.301 | 39/40 | 37.97 | +0.45c | 61 / 58.82 | 0.160 |
| FLB non-sports NO @ YES [0.02,0.10] T-48h | 58/58 | 54.80 | 0.037 | 142/151 | 143.70 | -1.12c | 200 / 198.50 | 0.391 |
| Macro NO [0.05,0.15] T-7d | 4/4 | 3.67 | 0.709 | 4/4 | 3.56 | +9.07c | 8 / 7.23 | 0.450 |
| Macro NO [0.05,0.15] T-48h | 6/6 | 5.53 | 0.617 | 1/1 | 0.88 | +11.50c | 7 / 6.41 | 0.543 |
| Macro NO [0.05,0.15] T-24h | 4/4 | 3.57 | 0.638 | 5/5 | 4.59 | +6.97c | 9 / 8.16 | 0.421 |
| Sports diag. NO [0.05,0.15] T-48h | 18/18 | 16.23 | 0.157 | 17/17 | 15.26 | +8.55c | 35 / 31.49 | 0.023 |
| Sports diag. NO [0.05,0.15] T-24h | 18/18 | 16.34 | 0.172 | 14/14 | 12.45 | +9.60c | 32 / 28.79 | 0.034 |
| Sports diag. FLB NO @ YES [0.02,0.10] T-48h | 19/19 | 17.83 | 0.299 | 14/14 | 13.25 | +4.14c | 33 / 31.08 | 0.133 |
| Sports diag. FLB NO @ YES [0.02,0.10] T-24h | 18/18 | 16.74 | 0.269 | 10/10 | 9.57 | +3.24c | 28 / 26.31 | 0.173 |

- The non-sports tail-favorite YES sleeves won 100% in 2026, but with 11-22 trades the fair-price probability of zero losses is 30-42%. IS results are -0.34c to +0.45c at 1c.
- Non-sports NO on YES [0.02, 0.10] at T-48h is the only non-sports sleeve whose 2026 win count is unusual (`p = 0.037`, before correcting for 78 sleeves). It lost money IS (142 wins vs 143.7 expected, -1.12c at 1c), and pooled it is indistinguishable from fair (`p = 0.39`). At T-24h the same band is +1.75c OOS with CI [-2.20, +4.48], and at T-6h -0.05c.
- Macro NO [0.05, 0.15] rests on 4-6 OOS trades; zero losses in samples that small is the expected outcome even at fair prices (`p = 0.62-0.71`).
- Sports longshot NO [0.05, 0.15] is the most persistent positive diagnostic: 35/35 pooled vs 31.5 expected (`p = 0.023`, not corrected for 78 sleeves), about +8.8c at 1c. It is a diagnostic slice of 300 sports markets, the sports sample is dominated by Yes/No match and prop markets with thin pre-close books, and a single loss costs about 85-95c against about 9c won per trade, so roughly one loss per 10 trades wipes it out. It is not a GO candidate without a much larger sports sample and executable quotes.

## 5. Robustness checks

| Sleeve | OOS 1c | volume >= $100k n / 1c | ex-top-2 events 1c | Break-even half-spread OOS | 2026 monthly 1c (n) |
| :--- | ---: | :---: | ---: | ---: | :--- |
| NOBIAS|all_nonsports|0.05-0.50|T-48h | -1.84 | 21 / -15.94 | -2.44 | -0.84c | 01: +6.5 (10), 02: -9.9 (18), 03: -3.2 (13), 04: +4.2 (17), 05: +3.1 (6), 06: -21.6 (7), 07: +3.4 (12), 08: -14.2 (18), 09: +7.1 (14), 10: -13.5 (14), 11: +9.4 (16), 12: +6.1 (13) |
| NOBIAS|all_nonsports|0.05-0.50|T-24h | -3.62 | 20 / -21.84 | -4.17 | -2.62c | 01: +8.2 (14), 02: -2.7 (22), 03: -2.1 (11), 04: -5.3 (16), 05: -5.8 (22), 06: -11.1 (21), 07: -0.1 (18), 08: -15.4 (19), 09: +11.0 (12), 10: -20.5 (12), 11: -0.5 (13), 12: +16.0 (9) |
| NOBIAS|all_nonsports|0.15-0.30|T-24h | +7.09 | 8 / +8.57 | +6.50 | +8.09c | 01: +22.3 (6), 02: +8.3 (7), 03: +6.1 (7), 04: -1.1 (4), 05: -1.0 (9), 06: -20.1 (5), 07: +22.7 (5), 08: +7.1 (7), 09: +18.4 (4), 10: -29.2 (2), 11: +7.7 (6), 12: +22.9 (6) |
| FLB|all_nonsports|NO@YES0.02-0.10|T-48h | +4.52 | 5 / +3.97 | +4.36 | +5.52c | 01: +5.5 (5), 02: +5.2 (7), 03: +2.9 (4), 04: +4.7 (7), 05: +3.8 (5), 06: +4.9 (4), 07: +4.0 (5), 08: +3.5 (4), 09: +5.5 (1), 10: +3.2 (3), 11: +4.9 (8), 12: +5.6 (5) |
| FLB|all_nonsports|YES0.90-0.98|T-24h | +4.01 | 8 / +4.72 | +3.56 | +5.01c | 01: +3.8 (3), 02: +3.3 (3), 04: +5.1 (3), 06: +4.5 (1), 07: +5.0 (1), 08: +1.6 (1), 09: +4.2 (2), 11: +3.4 (4), 12: +5.3 (2) |
| FLB|all_nonsports|YES0.90-0.98|T-6h | +4.24 | 3 / +2.92 | +3.76 | +5.24c | 01: +4.5 (3), 02: +3.7 (4), 03: +9.0 (1), 04: +7.4 (2), 06: +6.0 (2), 07: +2.0 (1), 08: +1.5 (1), 09: +3.5 (2), 11: +3.2 (5), 12: +2.5 (1) |
| NOBIAS|sports|0.05-0.15|T-48h | +8.82 | 2 / +9.75 | +8.30 | +9.82c | 02: +4.0 (1), 04: +8.5 (1), 05: +8.3 (1), 06: +8.0 (1), 07: +12.8 (2), 08: +7.2 (3), 09: +9.0 (1), 10: +8.5 (3), 11: +9.3 (3), 12: +10.2 (2) |

The $100k liquidity subset is small in a 1,760-market sample, so those cells are noisy. The broad NO-bias sleeve stays negative in most 2026 months. Monthly signs for the tail sleeves are mostly positive only because no losses landed in those months.

## 6. Limits and open questions

- **Sample size:** 1,760 of 172,245 markets. Tail bands have few trades, and a rare-loss strategy needs thousands of trades to estimate loss frequency. A full-universe history pull was out of scope for this run.
- **Price granularity:** 12-hour buckets for most 2024-2025 markets make T-6h and T-24h prices stale by up to about 12h. Staleness adds noise; the conservative observation rule prevents leakage.
- **Execution:** prices are history mid/last-type bucket prices, not historical order books. Real half-spreads on thin tails can exceed 1-3c, and taker fees on fee-enabled markets are not deducted.
- **Anchor:** `min(closedTime, umaEndDate, endDate)` sometimes predates actual close, moving entries earlier.
- **US access:** Polymarket's international exchange is geoblocked for US persons, so even a positive result could not be traded from the US on Polymarket itself. Nothing here changes the $0 live-capital gate.
- **Not tested:** maker-side entry (resting bids below the quoted price), multi-outcome negRisk bundles, and the full sports universe.

## 7. Verdict

**NO-GO.** Systematic NO-bias on non-sports markets is negative after 1c friction in both IS and held-out 2026 for the broad `[0.05, 0.50]` band. The tail FLB sleeves that look significant in 2026 are zero-loss samples whose win counts match fair prices once 2024-2025 is included. The sports longshot-NO diagnostic is the only positive pattern that repeats IS and OOS, and it is too small and uncorrected to act on.

Reproduce: `.venv/bin/python research/polymarket_nobias_flb_falsification.py sample|tokens|history|score` (inputs under `data/spl135/`, not committed).
