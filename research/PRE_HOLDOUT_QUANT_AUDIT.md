# Pre-holdout quant audit of frozen d0_00z_rev (dev data <= 2026-12-18 only)

Written 2026-12-25 (ET). Script: `research/pre_holdout_quant_audit.py` (outputs gitignored under `data/pre_holdout_audit/`).
$0 BigQuery billed, $0 live capital, 0 Kalshi REST calls, no `src/` edits, no daemon touched.
Holdout rows read: **0**. Dev predictions were read with a `climate_date <= 2026-12-18` predicate and asserted
(139,440 rows, max climate_date 2026-12-18). L2 cost curves: the 4-day (Dec 21-24) curves
`data/spl78/sim_l2_book_walk_4day.json`. Policy: 06h+10h, $5k fixed capital, 1/4-Kelly, 3c buffer, 5% city / 25% day caps.

Reproduction: champion 06h+10h >= 8c on the 4-day curves reproduces `WS_L2_DEPTH_4DAY.md` exactly:
FY $131.626 / $107.125 per day, Oct-Dec $75.614 / $49.540, Dec 1-18 $20.382 / $10.634 (1.0x / 1.5x).

## Bottom line

1. **Placebo (zero-weather) control: passes on the full year and Oct-Dec, fails to show anything in Dec 1-18.**
   On the exact brackets the champion trades, d0_00z_rev beats the market-only placebo by dLL -0.0383
   [-0.0493, -0.0278] over the full year and -0.0161 [-0.0330, -0.0001] in Oct-Dec, but in Dec 1-18 it is
   +0.0017 [-0.0285, +0.0348] (no better than a recalibrated market price). A market-only tilt cannot produce
   the champion's >= 8c signals: the logistic placebo's largest |p - mid| on 06h+10h book rows is 7.17c, so it
   places **0** trades and reproduces **0%** of champion PnL. The stored project `p_temp` (event-softmax tau)
   trades 256 signals and makes $1.36/day, 1.0% of the champion.
2. **Deflated Sharpe:** full year daily Sharpe 0.465 (1.0x) / 0.424 (1.5x); DSR >= 0.95 at N=29 and N=50 under the
   null-variance and champion-variant-variance choices, 0.888 / 0.798 (N=29) and 0.712 / 0.580 (N=50) under the
   harsher variance across this audit's variants (which includes zero-trade placebos). Oct-Dec daily Sharpe
   0.287 / 0.227; **no** N=29 or N=50 DSR reaches 0.95 (range 0.40-0.83). Dev Sharpe is not robust to multiple testing
   in the recent regime.
3. **00Z WN3 availability is still unmeasured.** The Dec 21 logger never saw a live 00Z arrival, and BigQuery
   metadata cannot recover historical arrival times (the object is a privacy-protected VIEW; the PARTITIONS view
   dry-runs at 10 MB, so it was not executed). One free probe on Dec 23 shows the Dec 23 00Z partition was already
   present at 08:04:53 UTC (init + 8.08h), i.e. before the assumed init + 8.5h. Measuring it needs the $0 dry-run
   logger running overnight.
4. **>= 8c vs >= 10c / >= 12c:** there is no contradiction and no bug. The -$25.13/d and -$53.14/d figures are
   paired differences against >= 8c. Absolute PnL stays positive: FY >= 10c $106.11/d, >= 12c $79.91/d (1.0x).
   Fee drag is flat across buckets (avg p(1-p) 0.217-0.227, fee 1.98-2.00c). Raising the threshold simply drops
   profitable trades: inside the champion's own >= 8c run the 8-10c bucket contributes +$32.91/d FY and +$13.28/d
   in Dec 1-18. Higher-edge trades are not toxic on the full year (per-contract PnL 8.73c / 9.30c / 8.85c for
   8-10 / 10-12 / >= 12c inside the champion run).

## 1a. Zero-weather placebo: log loss and Brier (date-cluster bootstrap, 2,000 resamples)

Placebo construction: walk-forward over the same 21 blocks (14-day blocks from 2026-03-06), expanding window,
training rows with climate_date <= block_start - 2 days (task spec "purged <= D-2"; the project's own embargo is
3 days, run as a sensitivity). Primary placebo `p_temp_logit` = sigmoid(a + b * logit(p_market)), binomial MLE on
all bracket rows. Secondary `p_temp_tau` = event-level softmax temperature scaling (the project's Arm-0 form), and
the stored `p_temp` column. No weather features anywhere. Fitted b is 1.17-1.21 and a is 0.14-0.19 across blocks
(market prices are under-confident, so the calibration sharpens them). The first block (Mar 6-19) has no prior
rows, so the placebo equals the raw market there. Note: the stored `p_temp` is not reproduced by refitting tau with
the 3-day embargo (max abs diff 0.116), so it was built on a different training set; it is reported only as a reference.

Contested = p_market 20-80c. Traded = the 3,720 deduped 1-lot signals of champion 06h+10h >= 8c (snapshot rows).
Negative dLL / dBrier = first named forecast is better.

| subset | window | rows | champ LL | placebo LL | market LL | champ - market dLL [95% CI] | champ - placebo dLL [95% CI] | champ - market dBrier [95% CI] | champ - placebo dBrier [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| all 06h+10h | FY | 66,516 | 0.27944 | 0.28972 | 0.29030 | -0.01086 [-0.01237, -0.00916] | -0.01028 [-0.01195, -0.00849] | -0.00265 [-0.00319, -0.00206] | -0.00265 [-0.00323, -0.00203] |
| all 06h+10h | Oct-Dec | 22,272 | 0.25372 | 0.25852 | 0.25975 | -0.00602 [-0.00820, -0.00396] | -0.00479 [-0.00722, -0.00251] | -0.00111 [-0.00192, -0.00034] | -0.00097 [-0.00184, -0.00013] |
| all 06h+10h | Dec 1-18 | 5,064 | 0.25419 | 0.25859 | 0.25819 | -0.00400 [-0.00917, +0.00070] | -0.00440 [-0.00979, +0.00078] | -0.00030 [-0.00209, +0.00134] | -0.00056 [-0.00243, +0.00120] |
| contested 06h+10h | FY | 20,967 | 0.61933 | 0.63231 | 0.63240 | -0.01307 [-0.01634, -0.00949] | -0.01298 [-0.01639, -0.00928] | -0.00567 [-0.00708, -0.00413] | -0.00568 [-0.00716, -0.00407] |
| contested 06h+10h | Oct-Dec | 6,598 | 0.61801 | 0.62211 | 0.62337 | -0.00536 [-0.01086, -0.00016] | -0.00411 [-0.00965, +0.00135] | -0.00260 [-0.00499, -0.00023] | -0.00210 [-0.00458, +0.00034] |
| contested 06h+10h | Dec 1-18 | 1,484 | 0.62312 | 0.62347 | 0.62284 | +0.00028 [-0.01060, +0.01075] | -0.00035 [-0.01188, +0.01057] | -0.00003 [-0.00486, +0.00453] | -0.00040 [-0.00549, +0.00443] |
| traded by champion | FY | 3,720 | 0.59542 | 0.63367 | 0.63328 | -0.03786 [-0.04875, -0.02733] | -0.03825 [-0.04931, -0.02777] | -0.01655 [-0.02125, -0.01200] | -0.01672 [-0.02148, -0.01214] |
| traded by champion | Oct-Dec | 1,066 | 0.60709 | 0.62314 | 0.62422 | -0.01713 [-0.03484, -0.00091] | -0.01605 [-0.03298, -0.00010] | -0.00848 [-0.01617, -0.00124] | -0.00792 [-0.01534, -0.00118] |
| traded by champion | Dec 1-18 | 178 | 0.63202 | 0.63035 | 0.63226 | -0.00025 [-0.03541, +0.03419] | +0.00167 [-0.02852, +0.03475] | -0.00072 [-0.01570, +0.01473] | +0.00016 [-0.01353, +0.01557] |

Placebo vs market dLL (is the recalibration itself informative?): all rows FY -0.00058 [-0.00127, +0.00015];
contested FY -0.00009 [-0.00118, +0.00104]; traded FY +0.00039 [-0.00165, +0.00244]. The placebo is statistically
indistinguishable from the raw market everywhere, so the champion's LL advantage is not a recalibration artifact.
Secondary tau placebo and stored p_temp give the same picture (traded FY champ - tau placebo -0.03888
[-0.04997, -0.02837]; traded Dec 1-18 +0.00075 [-0.02931, +0.03441]).

Caveat: the traded subset is selected on |champion - market| >= 8c, so its LL gap partly reflects that selection.
It answers "on the rows it bets, is the champion's probability better than a market-only recalibration?" and the
answer is yes for FY and Oct-Dec, and no for Dec 1-18.

## 1b. Placebo PnL under the champion policy (06h+10h >= 8c, $5k, 1/4-Kelly, 4-day L2 curves)

| forecast | window | 1-lot signals | 1-lot EV c | $/day 1.0x [date-cluster 95% CI] | $/day 1.5x | share of champion $/day 1.0x / 1.5x |
|---|---|---|---|---|---|---|
| d0_00z_rev | FY | 3,720 | +8.996 | $131.63 [$99.52, $165.09] | $107.13 | 100% / 100% |
| d0_00z_rev | Oct-Dec | 1,066 | +5.568 | $75.61 [$15.95, $132.61] | $49.54 | 100% / 100% |
| d0_00z_rev | Dec 1-18 | 178 | +1.281 | $20.38 [-$83.26, $120.34] | $10.63 | 100% / 100% |
| p_temp_logit (D-2) | FY / Oct-Dec / Dec | 0 / 0 / 0 | - | $0.00 / $0.00 / $0.00 | $0.00 | 0% / 0% |
| p_temp_logit (D-3) | FY / Oct-Dec / Dec | 0 / 0 / 0 | - | $0.00 | $0.00 | 0% |
| p_temp_tau (D-2) | FY | 13 | +29.08 | $1.02 [-$0.56, $2.64] | $0.55 | 0.8% / 0.5% |
| p_temp_tau (D-2) | Oct-Dec / Dec | 0 / 0 | - | $0.00 | $0.00 | 0% |
| stored p_temp | FY | 256 | +2.76 | $1.36 [-$3.58, $6.29] | $0.28 | 1.0% / 0.3% |
| stored p_temp | Oct-Dec | 9 | +7.11 | $0.87 [-$0.02, $2.09] | $0.67 | 1.1% / 1.4% |
| stored p_temp | Dec 1-18 | 0 | - | $0.00 | $0.00 | 0% |

Why: max |p - mid| on 06h+10h book rows is 7.17c for the logistic placebo (0 rows >= 8c), 9.33c for the tau
placebo (16 rows >= 8c), 11.63c for stored p_temp (344 rows), vs 65.2c for the champion. Signal overlap with the
champion (FY markets): tau placebo 8 of 13, stored p_temp 113 of 256.

## 1c. Deflated Sharpe Ratio (Bailey & Lopez de Prado), champion daily PnL

SR is per-day (mean/std, not annualized). DSR >= 0.95 is the usual pass mark. V[SR] is not known for the 29 tracks,
so three choices are shown: null sampling variance 1/(T-1); variance across the 7 champion hour/threshold variants
re-simulated here; variance across all 10 variants simulated in this audit (includes zero-trade placebos, which
inflates V and is harsh).

| window / slip | T | SR daily | skew | kurtosis | PSR(0) | V cross-audit / champ-variants / null | DSR N=29 audit / champ / null | DSR N=50 audit / champ / null |
|---|---|---|---|---|---|---|---|---|
| FY 1.0x | 288 | 0.4653 | 0.181 | 4.762 | 1.0000 | 0.03576 / 0.00216 / 0.00348 | 0.888 / 1.000 / 1.000 | 0.712 / 1.000 / 1.000 |
| FY 1.5x | 288 | 0.4243 | 0.195 | 5.194 | 1.0000 | 0.03272 / 0.00216 / 0.00348 | 0.798 / 1.000 / 1.000 | 0.580 / 1.000 / 1.000 |
| Oct-Dec 1.0x | 79 | 0.2866 | -0.611 | 3.747 | 0.9887 | 0.01183 / 0.00673 / 0.01282 | 0.691 / 0.825 / 0.665 | 0.622 / 0.787 / 0.591 |
| Oct-Dec 1.5x | 79 | 0.2271 | -0.584 | 4.084 | 0.9680 | 0.00910 / 0.00456 / 0.01282 | 0.599 / 0.764 / 0.480 | 0.532 / 0.726 / 0.402 |

SR0 (expected max SR under the null of no skill) for Oct-Dec 1.0x, N=29: 0.224 (audit V), 0.169 (champ V), 0.233 (null V),
against observed SR 0.287. Oct-Dec daily PnL is left-skewed (-0.61), which the DSR penalizes.
These are dev-sample numbers on dates that were used to choose the champion, so even a high DSR is a screening
statistic, not out-of-sample proof.

## 2. Real 00Z WeatherNext 3 availability

Local log `data/wn3_lag_log/`:
- Logger ran 2026-12-21 07:54:39 ET to 12:05:34 ET. `logger.log` ends with a normal "wn3_lag_logger stopped"
  (SIGTERM/SIGINT path), 0 errors, 0 bytes billed. launchd job `com.sports.shadow.wn3lag` (KeepAlive=true) is not
  loaded now, so it was unloaded deliberately; the log does not record who or why.
- 23 arrivals logged: 12 seed rows already present at startup (lags are upper bounds only), 11 live detections.
- **00Z: no live arrival captured.** The only 00Z row is Dec 21 00Z, seed, already present at 07:54 ET (init + 12.9h).
- Live detections, Dec 21 (init UTC -> first seen UTC, lag): 06Z-13Z all first seen together at 13:38:08-13:38:12 UTC
  (08:38 ET), i.e. they appeared as one batch between the 07:54 ET seed and 08:38 ET, so the 06Z lag of 458 min and
  12Z lag of 98 min are batch upper bounds, not per-hour latencies. 14Z -> 14:00:22 UTC (0.4 min, partition estimate
  622 MB vs 207 MB for neighbours, anomalous). 15Z -> 15:35:16 UTC (35.3 min). 16Z -> 16:34:07 UTC (34.1 min).
  17Z/18Z were never reached because the logger stopped at 17:05 UTC.
- Separate probe file `probe_2026-12-23_00z.jsonl`: at 2026-12-23 08:04:53 UTC (03:04:54 ET) the Dec 23 00Z
  partition was present (dry-run estimate 207 MB, 0 bytes billed), so Dec 23 00Z landed at or before init + 8.08h,
  earlier than the backfill assumption init + 8.5h (08:30 UTC). One upper bound, not a distribution.

BigQuery metadata (read-only credentials, metadata calls and dry runs only, 0 bytes billed):
- `weather-518407.weathernext_3.weathernext_3_0_0_0p05deg` is a **VIEW** (privacy-policy authorized view), not a table:
  no time_partitioning, num_rows 0, last modified 2026-10-21 05:12 ET (view definition, not data).
- `INFORMATION_SCHEMA.PARTITIONS` dry run: total_bytes_processed = 10,485,760 (not 0), so it was **not executed**.
  Even if free, PARTITIONS would describe the underlying table only if exposed.
- Dry-run presence probes: 00Z partitions for Dec 19-25 are all present now (estimates 1.04-2.70 GB), which says
  nothing about when they landed.
- Conclusion: historical 00Z arrival times are **not recoverable** from metadata. Real 00Z latency needs the $0
  dry-run logger (`python -m sports.shadow.wn3_lag_logger`, launchd `com.sports.shadow.wn3lag`) running overnight
  across 00Z-11Z. It was not started here because that changes a live launchd job.

## 3. Edge-threshold and bucket decomposition (4-day L2 curves)

Disjoint buckets are run standalone (each gets the full $5k and caps), so bucket $/day do not add up to >= 8c.
The attribution rows split the champion's own >= 8c run by the order's edge bucket.
Fill rate = filled orders / 1-lot signals. Max DD: "true" = largest peak-to-trough % of equity; the earlier reports'
"max DD %" is the % recorded at the largest dollar drawdown (reference convention), which is lower when equity has grown.

| window | policy | signals | win % 1-lot | 1-lot EV c [95% CI] | avg price | avg p(1-p) | avg fee c | avg half-spread c | fill rate 1.0x | ct/order 1.0x |
|---|---|---|---|---|---|---|---|---|---|---|
| FY | >= 8c | 3,720 | 63.47 | +8.996 [+7.25, +10.72] | 0.525 | 0.2208 | 1.996 | 1.484 | 0.854 | 133.6 |
| FY | 8-10c | 1,689 | 62.29 | +6.458 [+4.06, +8.90] | 0.538 | 0.2223 | 1.998 | 1.406 | 0.893 | 90.7 |
| FY | 10-12c | 1,090 | 64.86 | +9.824 [+7.24, +12.76] | 0.530 | 0.2210 | 1.996 | 1.443 | 0.968 | 137.9 |
| FY | >= 10c | 2,430 | 63.83 | +10.064 [+7.87, +12.23] | 0.518 | 0.2205 | 1.995 | 1.560 | 0.909 | 158.2 |
| FY | >= 12c | 1,575 | 63.37 | +10.244 [+7.62, +12.95] | 0.511 | 0.2207 | 1.994 | 1.654 | 0.930 | 174.2 |
| Oct-Dec | >= 8c | 1,066 | 62.66 | +5.568 [+2.44, +8.86] | 0.551 | 0.2200 | 1.993 | 1.772 | 0.887 | 121.4 |
| Oct-Dec | 8-10c | 557 | 62.84 | +3.932 [-0.70, +8.45] | 0.569 | 0.2191 | 1.998 | 1.622 | 0.901 | 84.1 |
| Oct-Dec | 10-12c | 325 | 64.31 | +6.711 [+2.03, +11.51] | 0.556 | 0.2204 | 1.991 | 1.731 | 0.957 | 133.2 |
| Oct-Dec | >= 10c | 625 | 62.08 | +6.291 [+2.18, +10.56] | 0.538 | 0.2213 | 1.989 | 1.901 | 0.952 | 151.1 |
| Oct-Dec | >= 12c | 362 | 61.05 | +6.743 [+1.64, +12.19] | 0.523 | 0.2224 | 1.986 | 2.073 | 0.956 | 167.1 |
| Dec 1-18 | >= 8c | 178 | 60.11 | +1.281 [-6.18, +8.54] | 0.568 | 0.2202 | 2.000 | 1.930 | 0.882 | 117.5 |
| Dec 1-18 | 8-10c | 100 | 59.00 | -2.600 [-12.53, +6.70] | 0.596 | 0.2173 | 2.000 | 1.764 | 0.890 | 82.2 |
| Dec 1-18 | 10-12c | 52 | 69.23 | +9.923 [+0.11, +21.38] | 0.573 | 0.2197 | 1.981 | 2.057 | 0.962 | 127.0 |
| Dec 1-18 | >= 10c | 97 | 60.82 | +4.134 [-3.51, +12.54] | 0.547 | 0.2241 | 2.000 | 2.019 | 0.969 | 148.6 |
| Dec 1-18 | >= 12c | 56 | 55.36 | +0.214 [-13.97, +15.33] | 0.531 | 0.2265 | 2.000 | 2.106 | 0.982 | 166.9 |

| window | policy | $/day 1.0x [95% CI] | paired delta vs >= 8c 1.0x [95% CI] | $/day 1.5x [95% CI] | paired delta vs >= 8c 1.5x | max DD true % 1.0x / 1.5x | max DD $ 1.0x | ref-convention DD % 1.0x | worst day 1.0x (date) | worst city 1.0x |
|---|---|---|---|---|---|---|---|---|---|---|
| FY | >= 8c | $131.63 [$99.52, $165.09] | - | $107.13 [$77.60, $136.91] | - | 11.01 / 11.72 | $1,223.77 | 7.60 | -$867.62 (Apr 13) | KMSY -$361.68 |
| FY | 8-10c | $37.44 [$24.07, $50.93] | -$94.18 [-$122.22, -$66.47] | $25.71 [$16.33, $34.96] | -$81.41 | 8.02 / 5.51 | $933.30 | 6.50 | -$509.21 (Oct 5) | KSAT -$235.32 |
| FY | 10-12c | $45.36 [$29.95, $62.27] | -$86.27 [-$112.49, -$58.47] | $34.32 [$21.85, $47.64] | -$72.81 | 6.51 / 5.68 | $578.62 | 4.94 | -$305.95 (Mar 21) | KMSY -$199.64 |
| FY | >= 10c | $106.11 [$74.95, $136.20] | -$25.52 [-$37.90, -$12.91] | $91.47 [$63.08, $119.57] | -$15.66 | 14.15 / 12.70 | $1,330.97 | 8.69 | -$858.97 (Apr 13) | KMSY -$508.52 |
| FY | >= 12c | $79.91 [$53.28, $105.76] | -$51.71 [-$70.41, -$33.46] | $69.81 [$44.83, $93.45] | -$37.31 | 13.01 / 12.50 | $1,215.16 | 13.01 | -$759.67 (Mar 28) | KMSY -$461.44 |
| Oct-Dec | >= 8c | $75.61 [$15.95, $132.61] | - | $49.54 [$1.56, $96.66] | - | 14.66 / 13.54 | $1,017.92 | 9.16 | -$659.79 (Oct 21) | KSEA -$649.70 |
| Oct-Dec | 8-10c | $19.70 [-$9.00, $46.46] | -$55.92 [-$102.80, -$7.87] | $13.60 [-$5.56, $31.75] | -$35.95 | 18.15 / 12.34 | $933.30 | 18.15 | -$509.21 (Oct 5) | KSDF -$144.68 |
| Oct-Dec | 10-12c | $26.89 [-$2.05, $55.86] | -$48.73 [-$93.53, -$2.27] | $16.73 [-$6.17, $39.02] | -$32.81 | 8.40 / 7.27 | $532.58 | 7.24 | -$257.72 (Nov 27) | KSEA -$392.16 |
| Oct-Dec | >= 10c | $50.34 [-$3.89, $104.66] | -$25.27 [-$50.86, +$1.92] | $35.68 [-$11.04, $82.15] | -$13.86 | 11.34 / 12.13 | $1,038.18 | 11.19 | -$592.30 (Oct 21) | KSEA -$668.82 |
| Oct-Dec | >= 12c | $33.77 [-$7.93, $76.17] | -$41.84 [-$77.74, -$4.48] | $27.45 [-$9.39, $65.25] | -$22.09 | 8.64 / 8.02 | $518.89 | 6.97 | -$467.74 (Nov 8) | KDCA -$616.75 |
| Dec 1-18 | >= 8c | $20.38 [-$83.26, $120.34] | - | $10.63 [-$71.02, $85.15] | - | 12.79 / 12.60 | $714.86 | 12.79 | -$607.76 (Dec 4) | KHOU -$513.13 |
| Dec 1-18 | 8-10c | $5.60 [-$39.09, $49.82] | -$14.78 [-$85.18, +$57.50] | $9.36 [-$18.73, $38.94] | -$1.28 | 3.66 / 2.35 | $191.10 | 3.66 | -$191.10 (Dec 4) | KHOU -$136.24 |
| Dec 1-18 | 10-12c | $12.97 [-$36.23, $62.66] | -$7.42 [-$84.85, +$70.08] | $1.88 [-$44.23, $46.43] | -$8.76 | 6.31 / 7.15 | $332.37 | 6.31 | -$226.53 (Dec 4) | KSEA -$299.16 |
| Dec 1-18 | >= 10c | $14.29 [-$66.52, $88.86] | -$6.09 [-$50.57, +$39.29] | **-$6.42** [-$77.13, $56.61] | -$17.06 | 12.45 / 12.34 | $671.03 | 12.45 | -$536.38 (Dec 4) | KHOU -$421.82 |
| Dec 1-18 | >= 12c | $11.06 [-$57.16, $80.42] | -$9.32 [-$75.87, +$55.75] | $6.17 [-$45.46, $54.38] | -$4.47 | 8.59 / 5.99 | $453.85 | 8.59 | -$381.02 (Dec 4) | KSDF -$231.08 |

Attribution inside the champion >= 8c run (PnL of its filled orders by edge bucket):

| window | slip | 8-10c orders / $ / $/day / c per ct | 10-12c | >= 12c |
|---|---|---|---|---|
| FY | 1.0x | 1,192 / $9,476.50 / $32.91 / 8.73c | 777 / $9,833.40 / $34.14 / 9.30c | 1,207 / $18,598.47 / $64.58 / 8.85c |
| FY | 1.5x | 1,244 / $6,570.78 / $22.82 / 8.94c | 801 / $7,893.57 / $27.41 / 9.35c | 1,254 / $16,387.59 / $56.90 / 8.31c |
| Oct-Dec | 1.0x | 423 / $1,814.50 / $22.97 / 5.16c | 248 / $1,317.68 / $16.68 / 3.94c | 275 / $2,841.33 / $35.97 / 6.15c |
| Oct-Dec | 1.5x | 441 / $957.26 / $12.12 / 4.14c | 254 / $787.28 / $9.97 / 3.00c | 283 / $2,169.12 / $27.46 / 5.14c |
| Dec 1-18 | 1.0x | 74 / $239.06 / $13.28 / 4.04c | 39 / **-$158.96** / -$8.83 / -3.15c | 44 / $286.77 / $15.93 / 3.84c |
| Dec 1-18 | 1.5x | 79 / $211.40 / $11.74 / 5.47c | 40 / **-$234.49** / -$13.03 / -5.87c | 45 / $214.51 / $11.92 / 3.41c |

Reading:
- Higher thresholds do not lose money on the full year; they earn less because they drop trades. The 8-10c bucket
  is positive standalone in every window at 1.0x (FY $37.44/d, Oct-Dec $19.70/d, Dec $5.60/d).
- Fee drag cannot explain the gap: avg p(1-p) is 0.217-0.227 and fee 1.98-2.00c in every bucket.
- Fill rate is not the cause either: higher thresholds fill more often (FY 0.854 at >= 8c vs 0.930 at >= 12c) and
  size larger (134 vs 174 contracts/order).
- Half-spread paid rises with edge (FY 1.41c in 8-10c to 1.65c at >= 12c), a small effect.
- December is different: 8-10c 1-lot EV is -2.60c, yet its sized L2 PnL is positive (+$5.60/d) because Kelly sizing
  and the 3c sweep buffer skip weak trades; and the 10-12c bucket lost money inside the champion run
  (-$158.96, KSEA -$299.16) even though standalone 10-12c made +$233.36. With 39-52 December trades per bucket,
  none of these December bucket differences is distinguishable from noise.
- Tail: the worst December day for every policy is Dec 4 (-$607.76 at >= 8c, 1.0x); worst December city is KHOU
  (-$513.13 at >= 8c).

## Drawdown note

The daily PnL paths match the reference simulator exactly, but the "max DD %" in earlier reports (FY 7.60%,
Oct-Dec 9.16%) is the percentage recorded at the largest *dollar* drawdown. The largest peak-to-trough percentage
is FY 11.01% (Apr 15) and Oct-Dec 14.66% (Oct 21) at 1.0x. Dollar max DD is $1,223.77 FY and $1,017.92 Oct-Dec,
24.5% and 20.4% of the $5k bankroll. Sizing is fixed at $5k, so the dollar figure relative to $5k is the relevant
risk number.

## Health

`ws_recorder` status at 12:40 ET Dec 25: pid 52645, connected, seq_gaps 0, valid_books 288, write_errors 0,
free_disk_gib 14.00 (disk_mode normal). PIDs 5445, 62756, 52645, 14816 running and untouched.

## Still open

- Live 00Z arrival distribution (needs overnight $0 logger).
- Realized markouts of champion-style taker entries on the Dec 21-25 tape (not part of this audit).
- Dec 1-18 shows no champion advantage over the market-only placebo on traded brackets; the sealed Dec 19-25
  holdout is the next evidence, and 7 days cannot establish significance either way.
