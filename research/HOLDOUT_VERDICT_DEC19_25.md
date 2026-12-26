# KXHIGH sealed holdout, 2026-12-19 .. 2026-12-25: NO-GO

Scored once on 2026-12-26 at 15:54:59 UTC (10:54 AM ET). Frozen d0_00z_rev (h5_stack), trained <= 2026-12-16, no refit. $0 live capital (simulated fixed $5,000).

## Verdicts

| rule | verdict |
|---|---|
| HOLDOUT_PREREG.md Section 6 | **NO-GO**. All three NO-GO triggers fire. |
| Locked walk-away rule (2026-12-25) | **Breached: walk away from KXHIGH.** |

Section 6 NO-GO triggers (any one is enough):

| trigger | value | fires |
|---|---|---|
| $/day 1.0x <= 0 | -$92.23 | yes |
| 1-lot EV <= 0 at >=8c AND at >=10c | -9.96c and -3.91c | yes |
| ΔLL > +0.010 with CI lower > 0 | +0.01514 [+0.00278, +0.02834] | yes |

GO conditions (all had to hold; 1 of 8 did):

| condition | value | pass |
|---|---|---|
| $/day 1.0x > 0 | -$92.23 | no |
| $/day 1.5x > 0 | -$65.86 | no |
| 1.0x CI lower > -$10/day | -$222.20 | no |
| 1-lot EV >=8c > 0 | -9.96c | no |
| city breadth >= 50% | 35.0% (7/20) | no |
| single-city concentration <= 50% | undefined (total PnL negative); harness records it as not met | no |
| ΔLL <= +0.005 | +0.01514 | no |
| >= 7 settled dates | 7 | yes |

Walk-away clauses: $/day breached, breadth breached, ΔLL breached, single-city share not evaluable (no positive total).

## Primary and secondary cells

$/day is over 7 dates; CIs are 95% block bootstrap (block 3). L2 slippage from the 5-day WS curves at 1.0x and 1.5x.

| cell | 1-lot n | 1-lot EV [CI] | breadth | $/day 1.0x [CI] | $/day 1.5x | total 1.0x / 1.5x | orders | avg deployed/day | max DD |
|---|---|---|---|---|---|---|---|---|---|
| 06h+10h, >=8c (**primary A+X**) | 46 | -9.96c [-20.00, +4.31] | 7/20 (35.0%) | -$92.23 [-$222.20, $27.19] | -$65.86 | -$645.59 / -$460.98 | 39 | $315.66 | 15.56% |
| 06h+10h, >=10c | 23 | -3.91c [-20.13, +12.30] | 4/11 (36.4%) | -$54.71 [-$145.74, $25.32] | -$43.29 | -$382.95 / -$303.06 | 22 | $205.71 | 10.2% |
| 06h only, >=8c | 22 | -23.23c [-41.50, -1.30] | 3/14 (21.4%) | -$82.84 [-$194.34, $13.62] | -$57.50 | -$579.85 / -$402.51 | 17 | $191.55 | 13.87% |
| 06h only, >=10c | 9 | -21.56c [-52.71, -1.73] | 2/6 (33.3%) | -$49.86 [-$129.86, $18.07] | -$43.39 | -$349.03 / -$303.72 | 8 | $101.43 | 9.09% |

1.5x loses fewer dollars than 1.0x because the sweep buys less when slippage is higher. Secondary cells cannot rescue a primary NO-GO, and none is positive.

## Log loss vs market (06h+10h, mid 20-80c)

n=539 rows. Model 0.63781, market 0.62267, ΔLL +0.01514, CI [+0.00278, +0.02834]. The model was worse than the market price and the CI excludes zero.

## Per-city PnL, primary A+X

| station | 1.0x | 1.5x |
|---|---|---|
| KLAX | -$217.31 | -$160.79 |
| KMDW | -$212.07 | -$175.50 |
| KMSY | -$112.22 | -$76.83 |
| KDCA | -$75.92 | -$49.75 |
| KNYC | -$72.08 | -$43.91 |
| KATL | -$54.31 | -$21.96 |
| KSAT | -$53.60 | -$41.36 |
| KSDF | -$17.13 | -$6.62 |
| KAUS | -$8.50 | -$1.32 |
| KPHX | -$7.93 | -$4.35 |
| KHOU | -$7.34 | -$2.15 |
| KOKC | -$1.96 | $0.95 |
| KTTN | $10.29 | $7.20 |
| KSFO | $14.14 | $8.31 |
| KDEN | $23.18 | $9.43 |
| KMSP | $24.89 | $14.45 |
| KMIA | $41.43 | $34.49 |
| KPHL | $80.85 | $48.73 |

## Gate 1: 5-day L2 replay (Dec 21-25)

0 true sequence gaps on all 5 closed days; 792 morning book-sides, 223 markets, 24 stations; pooled median spread 3.0c, 50-contract median slip 0.96c. Dev anchor with these curves (<= 2026-12-18): Oct-Dec $73.47 / $49.04 per day (1.0x / 1.5x), Dec 1-18 $20.03 / $9.93. Full table: research/WS_L2_DEPTH_5DAY.md.

## One-shot discipline

- HOLDOUT_END = 2026-12-25 locked at 15:23:16 UTC, after all 24 series were confirmed finalized (5 Pacific/Vegas series re-checked 15:22:56 UTC), before any feature build or scoring.
- HOLDOUT_PREREG.md sha256 3cf3a734a622b76d1cdf5f55617ad9267aada85a41e9cb8dda47add32ca20924, unchanged. Harness unchanged from HEAD.
- eval_holdout_d0_rev.py run exactly once with --unlock-holdout --confirm-gate1-cleared. rerun_disclosed = false.
- Holdout predictions sha256 3c9364fe70680f7b9ed3a893138b6582bbf6e451b524824eacd1e3f86a8399cc; L2 curves sha256 ffa4e4fa345ec71071a1758f211a4ef13d57380d38ce71bebdadf3a3b76b688d.
- No model-vs-outcome metric was computed before the scored run.
- 3,900 holdout rows, 7 dates, 24 stations per date (23 on Dec 24: KSAN absent). 0 rows missing d0 00Z, d-1 or prediction.

## Disclosures (all before scoring)

1. **LAMP rows restored for pre-holdout dates.** The first rebuild of Dec 17-18 mismatched dev on 18 LAMP-derived columns. IEM serves hourly LAV runs only for about the last week and thins older days to 00/06/12/18Z. The new `lamp_restore` stage copies the cached dev LAMP rows (init < 2026-12-19, 0 value conflicts) into the holdout store. Runs from Dec 19 on come from the fresh fetch (hourly from Dec 19 about 07Z). After it, 137/137 feature columns match; in assemble, 153 columns match and prediction differences are 0.0.
2. **BigQuery per-query cap changed.** The 350 GB cap rejected the ~2 TB dry-run upper bound. It now follows the dev backfill pattern (dry_est x 1.1 + 100 MB), with aborts on actual bytes (> 50 GB day 1, > 300 GB total).
3. An earlier settlement poller hit HTTP 429 and logged false "not settled" lines. It was stopped; finality was re-verified with paced requests.

## WeatherNext arrival time

Dev assumes 00Z + 8.5h (08:30Z). The one live measurement is 2026-12-26 00Z arriving 07:29:41Z (449.68 min, 7h30m). Both precede 06:00 local at all 24 stations (11:00Z or later), and no 06h/10h holdout row precedes either bound. This was measured on Dec 26 only, not on Dec 19-25.

## Cost

BigQuery: 16 queries, 30,905,729,024 bytes billed (30.9 GB), $0.19. Live capital: $0.

## Daemon health (10:55 AM ET)

l2daemon 5445, compa_daemon 62756, ws_recorder 52645, obs_latency_logger 14816, wn3_00z_lag_logger 15325 all alive. ws_recorder seq_gaps 0, write errors 0. l2daemon had a few rate_limited cycles (6 of 99 since 10:22 ET, 1-3 each) while the feature build was calling Kalshi; latest cycle 0. compa_daemon latest 0. wn3 logger 0 errors, 0 bytes billed. Free disk 15.28 GiB. **No daemon was stopped.**

## Limits

7 dates and 46 1-lot signals is a short window: the 1-lot EV and $/day CIs include zero. The ΔLL CI does not. The pre-registered rule does not allow extending or re-running this window.
