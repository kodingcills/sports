# KXRAIN: WeatherNext 3 precipitation edge, out-of-sample falsification

Dev window only: climate dates 2026-07-15 to 2026-12-18. Nothing after 2026-12-18 was read or scored.
Offline research only. Live capital used: **$0**. The `src/` tree and the live daemons were not touched.

## Verdict: NO-GO

WeatherNext 3 (WN3) precipitation forecasts do **not** add measurable information beyond the Kalshi KXRAIN
mid at 06:00 or 10:00 local time. The stacked market+WN3 model does not beat the raw market mid on log loss in
any universe/hour, and every block-bootstrap 95% CI for that difference contains 0. A pure WN3 model is clearly
worse than the market. Taker trades priced net of the Kalshi fee, the spread and slippage have per-trade EV
whose 95% CI contains 0 in every configuration tested.

The one positive-looking pattern is **not** a WN3 edge. In contested markets (mid 20-80c) the market
overprices rain: at 06h, contested mids average 0.481 while the realized YES rate is 0.408. Because of that,
simply buying NO on every contested market at the touch, with no model at all, earned **+4.31c/contract** net
(434 trades, CI [-1.86, +10.18]c). That is as good as or better than the WN3 stack's selected trades
(+5.15c on 62 trades, CI [-5.85, +14.52]c). The stack's YES-side trades lost money (-7.6c/contract at 06h).
This rain-overpricing bias is itself unproven (its CI also contains 0), it lost in October (-7.7c), and it is a
market-structure question, not evidence that WN3 helps.

## Data coverage

| Item | Value |
|---|---|
| Climate dates | 2026-07-15 .. 2026-12-18 |
| Settled binary KXRAIN markets | 4,376 (4,381 listed at or before the cap; 5 scalar settlements excluded) |
| Dataset rows | 8,752 (each market at 06h and 10h local civil time) |
| Stations | 39 (44 city codes; launch-day aliases COL/DET/MIL/PROV/TAM map to the same ICAO) |
| WN3 join | 0 rows missing; 6,123 station-days, d0 00Z and d-1 17Z, all full 24h CLI days |
| 06h | 3,523 tradable; 777 contested 20-80; 1,472 in the 05-95 band |
| 10h | 3,535 tradable; 664 contested 20-80; 1,226 in the 05-95 band |
| OOS window (walk-forward) | 2026-09-09/11 .. 2026-12-18, 6 expanding blocks, 2-day purge gap |
| BigQuery cost | 256.915 GB billed = **$1.61** at $6.25/TB (cap was $1.50; exceeded by $0.11; no further queries) |
| Kalshi API | 4,383 calls, **1** HTTP 429 (retried with backoff), 0 errors |

Forecast timing: the d0 00Z run is 10-14h old at the 06h anchor and 14-18h old at 10h, so it was available
before both anchors. No timing leak.

### Early closes and missing candles
- `close_time` before the anchor: 0 markets at 06h, 2 at 10h (launch-day listings KXRAIN-26OCT10-TAM and
  KXRAIN-26OCT07-IND). 5 launch-day markets opened after the anchor and are excluded.
- Early close happens when rain has already fallen, and it shows up in the book, not in `close_time`. At 06h,
  453 rows show bid 0.99 / ask 1.00, and at 10h 589 do. **All of them settled YES.** They fail the two-sided
  test (ask < 1), so they are correctly excluded as untradable.
- Kalshi omits hourly candles for hours with no book change. 400 rows at 06h and 248 at 10h had no candle
  ending exactly at the anchor. Carrying the last earlier candle forward recovers only pinned quotes
  (mid <= 5c or >= 98c), and **0** of them would be contested 20-80. So the missing candles do not affect the
  contested evaluation set.

### CLIIAH vs CLIHOU (Houston)
HOU markets settled on CLIIAH (Bush) from 2026-07-15 to 2026-08-13 (25 markets) and on CLIHOU (Hobby) from
2026-08-14. WN3 was pulled at KHOU. The 50 CLIIAH rows (48 tradable, 23 contested) were excluded. All of them
fall inside the initial training window, before the first OOS block (Sep 9-11), so they cannot affect any OOS
score. At most they slightly perturb training. Immaterial.

## OOS skill vs Kalshi mid

Positive delta means the second model has lower log loss. CI = 3-day date-block bootstrap.

| Universe / hour | n | mid LL / Brier | mkt-recal LL / Brier | pure WN3 LL / Brier | stack LL / Brier | dLL stack-vs-mid [95% CI] | dLL pure-vs-mid [95% CI] |
|---|---|---|---|---|---|---|---|
| tradable 06h | 2,556 | 0.1669 / 0.0515 | 0.1787 / 0.0553 | 0.2018 / 0.0605 | 0.1660 / 0.0523 | +0.00087 [-0.00289, +0.00435] | -0.03493 [-0.04562, -0.02509] |
| tradable 10h | 2,590 | 0.1354 / 0.0415 | 0.1431 / 0.0426 | 0.1749 / 0.0525 | 0.1363 / 0.0425 | -0.00087 [-0.00482, +0.00275] | -0.03948 [-0.05331, -0.02706] |
| contested 06h | 434 | 0.6250 / 0.2173 | 0.6389 / 0.2236 | 0.6566 / 0.2300 | 0.6253 / 0.2175 | -0.00032 [-0.01203, +0.01016] | -0.03167 [-0.06550, +0.00107] |
| contested 10h | 364 | 0.6284 / 0.2198 | 0.6346 / 0.2227 | 0.6923 / 0.2476 | 0.6304 / 0.2210 | -0.00202 [-0.01545, +0.01157] | -0.06394 [-0.10627, -0.02139] |

Notes:
- The stack's Brier score is slightly *worse* than the mid everywhere (e.g. 0.0523 vs 0.0515 at tradable 06h).
- The market-recalibrated baseline (LightGBM on logit mid, spread and hour) is worse than the raw mid. Beating
  it therefore means nothing, and the stack-vs-recal deltas are not evidence of edge.
- Blocks are mixed. The stack wins some blocks narrowly (tradable 06h block 3: +0.0075 [+0.0017, +0.0130]) and
  loses others clearly (block 2, Oct 14-29: -0.0119; contested pooled block 2: -0.0556 [-0.0940, -0.0212]).
- Station breakdown: the stack beats the mid at 23 of 39 stations (tradable 06h), 22 of 39 (tradable 10h),
  21 of 34 (contested 06h) and 16 of 33 (contested 10h). That is a coin flip, with no station cluster.
- Revision signal (d0 00Z minus d-1 17Z): correlation with the market residual (y - mid) is -0.006 (tradable
  06h), -0.010 (tradable 10h), -0.017 (contested 06h) and -0.034 (contested 10h). The revision carries no
  information beyond the mid.
- Wet vs dry forecast split (WN3 d0 day mean >= 0.05 in vs below): contested 06h wet n=298, LL mid 0.6278 vs
  stack 0.6300; dry n=136, LL mid 0.6188 vs stack 0.6150. Neither split shows a stack gain.
- Contested 06h/10h mid calibration shows YES overpricing in most bins, e.g. 06h mid [0.20,0.30): predicted
  0.246 vs observed 0.162; [0.40,0.50): 0.448 vs 0.340; [0.70,0.80): 0.748 vs 0.649.

## Net-of-cost economics (stack model, taker)

Costs: buy at the touch (YES ask, or NO = 1 - YES bid), plus the Kalshi taker fee ceil(0.07 p (1-p)) rounded up
to the cent, plus slippage. Slippage is shown as additive cents and as spread multiples: 1.0x = touch,
1.5x = touch + half the spread, 2.0x = touch + the full spread. Quarter-Kelly on a $5k bankroll, capped at 5%
per trade. Sharpe is annualized from daily PnL over all OOS dates. PnL/day is quarter-Kelly $/day.

| Config (slip 1.0x / touch) | trades | YES/NO | hit | EV/contract [95% CI] | Kelly PnL | $/day [95% CI] | Sharpe | max DD |
|---|---|---|---|---|---|---|---|---|
| tradable 06h, contested, edge>=5c | 122 | 31/91 | 0.574 | -0.21c [-7.12, +6.93] | -$268 | -2.71 [-34.70, +27.77] | -0.26 | 36.4% |
| tradable 06h, contested, edge>=8c | 74 | 11/63 | 0.568 | +1.74c [-6.09, +11.02] | +$153 | +1.55 [-29.96, +32.28] | 0.15 | 28.7% |
| tradable 10h, contested, edge>=5c | 97 | 22/75 | 0.619 | +2.83c [-4.40, +10.80] | +$703 | +7.10 [-30.26, +39.35] | 0.63 | 29.7% |
| contested-trained 06h, edge>=5c | 62 | 14/48 | 0.645 | +5.15c [-5.85, +14.52] | +$1,438 | +14.82 [-13.91, +41.52] | 1.71 | 20.3% |
| contested-trained 10h, edge>=8c | 28 | 7/21 | 0.679 | +12.96c [-6.39, +31.97] | +$1,544 | +15.92 [-12.81, +48.32] | 1.94 | 14.3% |
| **Baseline: always NO, contested 06h, no model** | 434 | 0/434 | 0.592 | **+4.31c [-1.86, +10.18]** | flat 1%/trade: +$2,353 | +24.26 [-8.29, +54.98] | 2.98 | 23.1% |
| Baseline: always NO, contested 10h, no model | 364 | 0/364 | 0.582 | +1.81c [-4.15, +7.83] | flat 1%/trade: +$807 | +8.32 [-15.61, +31.31] | 1.36 | 19.0% |

Slippage stress on the stack, EV/contract:
- tradable 06h, contested, edge>=5c: 1.0x -0.21c, 1.5x +1.44c, 2.0x +1.75c. It does not fall monotonically
  because higher costs filter out marginal trades.
- tradable 06h, edge>=8c: +1.74c, +1.40c, -0.57c.
- tradable 10h, edge>=5c: +2.83c, -0.87c, +1.69c.
- contested-trained 10h, edge>=8c: +12.96c, +7.69c, -0.95c.
- always-NO baseline 06h: +4.31c, +3.33c, +2.36c. At 10h: +1.81c, +0.89c, -0.01c.

Every stack CI contains 0. Quarter-Kelly drawdowns of 20-36% on a $5k bankroll are large relative to the PnL.
City concentration: in positive configurations the top city holds 32-75% of PnL (KDEN, KMIA, KLAS, KPIT), and
only 52-68% of traded cities are positive.

## Critical flaws and caveats
1. **Short history.** About 5 months, and only ~97-99 OOS dates. Contested OOS samples are 364-434 rows, and
   stack trade counts are 28-122. The CIs are wide (+/-6 to +/-20c), so this test can rule out a large edge but
   not a small one.
2. **The NO bias confounds attribution.** Any strategy that leans NO in contested markets inherits the
   market's rain overpricing. The stack is 64-85% NO-side trades, so its positive point estimates are mostly
   this bias. A WN3 edge has to be judged against the always-NO baseline, not against zero.
3. **Multiple comparisons.** 2 universes x 3 scopes x 2 models x 2 bands x 4 thresholds x 7 slippage settings.
   The best cell (contested-trained 10h, edge>=8c, +12.96c, n=28) is exactly what selection over noise produces.
4. **Fill realism.** Hourly candle closes at the touch assume the quoted size was available. Depth was not
   checked historically. The live snapshot shows a median 69 contracts at the YES touch near the money.
5. **Quarter-Kelly sizing uses model probabilities** that are not better calibrated than the mid, so the Kelly
   PnL is noisier than flat staking.
6. The contested spreads are wide in the tail (p90 about 11c, p99 about 70c), which limits how much of any
   small edge could be harvested.

## Unanswered questions
- Is the contested rain-overpricing (favorite-longshot / YES bias) real and persistent? It needs the
  post-Dec-18 holdout, scored once, pre-registered, and ideally more history.
- Would maker (resting) orders change the economics? This test priced taker fills only.
- Do later WN3 runs (e.g. 06Z/12Z) or hourly obs-conditioned updates add anything by 10h-14h? Not tested, and
  it would need new data.

## Next step
Stop spending on WN3 precipitation for KXRAIN. If anything KXRAIN-related continues, pre-register a single
holdout test of the model-free contested NO bias (fixed band 20-80c, fixed 06h anchor, taker at touch + fee,
with 1.5x slippage stress) on climate dates after 2026-12-18. Do not tune it on the dev window first.

## Reproduction
- `research/pull_wn3_kxrain_precip.py`: WN3 BigQuery pull (already done; do not re-run).
- `research/build_kxrain_dataset.py`: Kalshi candles and dataset build.
- `research/eval_kxrain_falsification.py`: walk-forward evaluation. Outputs are in `data/kxrain/` (not committed).
