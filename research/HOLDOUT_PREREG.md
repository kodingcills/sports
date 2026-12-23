# Pre-registered one-shot holdout evaluation: d0_00z_rev (h5_stack)

Status: LOCKED SPEC. Written 2026-12-22 (ET), before any post-2026-12-18 row was read, queried or scored.
Harness: research/eval_holdout_d0_rev.py. Any change to this file after the first holdout read must be
recorded in the "Amendments" section with a timestamp and reason, and the result must be reported as amended.

## 1. Purpose

Decide, once, whether the frozen pre-holdout champion d0_00z_rev (h5_stack), traded morning-only with an
edge-tiered L2 taker sweep, keeps a net-of-cost edge on climate dates the research never looked at
(2026-12-19 onward). Simulation on <= 2026-12-18 is profitable (Oct-Dec $5k fixed: $73.2/day at 1.0x L2
slippage, $51.7/day at 1.5x) but December 1-18 was weak ($16.0/day, $7.4/day at 1.5x; +1.28c/contract at
>= 8c). The holdout decides whether December was noise or a permanently sharper market.

## 2. Holdout window

- Holdout climate dates: 2026-12-19 .. HOLDOUT_END inclusive.
- HOLDOUT_END = the latest climate date that is fully settled (every KXHIGH market of that date for all 24
  stations has a final result) AND whose ET tape day has closed, at the moment Gate 1 is declared cleared.
  It is written into the run manifest before scoring. It is never moved afterwards.
- Minimum length: 7 settled holdout climate dates. With fewer, the verdict is INCONCLUSIVE (not GO).
- Gate 1 prerequisite: 3-5 clean days of live WS L2 tape (ws_recorder, 0 sequence gaps on the analysed days).

## 3. Frozen model

- Model: d0_00z_rev, h5_stack. Heads: p_market + EMOS+, LightGBM residual, CatBoost residual, MLX dist net,
  hurdle BQN (ACI-tempered). Feature set step2b_arm2_wn3_rev = step2b_arm2_wn3 with d0 00Z WeatherNext 3
  features + revision features wn3_rev_mean, wn3_rev_spread, wn3_rev_prob (d0 00Z minus d-1 17Z).
- Training cutoff: every head, EMOS+, the ACI temperature and the HybridStack weights are fit ONLY on rows
  with climate_date <= 2026-12-16 (the block-22 start 2026-12-19 minus the 3-day embargo used by all 21
  rolling blocks). The fitted objects are then applied unchanged to every holdout date.
- Zero refitting on holdout: no rolling re-block inside the holdout, no ACI updates on holdout outcomes,
  no recalibration, no threshold or policy change after seeing any holdout result.
- Note: no serialized model objects exist on disk. The dev artifacts are out-of-fold predictions
  (data/train_wn3_d0_00z_preds.parquet, column d0_rev_h5_stack, climate dates 2026-03-06 .. 2026-12-18).
  "Frozen" therefore means "frozen training procedure + frozen cutoff", reproduced by code, not a pickle.
- Causality: a d0 00Z WeatherNext row may be used at an anchor only if its observed arrival time is
  <= the anchor time. wn3_available_utc = init + 8.5h is an assumption until the live 00Z arrival probe
  measures it. If measured 00Z arrival is after the 06h local anchor for a station, that station-day's 06h
  rows are dropped from the 06h policy (never back-filled with later data), and the 06h-only policy is
  reported with that exclusion.

## 4. Pre-registered policies (4 scored combinations x 2 slippage multipliers)

Hours (station-local): A = 06h+10h (primary), B = 06h-only (secondary).
Edge tier: X = >= 8c (primary), Y = >= 10c.
Sizing, identical to research/sim_d0_rev_policy.py / research/eval_oct_dec_edge_levers.py:
- Candidates: 20-80c two-sided real bid/ask quotes, model_ev > 0 and abs_edge >= tier; filter first, then
  1 signal per market_ticker (first qualifying), dedupe_first_contract.
- Edge-tiered sweep: largest N <= 200 such that marginal price at N + taker fee <= win probability - 3c buffer.
- Quarter-Kelly stake on 1-lot cost at touch; per-city cap 5% and per-day cap 25% of bankroll.
- Bankroll $5,000 fixed (non-compounding).
- Execution cost: multi-day WS L2 book-walk curves (station/hour, then station, then hour, then overall;
  KSAN skips city curves, as in dev), IOC partial fills, at 1.0x and 1.5x the measured walk slippage.
- Taker fee: ceil-to-cent 0.07*P*(1-P) per contract (1-lot convention, conservative).
Primary decision cell: A + X (06h+10h, >= 8c) at $5k.

## 5. Metrics (computed on holdout dates only)

1. Net $/day at $5k fixed, after L2 walk slippage, at 1.0x and 1.5x; 3-day block bootstrap 95% CI.
2. Per-contract EV: 1-lot deduped net PnL in cents at touch, >= 8c and >= 10c, with 3-day block bootstrap CI.
3. City breadth: number of stations with positive 1-lot PnL among stations with >= 1 qualifying trade.
4. Single-city concentration: the largest station share of total net PnL. If total net PnL <= 0 the
   concentration test counts as FAILED.
5. Log-loss vs market: mean binary log-loss difference (model - market) on 20-80c rows at 06h+10h,
   with 3-day block bootstrap CI. Negative = model better than market.

## 6. Verdict rules (primary cell A+X unless stated)

GO (all must hold):
- $/day at 1.0x > 0 AND $/day at 1.5x > 0, and the 1.0x 95% CI lower bound > -$10/day.
- 1-lot per-contract EV at >= 8c > 0.
- City breadth >= 50% of traded stations.
- Single-city concentration <= 50%.
- Log-loss difference vs market <= +0.005.
- At least 7 settled holdout dates.

CONDITIONAL (not GO, not NO-GO): $/day at 1.0x > 0 but at least one GO condition fails; or fewer than 7
settled dates (INCONCLUSIVE). Action: no live capital; extend paper observation only, with a new
pre-registration for any further test.

NO-GO (any one):
- $/day at 1.0x <= 0.
- 1-lot per-contract EV at >= 8c <= 0 AND at >= 10c <= 0.
- Log-loss difference vs market > +0.010 with CI lower bound > 0.

Secondary cells (B, Y) are reported alongside and cannot turn a primary NO-GO into GO. If the primary is
CONDITIONAL and 06h-only >= 8c meets every GO condition, the verdict may be reported as
"CONDITIONAL - 06h-only candidate", which still requires its own pre-registered confirmation.

## 7. One-shot discipline

- The harness refuses to score unless BOTH --unlock-holdout and --confirm-gate1-cleared are passed.
- Exactly one scored run. Re-running after seeing results is a protocol violation and must be disclosed.
- --dry-run never reads holdout rows: dev predictions are read with a climate_date <= 2026-12-18 filter,
  and any holdout input is checked by parquet metadata / file existence only.
- No BigQuery pulls are performed by the harness. Building holdout features (market snapshots, labels,
  d0 00Z and d-1 17Z WeatherNext) is a separate, explicitly approved step.

## 8. Known blockers before the scored run (as of 2026-12-22)

- Holdout feature frames do not exist yet: the placetime/spatial-oos frame and eval parquets end at
  2026-12-18 (parquet metadata), and data/wn3_24stn_d0_00z.parquet and data/wn3_24stn_d1.parquet end at
  2026-12-18.
- Multi-day L2 curves: only 2026-12-21 is closed and compressed so far.

## Amendments

(none)
