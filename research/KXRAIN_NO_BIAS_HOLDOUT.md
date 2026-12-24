# KXRAIN: holdout check of the model-free contested 06h always-NO bias

Pre-registered follow-up to `research/KXRAIN_FALSIFICATION.md`. Holdout = settled binary KXRAIN markets with
climate date strictly after 2026-12-18. Offline research only. Live capital used: **$0**. BigQuery queries: **0**
($0). Only the public Kalshi REST API was used (market listings and hourly candles). `src/`, the KXHIGH holdout
data and the live daemons were not touched.

## Verdict: NO-GO (not confirmed; the holdout is far too small to decide)

The primary pre-registered test, buying NO on every contested (mid 20-80c) KXRAIN market at 06:00 local, stays
positive on the holdout but is small and statistically empty:

- **+2.59c/contract** at 1.0x slippage (touch) and **+1.50c** at 1.5x, on **22 trades over 3 dates**.
- The point estimate is below the dev-window +4.31c / +3.33c, and it is carried by one day and one city.
  Dec 22 supplies 15 of the 22 trades and +$1.53 of the +$0.57 flat 1-contract total. Without Dec 22 the other
  7 trades lose **-$0.96**. Without the top city (KTPA, 1 trade) EV is **-0.86c**.
- Dec 21 lost **-32.0c/contract** (3 trades), and Dec 19 had **0** contested markets (33 of 37 markets were
  tradable, all priced at or below 19c mid; it was a dry day).
- Usable 95% CIs all contain 0: date-cluster bootstrap [-32.0, +10.2]c at 1.0x and [-33.3, +9.1]c at 1.5x.

Nothing here justifies capital. The bias is not falsified either; 22 trades cannot separate a +4c edge from zero.
If KXRAIN is revisited, the only honest option is to keep accumulating settled post-Dec-18 dates untouched and
re-score the same frozen rule once, later, with a pre-set minimum sample. Do not tune the band, hour or side.

## Holdout coverage

| Item | Value |
|---|---|
| Settled climate dates after 2026-12-18 | **2026-12-19 .. 2026-12-22** (4 dates, not 5) |
| Settled binary markets | 151 (0 scalar settlements) |
| Dec 23 status at pull time (08:17 ET, Dec 24) | not settled: 31 `determined` (22 yes / 9 no), 8 `closed` with no result. Excluded by the same `finalized`/`settled` status filter as the dev build |
| Dec 24-25 | `active` (82 markets), excluded |
| 06h | 126 tradable, **22 contested 20-80** |
| 10h | 124 tradable, **15 contested 20-80** |
| Early close / opened after anchor | 0 / 0 at both hours |
| Missing candle exactly at anchor | 15 rows at 06h, 13 at 10h; carrying the previous candle forward gives bid 0.00 / ask 0.01 in every case (pinned dry), so 0 would be contested |
| Pinned 0.99/1.00 books (rain already fell) | 9 at 06h, 14 at 10h, all settled YES, excluded as not two-sided (ask < 1 fails) |
| Houston | all 4 HOU markets settle on CLIHOU, no station mismatch |
| BigQuery | 0 queries, $0.00 |
| Kalshi API (pull run) | 158 calls, 1 HTTP 429 (retried with backoff), 0 errors; paced at <= 2.4 req/s |

Dec 23 was expected to be settled but was not at scoring time. It was **not** scored, not even as a
sensitivity, so its known `determined` outcomes cannot influence this result. It can be added later as part of
a single pre-declared extension.

## Definitions (identical to the dev build and evaluation)

- Listing, station timezone per city code, 06h/10h local civil-time anchors, candle-at-anchor snapshot,
  two-sided quote test, early-close and opened-after-anchor filters, and the contested band
  `0.20 <= mid <= 0.80`: copied from `research/build_kxrain_dataset.py`.
- Trades and statistics are computed by importing `trades_for` and `trade_stats` from
  `research/eval_kxrain_falsification.py` (`force_side="no"`, `slip_mult`), so pricing is identical:
  NO price = `1 - yes_bid + (slip_mult - 1) * spread`, capped at 0.99; 1.0x = touch, 1.5x = touch + half the
  spread, 2.0x = touch + full spread. Taker fee `ceil(round(0.07*p*(1-p)*100, 9))/100`.
- An independent manual recomputation of EV matched the imported function exactly at all three slippage levels
  and both hours.
- No band, hour, side or threshold was changed after looking at the holdout.

## Primary test: 06h contested 20-80c, always NO

| Slippage | trades | NO win rate | avg NO price | EV/contract | dev-block CI | date-cluster CI | trade iid CI | flat 1% of $5k PnL | $/day | Sharpe | max DD |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0x (touch) | 22 | 0.636 | 0.591 | **+2.59c** | degenerate | [-32.00, +10.20]c | [-18.96, +22.50]c | +$138.90 | +$34.72 | 5.10 | 1.74% |
| 1.5x | 22 | 0.636 | 0.602 | **+1.50c** | degenerate | [-33.33, +9.10]c | [-19.84, +21.27]c | +$111.38 | +$27.85 | 4.44 | 1.77% |
| 2.0x | 22 | 0.636 | 0.613 | +0.36c | degenerate | [-34.67, +7.93]c | [-20.91, +20.05]c | +$85.23 | +$21.31 | 3.69 | 1.79% |

Calibration: mean 06h contested mid **0.421** vs realized YES rate **0.364** (gap +5.7c). ROI on cost at 1.0x:
+4.24%. Flat 1-contract total: +$0.57.

The dev evaluator's EV CI is a 3-day moving date-block bootstrap. With only 3 trade dates every resample is a
rotation of the same 3 dates, so it collapses to a point ([2.591, 2.591]) and is meaningless here. The
date-cluster CI resamples whole dates with replacement; the trade-level CI ignores same-day weather
correlation and is optimistic. The $/day, Sharpe and CI figures for the flat 1% stake are computed over only 4
calendar dates and should not be read as performance estimates.

Spread on contested 06h rows: median 2c, mean 2.27c, p90 4c, max 6c.

### Per-date breakdown, 06h

| Date | markets | tradable | contested | mean mid | YES rate | NO win rate | EV 1.0x | EV 1.5x | flat 1ct PnL 1.0x |
|---|---|---|---|---|---|---|---|---|---|
| Dec 19 | 37 | 33 | 0 | n/a | n/a | n/a | n/a | n/a | $0.00 |
| Dec 20 | 38 | 35 | 4 | 0.279 | 0.250 | 0.750 | 0.00c | -0.88c | $0.00 |
| Dec 21 | 38 | 27 | 3 | 0.380 | 0.667 | 0.333 | -32.00c | -33.33c | -$0.96 |
| Dec 22 | 38 | 31 | 15 | 0.467 | 0.333 | 0.667 | +10.20c | +9.10c | +$1.53 |
| Dec 23 | not settled at scoring time | | | | | | | | |

### City concentration, 06h, 1.0x

18 cities traded, 11 positive. Top city KTPA: 1 trade, +$0.75, which is **132%** of the +$0.57 total because
other cities net negative. EV excluding KTPA: **-0.86c/contract**. Largest losers: KSAT (2 trades, -$1.38),
KIND (-$0.74), KDFW (-$0.50).

| City | trades | wins | flat 1ct PnL |
|---|---|---|---|
| KTPA | 1 | 1 | +$0.75 |
| KORD | 1 | 1 | +$0.57 |
| KSGF | 1 | 1 | +$0.56 |
| KMKE | 1 | 1 | +$0.44 |
| KMCO | 1 | 1 | +$0.41 |
| KDEN | 1 | 1 | +$0.34 |
| KCLE | 1 | 1 | +$0.32 |
| KSTL | 1 | 1 | +$0.27 |
| KDTW | 1 | 1 | +$0.26 |
| KSDF | 1 | 1 | +$0.26 |
| KLEX | 1 | 1 | +$0.17 |
| KAUS | 3 | 2 | -$0.13 |
| KATL | 1 | 0 | -$0.27 |
| KMSP | 2 | 1 | -$0.35 |
| KDJT | 1 | 0 | -$0.41 |
| KDFW | 1 | 0 | -$0.50 |
| KIND | 1 | 0 | -$0.74 |
| KSAT | 2 | 0 | -$1.38 |

## Side-by-side with the dev window (walk-forward OOS, Sep 10 - Dec 18)

| Metric, contested always NO | Dev 06h | Holdout 06h | Dev 10h | Holdout 10h |
|---|---|---|---|---|
| trades | 434 | 22 | 364 | 15 |
| mean mid | 0.481 | 0.421 | 0.465 | 0.430 |
| realized YES rate | 0.408 | 0.364 | 0.418 | 0.267 |
| mid - YES gap | +7.3c | +5.7c | +4.7c | +16.3c |
| NO win rate | 0.592 | 0.636 | 0.582 | 0.733 |
| avg NO price, 1.0x | 0.529 | 0.591 | 0.544 | 0.579 |
| EV 1.0x [95% CI] | +4.31c [-1.86, +10.18] | +2.59c [-32.00, +10.20] | +1.81c [-4.15, +7.83] | +13.47c [+5.33, +23.00] |
| EV 1.5x [95% CI] | +3.33c [-2.83, +9.24] | +1.50c [-33.33, +9.10] | +0.89c [-5.06, +6.93] | +12.60c [+4.00, +22.00] |
| EV 2.0x [95% CI] | +2.36c [-3.79, +8.29] | +0.36c [-34.67, +7.93] | -0.01c [-5.92, +6.00] | +11.73c [+2.67, +21.00] |
| flat 1% of $5k PnL, 1.0x | +$2,353 (+$24.26/d, Sharpe 2.98, DD 23.1%) | +$138.90 (+$34.72/d, Sharpe 5.10, DD 1.74%) | +$807 | +$180.09 |
| top city share of PnL, 1.0x | KMIA 24% | KTPA 132% | KTPA 56% | KAUS 32% |

Holdout CIs in this table are the date-cluster bootstrap. The direction of the 06h mispricing is the same as in
dev (mid above realized YES), but smaller, and the NO entry price is higher (0.591 vs 0.529), so less of the
gap survives costs.

## Secondary diagnostic only: 10h contested 20-80c, always NO

Not part of the pre-registered primary test. 15 trades, NO win rate 0.733, mean mid 0.430 vs realized YES
0.267. EV +13.47c (1.0x), +12.60c (1.5x), +11.73c (2.0x). All 3 trade dates were positive (+23.0c, +5.3c,
+14.0c), so the date-cluster CI lies above 0, but with 3 clusters that CI is not meaningful, and the
trade-level CI crosses 0 ([-8.53, +33.34]c at 1.0x). In dev, 10h was the weaker hour (+1.81c, and -0.01c at
2.0x). Picking 10h now because it looks better on 15 trades would be exactly the selection bias the
pre-registration was meant to prevent. It is recorded, not acted on.

| Date | contested | mean mid | YES rate | EV 1.0x | EV 1.5x |
|---|---|---|---|---|---|
| Dec 19 | 0 | n/a | n/a | n/a | n/a |
| Dec 20 | 2 | 0.260 | 0.000 | +23.00c | +22.00c |
| Dec 21 | 3 | 0.420 | 0.333 | +5.33c | +4.00c |
| Dec 22 | 10 | 0.467 | 0.300 | +14.00c | +13.30c |

10h spread: median 1c, mean 1.73c, p90 3c, max 4c. 13 cities, 10 positive; top city KAUS 32% of PnL.

## Capital and profitability

- Live capital: **$0**. Data cost: **$0** (no BigQuery).
- Simulated only: flat 1% of a $5k bankroll per trade on 06h contested always-NO gives +$138.90 at 1.0x and
  +$111.38 at 1.5x over 4 dates (3 with trades). Flat 1 contract per trade gives +$0.57 and +$0.33.

## Live daemon health

- `ws_recorder` (PID 52645): connected, 144/144 valid books, **seq_gaps: 0**, parse errors 0.
- `l2daemon` (PID 5445) and `compa_daemon` (PID 62756): running, heartbeat status ok.
- Caveat: during the pull window (08:17:35-08:18:43 ET) `l2daemon` logged `rate_limited: 1` in 2 cycles
  (08:17:42 and 08:18:22 ET) and `compa_daemon` in 1 cycle (08:17:38 ET). Both had zero rate-limited cycles
  from 07:00 to 08:17 ET, and the research pull itself received 1 HTTP 429. The pull probably contributed to
  those daemon 429s. Both daemons kept status ok with 0 errors, and no further Kalshi calls were made after
  the pull (reruns read the cache).

## Flaws and limits

1. **Sample size.** 4 settled dates, 3 with contested markets, 22 primary trades. This cannot confirm or
   reject a +3-4c edge.
2. **Concentration.** One day (Dec 22) and one city (KTPA) carry the positive 06h result.
3. **Fills.** Candle closes at the touch assume quoted size was available; historical depth was not checked.
   Taker pricing only, no maker orders.
4. **Dec 23 not settled** at scoring time, so the holdout is one day shorter than planned.

## Reproduction

```
.venv/bin/python research/eval_kxrain_no_bias_holdout.py            # uses cached listing/candles if present
.venv/bin/python research/eval_kxrain_no_bias_holdout.py --refresh-listing
```

Outputs are under `data/kxrain/holdout/` (gitignored, not committed).
