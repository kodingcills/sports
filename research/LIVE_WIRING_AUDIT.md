# Live-wiring gap audit: frozen d0_00z_rev (h5_stack) vs the running live shadow

Read-only audit, 2026-12-22 ET. No src/ edits, no daemon touches, $0 BigQuery, $0 live capital.
Scope: /Users/tofuinparis/Projects/sports (baseline l2daemon, PID 5445; ws_recorder, PID 52645) and the
challenger worktree /Users/tofuinparis/.t3/worktrees/sports/prod-m3-comp-a-shadow-v-6a91669c5f9e6139
(compa_daemon, PID 62756), which runs from the main repo's data/shadow_l2_m3_compA/.

## 0. What runs live today

| Item | Live today | Frozen research champion |
|---|---|---|
| Model | Frozen M3 hybrid stack, NO WeatherNext features. Artifact data/shadow_l2/model/ (manifest.json, stack.pkl, train.parquet), train_end 2026-08-19 (manifest.json lines 4-5). Loader src/sports/shadow/stack_live.py:30-76 checks model_config_sha256 and train_end <= dev_end. | d0_00z_rev h5_stack: 5 heads on step2b_arm2_wn3 features + d0 00Z WN3 + revision features wn3_rev_mean, wn3_rev_spread, wn3_rev_prob. Only out-of-fold predictions are saved (data/train_wn3_d0_00z_preds.parquet, d0_rev_h5_stack); no serialized head/stack objects exist. |
| Universe | 5 dev series KXHIGHNY, KXHIGHCHI, KXHIGHMIA, KXHIGHAUS, KXHIGHDEN; KXHIGHPHIL / KXHIGHLAX excluded (configs/m4_maker_shadow_frozen.json "universe"). | 24 KXHIGH stations. |
| Entry hours | 06, 10, 14 local; 17 excluded (config "strategy.entry_local_hours"). | 06h+10h (or 06h-only). 14h/17h lose money. |
| Execution | Passive maker join-the-touch, 1 contract, strict trade-through fills, rest 60 min (config "strategy", "execution"; src/sports/shadow/maker_l2.py:60-75; order posted at src/sports/shadow/l2daemon.py:638-650). | Aggressive taker IOC sweep of the L2 book, edge-tiered N, 3c buffer, quarter-Kelly, 5% city / 25% day caps. |
| Book feed | Public REST polling of every watched market every 20 s (l2daemon.py:420-453). | Research L2 curves come from the WS recorder tape. |

## 1. WeatherNext d0 00Z + d-1 17Z live fetch

Finding: src/ has NO WeatherNext feature ingestion. The only WN3 code in src/ is
src/sports/shadow/wn3_lag_logger.py (metadata-only dry-run partition probe, lines 1-12, 84-94), and its
launchd job is not loaded (stopped 2026-12-21 12:05 ET per data/sim_d0_rev_policy.json sec5).
Live features are built by src/sports/shadow/live_features.py:1-20 (Kalshi candles, ASOS, DSM, HRRR/NBM/GEFS,
MOS) and consumed in src/sports/shadow/stack_runtime.py:226-234.

The proven query pattern lives in research/backfill_wn3_d1.py:171-215 (reused by
research/backfill_wn3_d0_00z.py):
- SELECT init_time, grid lon/lat, f.hours, mean/p10/p90 temperature FROM table, UNNEST(forecast) f
- WHERE init_time IN (TIMESTAMP literals) AND ( ST_DWITHIN(geography, ST_GEOGPOINT(lon, lat), 4000) OR ... )
  with one literal ST_DWITHIN per station, joined by OR, zero JOINs (lines 184-187, 193-206).
- Dry run first, then maximum_bytes_billed = int(dry_est * 1.1) + 100 MB (lines 207-213).
- d-1 17Z uses init = (D-1) 17Z, hours 11..40; d0 00Z uses init = D 00Z, hours 4..33 (lines 181-192).

Revision features (research/train_wn3_d0_00z.py:167-175):
wn3_rev_mean = tmax_mean(00Z) - tmax_mean(d-1 17Z); wn3_rev_spread likewise;
wn3_rev_prob = gaussian bracket prob(00Z) - gaussian bracket prob(d-1 17Z), sd = spread / 2.563103 clipped [0.75, 15].

Live design (not built):
1. d-1 17Z for climate date D is available the prior evening; fetch once and cache per (station, D).
2. d0 00Z for D: start probing after init with the $0 dry-run probe (same method as wn3_lag_logger), and
   only after the partition is observed present run ONE billed clustered query for the 24 stations.
   Record the observed arrival time; do not assume init + 8.5h.
3. Gate each anchor on observed arrival <= anchor time. If 00Z has not landed by the 06h local anchor for a
   station, skip that station's 06h entry (no substitution with d-1), per HOLDOUT_PREREG.md section 3.
4. Hard per-day byte cap and maximum_bytes_billed on every billed query; log bytes billed.
Open issue: live 00Z arrival time is still unmeasured.

## 2. Size caps and resting/passive quote logic

- There is NO 15-contract cap constant in src/. 15 contracts is the observed median displayed touch size
  on the Dec-21 WS tape (data/sim_l2_book_walk.json book_walk.overall_06_10.tob_qty_median = 15.0;
  stress_ws_depth morning median touch 15.0). The size caps that do exist:
  - configs/m4_maker_shadow_frozen.json "strategy.contracts": 1, "sizing": "flat"; kelly "depth_cap": 10
    (diagnostic only, "role": "diagnostic_size_only").
  - src/sports/shadow/l2daemon.py:656-673 computes the diagnostic Kelly size; orders are created with no size
    field beyond 1 contract (l2daemon.py:640-641).
  - src/sports/shadow/daemon.py:137 depth_cap = 10 and daemon.py:258-273 taker walk capped by depth_cap
    (older M3 shadow path, not the running l2daemon).
  - configs/m3_frozen.json depth_cap 10; src/sports/backtest/kelly.py:38 depth_cap default 10.
- Passive logic: maker_l2.decide (maker_l2.py:60-75) posts at the touch; l2daemon rests orders 60 min,
  pulls :51-:56 and re-posts (l2daemon.py docstring lines 15-16, 570-571); fills only on strict
  trade-through (config "execution"). 14h entries are enabled.
- Changes needed for morning IOC L2 sweeps:
  1. Entry hours -> [6, 10] or [6]; remove 14.
  2. Replace maker_l2.decide with taker-side selection on executable prices (buy YES at yes_ask, buy NO at
     1 - yes_bid), model_ev > 0 after taker fee, abs_edge >= 8c (or 10c).
  3. Size by the tiered rule: largest N <= 200 with marginal price + fee <= win prob - 3c, limited by
     quarter-Kelly, 5% city and 25% day caps (logic in research/eval_oct_dec_edge_levers.py:372-438).
  4. Walk displayed depth with book.walk_taker (src/sports/shadow/book.py:90-112), which needs a Book with
     yes_asks()/no_asks(); l2daemon stores its own L2 class (l2daemon.py:227-264), so add an adapter.
  5. IOC semantics: partial fill accepted, remainder cancelled; record VWAP and per-level fees.
  6. Per-city caps from multi-day WS depth (thin books such as KSDF).
  7. Universe 5 -> 24 stations, which multiplies REST polling load (see section 3).
  8. Real order placement does not exist: ReadOnlySession refuses non-GET, account and signed requests
     (src/sports/shadow/client.py:62-84), and l2daemon states no order-entry code exists (l2daemon.py:22-24).
     Live trading needs a separate, explicitly approved execution module.

## 3. HTTP 429s: baseline vs challenger

Measured from heartbeat lines (field rate_limited) over the 24 h ending 2026-12-22 ~21:45 ET:
- baseline data/shadow_l2.log: about 120-132 (the 9:01 AM scorecard said 133).
- challenger data/shadow_l2_m3_compA/daemon.log: about 37 (scorecard said 32).
By watched-market count, baseline: 60 markets -> ~130 of its 429s; 30 markets -> 2. Challenger: 60 markets
-> ~37; 30 markets -> 3. Requests per cycle are the same (~71 at 60 markets, ~36 at 30).
Median cycle duration: baseline 11.55 s vs challenger 17.37 s. 65 of 88 baseline 429-minutes fall within
2 minutes of a challenger 429-minute, i.e. both hit the same shared per-IP limit at the same times.

Root cause: both daemons poll every watched book over REST each 20 s cycle. Baseline is paced at
6.0 req/s (configs/m4_maker_shadow_frozen.json polling.max_requests_per_second) and its KalshiReader
(l2daemon.py:156-171) retries 429 with backoff but never slows its base pace. The challenger is paced at
4.0 req/s (its configs/m3_agn_compA_shadow.json) and HardenedKalshiReader doubles its gap for 120 s after a
429, capped at half pace (compa_daemon.py:171-172, 193-196). Same request volume, faster bursts, no
adaptive slow-down: that is why baseline collects ~3-4x the 429s. 429s cluster when both climate dates are
listed (60 markets), roughly doubling requests per cycle.

Fix (after gates clear):
1. Stop REST book polling in the trading daemon; consume the WS orderbook_delta feed that ws_recorder
   (PID 52645) already maintains for all 288 tickers with 0 sequence gaps, via a local fan-out (for example
   the normalized tape data/ws_l2_tape/<date>/l2_tob_and_trades.jsonl or a local socket). Do not open a
   second WS connection unless needed.
2. Keep REST only for market discovery (every 300 s), settlements and trades not covered by WS.
3. Port HardenedKalshiReader-style adaptive 429 slow-down + jittered backoff to any remaining REST calls,
   and pace at <= 4 req/s.
4. Re-measure 429s/24h after the switch; target near 0.

## 4. src/ files that will need edits ONLY after Gate 1 + holdout clear

- src/sports/shadow/live_features.py: add WN3 d0 00Z + d-1 17Z features and revision columns.
- NEW src/sports/shadow/wn3_live.py (suggested): clustered BigQuery fetch with dry run, maximum_bytes_billed,
  literal ST_DWITHIN OR predicates, arrival gating, cache.
- src/sports/shadow/stack_runtime.py and stack_live.py: serve d0_00z_rev heads + stack; new artifact with
  manifest recording train cutoff <= 2026-12-16 (or the frozen holdout-period cutoff) and feature-set hash.
- src/sports/shadow/maker_l2.py: add taker/IOC decision alongside the maker rule (do not change the frozen
  M4 maker config in place).
- src/sports/shadow/book.py: expose depth walking for the l2daemon L2 representation.
- src/sports/shadow/l2daemon.py: WS book source instead of REST polling, morning-only anchors, IOC sweep
  fills, tiered sizing and caps, 429 adaptive backoff.
- src/sports/shadow/m4_config.py + NEW config file: new pre-registered config for the taker policy
  (universe 24 stations, entry hours, tier, buffer, caps). Keep configs/m4_maker_shadow_frozen.json frozen.
- src/sports/shadow/client.py: only if a shared WS book client is added.
- Execution/order entry: does not exist; separate approval required before any live capital.

## 5. Other gaps / surprises

- Live model artifact is the old M3 stack trained to 2026-08-19; nothing live uses WeatherNext.
- Holdout feature inputs do not exist: placetime/spatial-oos frames and both WN3 parquets end 2026-12-18.
- Tape day files are contiguous across ET midnight (Dec 21 ends seq 11420145, Dec 22 starts 11420146 with
  deltas), so any multi-day replay of a later day must replay earlier days first to rebuild books.
