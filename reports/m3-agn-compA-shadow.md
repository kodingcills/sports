# City-agnostic M3 + Component A: live L2 paper challenger shadow

A forward-only paper A/B against the running M4 maker shadow (baseline). Frozen in
`configs/m3_agn_compA_shadow.json` (loaded by `sports.shadow.compa_config.load_challenger`).

| | Baseline (M4 maker shadow) | Challenger |
|---|---|---|
| Probabilities | frozen M3 hybrid stack | Challenger v1.2 step `d1_m3_agn` (`m3+agn`: no city id, no station categorical, no EMOS+ city intercepts, station descriptors added). Hourly LAMP and ECMWF IFS are **not** inputs |
| Execution | join-the-touch maker, theta 0.02 | Component A logit AMM, B and C off, as pre-registered for release candidate v1.2-a |
| Risk | none | $3.00 worst-case loss per event, 3 contracts per bracket side, $12.00 per climate date (Z3-proven `amm.fits_caps`), checked again after every paper fill |
| Universe, anchors, pull window, fill rule, rest, polling | frozen M4 values | identical (checked against the baseline config's file hash and contents at load), except the request pace: 4 req/s vs 6, so the two daemons together stay near 10 req/s on their shared IP |
| Store | `data/shadow_l2/` | `data/shadow_l2_m3_compA/` only; the baseline's directory is refused by path |

## Model artifact (development data only)

`python -m sports.shadow.agn_train train` reproduces the `d1_m3_agn` walk-forward at the first holdout block
(2026-08-21) on the development store (`data/sports.duckdb`, read-only, nothing after 2026-08-21 04:00 UTC), as
`stack_runtime.train_artifact` does for M3:

- model config sha256 `c2ff85ce…` (= the published step), train end 2026-08-19, 72,816 rows, stack fitted on
  9,904 events, ACI tau 1.0408;
- out-of-fold reproduction against the published `steps/d1_m3_agn.parquet`, 54,966 rows: max |diff| = **0.0** for
  EMOS+, LightGBM, CatBoost, MLX, Hurdle-BQN and the stack; NaN pattern identical.

## Live feature path

`agn_runtime.build_agn_live_store` = the M4 live store (same collectors and windows) plus what the station
descriptors read: 30 days of final NWS CLI, hourly METAR and the NBM 00Z day-0 TMAX runs (completed days cached
under `shadow_l2_m3_compA/history/`). Skew check (`agn_train skew`) on five development snapshots (one per city;
06 / 10 / 14 local), rebuilt through the live path and compared with the training rows:

- all **124** `m3+agn` model inputs identical (0 differing, 0 NaN mismatches) in every case;
- stack probability max |diff| <= 1.1e-16; NBM history 30 / 30 runs found;
- only the unused v1.1 AFD / NBM-qmd columns differ (those tables are not in the live store).

## Verification

- `pytest`: 644 passed, 30 skipped (real-data tests that need the research stores inside the checkout), 2 xfailed
  (strict, pre-existing spec notes). 609 passed before this change.
- Formal gate (`tests/formal`): 171 passed, 2 xfailed. Z3 obligations: 212 (v2) + 288 (candidate) + 14 (challenger).
  New: F1 no order / account endpoint reachable from `compa_daemon` (call-graph Datalog, with four negative
  controls); F2 a fill never raises the conservative loss bound; F3 admission from resting orders bounds every fill
  subset; F4 random multi-event live sessions respect every cap (Hypothesis).
- Live Component A decisions are asserted equal to `amm.quote_event` + `amm.select_orders` (the backtest path) on
  the same probabilities, touch and held position.

## Hardening

GET retries with jittered exponential backoff on connection errors, timeouts, 5xx and malformed JSON; connection
pool reset after a network error; at most half pace for 120 s after an HTTP 429 (Retry-After honoured); a request
pace of 4 req/s (baseline 6) and 1 req/s for anchor-time candle pulls (baseline 1.5), because both daemons share one
IP and the first launch minutes showed extra 429s on the baseline when both paced at 6 req/s; a circuit
breaker after repeated failures (no request sent while open, one error row per cycle); hourly `CHECKPOINT` and a
`FORCE CHECKPOINT` at shutdown; the baseline's disk guard (depth stops below 3 GB free, market data pauses below
1 GB); per-anchor caches pruned after 2 days, history after 45; a rotating 20 MB x 5 log; weather requests start
60 s after each anchor at 0.2 req/s so they do not land on the baseline's seconds.

## Operations

```
deploy/launchd/install_m3compa.sh <this checkout> <main checkout>/data   # render, lint, bootstrap
launchctl kickstart -k gui/$(id -u)/com.sports.shadow.m3compa             # restart (state resumes from the store)
launchctl bootout gui/$(id -u)/com.sports.shadow.m3compa                  # stop
```

Log `data/shadow_l2_m3_compA/daemon.log`; heartbeat `data/shadow_l2_m3_compA/heartbeat.json`; per-cycle rows in
`l2_heartbeat`; risk in `l2_event_risk` / `l2_kill`; settlement metadata in `l2_settlement_sources` and `l2_daily`.

## Caveats

- `d1_m3_agn` + Component A was never scored on development data. On development data `d1` with the simple maker
  made $418.82 vs $433.50 for M3, and M3 + Component A made $458.60. The realism reference (fill rate 0.569) is the
  `m3_A` row. No development or holdout data are scored here, so the trial count stays at 1,370.
- Kalshi's current rules and event metadata name **The Weather Company** as the settlement source; every
  development label is the NWS CLI final maximum. `l2_settlement_sources` records the class per event so a
  TWC / NWS disagreement can be separated later.
- The daily realism replay uses the development 1-minute-candle simulator, which ignores prints only in candles
  ending :52-:56, while the live rule ignores :51:00-:56:59 (the reported strict xfail). Both daemons share it.
- The challenger's decisions land about 1-3 minutes after the baseline's at each anchor (60 s start delay plus the
  feature build); both predict as of the anchor itself.
