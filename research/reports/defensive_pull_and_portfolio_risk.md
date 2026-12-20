# Defensive METAR/SPECI quote-puller and portfolio-level risk caps for Component A

Branch `feat-defensive-pull-and-portfolio-risk` (base `origin/prod-m3-comp-a-shadow-v2-telemetry` @ `30d48b4`). Development data
only (climate dates 2025-05-16 .. 2026-08-20, 462 dates, 5 cities, M3 probabilities, Component A execution, 06/10/14 local
anchors, maker fee 0). **Capital at stake: $0.** No order was sent anywhere. **Kalshi requests during this task: 0** (no
trading, market, candle or weather-feed call; the optional Kalshi weather source is inert unless enabled by flag *and*
environment variable). Live daemons PID 5445 and PID 62756 were not touched, signalled or read; no live store was opened.
Network use: NOAA TGFTP and aviationweather.gov (smoke tests), NOAA NCEI GHCN-Daily (7 one-off CSV downloads, 1.6 MB).

## Verdict

- **Defensive METAR/SPECI pulls do not help on development data; they hurt.** The deployable candidate (M3 clock
  blackout + latency-delayed METAR/SPECI triggers, 2.7 min feed latency, 10 min cooldown) makes **−$53.04
  [−$75.55, −$29.72]** vs the current static blackout ($405.56 vs $458.60; P(Δ ≤ 0) = 1.000), daily Sharpe −0.037
  [−0.055, −0.018], 14:00 net 1.49c/fill vs 2.22c. The 847 fills it removes were **good** fills: +6.17c/fill at
  settlement, +3.71c mid markout in our favour (at 14:00: 320 removed fills, +12.44c/fill, +7.28c markout).
- **Latency makes it worse monotonically**: 0 / 1.5 / 2.7 / 4 / 6 min → −$31.43 / −$41.93 / −$53.04 / −$79.92 / −$102.96.
  Longer cooldowns are worse (20 min −$159.50; "until recompute" −$306.29, fill rate 56.9% → 22.3%).
  **SPECI-only pulls are neutral** (−$0.28 [−$5.92, +$6.04], 67 fills removed).
- One variant was positive: **5-min cooldown +$8.98 [−$5.54, +$23.20]** (P(Δ ≤ 0) = 0.114); the 286 fills it removes
  are toxic (−3.02c/fill, −4.17c markout). It is the best of 14 variants on the same data, its CI includes 0, and
  it removes fills at hh:55-hh:58 only. **This is a hypothesis for the live shadow, not a result.**
- Even the existing static blackout is not doing anything measurable: no pull at all makes +$3.81 [−$10.43, +$18.37]
  vs the M3 blackout; the wider v2 static schedule costs −$36.33 [−$60.14, −$10.34].
- **Cross-city forecast residuals of the calibrated model are ~uncorrelated** across the five development cities
  (randomised-PIT normal scores, |r| ≤ 0.084 at every anchor, means −0.018..−0.003; tail co-movement 0.02-0.20 vs
  0.10 under independence on ~450 days); realised per-city daily P&L is also ~uncorrelated (|r| ≤ 0.132).
- **Raw weather is strongly correlated inside the Northeast**: NYC-PHL day-of-year temperature anomaly r = **0.926**,
  persistence-forecast error r = **0.855**, upper/lower tail co-movement **0.67/0.67** (2010-2026, 6,183 days).
  Chicago-Austin persistence error r = 0.232; Miami-Austin (the dev "Gulf" pair) −0.089. The model's PHL
  residuals no longer exist on disk, so **NYC-PHL model residual correlation is unmeasured**. It is the one pair where
  the $132 worst case scenario can plausibly materialise.
- **The portfolio cap layer is proven and cheap only where it is loose.** Z3 proves on the code itself that an
  admitted order keeps every joint settlement (any correlation) and every fill subset within the daily, regional and
  gross caps (18 theorems + 6 fill-monotonicity theorems, all UNSAT). On dev, a $9 daily cap costs −$14.27 [−$33.52,
  +$6.79] and lowers the worst day from −$6.63 to −$5.74 and max drawdown from $13.31 to $12.50 (Sharpe 0.378 → 0.385);
  a $4.50 region cap is free (+$1.26 [−$9.75, +$12.99]); tight caps cost real money ($6 daily −$89.09, $15 gross
  −$84.89, $3 region −$43.40). Recommended config for live: **$3 event / $9 per region / daily = 3 x number of
  regions traded (≤ $15 for 5 regions) / no gross cap**. Section 3 gives the reasoning.
- **PHL/LAX**: the spatial OOS traded two events per date in two different regions, so its daily worst case was
  already ≤ $6.00; every daily cap ≥ $6 and region cap ≥ $3 in this grid leaves the OOS result **exactly
  unchanged** (+$179.20, Sharpe 0.243, max DD $14.90). This follows by construction; nothing was re-scored. The
  gross-cap effect and a joint 7-city replay are unmeasurable without the deleted order-level data.

## 1. Workstream 1: defensive quote-puller

### Module (`src/sports/shadow/defensive_pull.py`)

| Piece | What it does |
|---|---|
| `TgftpSource` | NOAA TGFTP `/data/observations/metar/stations/<ICAO>.TXT`, one GET per station, `If-None-Match` / `If-Modified-Since` (unchanged file = 304); TGFTP drops the SPECI keyword, so off-routine minutes are classed SPECI |
| `AwcSource` | aviationweather.gov `/api/data/metar?ids=...&format=json&hours=2`, all stations in one GET, ETag aware, uses `metarType` (the API rejects fractional `hours` with HTTP 400; found in the smoke test) |
| `KalshiWeatherSource` | optional `/trade-api/v2/live_data/weather/{city}`; sends nothing unless `enabled=True` **and** `SPORTS_ALLOW_KALSHI_WEATHER=1` (tested: zero calls otherwise) |
| Resilience | per-key circuit breaker (3 failures → open 60 s, doubling to 900 s), `Retry-After` honoured, full-jitter backoff helper, exceptions never kill a poller |
| `MetarTriggerDetector` | per station, NWS climate day in LST: `speci`, `new_max`, `crossing` (running max crosses a bracket threshold of an active event), `approach` (within 1 F below the next threshold), `jump` (≥ 3 F vs previous report); cross-source dedupe on (station, obs time), every source's latency recorded; deliveries older than 30 min (restart backfill) update state but never pull; out-of-order reports ignored |
| `QuotePullPolicy` | per-event pull until `until_ts` (cooldown), optional hold until the model recomputes; `gate(event, chosen, now)` drops a Component A plan for a pulled event |
| `PullLogger` | bounded thread-safe buffers; `flush(con)` on the L2 thread writes `dp_obs`, `dp_signals`, `dp_fetch` with one `executemany` each |
| `DefensivePullFeed` | pollers on their own asyncio loop in a daemon thread (HTTP via `asyncio.to_thread`); the L2 loop calls only the non-blocking `drain()` / `is_pulled()` / `flush()`; 30 s base poll, 10 s around the routine report minute |

Not wired into either running daemon (deliberately: no live daemon was changed or restarted).

### Live smoke tests (read-only; NOAA TGFTP + aviationweather.gov only; 0 Kalshi requests)

Stations: KNYC, KORD, KMDW (the Chicago settlement station), KMIA, KAUS, KDEN, KLAX, KPHL.

| Run | Window (UTC) | TGFTP requests / ok / 304 / errors | AWC requests / ok / 304 / errors | Median RTT TGFTP / AWC |
|---|---|---|---|---|
| 45 s smoke (CLI) | 20:33:14-20:33:59 | 32 / 32 / 24 / 0 | 4 / 4 / 3 / 0 | 0.072 s / 0.027 s |
| 15 min across the 20:51-20:54Z routine cycle | 20:47-21:02 | 680 / 680 / 664 / 0 | 84 / 82 / 64 / 2 (1 ReadTimeout, 1 HTTP 502; no breaker trip) | 0.065 s / 0.044 s |
| `pytest` live smoke (`SPORTS_LIVE_SMOKE=1`, 30 s) | ~21:06 | pass (≥ 8 ok) | pass (≥ 1 ok) | |

Both sources parsed identical temperatures and observation times for all 8 stations (e.g. KNYC 19:51Z T-group 6.1 C = 43 F,
KLAX 19:53Z 21.1 C = 70 F). Fresh-delivery latency, observation time to first sight by our poller (10 s poll
resolution in the :50-:02 window), for the eight reports issued during the cycle run:

| Station | Obs (Z) | TGFTP min | AWC min |
|---|---|---|---|
| KNYC | 20:51 | **1.41** | 1.60 |
| KORD | 20:51 | 2.25 | 2.78 |
| KPHL | 20:54 | 2.42 | 2.93 |
| KMDW | 20:53 | 2.95 | 2.92 |
| KMIA | 20:53 | 2.95 | 2.92 |
| KAUS | 20:53 | 2.95 | 2.92 |
| KDEN | 20:53 | 2.95 | 2.92 |
| KLAX | 20:53 | 2.95 | 3.26 |
| **p50 / max** | | **2.95 / 2.95** | **2.92 / 3.26** |

Best of the two sources: p50 2.92 min, max 2.95 min; each source was first on 4 of 8. This agrees with the earlier probe
(p50 2.66-2.98 min, KNYC 1.33-1.66 min). The four `new_max` signals the run raised (KMIA, KMDW, KDEN, KLAX at 20:53Z)
were exercised end to end against pseudo-events. One cycle is a small sample; no SPECI was issued during the run.
The first cycle run exposed a logging bug: AWC returns its whole 2-hour window on every changed response, so old
reports were logged again as fresh deliveries. The table uses each report's first sighting only, and the bug is
fixed (`DefensivePullFeed.ingest` drops repeats per source and marks older-than-newest reports as backlog; regression
test added). It did not affect triggers (the detector already de-duplicates).

### Offline replay / ablation (`python -m sports.analysis.defensive_replay`)

64,105 METAR/SPECI reports of the five development stations (8,501 SPECI) from `data/sports.duckdb` (`read_only`), fed in
order through the live `MetarTriggerDetector` with all 2,299 development events registered. A report reaches the
puller `latency` after its observation time; a pull removes every print of the station's events in 1-minute candles that
**start at or after** the arrival and end by the pull's end (never credited for prints it could not have avoided). Same
simulator, fill rule and bootstrap as the v2 / candidate reports (circular block bootstrap, 7-day blocks, B = 2,000, seed
20261220). `static_m3` reproduces the M3 + Component A row exactly ($458.60, 15,577 fills / 27,388 orders).
Primary triggers fired 28,880 times (62.4 per day over 5 stations; `new_max` 14,078, `jump` 11,846, `speci` 8,361,
`approach` 5,201, `crossing` 4,181).

| Pull plan | Net P&L | Fills / orders | Fill rate | Net c/fill | Adverse c/fill | Daily Sharpe | Max DD | Worst day | 14:00 fill rate | 14:00 c/fill | 14:00 adverse c/fill | 14:00 mid markout c |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | $462.41 | 15,814 / 27,379 | 57.8% | 2.92 | 2.49 | 0.377 | $14.11 | −$6.71 | 75.8% | 2.32 | 3.99 | −2.19 |
| **static_m3 (current)** | **$458.60** | 15,577 / 27,388 | 56.9% | 2.94 | 2.50 | 0.378 | $13.31 | −$6.63 | 75.1% | 2.22 | 4.08 | −2.23 |
| static_v2 | $422.27 | 14,714 / 27,466 | 53.6% | 2.87 | 2.57 | 0.359 | $13.53 | −$7.81 | 72.4% | 1.81 | 4.42 | −2.57 |
| defensive only | $403.19 | 15,116 / 27,415 | 55.1% | 2.67 | 2.75 | 0.336 | $15.33 | −$7.47 | 71.8% | 1.49 | 4.79 | −2.91 |
| **static_m3 + defensive** | **$405.56** | 14,759 / 27,431 | 53.8% | 2.75 | 2.69 | 0.341 | $15.36 | −$7.47 | 70.2% | 1.49 | 4.78 | −2.84 |
| + latency 0 min | $427.17 | 14,899 / 27,424 | 54.3% | 2.87 | 2.57 | 0.356 | $15.74 | −$7.11 | 71.4% | 1.68 | 4.58 | −2.59 |
| + latency 1.5 min | $416.67 | 14,831 / 27,425 | 54.1% | 2.81 | 2.63 | 0.349 | $15.20 | −$7.39 | 70.6% | 1.58 | 4.69 | −2.75 |
| + latency 4 min | $378.68 | 14,646 / 27,446 | 53.4% | 2.59 | 2.85 | 0.316 | $18.66 | −$7.47 | 69.4% | 1.22 | 5.05 | −3.18 |
| + latency 6 min | $355.64 | 14,659 / 27,441 | 53.4% | 2.43 | 3.02 | 0.298 | $20.22 | −$7.47 | 69.4% | 0.94 | 5.36 | −3.46 |
| + cooldown 5 min | $467.58 | 15,295 / 27,396 | 55.8% | 3.06 | 2.39 | 0.388 | $14.45 | −$7.11 | 73.8% | 2.28 | 4.01 | −2.10 |
| + cooldown 20 min | $299.10 | 13,767 / 27,467 | 50.1% | 2.17 | 3.27 | 0.260 | $26.62 | −$6.86 | 64.7% | 0.37 | 5.92 | −4.08 |
| + until recompute (60 min) | $152.31 | 6,207 / 27,842 | 22.3% | 2.45 | 2.94 | 0.213 | $10.48 | −$4.51 | 23.2% | −2.41 | 8.48 | −6.33 |
| + SPECI only | $458.32 | 15,517 / 27,398 | 56.6% | 2.95 | 2.50 | 0.379 | $13.52 | −$6.63 | 74.9% | 2.20 | 4.13 | −2.25 |
| + new max only | $417.64 | 14,900 / 27,404 | 54.4% | 2.80 | 2.64 | 0.348 | $14.39 | −$7.81 | 71.1% | 1.66 | 4.64 | −2.73 |
| + new max / approach | $413.46 | 14,849 / 27,405 | 54.2% | 2.78 | 2.66 | 0.345 | $15.30 | −$7.81 | 70.6% | 1.57 | 4.71 | −2.81 |

Rows marked "+" are static_m3 + defensive with one setting changed from the primary (2.7 min, 10 min, all triggers).
"Adverse c/fill" = mean realised edge of all posted orders − of filled orders (higher = more adverse selection).

Paired vs `static_m3` (same bootstrap indices) and what the extra pulls removed:

| Pull plan | Δ net P&L [95% CI] | P(Δ ≤ 0) | Δ fill rate pp | Δ adverse c/fill | Δ daily Sharpe | Δ max DD | Fills removed | Their net c/fill | Their mid markout c |
|---|---|---|---|---|---|---|---|---|---|
| none | +$3.81 [−$10.43, +$18.37] | 0.305 | | | | | 0 | | |
| static_v2 | −$36.33 [−$60.14, −$10.34] | 0.998 | −3.3 [−3.6, −3.0] | +0.07 [−0.10, +0.23] | −0.019 [−0.040, +0.003] | +$0.22 [−$3.44, +$3.76] | 925 | +4.36 | +0.41 |
| defensive only | −$55.41 [−$80.20, −$30.71] | 1.000 | −1.7 [−2.0, −1.5] | +0.25 [+0.10, +0.40] | −0.042 [−0.064, −0.022] | +$2.02 [−$2.31, +$4.82] | 714 | +8.33 | +5.50 |
| **static_m3 + defensive** | **−$53.04 [−$75.55, −$29.72]** | 1.000 | −3.1 [−3.3, −2.8] | +0.19 [+0.04, +0.33] | −0.037 [−0.055, −0.018] | +$2.05 [−$1.84, +$4.73] | 847 | +6.17 | +3.71 |
| latency 0 | −$31.43 [−$54.34, −$6.84] | 0.998 | −2.5 [−2.8, −2.3] | +0.07 [−0.08, +0.22] | −0.022 [−0.040, −0.002] | +$2.43 [−$1.88, +$4.43] | 707 | +4.35 | +2.40 |
| latency 1.5 | −$41.93 [−$63.33, −$19.81] | 1.000 | −2.8 [−3.0, −2.6] | +0.14 [−0.01, +0.28] | −0.029 [−0.048, −0.011] | +$1.89 [−$1.67, +$4.26] | 773 | +5.53 | +3.22 |
| latency 4 | −$79.92 [−$102.19, −$55.51] | 1.000 | −3.5 [−3.8, −3.3] | +0.35 [+0.20, +0.49] | −0.062 [−0.082, −0.042] | +$5.35 [−$1.11, +$6.73] | 970 | +8.29 | +5.50 |
| latency 6 | −$102.96 [−$128.14, −$77.45] | 1.000 | −3.5 [−3.7, −3.2] | +0.52 [+0.36, +0.68] | −0.080 [−0.102, −0.058] | +$6.91 [−$1.00, +$8.82] | 951 | +11.18 | +7.74 |
| cooldown 5 | +$8.98 [−$5.54, +$23.20] | 0.114 | −1.0 [−1.2, −0.9] | −0.11 [−0.20, −0.02] | +0.010 [−0.002, +0.023] | +$1.14 [−$1.77, +$1.93] | 286 | −3.02 | −4.17 |
| cooldown 20 | −$159.50 [−$194.86, −$122.47] | 1.000 | −6.8 [−7.1, −6.4] | +0.77 [+0.52, +1.02] | −0.118 [−0.153, −0.087] | +$13.31 [−$0.69, +$16.01] | 1,841 | +8.74 | +5.25 |
| until recompute | −$306.29 [−$383.10, −$226.50] | 1.000 | −34.6 [−35.9, −33.3] | +0.44 [−0.15, +1.02] | −0.165 [−0.232, −0.103] | −$2.83 [−$12.34, +$3.71] | 9,257 | +3.30 | −0.72 |
| SPECI only | −$0.28 [−$5.92, +$6.04] | 0.525 | −0.2 [−0.3, −0.2] | +0.00 [−0.04, +0.04] | +0.001 [−0.004, +0.006] | +$0.21 [−$1.16, +$0.74] | 67 | +3.42 | +4.01 |
| new max only | −$40.96 [−$62.53, −$18.29] | 1.000 | −2.5 [−2.7, −2.3] | +0.14 [+0.01, +0.27] | −0.030 [−0.048, −0.011] | +$1.08 [−$1.84, +$4.45] | 691 | +6.39 | +3.80 |
| new max / approach | −$45.14 [−$66.72, −$23.18] | 1.000 | −2.7 [−2.9, −2.5] | +0.16 [+0.02, +0.29] | −0.033 [−0.051, −0.015] | +$1.99 [−$1.56, +$4.73] | 742 | +6.32 | +3.92 |

Removed fills of the primary by anchor: 06:00 82 (+1.90c), 10:00 445 (+2.45c), 14:00 320 (**+12.44c**, +7.28c markout).
Under the 5-min cooldown: 10:00 172 removed (−5.37c, −3.01c markout), 14:00 84 (−1.12c, −7.40c markout).

**Why the triggers fail.** The trigger set is mostly the normal diurnal path: `new_max` and `jump` fire on most
morning/midday routine METARs (62 signals a day across five stations). The development M3 model already prices that
path, and fills after a report are, on average, the market moving toward our quote, not through it. A 10-min
cooldown also reaches past the next anchor: the 13:51 report pulls 14:00-14:04, the minutes when a fresh 14:00 quote
earns most. Only the hh:55-hh:58 slice (5-min cooldown) shows adverse selection.

**What would have to change for a puller to earn its keep** (untested): trigger on *surprise vs the model's expected
path* (residual of the new report against the model's intraday forecast), not on raw new highs; never extend a pull
past the next model recompute; restrict to the 5-min post-report slice, and test that on the live shadow.

## 2. Workstream 2: regional correlation (`python -m sports.analysis.portfolio_risk_eval`)

### 2a. Model residuals (development, 5 cities; M3 eval frame)

Randomised-PIT normal score of the settled high under the model's bracket distribution, and the point residual
label − E_model[T]. Pairs over common dates (426-461).

| Anchor | Residual | max \|r\| over 10 pairs | mean r | MIA-AUS r ("Gulf") |
|---|---|---|---|---|
| 06:00 | PIT z | 0.053 | −0.007 | −0.021 |
| 06:00 | label − E[T] | 0.073 | −0.003 | +0.028 |
| 10:00 | PIT z | 0.083 | −0.018 | −0.048 |
| 10:00 | label − E[T] | 0.091 | −0.009 | +0.021 |
| 14:00 | PIT z | 0.084 | −0.003 | −0.062 |
| 14:00 | label − E[T] | 0.079 | +0.019 | +0.012 |

Tail co-movement (P(both beyond their 90th / 10th percentile | one is); 0.10 under independence) ranges 0.02-0.20 at
06:00, with no pair consistently above 0.10. With n ≈ 450, |r| < 0.093 is indistinguishable from 0 at 5%.

### 2b. Observed-temperature residuals (7 stations incl. PHL, LAX; NOAA NCEI GHCN-Daily TMAX, 2010-2026)

Persistence-forecast error (T_d − T_{d−1}) and day-of-year anomaly (±15-day window climatology). 5,902-6,184 common days.

| Pair | Same region | Persistence r | Persistence upper / lower tail | Anomaly r | Anomaly upper / lower tail |
|---|---|---|---|---|---|
| **NYC-PHL** | Northeast | **+0.855** | **0.67 / 0.67** | **+0.926** | **0.77 / 0.77** |
| NYC-MDW | | −0.038 | 0.12 / 0.10 | +0.397 | 0.29 / 0.30 |
| PHL-MDW | | −0.022 | 0.14 / 0.10 | +0.415 | 0.27 / 0.35 |
| MDW-AUS | | +0.232 | 0.18 / 0.24 | +0.369 | 0.23 / 0.32 |
| MIA-AUS | Gulf/SE | −0.089 | 0.14 / 0.05 | −0.020 | 0.13 / 0.11 |
| AUS-DEN | | −0.157 | 0.11 / 0.06 | +0.201 | 0.22 / 0.23 |
| NYC-LAX | | +0.029 | 0.15 / 0.14 | −0.041 | 0.11 / 0.06 |
| DEN-LAX | | −0.017 | 0.16 / 0.10 | +0.095 | 0.16 / 0.13 |
| mean within region / across | | 0.383 / −0.019 | | 0.453 / 0.077 | |

Development window only (462 days): NYC-PHL persistence r = +0.865, tails 0.63 / 0.78; summer (JJA) NYC-PHL anomaly
r = +0.858. Persistence-error correlation is the closer proxy for forecast-error correlation (NYC-MDW: model PIT r
0.013, persistence −0.038, anomaly 0.397), so slow regional anomalies are mostly absorbed by a forecast and fast
synoptic errors are what co-move. Those co-move strongly only for neighbours ~130 km apart (NYC-PHL).

**Region map caveat.** The specified five regions put AUS with MIA; the data does not support that pairing (r ≈ −0.09 to
+0.11). AUS co-moves more with Chicago (fronts across the Plains). The map is a config value
(`portfolio.REGIONS`); it is left as specified and flagged.

### 2c. Realised P&L dependence (M3 + Component A, development)

Per-city daily P&L correlations |r| ≤ 0.132 (NYC-DEN +0.132; the rest ≤ 0.078). The five worst days are broad, small
losses (−$6.63 on 2026-06-16: DEN −2.34, MDW −2.29, NYC −1.86, MIA −1.37, AUS +1.23). 83 of 462 days had ≥ 2 cities
lose > $1, 14 days ≥ 3.

## 3. Workstream 2: `PortfolioRiskCap` (`src/sports/v2/portfolio.py`)

Per climate date, on top of Component A's $3.00 event cap (held + any subset of resting + candidate):

- **daily cap**: Σ over the date's events of the floored conservative worst case;
- **regional cap**: the same sum over the events of one region;
- **gross cap**: Σ cost of every held contract and resting order.

Summing worst cases is exact, not an approximation: events settle on different stations, so every combination of outcomes
is possible (including perfect correlation) and the joint worst case is the sum of per-event worst cases. No correlation
estimate enters the cap, so an under-estimated correlation cannot break it. A locked-in profit on one event is
floored at 0 and never buys room for another. `PortfolioRiskCap` keeps the book (held / resting per event) and
exposes `admit`, `plan` (filters Component A's greedy selection), `on_fill`, `cancel`, and `audit` (recomputes every
cap from scratch). `v2.backtest.simulate(..., portfolio=cfg)` adds the caps to the dev simulator and asserts them on
the realised positions after every event snapshot (`portfolio=None` is byte-for-byte the old path: $458.60 reproduces).

### Proofs and property tests

| Gate | Content | Result |
|---|---|---|
| P1 (Z3) | 3 events (2 share a region), symbolic held positions and symbolic prices for every resting order and candidate; `fits_all` (executed on Z3 terms) admits ⇒ for all 27 joint settlements and every fill subset of every event: date loss ≤ daily cap, region loss ≤ regional cap, date loss ≤ gross cap and ≤ Σ gross; 2 layouts × 3 candidates × 3 cap settings | 18 theorems UNSAT |
| P1 non-vacuity | the admission predicate can both admit and reject under a binding cap | sat / sat |
| P2 (Z3) | a full or partial fill never raises the floored event worst case and leaves gross unchanged (3 layouts, every order, every fill size) | 6 theorems UNSAT |
| P3 (Z3 Datalog) | no order / account endpoint reachable from `defensive_pull`, `portfolio`, both research drivers and their public API; 3 injected negative controls detected | unsat; 3/3 sat |
| Hypothesis | 150 random 4-event / 3-region sessions (random caps, quotes, admissions, partial fills): after every step `audit()` is clean and, by exhaustive enumeration of every outcome and every fill subset, the joint daily / regional / gross loss ≤ caps; the bound is attained exactly when nothing rests | pass |
| Unit | 44 events × $3.00 = $132 reachable without the layer; a $24 daily cap admits exactly 8 | pass |

### Impact on development P&L (M3 + Component A, M3 clock pulls; paired vs the current $12 date cap)

| Caps (per climate date) | Net P&L [95% CI] | Fills / orders | Daily Sharpe | Max DD | Worst day | Max held daily wc | Max held region wc | Δ P&L [95% CI] | P(Δ ≤ 0) | Δ Sharpe [95% CI] | Δ max DD [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **$12 date (current)** | $458.60 [$344.91, $566.12] | 15,577 / 27,388 | 0.378 | $13.31 | −$6.63 | $11.55 | $5.79 | | | | |
| daily $9 | $444.33 [$332.16, $546.35] | 14,883 / 26,444 | 0.385 | $12.50 | −$5.74 | $9.00 | $5.79 | −$14.27 [−$33.52, +$6.79] | 0.908 | +0.007 [−0.012, +0.028] | −$0.81 [−$4.55, +$1.59] |
| daily $6 | $369.51 [$277.40, $457.82] | 12,140 / 22,604 | 0.379 | $9.95 | −$4.71 | $6.00 | $4.53 | −$89.09 [−$138.37, −$39.71] | 1.000 | +0.001 [−0.043, +0.046] | −$3.36 [−$11.70, +$1.28] |
| region $3 | $415.20 [$306.46, $517.16] | 14,724 / 26,154 | 0.355 | $14.10 | −$7.53 | $10.80 | $3.00 | −$43.40 [−$68.67, −$19.74] | 1.000 | −0.023 [−0.046, −0.002] | +$0.79 [−$3.34, +$3.60] |
| region $4.50 | $459.86 [$346.87, $566.76] | 15,460 / 27,220 | 0.381 | $13.35 | −$7.52 | $11.52 | $4.49 | +$1.26 [−$9.75, +$12.99] | 0.421 | +0.003 [−0.008, +0.014] | +$0.04 [−$2.11, +$1.30] |
| gross $15 | $373.71 [$272.33, $471.45] | 11,788 / 22,240 | 0.347 | $12.86 | −$5.83 | $10.65 | $5.25 | −$84.89 [−$126.66, −$44.09] | 1.000 | −0.032 [−0.066, +0.005] | −$0.45 [−$4.77, +$4.31] |
| daily $9 + region $4.50 | $444.76 [$337.74, $548.53] | 14,903 / 26,460 | 0.385 | $12.54 | −$5.74 | $9.00 | $4.49 | −$13.84 [−$34.47, +$8.39] | 0.899 | +0.007 [−0.012, +0.030] | −$0.77 [−$5.35, +$1.88] |

Worst single event stays $3.00 in every row ($2.97 under daily $6). Only the Gulf region (MIA + AUS) has two dev
events, so the region cap binds only there, on the one dev pair with no measurable co-movement. That is why it costs
money and buys nothing here (region $3 even worsens the worst day: −$7.53, by shifting which orders get admitted). On a
correlated pair (NYC + PHL) the same cap is the one that matters. The dev data cannot show that benefit.

**Recommended live config**: event $3.00 (unchanged) / region $9.00 / daily = $3.00 × regions traded (≤ $15.00 for the
five regions) / gross off. Reasoning: with model residuals near-uncorrelated a tight daily cap only costs fills; the
risk worth paying to remove is a correlated cluster (NYC + PHL + BOS + DCA + EWR + TTN in one Northeast heatwave), which a
region cap removes and a daily cap does not target. This caps the universe-wide same-day worst case at $15 instead of
$132 (44 markets). The cost of the region/daily caps at that scale is **unmeasured** (no multi-city-per-region dev data).

### PHL / LAX

The spatial OOS (`spatial-oos-phl-lax` @ `72f0abe`, scored once 2026-12-20; ledger blocks re-runs) traded one PHL and
one LAX event per date: Northeast and West Coast. Each event's worst case ≤ $3.00, so every date's worst case ≤ $6.00 and
each region holds one event. Hence daily caps ≥ $6 and region caps ≥ $3 never bind, and s4 + Component A stays exactly
**+$179.20 [+$111.86, +$249.95]**, daily Sharpe 0.243, max DD $14.90, worst event $3.00 (PHL +$66.25 / DD $12.38; LAX
+$112.95 / DD $9.68). The gross cap could bind; its effect is unmeasurable because the PHL/LAX order-level data
(the `data/spatial_oos/` store, ~1.3 GB) is no longer on disk and rebuilding it needs Kalshi candles (not allowed). No
PHL/LAX row was re-scored or re-simulated.

## 4. Tests

- Full suite: **720 passed, 31 skipped, 2 xfailed** (the two pre-existing strict spec-note xfails), 0 failed, 114.6 s
  (`PYTHONPATH=src:<z3> python -m pytest -q`; skips = real-data tests needing research stores inside the checkout).
  With `SPORTS_DATA_DIR=<main>/data`: `tests/test_v2_backtest.py` + `tests/test_candidate.py` 29 passed (the
  development-frame reproduction checks that the default `simulate` is unchanged).
- New: `tests/test_defensive_pull.py` 26 (+1 opt-in live smoke, run once and passed, `SPORTS_LIVE_SMOKE=1`), `tests/test_portfolio_risk.py`
  9 incl. 150 Hypothesis sessions, `tests/formal/test_portfolio_formal.py` 26 (18 P1 + non-vacuity + 3 P2 tests / 6 theorems + P3 + 3
  negative controls). `tests/formal/callgraph.build_graph` gained an optional `roots` argument (default unchanged).

## 5. Trials

14 new pull-plan rows + 6 new cap rows = 20 development screening rows: cumulative **1,370 → 1,390**. None is a
confirmatory test; the M3 holdout and PHL/LAX were not touched.

## 6. Unanswered

1. NYC-PHL (and Northeast-wide) **model** residual correlation: the PHL predictions are gone; it is the number that
   sizes the region cap.
2. Whether the 5-min post-report slice (hh:55-hh:58) is really toxic or a selection artefact of 14 variants.
3. Whether a *surprise-vs-model* trigger beats a raw new-high trigger (not built: needs the live model's intraday
   expected path).
4. The live free-feed latency distribution under load and over days (only one report cycle sampled), and whether
   competing takers are faster (the replay assumes everyone else sees the report at the same time we do).
5. Cost of region / daily caps with 24-44 markets (several per region); the dev universe has at most two per region.
6. The development simulator's fill model (1-minute candles, strictly-better print fills, a pull leaves the price
   unchanged on re-post) may misstate both the toxicity of post-report fills and the cost of pulling.

## 7. Remaining before live shadow deployment

1. Shadow-only wiring in a copy of the challenger daemon: run `DefensivePullFeed` in **log-only** mode (signals and
   counterfactual pulls recorded, quotes untouched) and score counterfactual pulled fills from live markouts; only a
   5-min-cooldown / SPECI variant is worth testing.
2. Wire `PortfolioRiskCap` into `compa_l2.select_orders_live` behind a config flag; extend the F1 call-graph proof to
   the wired daemon; a Hypothesis multi-event session test through the live path (as F4) with the new caps.
3. Re-measure model residual correlation for Northeast pairs on live data (NYC + PHL both live) before choosing the
   region cap level.
4. Day-long soak of the feed (both sources, breaker trips, 304 ratio, memory) under the shared-IP rule; confirm NOAA
   rate limits (none hit: 0 errors in the smoke runs).
5. Decide region membership of AUS / SAT / HOU / DFW / OKC from data (current map is specification, not evidence).
