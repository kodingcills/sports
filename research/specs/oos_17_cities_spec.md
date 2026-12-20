# Pre-registration: 17-city spatial out-of-sample test of city-agnostic M3 + Component A

Status: **FROZEN, NOT RUN** (2026-12-20). Machine-readable twin: `configs/spatial_oos_17_cities_frozen.json`. The
code checks the sha256 of both files before every stage and refuses to run if either changed after this commit.

Branch `spatial-oos-17-cities`, base `fe189ad` (= `origin/prod-m3-comp-a-shadow`, the live challenger's code) plus
the merge of `origin/spatial-oos-phl-lax` (`72f0abe`: the spatial OOS runner, guard unlock and crossed-candle
drop). `main` is not touched.

## 1. What is tested

One question: does the city-agnostic M3 hybrid stack (`d1_m3_agn`), executed by Component A exactly as the live
challenger shadow runs it, make money on Kalshi high-temperature cities it has never seen, and is that money
forecasting alpha rather than spread capture?

Nothing is tuned for this test. The probabilities come from the frozen production artifact, the execution from the
frozen Component A configuration, the fill model from the frozen simulator.

## 2. What was read before freezing (and nothing else)

| Source | What was read | Why |
|---|---|---|
| Kalshi `GET /series?category=Climate and Weather` | tickers, titles, settlement sources, `fee_type` / `fee_multiplier` | find the active US daily-high series |
| Kalshi `GET /markets` and `/historical/markets` of the candidate `KXHIGHT*` series | event dates, market counts, traded volume only | which series are active and liquid, and since when |
| Kalshi one candle call and one orderbook call on **KXHIGHNY** (development city) | `x-ratelimit-*` headers only | pace the ingest so the two live daemons keep their share of the token bucket |
| NWS `api.weather.gov/stations/{ICAO}`, IEM `{state}_ASOS` network metadata | coordinates, elevations, time zones | station registry and static descriptors |

No Kalshi price, candle or settlement result and no observation, forecast or CLI value of the 17 cities was looked
at. The listings carry result fields; only dates, counts and volume were computed from them.

## 3. Universe: 17 unseen cities

As of 2026-12-20 Kalshi lists 25 active US city daily-high series: the 5 development series, the 2 consumed
spatial OOS series (KXHIGHPHIL, KXHIGHLAX), and 18 `KXHIGHT*` series. One of those, **KXHIGHTORL** (Orlando), was
listed on 2026-12-16 and has 3 events in the window with a median event volume of $450, so it is not liquid. That
leaves 24 liquid series and **17 unseen cities**. Not series at all: `KXHIGHTMEM` and `KXHIGHTKSAN` (no market
listed), `KXHIGHHOU` (legacy, last event 2025-01-28), `KXHIGHOU` and `KXHIGHTEMPDEN` (no market listed).

Every one of the 17 is `quadratic` with fee multiplier 1 (the development fee regime) and settles on the NWS CLI
product named in its rules (Kalshi's rules text cites The Weather Company as the reporting source, as it now does
for the development series too).

| Series | CLI | ICAO | Station | Time zone | First event in window | Events in window | Median event volume in window | Regime |
|---|---|---|---|---|---|---|---|---|
| KXHIGHTLV | CLILAS | KLAS | Las Vegas Harry Reid | America/Los_Angeles | 2026-08-21 | 120 | $24.2k | Mountain |
| KXHIGHTSAN | CLISAN | KSAN | San Diego Lindbergh | America/Los_Angeles | 2026-08-21 | 120 | $4.1k | Coastal (Pacific) |
| KXHIGHTATL | CLIATL | KATL | Atlanta Hartsfield | America/New_York | 2026-08-21 | 120 | $37.4k | Inland |
| KXHIGHTHOU | CLIHOU | KHOU | Houston Hobby | America/Chicago | 2026-08-21 | 120 | $29.0k | Coastal (Gulf) |
| KXHIGHTPHX | CLIPHX | KPHX | Phoenix Sky Harbor | America/Phoenix | 2026-08-21 | 120 | $42.7k | Mountain |
| KXHIGHTNOLA | CLIMSY | KMSY | New Orleans Armstrong | America/Chicago | 2026-08-21 | 120 | $13.3k | Coastal (Gulf) |
| KXHIGHTSDF | CLISDF | KSDF | Louisville Muhammad Ali | America/Kentucky/Louisville | 2026-08-28 | 113 | $2.7k | Inland |
| KXHIGHTSEA | CLISEA | KSEA | Seattle-Tacoma | America/Los_Angeles | 2026-08-21 | 120 | $35.0k | Coastal (Pacific) |
| KXHIGHTBOS | CLIBOS | KBOS | Boston Logan | America/New_York | 2026-08-21 | 120 | $24.6k | Coastal (Atlantic) |
| KXHIGHTOKC | CLIOKC | KOKC | Oklahoma City Will Rogers | America/Chicago | 2026-08-21 | 120 | $24.0k | Inland |
| KXHIGHTDAL | CLIDFW | KDFW | Dallas / Fort Worth | America/Chicago | 2026-08-21 | 120 | $36.6k | Inland |
| KXHIGHTDC | CLIDCA | KDCA | Washington National | America/New_York | 2026-08-21 | 120 | $20.7k | Inland |
| KXHIGHTSATX | CLISAT | KSAT | San Antonio Intl | America/Chicago | 2026-08-21 | 120 | $15.0k | Inland |
| KXHIGHTTTN | CLITTN | KTTN | Trenton-Mercer | America/New_York | 2026-08-26 | 115 | $2.4k | Inland |
| KXHIGHTMIN | CLIMSP | KMSP | Minneapolis-St Paul | America/Chicago | 2026-08-21 | 120 | $24.5k | Inland |
| KXHIGHTSFO | CLISFO | KSFO | San Francisco Intl | America/Los_Angeles | 2026-08-21 | 120 | $40.5k | Coastal (Pacific) |
| KXHIGHTEWR | CLIEWR | KEWR | Newark Liberty | America/New_York | 2026-08-26 | 115 | $2.6k | Coastal (Atlantic) |

2,023 city-dates in total. KXHIGHTSAN, KXHIGHTSDF, KXHIGHTTTN and KXHIGHTEWR are thin: median event volume
$2.4k–$4.1k, against $13k–$43k for the other 13.

## 4. Window: climate dates 2026-08-21 .. 2026-12-18

* It is the only window in which **all 17 series trade**: KXHIGHTSAN, KXHIGHTSDF, KXHIGHTTTN and KXHIGHTEWR were
  listed between 2026-08-19 and 2026-08-28, so they have no date in the development window (which ends 2026-08-20).
  The other 13 started between 2026-01-14 and 2026-02-11; their earlier dates stay untouched and are not used.
* It is the window the frozen production artifact was built for. Every model input was fitted on development
  climate dates ≤ 2026-08-19 (base models; stack weights fitted on out-of-fold rows before 2026-08-21; ACI
  temperature replayed to 2026-08-21). So every out-of-sample date is strictly later than every training label:
  the test is **spatial and temporal** out of sample, with no refit and no contemporaneous development-city label
  (a walk-forward on earlier dates would train on NYC / Chicago labels of the same weather days as, say, Boston).
* The same dates are the consumed temporal holdout of the five development cities. No development-city row of
  this window is read: the artifact holds development rows ≤ 2026-08-19 only, and the out-of-sample store holds
  the 17 stations only.

Ingest slice: weather (IEM ASOS / HFMETAR / METAR / SPECI, CLI, DSM; NODD HRRR / GEFS / NBM; IEM MOS LAMP / GFS MOS
/ NBS / NBE; NOAA AIGFS) for climate dates **2026-07-15 .. 2026-12-18** (the 30-day station descriptors need the
month before the first scored date); Kalshi markets and 60-minute / 1-minute candles for climate dates
**2026-08-21 .. 2026-12-18** only. The frozen ingest code adds its own margins (observations to end + 2 days, CLI
to end + 9 days); every feature reads only rows with `available_at_ts <= as_of`.

## 5. Frozen model (zero retuning, zero city-specific parameters)

* **Probabilities**: `m3_agn_hybrid_stack`, the v1.2 step `d1_m3_agn` (`m3+agn`, model config sha256
  `c2ff85ce…`), column `p_hybrid_stack`. No hourly LAMP archive, no ECMWF IFS.
* **Artifact**: the live challenger's `data/shadow_l2_m3_compA/model/`, copied read-only into the isolated store
  and accepted only if `train.parquet` = `eafc5d24…` and `stack.pkl` = `b36bbe97…` (the sha256 values its manifest
  records; manifest: train_end 2026-08-19, 72,816 training rows / 12,136 events, 9,904 stack events, ACI τ
  1.04077, OOF reproduction of the published `d1_m3_agn` step bit-identical on 54,966 rows). The v1.2 development
  frame it was built from (sha256 `cf92590c…`) no longer exists on disk, so the artifact is checked by hash
  rather than rebuilt.
* **Inference**: `sports.shadow.agn_runtime.LiveAgnStack`, the live daemon's own class: base models refitted
  once from `train.parquet` with their frozen seeds, Hurdle-BQN tempered with the frozen τ, frozen stack weights.
  Nothing is fitted, calibrated or updated on any out-of-sample row.
* **Features**: `agn_runtime.agn_features`, the live daemon's feature path (`arena3.load_features3` +
  `v11.features.build_v11_raw` / `derive`) on a batch store filled by the frozen research ingest code, fixed
  anchors 06 / 10 / 14 / 17 local, 25-minute observation-lag spine.
* **City-agnostic**: no city id, no station categorical, no EMOS+ city intercepts. The only station-specific
  inputs are the static descriptors below, fixed by one rule before any data.

### Static station descriptors (model inputs; frozen here)

Rule: lat / lon are the NWS observing-site point; elevation is from IEM network metadata (the development source).
The water body is the nearest large saline body (ocean, saline bay or estuary), Great Lake or large lake that
drives a sea / bay / lake breeze, preferring open water over rivers and inner harbours (the KNYC / KLAX / KPHL
convention). Distance is great-circle to the named shore point (1 km steps below 100 km, 10 km above). Bearing is
the initial great-circle bearing to that point (5° steps), NaN beyond 250 km, since the farthest development
station with a bearing is KAUS at 240 km. Applied to KNYC, KAUS and KPHL, the rule returns their stored values
(18.0 km / 180°, 236 km / 136°, 51.2 km / 205°).

| ICAO | lat | lon | elev m | water body (shore point) | km | bearing |
|---|---|---|---|---|---|---|
| KLAS | 36.0719 | −115.1634 | 663 | Pacific, Santa Monica Bay | 380 | NaN |
| KSAN | 32.7336 | −117.1831 | 9 | Pacific, Ocean Beach | 7 | 285 |
| KATL | 33.6403 | −84.4269 | 315 | Atlantic, Tybee Island | 380 | NaN |
| KHOU | 29.6375 | −95.2825 | 14 | Galveston Bay, La Porte | 27 | 85 |
| KPHX | 33.4278 | −112.0035 | 337 | Gulf of California, Puerto Peñasco | 280 | NaN |
| KMSY | 29.9928 | −90.2508 | 0 | Lake Pontchartrain, Kenner | 5 | 355 |
| KSDF | 38.1741 | −85.7365 | 146 | Lake Michigan, Michigan City | 410 | NaN |
| KSEA | 47.4447 | −122.3136 | 137 | Puget Sound, Normandy Park | 3 | 270 |
| KBOS | 42.3606 | −71.0106 | 9 | Massachusetts Bay, Winthrop Beach | 4 | 70 |
| KOKC | 35.3886 | −97.6003 | 397 | Gulf of Mexico, Galveston Bay | 700 | NaN |
| KDFW | 32.8974 | −97.0220 | 182 | Gulf of Mexico, Galveston Bay | 420 | NaN |
| KDCA | 38.8483 | −77.0342 | 20 | Chesapeake Bay, Chesapeake Beach | 47 | 110 |
| KSAT | 29.5328 | −98.4636 | 236 | Copano Bay | 210 | 140 |
| KTTN | 40.2764 | −74.8164 | 65 | Raritan Bay, South Amboy | 51 | 65 |
| KMSP | 44.8831 | −93.2289 | 265 | Lake Superior, Duluth | 230 | 20 |
| KSFO | 37.6196 | −122.3656 | 5 | Pacific, Sharp Park (Pacifica) | 12 | 280 |
| KEWR | 40.6825 | −74.1694 | 2 | Lower New York Bay, Great Kills | 16 | 170 |

Known extrapolations (reported, not fixed): KSEA (3 km), KBOS (4 km) and KMSY (5 km) sit closer to water than
any development station (minimum 12 km); KLAS (663 m) lies between the development elevations (188 m and 1,656 m).
With five training stations the descriptors still partly act as station identity.

## 6. Frozen execution

* **Component A** (`sports.v2`, as in the live challenger config `configs/m3_agn_compA_shadow.json`): γ 0.02,
  half-spread max(1c, 1c + 4c r(1−r)), min edge 2c, at most 1 tick inside / 3 ticks behind the touch, two-sided,
  Jacobian inventory skew on, simplex skew / router / toxicity schedule off, 1 contract per order, caps
  **$3.00 worst-case event loss** (Z3-proven `amm.fits_caps`, checked again on every realised fill), 3 contracts
  per bracket side, $12.00 per climate date.
* **Books**: one Component A book per city. Within a book the $12.00 date cap never binds (one event per city-date),
  which is how the PHL / LAX test ran. In one shared 17-city book the $12.00 cap (four events at $3.00) would bind
  every day, and the simulator admits events in ticker order, so alphabetically later cities would be starved.
  That shared-book run is reported as a secondary diagnostic only.
* **Anchors** 06 / 10 / 14 local (17:00 is scored for Bar 1, never traded). **Fill model**: 60-minute rest, strict
  trade-through on 1-minute prints (touching never fills), prints in candles ending :52–:56 ignored, maker fee 0,
  held to settlement (`sports.v2.backtest.simulate`, `fill_extremes(tox=None)`).
* **Flat taker** (Bar 2): one contract per market snapshot at 06 / 10 / 14. Buy YES at the ask if p − ask ≥ 2c,
  else buy NO at 1 − bid if bid − p ≥ 2c; fresh quote required. The trade crosses the spread, so it pays the
  half-spread against the mid, plus the whole-cent Kalshi taker fee ⌈0.07 P (1−P)⌉; held to settlement
  (`v11.score.taker`).
* **Dummy maker** (Bar 5): zero weather. p_j = (yes_bid_j + yes_ask_j) / 2 where bracket j has a two-sided fresh
  quote, else the market microprice `p_market_j`, normalised, then run through the identical per-city Component A
  books with the same caps, anchors and fill model. It earns only what passive quoting around the mid earns.

## 7. Evaluation set, bootstrap, capital

* **Evaluation set**: event snapshots in the window whose event passes the frozen oracle rule (Kalshi result =
  first final NWS CLI, the AUTO_PASS statuses), with a label, market coverage, a d1 probability for every bracket
  and exactly one winning bracket (`arena_score.eval_frame`).
* **Bootstrap**: circular moving-block over the ordered scored climate dates (cities pooled per date), block 7,
  B = 2,000, seed 20261220. One index matrix serves every row, slice and paired statistic; CIs are 2.5 / 97.5
  percentiles.
* **Capital and ROI**: stake = Σ cost of every filled contract (YES price, or 1 − price for NO), plus fees for the
  taker. ROI = net P&L / stake, with a CI as the ratio of the resampled per-date sums. Also reported: the peak
  stake opened on one climate date, max drawdown, and fills.

## 8. Pre-registered bars

**Verdict: PASS iff B1, B2, B3 and the leakage gate L all pass.** B4, B5 and B6 are pre-registered
decompositions. Each reports its hypothesis as CONFIRMED or NOT CONFIRMED; none changes the verdict.

| Bar | Rule |
|---|---|
| **B1** probability edge | pooled event Δ log-loss (d1 hybrid stack − Kalshi market microprice), all 17 cities, anchors 06 / 10 / 14 / 17: **95% CI upper bound < 0** |
| **B2** directional alpha (taker) | flat 1-contract taker, anchors 06 / 10 / 14, half-spread and whole-cent fees paid: **net P&L 95% CI lower bound > 0 and ROI > 0** |
| **B3** maker | d1 + Component A, per-city books, anchors 06 / 10 / 14: **net P&L 95% CI lower bound > 0 and worst-case event loss ≤ $3.00** |
| **L** leakage gate | artifact sha256 equal to the frozen values; artifact trained on the five development stations with train_end ≤ 2026-08-19; the OOS store holds only the 17 stations / series; no fit / calibration / update reads an OOS row; G1 future-perturbation proof on the OOS store at 2026-11-10 20:00Z (14:00 CST anchors) and 22:00Z (14:00 PST / 17:00 EST anchors): features and predictions of every snapshot at or before the cutoff bit-identical under randomisation / deletion of every later row of every point-in-time table, and both planted leaks (ASOS read 1 h early, NWP read 6 h early) caught; two independent base-model fits give bit-identical OOS predictions |
| B4 regimes | per-regime (Coastal / Inland / Mountain; Pacific and Atlantic-Gulf coastal subgroups) and per-city tables (N dates, N event snapshots, Δ LL [CI], taker P&L [CI] / ROI, maker P&L [CI] / ROI, adverse selection, fills, worst event loss, dummy P&L). **H4** coastal weakness is systematic: Coastal − Inland event Δ LL difference, 95% CI lower bound > 0. **H4b** Pacific marine-layer weakness: Pacific coastal subgroup event Δ LL, 95% CI upper bound ≥ 0 |
| B5 dummy ablation | mid + Component A on the same tape. **H5** forecasting alpha beyond spread capture: paired (d1 + A) − (mid + A) net P&L, 95% CI lower bound > 0 |
| B6 time of day | per anchor 06 / 10 / 14: d1 + A P&L [CI], fills, fill rate, net c/fill, adverse selection per fill [CI]; taker and dummy P&L. **H6** the 14:00 toxicity cliff replicates: d1 + A adverse selection per fill, 14:00 − 06:00 and 14:00 − 10:00, both with 95% CI lower bound > 0 |

Regime rule (fixed here): **Coastal** = descriptor water body ≤ 30 km (KSAN, KHOU, KMSY, KSEA, KBOS, KSFO, KEWR);
**Mountain / desert West** = west of 105° W and not coastal (KLAS, KPHX); **Inland** = everything else (KATL,
KSDF, KOKC, KDFW, KDCA, KSAT, KTTN, KMSP). No station in the set is above 700 m: the only true mountain station
(KDEN, 1,656 m) is a development city, so "Mountain" here means the hot interior West.

Secondary rows (diagnostic, select nothing): the d1 simple maker (M3 join-the-touch rule); d1 + A in one shared
17-city book with the literal $12.00 date cap; the taker at all four anchors; middle-zone 20–80c per-market Δ LL;
calibration slopes; price zones; base-model log-losses.

## 9. One shot, isolation, safety

* Scored **exactly once**. The result goes to `data/spatial_oos17/spatial_oos17_ledger.json` and to the root
  checkout's `data/spatial_oos17_ledger.json`, and scoring refuses to run while either entry exists. Any failed
  bar is final for this candidate on these cities: no re-tuning, no re-run.
* Every byte of the 17 cities lives in this checkout's git-ignored `data/spatial_oos17/` (own DuckDB store, HTTP
  cache, frames, predictions). The root store `data/sports.duckdb` is not opened at all. The live challenger
  artifact is only read (copied, sha-checked).
* Neither live shadow daemon (baseline PID 5445, `data/shadow_l2/`; challenger PID 77529,
  `data/shadow_l2_m3_compA/`) is signalled, attached to or written to; neither shadow store is opened. Kalshi
  historical candles are read at ≤ 2.0 calls/s (100 of the 200 tokens/s the shared bucket refills), backing off
  on HTTP 429.
* Disk watchdog: the ingest stops below 5 GiB free. Raw GRIB / gzip bytes are never written (point values only).
* Infrastructure changes allowed, none touching a model, feature, threshold, fill-model or execution parameter:
  registry entries and descriptors for the 17 cities (resolvable only inside `sports.spatial.unlock.scope17()`),
  the scope itself, a configurable Kalshi candle rate and a Kalshi climate-date floor for the ingest, isolated
  storage, the ledger.
* Trials: 1,370 before; this test adds 1 (→ 1,371). DSR is reported as a diagnostic.
