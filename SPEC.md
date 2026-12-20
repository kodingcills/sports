# Kalshi Weather Calibration Benchmark — v1 Specification

Status: v1, synthesized from three probes run 2026-12-19, plus the Milestone 1
pipeline (section 10), the Milestone 2 multi-year store, feature store and
hybrid arena (section 11), and Milestone 3 (section 12: frozen holdout, station
guidance + AIGFS, event-driven snapshots, hurdle-BQN head, multinomial Kelly,
live shadow daemon; probe 4). Decided policies: Gate G2 = pre-settlement CLI
match (section 7); default taker-fee rounding = whole cent (section 4.5);
observation availability lags HFMETAR 25 min, METAR/SPECI 25 min (section 4.6,
Milestone 3; the Milestone-2 HFMETAR 15 min is the lag-sensitivity variant);
frozen holdout 2026-08-21..2026-12-18, scored exactly once (section 12.1). Challenger v1.1
(section 13) is development-only (climate dates <= 2026-08-20).

| Probe | Path | Scope |
|---|---|---|
| P1 | `research/spikes/probe-1-kalshi/` | Kalshi public API, fees, settlement oracle vs NWS CLI |
| P2 | `research/spikes/probe-2-weather-archive/` | NOAA NODD archives, publish lag, IEM ASOS/HFMETAR/DSM/CLI |
| P3 | `research/spikes/probe-3-m4-math/` | M4 Pro stack, bracket-integration math |
| P4 | `research/spikes/probe-4-m3-guidance/` | Milestone 3: station-guidance publish lags (LAMP, NBS, NBE), AIGFS archive depth |

Every constant below cites its probe. `[UNVERIFIED]` marks something a probe
flagged and did not resolve; those items are collected in §9. Design
parameters that no probe measured (bin counts, clip values, trade sizes) are
not fixed here: they are run configuration, hashed into `config_sha256` (§7, G4).

Normative code lives in `src/sports/contracts/`; the executable checks live in
`tests/`. If this document and a test disagree, the test is authoritative and
this document is the bug.

---

## 1. Goal and Two-Bar Scorecard

Measure whether a weather model prices Kalshi daily-high temperature brackets
better than the market, on two independent bars. Both bars use the same
decision snapshots, the same labels (§4.7) and the same run provenance (G4).

### Bar 1: proper scoring vs the market

For each decision snapshot and each market (one bracket of one event), the
model emits `p_yes`. Scored against the settled outcome `y ∈ {0,1}`:

The unit of evaluation is an **event snapshot**: one event, one decision time,
with K bracket probabilities `p_1..p_K` (sum 1) and one-hot outcome `y`.

| Metric | Definition | Unit |
|---|---|---|
| Brier (multi-bracket) | `Σ_i (p_i − y_i)²` over the event's brackets (= K × the per-market binary Brier) | per event snapshot |
| Log-loss | `−ln max(p_win, ε)`, `p_win` = probability of the bracket that resolved YES (`ε = 1e-4`, config) | per event snapshot |
| CRPS | discrete CRPS (ranked probability score) over the event's bracket grid: `Σ_k (F(k) − 1[R ≤ k])²` at each interior bracket upper edge `k` | per event snapshot |
| Debiased ECE | equal-mass binning (15 bins, config) of the per-market `(p_i, y_i)` pairs; `ECE² = Σ_b w_b[(ȳ_b − p̄_b)² − ȳ_b(1 − ȳ_b)/(n_b − 1)]` (per-bin sampling-variance correction); reported as `sign·√|ECE²|` | per market |

Confidence intervals: date-clustered bootstrap (climate dates resampled with
replacement, 2,000 draws, fixed seed) of the mean (model − market) difference.

The market baseline is scored identically. Market probability = **mid** of the
latest closed candle (`(yes_bid_close + yes_ask_close)/2`), used as the
microprice proxy because historical candles carry no sizes (P1: "depth is not
in candles"), then renormalized to sum to 1 across the event's brackets. A
side quoted at its bound (`yes_bid = 0` or `yes_ask = 1`) is empty. A bracket
with one empty side uses the midpoint between the quoted side and the empty
bound (`ask/2` when there is no bid; `(bid + 1)/2` when there is no ask); a
bracket with both sides empty, no candle, or a candle older than 180 min
(config) makes the whole event snapshot uncovered. Uncovered snapshots and
snapshots that use a one-sided bracket are counted in the scorecard. The raw
per-market two-sided mid is kept in `decision_snapshots.market_mid` (null
unless both sides are quoted).

Win condition for Bar 1: a lower score than the market on the held-out fold,
reported with the market score side by side in `scorecard_runs`.

### Bar 2: simulated net P&L, crossing the real spread

* Quotes: real historical `yes_bid_close` / `yes_ask_close` of the latest
  closed candle with `available_at_ts = end_period_ts ≤ as_of_ts` (P1:
  historical candlesticks carry `yes_bid` and `yes_ask` OHLC at 1m/60m/1440m
  back to Aug 2021, 100% of sampled candles).
* Fills are taker only: buy YES at `yes_ask`; buy NO at `1 − yes_bid`
  (P1: "best yes ask = 1 − best no bid"). A side priced at ≥ $1 is untradeable.
* Fee per fill: exact quadratic taker fee (§4.5), **whole-cent rounding by
  default**; the centicent reading is reported as a sensitivity. Maker fee 0,
  settlement fee 0 (P1). No maker fills in v1.
* Positions are held to settlement and paid $1 per winning contract.
* Net P&L = Σ(payout − cost − fee). Milestone 1 rule: one contract per signal;
  buy YES if `p − yes_ask ≥ θ`, else buy NO if `yes_bid − p ≥ θ`, for
  `θ ∈ {0.02, 0.05, 0.08}` (config; 0.05 is the headline row in `scorecard_runs`).
* Implementation: `fees.taker_round_trip_to_settlement`.

---

## 2. Architecture

```
weather layer (domain-specific)          market layer           core (domain-agnostic)
-------------------------------          ------------           ----------------------
nwp_point_forecasts   (NODD)             kalshi_markets         decision_snapshots
asos_observations     (IEM)              kalshi_candles         model_predictions
cli_reports           (IEM AFOS)                                scorecard_runs
settlement_exceptions                                           fees, bracket_math, leakage
          \__ point-in-time feature store (available_at_ts) __/
```

* **Weather ingestion + point-in-time feature store**: writes the four
  point-in-time tables, each with `available_at_ts`. Feature builders read them
  only through `available_at_ts ≤ as_of_ts` (`leakage.latest_available`,
  `leakage.build_feature_matrix`).
* **Prediction / scorecard core**: consumes `decision_snapshots`, produces
  `model_predictions` and `scorecard_runs`. It must not depend on weather
  semantics beyond a predictive distribution and a bracket grid.
* **NBA and other domains: deferred to Phase 2.** v1 ships only the weather
  layer. Today all contracts sit in `sports.contracts`; the split above is the
  layout boundary future modules must respect.

Stack (P3): Python 3.12 (uv-locked), duckdb, lightgbm, catboost, mlx, numpy,
scipy, pandas, pyarrow, pydantic, all arm64 wheels. GRIB tooling is the
optional `grib` group. LightGBM needs Homebrew `libomp` (the wheel does not
bundle it; P3).

---

## 3. Tables

DDL: `schemas.create_tables(con)`; row models: `schemas.*` (strict Pydantic v2,
`extra="forbid"`, frozen). Column order equals model field order (tested).
All timestamps are UTC (`TIMESTAMP`, naive in DuckDB, tz-aware UTC in models).

| Table | Point-in-time | Key invariants enforced |
|---|---|---|
| `nwp_publish_lags` | – | constants of §4.1 |
| `nwp_point_forecasts` | yes | `valid_ts = init_ts + fxx h`; `available_at_ts = init_ts + publish_lag_s`; `publish_lag_s` = §4.1 constant; `s3_last_modified_ts` audit only |
| `asos_observations` | yes | `available_at_ts ≥ obs_ts`; precision `TENTH_C` iff a T-group was parsed; HFMETAR: `iem_tmpf` null, never KNYC; 1-min/5-min: `WHOLE_F`, `available_at_ts ≥ obs day + 6 d` |
| `cli_reports` | yes | `available_at_ts = issued_at_ts`; `is_preliminary = issued_at_ts < LST day end`; every version kept (PK includes `raw_text_sha256`) |
| `dsm_reports` | yes | ASOS Daily Summary Message, whole °F; `available_at_ts = max(WMO header time, IEM filename time) ≥ issued_at_ts`; intermediates carry `as_of_lst_hhmm`; every issuance kept |
| `kalshi_markets` | – | climate date and series from the event ticker; strike shape by `strike_type` |
| `kalshi_candles` | yes | `available_at_ts = end_period_ts`; `yes_bid_close ≤ yes_ask_close` |
| `settlement_exceptions` | – | only non-auto-pass oracle statuses |
| `settlement_labels` | – | one row per settled event-day (auto-pass included): oracle status, Kalshi value, winning bracket, first-final CLI; `label_f` = section 4.7 label. Scoring only, never a feature |
| `decision_snapshots` | – | `market_mid` = mid iff both sides quoted; running max and its source null together |
| `model_predictions` | – | `p_yes ∈ [0,1]`; distribution and mixture parameters recorded |
| `scorecard_runs` | – | `run_id` = provenance hash (G4), one row per model; also stores the canonical `fold_spec_json` / `config_json` it hashes and the full scorecard in `details_json` |
| `ingest_meta` | – | key/value: Kalshi `/historical/cutoff` read at ingest, availability constants, slice |

Temperatures feeding the running max are stored as **integer tenths of °C**;
°F is derived with `F = (9·t + 1600)/50` (P3). Money is `Decimal`/`DECIMAL`.

---

## 4. Empirical data contracts

### 4.1 NWP availability (P2)

`available_at_ts = init_ts + (p99 + 10 min)` per product, where p99 is the
recent-window (2026-12-12..19) `LastModified − init` 99th percentile
(`evidence/02_lastmodified_lag_summary.csv`). **Never** use S3 `LastModified`
for historical rows: HRRR objects before July 2020 were bulk re-copied in
Jun–Oct 2020 (lag up to 3057 h), AIGEFS objects show 77–281-day lags, and NBM
qmd 2024-04-15 was written 27.91 h late.

| Source | p50 min | p95 min | p99 min | **p99 + 10 min** | `PUBLISH_LAG_SECONDS` | v1 input |
|---|---|---|---|---|---|---|
| HRRR sfc | 66.3 | 94.3 | 97.8 | **107.8** | 6468 | yes |
| GEFS 0.25° (last member) | 237.4 | 250.2 | 253.0 | **263.0** | 15780 | yes (Milestone 2: `geavg`/`gespr` TMAX) |
| NBM core | 94.6 | 102.0 | 229.2 | **239.2** | 14352 | yes |
| NBM qmd | 447.4 | 481.7 | 514.1 | **524.1** | 31446 | yes |
| RRFS 3 km CONUS | 119.2 | 156.0 | 159.7 | **169.7** | 10182 | yes |
| AIGFS | 504.2 | 1356.5 | 1373.3 | **1383.3** | 82998 | no |
| AIGEFS | 457.1 | 2277.7 | 5042.3 | **5052.3** | 303138 | no (re-copied; 24/80 recent cycle-fxx > 24 h) |
| AIGFS (Milestone 3) | as above | | | | 82998 | yes, from 2026-04-16 (§12.2) |
| LAMP (P4) | 36.0 | 38.0 | 38.0 | **48.0** | 2880 | yes (§12.2) |
| NBS (P4) | 44.6 | 78.3 | 86.4 | **98** (observed max 97.5) | 5880 | yes |
| NBE (P4) | 48.7 | 83.3 | 106.2 | **117** | 7020 | yes |
| GFS MOS (P4) | — | — | unmeasured | **360 (bound)** | 21600 | yes, conservative bound |

* The lag rises with forecast hour (HRRR f00 p50 51.4 min, f36 p50 93.2 min).
  P2 publishes per-fxx p50/p95/max but no per-fxx p99, so v1 uses one constant
  per product. Each constant is ≥ every per-fxx max in the same window (tested).
* Old windows (2024-12, 2025-12, 2026-06) match recent lags for HRRR, GEFS,
  NBM core and NBM qmd, except GEFS 2025-12 (p50 353.0, p95 869.8 min). The
  constants come from the recent window only.
* Archive depth: HRRR from 2014-07-30, GEFS from 2017-01-01, NBM from
  2020-05-18, RRFS ops from 2026-08-12. HRRR and RRFS both publish through
  2026-12-19. GEFS 0.25° member files are absent on the monthly samples from 2020-06-15 to 2020-09-15.
* Retrieval: anonymous NODD S3 with idx byte-range subsetting (HTTP 206;
  1.8–18.9% of file bytes). Storage for point extracts: 836.4 MB for 5 cities ×
  1 year, all tables (P2).

### 4.2 Kalshi API tiers (P1)

* Public REST `https://api.elections.kalshi.com/trade-api/v2`, no
  authentication, for series, markets, events, `/historical/*`, candlesticks,
  trades and orderbook. Only `/historical/fills` and `/historical/orders` return 401.
* **Dual-tier cutoff.** Read `/historical/cutoff` on every run. Observed
  2026-12-19: `market_settled_ts = trades_created_ts = 2026-10-24T00:00:00Z`,
  `orders_updated_ts = 2026-12-05T00:00:00Z`. Markets settled before
  `market_settled_ts` are on `/historical/markets`; the tiers overlap
  (KXHIGHLAX-26OCT22 settled 2026-10-27 and is still on live `/markets`).
  **Query both tiers and dedupe** markets by `ticker`, trades by `trade_id`,
  candles by `(ticker, interval, end_period_ts)`. Identical duplicates collapse
  to the historical row; differing duplicates raise
  `CandleTierConflict` (P1 saw no conflict, so none is resolved silently).
  Routing helper: `fees.route_market_tier`.
* **Field normalization** (`fees.normalize_candle`):

  | Field | Historical tier | Live tier |
  |---|---|---|
  | OHLC in `yes_bid`, `yes_ask`, `price` | `open`, `high`, `low`, `close` (`price` also `mean`, `previous`) | `open_dollars`, …, `close_dollars` |
  | volume | `volume` | `volume_fp` |
  | open interest | `open_interest` | `open_interest_fp` |

  Both tiers send fixed-point dollar strings (e.g. `"0.3800"`). A candle with
  keys from both tiers is rejected. Invariant: `yes_bid_close ≤ yes_ask_close`.
* Trades carry prints and taker side only (`yes_price_dollars`, `count_fp`,
  `taker_side`, …), no quotes. The live orderbook returns bids only.

### 4.3 Climate date and tickers (P1)

* The climate date is the `YYMONDD` token of the **event ticker**, never
  `close_time`. `close_time` changed regime during 2026 (KXHIGHNY 05:00Z for
  Aug 14–Sep 30 events, 06:00Z for Nov 1–Dec 10, 04:59Z from Dec 11).
* The climate day is 00:00–24:00 **LST** (no DST): during DST, 01:00–00:59
  local clock. Per-station LST offsets come from P1's series table
  (`schemas.STATIONS`, 23 series).
* Ticker shapes (`fees.parse_kalshi_ticker`):
  * modern: `KXHIGHNY-26OCT22`, market `KXHIGHNY-26OCT22-B67.5`, `KXHIGHTDC-26JUL04-T100`;
  * legacy (pre-late-2024): `HIGHNY-21AUG06-T86`, `HIGHCHI-24APR20-B50.5`;
    legacy MIA/AUS markets use a double dash, `HIGHMIA--23MAY11-T89`, under
    event `HIGHMIA-23MAY11`. Legacy series map to `KX` + series.
  * every event/market ticker in `evidence/candles_trades_depth.csv` parses to
    its listed event, date and series (tested).
* Strike semantics (observed in settled events KXHIGHNY-26OCT22 and -26DEC17):
  `between` floor/cap → YES iff `floor ≤ R ≤ cap`; `greater` floor *f* →
  YES iff `R ≥ f+1` ("71° or above" for 70); `less` cap *c* → YES iff
  `R ≤ c−1` ("62° or below" for 63). Legacy markets can have null
  `strike_type` (parse `yes_sub_title`). Old events have 1–5 threshold-only
  markets; the 6-market grid (2 tails + 4 two-degree brackets) is standard later.
* Settlement station: `rules_primary` names the CLI PIL. Chicago settles on
  Midway (CLIMDW), Houston on Hobby (CLIHOU).

### 4.4 Market depth and history (P1)

Settled event-days through 2026-12-18: KXHIGHNY 1,957 (from 2021-08-06),
KXHIGHCHI 1,945 (2021-08-19), KXHIGHMIA 1,317 and KXHIGHAUS 1,314
(2023-05-11), KXHIGHDEN and KXHIGHPHIL 759 (2024-11-20), KXHIGHLAX 712
(2025-01-05); 16 `KXHIGHT*` series launched during 2026.

### 4.5 Fees (P1, `evidence/kalshi-fee-schedule.txt`, effective July 7, 2026)

```
taker_fee = round_up(M × 0.07   × C × P × (1 − P))     M = 1 on every HIGH series
maker_fee = round_up(M × 0.0175 × C × P × (1 − P))     maker M default 0  → 0
settlement fee = 0
round_up: "rounds up such that the fee + positionCost is rounded to a centicent"
```

* Every high-temperature series returns `fee_type "quadratic"`,
  `fee_multiplier 1`; `/series/fee_changes` has no HIGH rows; no HIGH series
  in the Non-Standard Fees table.
* **Rounding unit — DECIDED: whole cent.** The formula text says centicent
  ($0.0001); the same schedule's General Trading Fees Table lists values equal
  to rounding up to a whole **cent** (1 contract at $0.50 → $0.02, not
  $0.0175; 100 at $0.05 → $0.34, not $0.3325). The default is
  `fees.DEFAULT_FEE_UNIT = fees.CENT`: it reproduces all 21 table rows exactly
  and never charges less than the centicent reading (both tested), so P&L is
  conservative. `unit=fees.CENTICENT` stays available as an explicit
  parameter; Bar 2 reports it as a sensitivity and records both units in config.
* Exact arithmetic: `Decimal` only; floats are rejected.

### 4.6 Observations and the running max `M_t` (P2, P3)

* **0.1 °C T-group only.** `M_t` = max over the LST day of 0.1 °C values
  (hourly METAR T-group `Tsnnnsnnn`, 6-hour max group `1snnn` in RMK, and
  5-min HFMETAR T-group), converted with `tenth_c_to_f`. The whole-°C METAR
  body rounds to a different °F than the T-group on ~40% of hourly rows (434
  recent, 397 old), so it never feeds `M_t`. Parser: `metar.parse_metar_temps`.
* IEM `tmpf` follows the T-group within 0.11 °F on 1027/1027 recent and
  922/922 old rows that have one; rows without a T-group (mostly specials) carry
  whole-°C-derived `tmpf` (±1 °F quantization).
* **HFMETAR** (`MADISHF`, `report_type=1`): present for LGA, MDW, MIA
  (~2,592 rows per station over 9 days), T-group on 97–100% of rows, and
  **`tmpf = M` on 100% of rows** → parse the raw text. **KNYC has no HFMETAR**
  (enforced by `AsosObservation`). KXHIGHNY therefore uses hourly METAR
  (`running_max_source = hourly_metar`, soft censoring).
* **Correction (Milestone 1): the HFMETAR T-group is whole-degree °C.** On
  the Milestone-1 slice (KMDW, KMIA, KAUS, KDEN; 105,111 HFMETAR rows, 104,672
  with a T-group) the tenths digit is 0 on **100%** of HFMETAR T-groups and
  the T-group equals 10 × the body value on 99.5–99.9% of rows; hourly METAR
  T-groups have a 0 tenths digit on 9.9–13.1% (real tenths). Probe 2 checked
  presence, not precision. A whole-°C reading `c` only implies a true value
  ≥ `c − 0.5 °C`, so HFMETAR enters `M_t` as `tgroup_tenth_c − 5`
  (`snapshots.HFMETAR_LOWER_BOUND_TENTHS`). Rows are stored as parsed
  (`tgroup_tenth_c` unchanged). Before this correction, 17 of 600 warm-up
  snapshots had a CLI label 1 °F below `nws_round(M_t)`, all from HFMETAR
  values at whole °C; after it, 0 of 600. Over the whole slice one event-day
  still has a label below `nws_round(M_t)`: KXHIGHNY-26NOV13 (hourly METAR
  T-group max 48.0 °F, 17:00 DSM 52 °F, preliminary CLI 52, final CLI 47,
  Kalshi settled 47), a source-data disagreement, not a parsing error. On the Milestone-2 store (3,639 labelled
  event-days, 2024-12-19..2026-12-18) there are 8 such event-days (0.22%), all
  inspected and all source disagreements: DSM max spikes at odd hours that the
  CLI excluded (KXHIGHCHI-25OCT09: DSM 75 °F at 08:53 LST vs T-groups/CLI 63;
  KXHIGHMIA-25NOV11; KXHIGHCHI-25AUG20; KXHIGHMIA-25DEC30), sensor readings
  rejected after the fact (KXHIGHNY-24DEC29: final DSM max missing, CLI 60 vs
  T-groups 68–69 °F), and CLI-vs-observation disagreements (KXHIGHNY-26NOV13,
  KXHIGHNY-26AUG27, KXHIGHNY-25DEC03). They stay in the scored set
  (`tests/test_real_data_leakage.py`, `KNOWN_LABEL_BELOW_RUNNING_MAX`).
* **1-min / 5-min ASOS** (`asos1min.py`): whole °F only, latest record
  ~5.5–5.6 days behind query time. **Offline backfill/validation only**:
  `available_at_ts ≥ obs day + 6 days`, never used in live snapshots.
  `asos5min.py` returns 404.
* `data=max_tmpf_6hr` is not returned by `asos.py`; parse `1snnn` from text.
* IEM latency snapshot (one query, 15:17 UTC): latest METAR 24–26 min old,
  latest HFMETAR 32 min old. This is one snapshot, not a lag distribution; the
  ingester must set `available_at_ts` per row (see §9).
* **Observation availability — Milestone 3 (current):** HFMETAR **25 min (1,500 s)**,
  METAR/SPECI 25 min (1,500 s). HFMETAR is raised above the largest first-seen IEM
  latency the Milestone-1 sampler observed (23.8 min), so no optimistic feed-speed
  assumption remains; the Milestone-2 value (900 s) is kept as
  `schemas.M2_OBS_AVAILABILITY_LAG` and run as the lag-sensitivity variant (§12.1).
  `python -m sports.ingest.m3` re-stamps every observation row with the current lag.
* **Observation availability — Milestone 2 (superseded):** `available_at_ts = obs_ts + lag` with
  **HFMETAR 15 min (900 s)** and **METAR/SPECI 25 min (1,500 s)**
  (`schemas.OBS_AVAILABILITY_LAG`; the ingester enforces the exact lag on every
  row, tested on the real store).
  * *Why:* Milestone 1 used conservative ceilings (METAR/SPECI 90 min, HFMETAR
    120 min), which delayed every observation by 1.5–2 h relative to what the
    market sees and handicapped every weather model at the decision times that
    matter most (intraday). Milestone 2 models a near-live feed.
  * *Evidence (all observed samples, no new study):* probe 2 (one query,
    2026-12-19 15:17 UTC): newest hourly METAR 24.4–26.4 min old, newest
    HFMETAR 32.4 min old; Milestone-1 live sampler (2026-12-19 16:12–16:51 UTC):
    11 HFMETAR first-seen arrivals at IEM with latency ≤ 23.8 min, newest-row
    age up to 43.7 min (METAR, includes the hourly cadence) and 40.7 min
    (HFMETAR).
  * *Caveat, stated plainly:* 25 min for METAR/SPECI matches the newest-METAR
    age observed. **15 min for HFMETAR is below the largest first-seen IEM
    latency the sampler saw (23.8 min)**, so for HFMETAR it is an assumption
    that the live feed is faster than IEM polling, not a measured ceiling. Any
    HFMETAR row that in reality arrived 15–24 min after `obs_ts` is used up to
    9 min early. The Milestone-1 values are kept as
    `schemas.M1_OBS_AVAILABILITY_LAG` for sensitivity reruns.
  * *Milestone 1 (superseded):* METAR/SPECI 90 min, HFMETAR 120 min
    (ceiling 60/60/90 min + 30 min safety).
* DSM: whole °F (`471440/` = 47 at 14:40), intraday intermediates exist;
  issuance time only via `fmt=zip` filenames or `afos/list.json` `entered`
  (`fmt=text` strips headers for LGA/MDW/MIA).

### 4.7 Settlement label and oracle (P1)

* **Label** = the `MAXIMUM` of the **first non-preliminary** raw NWS CLI
  product for the PIL in `rules_primary` and the event's climate date.
  Preliminary ⇔ transmitted before 00:00 LST ending the climate day (text flags
  such as `VALID TODAY AS OF` are unreliable). Transmission time = WMO header
  `DDHHMM` anchored to the IEM filename timestamp. Keep every version, including
  duplicate and corrected issuances; never overwrite. `MM` → null; record
  flags (`92R`) → 92.
* Kalshi side: integer from `expiration_value` when numeric (empty on 464
  event-days, mostly Nov 2025–Jan 2026), otherwise the winning bracket.
* **Not** IEM `json/cli.py`: it differs from the first final CLI on 7
  event-days (stores later revisions).
* Settlement source text now names The Weather Company; contract terms use
  "the first official non-preliminary report", ignore revisions after
  expiration, and allow revisions only if the first report is judged materially
  erroneous.
* **Match rates over 9,569 settled event-days (23 series, 2025-01-01 →
  2026-12-18)**, as reported by P1:

  | Status | Event-days | In exceptions table |
  |---|---|---|
  | MATCH_FIRST_FINAL_CLI | 9,073 | no |
  | BRACKET_ONLY_MATCH_FIRST_FINAL_CLI | 462 | no |
  | NO_CLI_FINAL_IN_IEM_ARCHIVE | 19 | yes (not comparable) |
  | SCALAR_SETTLEMENT | 5 | yes (not comparable) |
  | MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT | 4 | yes |
  | BRACKET_ONLY_MATCH_LATER_CLI_REVISION | 1 | yes |
  | MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI | 2 | yes |
  | MISMATCH_UNEXPLAINED | 3 | yes |

  First final CLI: 9,535 / 9,545 comparable. Any CLI version issued before
  settlement: 9,540 / 9,545. Winning bracket agrees with the first final CLI on
  9,539 event-days and differs on 6 (the 5 revision cases + KXHIGHTHOU-26DEC04).
  The 34 non-auto-pass rows are in `evidence/settlement_oracle_exceptions.csv`.
* Settlement lag after LST day end: median 6.34 h, p90 9.36 h, p99 12.4 h,
  max 206 h; 35 event-days > 24 h.

---

## 5. Bracket math (P3 + already-set mixture)

Module: `src/sports/contracts/bracket_math.py`, promoted from
`research/spikes/probe-3-m4-math/bracket_math.py` (which stays unchanged).

* `Y` continuous daily max (°F), predictive law Normal or Skew-Normal
  (`|skew| ≤ 100`). Reported `R = round_half_up(Y)`. Integer bracket `[a,b]`
  ⇔ `Y ∈ [a−0.5, b+0.5)`; open tails allowed at the ends of a contiguous grid.
* Censoring by `M_t`: HARD `Y | Y ≥ M_t`; SOFT `f(y)·G(y − M_t)` on `y ≥ M_t`
  with gap families exponential / uniform / point (`delta = 0` ≡ HARD). Source
  mapping (P3): `hf_asos`, `dsm` → hard; `hourly_metar` → soft.
* **Already-set mixture (new).** With `p = p_already_set ∈ [0,1]`:

  ```
  P(R ∈ B_i) = p · 1[nws_round(M_t) ∈ B_i]  +  (1 − p) · P_cont(R ∈ B_i | Y ≥ M_t)
  ```

  * Point mass: on the one bracket containing `r_M = nws_round(M_t, tie)`
    (default tie half-up, so `M_t ∈ [lo−0.5, hi+0.5)` of that bracket; e.g.
    `M_t = 36.5 °F` → 37). Outside a closed grid it joins the outside mass.
  * Continuous part: exactly P3's law, conditioned on `Y ≥ M_t` (hard or soft).
    In soft mode the atom stays at the observed `M_t` (latent gap ignored for
    the atom).
  * `p > 0` requires `M_t`. `p = 0` is bit-for-bit P3 (tested against the probe
    module).
* Invariants (tested, `tests/test_bracket_math.py`): probabilities in
  `[0,1]`, sum to 1 within 1e-9 (closed grids: plus outside mass), finite at
  `M_t = μ ± 200σ`; zero mass on brackets with `hi < r_M`; raising `p` never
  decreases `P(R ≤ k)` (the atom is the bottom of the continuous support);
  raising `M_t` at fixed `p` never increases `P(R ≤ k)`; Monte Carlo agreement
  within 5σ; the atom bracket from integer tenths of °C equals exact rational
  half-up rounding.

---

## 6. Baseline ladder

All rungs emit a predictive law plus `p_already_set`, go through
`bracket_probabilities`, and are scored by the same scorecard. Each rung must
also be scored with `p_already_set = 0` as an ablation.

| Rung | Model | Notes |
|---|---|---|
| 1 | **Market microprice** | Mid of latest closed candle (§1); no model. |
| 2 | **EMOS** | Normal/Skew-Normal with parameters linear in NWP features (HRRR, GEFS member mean/spread, NBM core, NBM qmd, RRFS), L-BFGS-B fit (P3: 0.037 s/fold). Conditioning on `M_t` via §5; `p_already_set` is a fitted function of snapshot features, constrained to `[0,1]`. |
| 3 | **LightGBM / CatBoost** | CatBoost `RMSEWithUncertainty` gives loc and scale. LightGBM in P3 used a constant sigma, so its NLL/CRPS are not comparable until it has a distributional head. |
| 4 | **MLX distributional NN** | MLP to (loc, log-scale), Metal GPU (P3: 60-128-128-2). |

P3 timing (one synthetic fold, 10,000 × 60): every rung fits in ≤ 2.2 s, so
compute does not constrain the ladder. These numbers describe P3's synthetic
data, not weather skill.

Milestone 2 implements rungs 2–4 plus a stacked rung 5 as the hybrid arena
(§11.4); every rung is scored on the same out-of-sample snapshots.

---

## 7. Verification gates

A run may be written to `scorecard_runs` only if all four gates pass.

| Gate | Check | Executable |
|---|---|---|
| **G1 Leakage** | For every feature builder: copy the store, randomize every column except `available_at_ts` of every row with `available_at_ts > as_of_ts` (keys and timestamps included), or delete those rows; the feature matrix must be bit-for-bit identical (`frame_digest`). Vacuous runs (no future rows) are refused. Negative controls (availability from `init_ts`, from `obs_ts`, from a candle's start, and a whole-table statistic) must be caught. | `leakage.assert_future_perturbation_invariant`; `tests/test_leakage_invariance.py` |
| **G2 Oracle** (decided: pre-settlement CLI match) | Labels from §4.7. Pass iff (a) CLI-version-before-settlement match rate ≥ 0.999 over comparable event-days **and** (b) every non-auto-pass event-day has a `settlement_exceptions` row. Both rates are reported exactly (rational). | `oracle.evaluate_oracle_gate`; `tests/test_kalshi_contracts.py` |
| **G3 Invariants** | Hypothesis properties of §5 and the fee model (fee ≥ raw and < raw + unit, on the unit grid, symmetric in `P ↔ 1−P`, monotone in `C`; YES+NO legs never jointly profit). Profile: derandomized, no example database. | `tests/test_bracket_math.py`, `tests/test_kalshi_contracts.py` |
| **G4 Provenance** | `run_id = sha256(canonical_json{git_sha, dataset_sha256, fold_spec_sha256, config_sha256})`. Refused unless `git status --porcelain --untracked-files=all` is empty. `scorecard_runs.run_id` is the primary key, so a run is recorded once. | `leakage.compute_run_provenance`, `leakage.hash_dataset` |

**G2 note — the 99.9% threshold vs P1's number.** P1 printed the first-final
match rate as "99.90%", but 9,535 / 9,545 = 0.998952…, which is **below**
0.999 (it rounds up to 99.90%). The first-final rate therefore fails a strict
0.999 gate by half an event-day. **DECIDED:** G2 gates on the **pre-settlement CLI match**: an event-day
matches when Kalshi's settled value equals any official non-preliminary NWS
CLI version issued before Kalshi settlement (9,540 / 9,545 = 0.999476… on the
P1 audit), which the contract terms permit. Revisions, mismatches, missing CLI
and scalar settlements are routed to `settlement_exceptions`; the first-final
rate is always reported next to it (`oracle.ORACLE_GATE_RULE =
"pre_settlement_cli_match"`).

Run all gates: `uv run pytest` (collects `tests/` and
`research/spikes/probe-3-m4-math/`).

---

## 8. Model and prediction records

`model_predictions` stores `p_yes` and the parameters that produced it
(`family`, `loc_f`, `scale_f`, `skew`, `censor_mode`, `censor_delta_f`,
`censor_gap`, `p_already_set`). `decision_snapshots` stores
`running_max_tenth_c` and `running_max_source`; `features_sha256` is the
digest of the feature row the model saw.

---

## 9. Open / unverified

From P1:
1. [UNVERIFIED] Why Kalshi differs from every NWS CLI version on KXHIGHDEN-25JUN20, KXHIGHLAX-25JUL04, KXHIGHTHOU-26DEC04, KXHIGHPHIL-25DEC26 and KXHIGHCHI-26JAN04 (hypothesis: The Weather Company value or another NWS product; HOU CF6 shows 86 = Kalshi).
2. [UNVERIFIED] Whether 1-min candle `yes_bid`/`yes_ask` are end-of-minute snapshots or extremes; depth is absent, so Bar 2 fills assume top-of-book size is enough.
3. [UNVERIFIED] Gaps or stale bid/ask in illiquid brackets (only presence was checked).
4. [UNVERIFIED] Fee schedule before July 7, 2026. No HIGH-series rows in `/series/fee_changes`, but older schedules were not read.
5. **Fee rounding unit — DECIDED (whole cent default, §4.5).** Which unit Kalshi actually applies to fills is still unverified (fills need auth); centicent is reported as a sensitivity.
6. [UNVERIFIED] IEM AFOS completeness: 19 event-days lack a numeric final CLI in IEM.
7. [UNVERIFIED] Scalar settlement payouts (0.99/0.01): cause and rule.
8. [UNVERIFIED] Non-US KXHIGH* series (°C) not audited; out of v1 scope.
9. **G2 threshold — DECIDED (§7):** pre-settlement CLI match (first-final rate 0.998952 < 0.999 is reported alongside).

From P2:

10. [UNVERIFIED] Isolated single-day `LastModified` rewrites between monthly samples (the every-day scan did not complete). Irrelevant to availability, which never uses `LastModified`.
11. [UNVERIFIED] Whether rewritten HRRR ≤ 2020-06 objects are byte-identical to the originals.
12. [UNVERIFIED] IEM METAR/HFMETAR revision after first ingest and the full IEM ingest-lag distribution. Milestone 2 uses near-live lags (METAR/SPECI 25 min, HFMETAR 15 min, §4.6); the HFMETAR value is below the largest first-seen latency sampled (23.8 min over ~40 min of sampling). A multi-day latency study (ideally against a faster feed than IEM) is still open.
13. [UNVERIFIED] DSM archive depth before 2025 for LGA/MDW/MIA.
14. [UNVERIFIED] Whether KNYC 1-min gaps (0 rows on 2023-12-15) are systematic.
15. [UNVERIFIED] Whether RRFS replaces HRRR later (both live as of 2026-12-19).
16. HFMETAR availability was checked only for NYC, LGA, MDW and MIA; the other 19 settlement stations are unchecked.
17. Per-fxx p99 publish lags were not published; v1 uses one constant per product.
18. Resolved by cross-check: P2's open question of which CLIMIA 2026-12-15 value Kalshi used (83 or 79) is answered by P1: Kalshi settled 79, the later pre-settlement version (status MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT).

From P3:

19. [UNVERIFIED] NWS tie rule for negative half-integers (half-up vs half-away). Probabilities are unaffected; `nws_round` on exact negative ties differs. Default half-up, recorded per run.
20. [UNVERIFIED] Whether 0.1 °C values derive from whole-°F sensor readings (then `M_t` carries no extra information beyond integer °F; brackets are unaffected).
21. Soft-mode gap `delta` is uncalibrated; it must be fitted from 1-min/5-min data offline. `D ⟂ Y` is a simplification.
22. `M_t` is treated as exact (sensor/quantization noise ignored).
23. **Probes 2 and 3 do not line up on "hard" sources.** (Partly resolved in Milestone 1: the HFMETAR T-group is whole-degree °C, §4.6; it is used as a lower bound, which makes HARD valid for it.) P3 maps `hf_asos` (true running max from 1-min/5-min ASOS) to HARD censoring, but P2 shows 1-min/5-min ASOS arrives ~5.5 days late in whole °F, so it cannot serve live snapshots. The live high-frequency source is 5-min HFMETAR. Whether a 5-min HFMETAR max equals the true running max (which would justify HARD) is unverified.
24. LightGBM needs Homebrew `libomp`; untested without it.

New in this spec:

25. The already-set atom is placed at the observed `M_t` in SOFT mode (the latent gap is ignored for the atom).
26. `p_already_set`: rung 2 (EMOS, §10.4) fits a logistic model and reports the `p = 0` ablation; rungs 3–4 must supply their own.
27. Bar 1/Bar 2 design parameters (log-loss clip, ECE bins, trading rule, size) are config, not probe facts.

From Milestone 3 (§12):

28. [UNVERIFIED] GFS MOS publish lag: no publish timestamp was readable; a 6-h bound is used (§12.2).
29. LAMP's publish lag rests on 24 cycles of a single day (NOMADS retention); NBS/NBE on 7 days of recent S3
    `LastModified` only (older objects may have been re-copied, as P2 found for other buckets).
30. [UNVERIFIED] Kalshi 1-minute candles omit minutes without a book change; the latest candle at or before
    `as_of` is treated as the book state (§12.3).
31. The authenticated WebSocket feed of the shadow daemon is untested live (no key was used); the public REST
    L2 path is the tested default (§12.7).

---

## 10. Milestone 1 pipeline

### 10.1 Commands

```
uv sync --group grib                       # eccodes is also a core dependency (noaa.py)
uv run python -m sports.ingest --cities NY CHI MIA AUS DEN \
    --start-date 2026-09-20 --end-date 2026-12-18 --db data/sports.duckdb
uv run python -m sports.backtest --db data/sports.duckdb --report reports/milestone-1-emos.md
uv run pytest
```

`data/` (the DuckDB store and `data/cache/`) is git-ignored and never
committed. Every HTTP response (or, for GRIB, the extracted point values) is
cached under `data/cache/`; each table's rows for the slice are deleted and
rewritten in one transaction, so re-running the same slice is idempotent and,
with a warm cache, makes no network call except the always-live
`/historical/cutoff` read (recorded in `ingest_meta`).

Milestone 1 slice: KXHIGHNY/KNYC/CLINYC, KXHIGHCHI/KMDW/CLIMDW,
KXHIGHMIA/KMIA/CLIMIA, KXHIGHAUS/KAUS/CLIAUS, KXHIGHDEN/KDEN/CLIDEN; climate
dates 2026-09-20 to 2026-12-18 (crosses the 2026-10-24T00:00Z historical cutoff).

### 10.2 Sources (`src/sports/ingest/`)

* **`kalshi.py`**: series markets paged from both `/historical/markets` and
  `/markets`, deduplicated by ticker (historical row kept). 60-min candles:
  historical-tier markets one by one, live-tier markets through the batch
  `/markets/candlesticks` endpoint (grouped by climate date: the API rejects
  batches above 10,000 requested candlesticks); markets listed in both tiers
  are fetched from both and merged by `fees.dedupe_candles`. Every decision
  time is on the hour, so the 60-min candle ending at `as_of_ts` is available
  and 1-min candles are not needed. Event tickers with no documented shape
  (e.g. legacy `HIGHCHI-2-24FEB28`) are counted and skipped; none is in scope.
  Rate: ≤ 8 req/s with exponential back-off on 429/5xx.
* **`iem.py`**: CLI and DSM via `afos/retrieve.py?fmt=zip` (window: slice −2 d
  to +9 d, so finals and revisions after the last day are included); METAR
  (report_type 3), SPECI (4) and HFMETAR (1, never KNYC) via `asos.py`
  `data=metar`, one request per kind; T-group and RMK 6-hour max parsed from
  raw text. The settlement oracle (probe-1 classification) writes
  `settlement_labels` and `settlement_exceptions`; cases outside the status
  enum (bracket-only mismatch, Kalshi equal only to a revision issued after
  settlement, expiration value outside the winning bracket, not exactly one
  YES market) are `MISMATCH_UNEXPLAINED` with a note.
* **`noaa.py`**: anonymous NODD S3, `.idx` + one HTTP Range per file (206
  required), eccodes decode, nearest grid point (found once per grid with
  `codes_grib_find_nearest`, then read by index). Values stored in Kelvin.
  * HRRR `TMP:2 m above ground`, cycles 06Z (f09–f18), 12Z (f03–f12) and 18Z
    (f00–f06) of the climate date, valid hours 15Z..00Z(+1) (27 files/day). 00Z
    is not pulled: with the 107.8-min lag it is never the latest available
    cycle at any decision time. DPT/wind/cloud are separate non-adjacent
    messages in the HRRR idx (1.2–2.4 MB each), so they were not pulled.
  * NBM core `TMAX:2 m above ground` (12-h max ending 00Z next day) and the
    adjacent `TMAX … ens std dev` message (one range, ~4 MB): cycles D−1 12Z
    (f036), D 00Z (f024), D 06Z (f018), D 12Z (f012). NBM is used instead of
    GEFS because it ships a spread in a single message (GEFS needs 31 members).
    (Milestone 2 adds GEFS mean/spread files and 3-hourly HRRR cycles, §11.2,
    and corrects the NBM row-scanning bug that affected KMDW here.)
  * `available_at_ts = init_ts + PUBLISH_LAG_SECONDS[source]`; the range
    response's `Last-Modified` is stored as audit only.

### 10.3 Decision snapshots (`snapshots.py`)

Four decision times per city-day at 06:00, 10:00, 14:00 and 17:00 **local
clock time** (IANA zone, DST-aware) on the climate date; the climate day stays
00:00–24:00 LST, and every decision time falls inside it. One
`decision_snapshots` row per market (`snapshot_id =
"<event>@<YYYYMMDDTHHMMZ>/<strike>"`). Features (all via
`available_at_ts <= as_of_ts`):

* `M_t` (`running_max_tenth_c`): max of hourly METAR/SPECI T-groups, RMK
  6-hour max groups whose 6-hour window lies inside the LST day, HFMETAR
  T-groups and the latest DSM for the date (whole °F → nearest tenth °C, which
  rounds back to the same °F). `running_max_source`: `dsm` if the DSM strictly
  exceeds every T-group value, else `hf_asos` if an HFMETAR value is the max,
  else `hourly_metar`.
* HRRR: per valid hour, the value of the latest available cycle; day max over
  15Z..00Z and the max over hours still after `as_of_ts`.
* NBM: TMAX and its std dev from the latest available cycle.
* Quotes: latest 60-min candle with `end_period_ts <= as_of_ts`, and its age.

### 10.4 Rung 2: EMOS (`src/sports/models/emos.py`)

`Y ~ Normal(μ, σ)`, with
`μ = a0 + a_city + a·z(NBM TMAX, HRRR day max, hours to 18:00 LST, HRRR upside)`,
`log σ = b0 + b·z(log NBM sd, hours to 18:00 LST, |HRRR − NBM|)`, and
`logit p_already_set = c0 + c·z(hours to 18:00 LST, HRRR upside, NBM upside)`,
where upside = forecast max − `M_t` (±15 °F clip) and `z()` standardises with
training-fold statistics only. All parameters are fit jointly by maximum
likelihood of the integer label under exactly the section 5 mixture
(HARD conditioning on `M_t`), L-BFGS-B. City intercepts get an L2 penalty.
Predictions go through `bracket_probabilities`; the `p_already_set = 0`
ablation is scored alongside.

### 10.5 Walk-forward (`src/sports/backtest/engine.py`)

Warm-up 2026-09-20..2026-10-19; evaluation 2026-10-20..2026-12-18, one fold
per evaluation date E, refit daily on event snapshots with
`climate_date < E − 1 day` (1-day embargo, asserted per fold). Training labels
are the first non-preliminary CLI read point-in-time at E 00:00 UTC (before
every decision time on E). Scored set: event snapshots whose oracle status is
auto-pass, whose market is covered (section 1) and that EMOS predicted.

### 10.6 Official run (`python -m sports.backtest`)

Runs G2 (from `settlement_labels`/`settlement_exceptions`), G3 (the invariant
test modules), G1 on the real store (cutoff 2026-10-23T23:00Z: copy, drop later
snapshots, randomise/delete every later point-in-time row in all five
point-in-time tables, require identical features + market baseline + EMOS
predictions), and G4 (clean tree unless `--allow-dirty`, which is recorded in
the config). Only if all pass are `scorecard_runs` (one row per model) and
`model_predictions` written. `dataset_sha256` hashes the content of the input
tables (not the DuckDB file, which changes when results are written).

---

## 11. Milestone 2: multi-year store, feature store, hybrid arena

### 11.1 Ingestion at scale (`python -m sports.ingest`)

```
uv run python -m sports.ingest --cities NY CHI MIA AUS DEN \
    --start-date <START> --end-date 2026-12-18 --db data/sports.duckdb --summary-json data/ingest_summary.json
uv run python -m sports.arena --db data/sports.duckdb --report reports/milestone-2-hybrid-arena.md
uv run pytest
```

The three source groups (Kalshi, IEM, NOAA NODD) run concurrently (different
hosts), each with its own rate limit, against the same on-disk cache as
Milestone 1. IEM ASOS and AFOS requests are split at calendar-quarter starts
(`iem.quarter_chunks`), so interior chunks are reused when the slice is
extended; Kalshi candles are cached per market and NWP point values per GRIB
message. Extending the slice therefore only fetches the new dates.

**Measured cold-cache throughput (2026-12-19, this machine):**

| Source | Requests | Volume | Wall clock | Rate / limit |
|---|---|---|---|---|
| Kalshi historical candles (`/historical/markets/{t}/candlesticks`) | 19,085 (8,250 for 2025-12-19..2026-12-18, then 10,835 for 2024-12-19..2025-12-18; 1,105 more were already cached: 990 by Milestone 1, 115 by the benchmark) | 218.8 MB | 83 min 42 s (2,171 s + 2,851 s) | 3.80 calls/s sustained, 0 retries |
| NOAA NODD HRRR + NBM + GEFS (730 days) | 122,476 (64,240 GRIB messages + idx) | 72.7 GB byte ranges | 22 min 50 s | 48 connections, 0 retries |
| IEM ASOS (METAR/SPECI/HFMETAR) + AFOS (CLI/DSM), 2 years | 216 | 134 MB | 9 min 22 s | 0.4 req/s, 0 retries |

* **Kalshi is the bottleneck.** Every historical-tier candle call costs 50
  tokens (`x-ratelimit-cost: 50`) from a 600-token bucket
  (`x-ratelimit-limit: 600`) that refills at ~200 tokens/s, independent of the
  requested window or interval (measured: 60-min/2-day, 60-min/3-h, 1440-min
  and 1-min windows all cost 50). The sustained ceiling is therefore ~4 calls/s;
  a 20 req/s burst got 51 × 200 and 149 × 429 in 10 s. There is no batch or
  event-level candle endpoint for the historical tier (`/historical/markets/candlesticks`
  and event candlesticks return 404 / empty for settled-before-cutoff markets).
  The ingester runs at `pipeline.KALSHI_CANDLE_RATE = 3.8` calls/s and honours
  `x-ratelimit-reset` on a 429. One year of the 5 series is ~9,240 historical
  markets (~40 min cold); two years ~20,200 (~89 min cold).
* Decision rule applied (task brief): two years would take > 25 min cold, so
  the guaranteed target was one full year (2025-12-19..2026-12-18), fetched
  first (36 min). The earlier year was then fetched in the background while the
  feature store and models were built; it completed with 0 retries, so the
  Milestone-2 store holds the full 730 days (2024-12-19..2026-12-18,
  `ingest_meta.slice`). With a warm cache the 730-day ingest itself is a few
  minutes (table writes and snapshot features only).
* Additional cold-cache cost after the NBM fix (below): re-extracting 2,920
  NBM messages took 1,049 s (10.3 GB, 1 retry); `swapScanningAlternativeRows`
  makes each NBM decode ~4× slower.

### 11.2 NWP pulled (`noaa.py`)

| Product | Files per climate date D | Variable | `available_at_ts` |
|---|---|---|---|
| HRRR | cycles 00, 03, …, 21Z on D (off-synoptic cycles to f18), valid 15Z..00Z: 68 messages | `TMP:2 m` | `init + 6,468 s` |
| NBM core | D−1 12Z, D 00/06/12Z: 4 messages | `TMAX:2 m` + `ens std dev` (12Z–00Z) | `init + 14,352 s` |
| GEFS 0.25° | D−1 18Z, D 00/06/12Z × windows ending 18Z and 00Z × {`geavg` mean, `gespr` spread}: 16 messages | `TMAX:2 m` 6-h max | `init + 15,780 s` |

GEFS quantiles/skewness would need all 31 member files per lead and are not
pulled. Rows carry `member = det | mean | spread`.

**Correction (Milestone 2): NBM alternative row scanning.** NBM core GRIB2
messages use boustrophedon storage (`scanningMode = 80`,
`alternativeRowScanning = 1`): every odd grid row is stored right-to-left,
while the lat/lon iterator behind `codes_grib_find_nearest` assumes standard
order. Milestone 1 (extraction version 1) therefore read stations on odd grid
rows from a mirrored column. Only KMDW is on an odd row (row 857 of the
2,345 × 1,597 grid; NYC 860, MIA 170, AUS 332, DEN 774): its NBM TMAX had a
6–15 °F monthly MAE against the CLI high (other stations 1–3 °F), e.g.
2025-12-19 NBM 49.2 °F vs CLI 24 °F, and the Milestone-1 EMOS used those KMDW
values. Version 2 sets `swapScanningAlternativeRows = 1` before reading values
(KMDW then reads 25.0 °F that day) and re-extracts every cached version-1 NBM
message (`noaa.EXTRACT_VERSION`, `REEXTRACT_V1_SOURCES`). HRRR
(`scanningMode = 64`) and GEFS (`0`) do not use alternative rows.
`tests/test_real_data_arena.py` checks that NBM, HRRR and GEFS each stay within
5 °F MAE of the label at every station.

**Correction (Milestone 2 development): GEFS feature assembly.** A first
version pivoted GEFS windows on absolute `valid_ts`, which differs between
events, so `gefs_mean_f` came out all-NaN on the multi-event store; it now
pivots on the window position relative to the climate date. Found by the
real-data feature tests before any official run.

### 11.3 Feature store (`src/sports/features/store.py`)

`build_features(con)` returns one row per market snapshot. Every source is read
through `available_at_ts <= as_of_ts`; nothing is aggregated across snapshots;
METAR weather groups are parsed from each row's own `raw_text`
(`metar.parse_metar_weather`), so no derived table escapes the G1 perturbation.

* **NWP:** NBM mean/spread and jump vs the previous NBM cycle; HRRR composite
  day max and remaining max (§10.3), latest-cycle max, afternoon trajectory
  (valid 18Z/21Z/00Z) and 18→21Z slope, **cycle-to-cycle jump** (latest cycle
  minus the cycle 6 h earlier, over the valid hours both cover); GEFS mean and
  spread of the 12Z–00Z TMAX (max of the two 6-h windows) and its 6-h jump;
  HRRR − NBM, GEFS − NBM, across-model mean/std, |HRRR − NBM| / NBM sd, GEFS
  spread / NBM sd; forecast upside over `M_t`; age of the newest HRRR/NBM/GEFS
  input (time since its `available_at_ts`).
* **Intraday physics:** `M_t` (§4.6 rule), current temperature (newest
  T-group), 1-h and 3-h heating rates (hourly T-groups, ±20/±30 min matching),
  dew point and depression, wind speed/gust, sin/cos direction, onshore flag and
  component (KNYC 130–230°, KMDW 30–130°, KMIA 60–160°, ≥ 3 kt), sky-cover
  fraction (okta midpoints), HRRR nowcast error (obs − HRRR at the current
  hour), hours to a fixed 15:00 LST climatological peak, sin/cos day of year,
  distance from `M_t` to the next/previous whole-°F rounding cliff.
* **Kalshi microstructure:** bid, ask, raw mid, spread, one-sided flag,
  normalised microprice (§1 rule), 1-h and 3-h momentum (the same rule
  evaluated with candles available at as_of − 1 h / − 3 h), candle volume and
  open interest, bracket-sum overround (Σ ask − 1, Σ mid − 1), market-implied
  mean/std (bracket centres; open tails at edge ∓ 1 °F), NWP − market mean,
  bracket position relative to market/NWP/`M_t`, and a "dead bracket" flag
  (top edge ≤ `M_t`).

### 11.4 Hybrid arena (`src/sports/models/`, `src/sports/backtest/arena*.py`)

| Model | Rung | Definition |
|---|---|---|
| `market` | 1 | normalised candle mid (§1) |
| `emos_plus` | 2 | §10.4 EMOS mixture with richer `mu`/`sigma`/`p_already_set` inputs (NBM, HRRR, GEFS, cycle jumps, nowcast error, physics) |
| `lgbm_direct` | 3 | LightGBM binary per bracket, weather + bracket features only, simplex-normalised |
| `lgbm_residual` | 3 | LightGBM with `init_score = logit p_market`: `logit p = logit p_market + f(weather, microstructure)`, simplex-normalised |
| `catboost_residual` | 3 | CatBoost oblivious trees, `baseline = logit p_market`, city and decision hour as categorical features |
| `mlx_dist_net` | 4 | MLX MLP on `Device(gpu, 0)`: censored-normal distribution head (EMOS mixture) + per-bracket residual head, `z = α log p_market + β log p_dist + c`, softmax; loss CE + RPS + 0.3 × CE(p_dist) |
| `hybrid_stack` | 5 | out-of-fold log-linear pool of all six, weights per decision hour, ridge to the market (Dirichlet calibration without class biases; temperature nested) |

**Walk-forward (identical for every model):** weekly blocks from
`base_start = data_start + warm-up` (60 days for a one-year slice, 90 days
for ≥ 600 days); training rows `climate_date < block_start − 1 day`
(asserted per block), labels = first non-preliminary CLI known at
`block_start 00:00 UTC`. Iteration/epoch counts come from early stopping on the
latest 15% of each block's training dates, then a refit on the whole block
fold. The stack starts `meta_warmup` (42 / 56 days) after `base_start` on the
same grid and trains on base predictions that were themselves out of fold.
Every model is scored on the same snapshots (§1 common set, window
`[stack_start, end]`). Seeds and thread counts are fixed; blocks run in
parallel processes and their results do not depend on the process layout.

### 11.5 Bar 2 extensions (`arena_score.py`)

* Flat: the §1 rule for every arena model at θ ∈ {0.02, 0.05, 0.08, 0.10},
  whole cent (default) and centicent fees.
* Selective (fresh two-sided quotes only): a **pre-registered** configuration
  (θ = 0.05, spread ≤ $0.05, all hours, 0.25 × Kelly, $1,000 notional bankroll
  not compounded, ≤ $50 cost per event snapshot) on the whole window and the
  test half; and a **validation-selected** configuration: a 168-point grid
  scored on the first half of the scored dates, best validation net P&L
  (≥ 30 trades) reported on the second half only.
* Maker sensitivity (diagnostic only): midpoint fill, zero fee, two-sided
  quotes, 1 contract; ignores queue position and adverse selection.
* Money: integer units of $1/20,000 (half-centicents), so two-sided midpoints
  and every fee are exact; the flat selective path reproduces the Milestone-1
  Decimal simulator exactly (tested).

### 11.6 Gates

G1 runs on the real store over the feature store **and** the whole arena: copy
the store, drop snapshots after the cutoff (default `stack_start + 10 days`,
23:00 UTC), randomise or delete every later row of the five point-in-time
tables (3 trials); the digest of all features, the market microprice, every
base model's walk-forward predictions and the stack's predictions must not
change. `tests/test_real_data_arena.py` repeats it on a short fold grid and
adds negative controls (observations by `obs_ts`, candles by period start,
GEFS by `init_ts`). G2–G4 are unchanged.

---

## 12. Milestone 3: frozen holdout, alpha upgrades, live shadow daemon

### 12.1 Frozen holdout and selection-bias controls (`backtest/holdout.py`, `backtest/m3_run.py`)

* **Holdout:** climate dates **2026-08-21 .. 2026-12-18** (120 days) for the 5 core cities. **Development /
  validation:** climate dates **<= 2026-08-20**. Every Milestone-3 feature, model, hyperparameter, ensemble
  weight and trading threshold is fixed on development dates.
* **Enforced in code.** `python -m sports.m3 dev` opens only `holdout.make_dev_store`: an in-memory copy with
  every point-in-time row available after **2026-08-21 04:00 UTC** (before the 2026-08-21 LST day starts at any
  station; KNYC first, 05:00 UTC) deleted and every market, candle, label, exception and snapshot of a later
  climate date deleted; `assert_dev_store` / `assert_dev_frame` re-check it. `python -m sports.m3 holdout` is
  the only code path that scores holdout dates. It refuses a dirty tree (G4), a frozen configuration
  (`configs/m3_frozen.json`) whose model hash differs from the code, and an existing ledger entry
  (`data/holdout_ledger.json`): the entry is written the moment the first holdout metric is computed, so the
  holdout is **scored exactly once**.
* **What is frozen.** Hyperparameters (pre-registered, never tuned), feature sets, the Kelly and ACI settings
  (pre-registered), each model's flat edge threshold per variant (selected on development: best development
  net P&L with >= 30 trades among 0.02/0.05/0.08/0.10), and the hybrid stack's weights (fitted at the first
  holdout block on out-of-fold development predictions and never refitted). Inside the holdout the base models
  keep their weekly walk-forward refit on labels known at each block start and the ACI temperature keeps its
  online update: model mechanics, not selections.
* **Fold grid.** Weekly blocks from 2024-12-19 + **92 days** warm-up (2025-03-21), so a block starts exactly on
  2026-08-21 and none straddles the boundary; stack from +56 days; 1-day embargo; labels as §11.4.
* **Variants** (each a full walk-forward of every model): spine fixed-clock or event-driven (§12.3) x HFMETAR
  lag 25 min (primary) or 15 min (Milestone-2 value): `fixed_25m`, `event_25m`, `fixed_15m`, `event_15m`.
* **Pre-registered primary:** hybrid stack, fixed-clock, HFMETAR 25 min, flat 1 contract at its
  development-selected edge.
* **Deflated Sharpe ratio** (`backtest/dsr.py`, Bailey & López de Prado 2014) of each holdout strategy's daily
  net P&L, with N = every strategy configuration evaluated in Milestones 1-3 (Milestone 1: 3; Milestone 2:
  6 models x (4 flat + 1 pre-registered + 168 grid + 4 maker) = 1,062; Milestone 3: every development
  configuration plus every holdout row) and Var[SR] from the development trials. Bar 1 / Bar 2 CIs stay
  date-clustered bootstraps (B = 2,000).
* **Disclosure:** the holdout dates were inside the Milestone-1/2 out-of-sample windows, and the Milestone-2
  architecture was chosen after seeing them; the holdout is untouched only with respect to Milestone-3 choices.

### 12.2 Station guidance and AI-NWP (`ingest/mos.py`, `ingest/noaa.py`, `features/guidance.py`)

* **IEM MOS archive** (`cgi-bin/request/mos.py`, anonymous): LAMP (`LAV`, runtimes 00/06/12/18Z, hourly TMP),
  GFS MOS (`GFS`, 00/06/12/18Z: `n_x` daytime max in the 00Z column, 3-hourly TMP), NBS and NBE
  (01/07/13/19Z: `txn` daytime max and `xnd` std dev in the 00Z column; NBS TMP). Stored in
  `nwp_point_forecasts` (sources `LAMP`, `GFS_MOS`, `NBS`, `NBE`; Kelvin; spreads as K deltas) with
  `init_ts = IEM runtime` and `available_at_ts = init_ts + lag` (§4.1 table). IEM labels the LAMP bulletin
  issued at HH:30 with runtime HH:00 (P4 checked KNYC 2026-12-18 12:00 against NOMADS `lmp.t1230z`).
  Quarter requests repeat a boundary runtime; duplicates are dropped (`quantile` is NULL, so the table's
  UNIQUE key cannot catch them).
* **Publish lags (P4, measured 2026-12-19, recent window only):** LAMP from the NOMADS listing write times
  (24 cycles, one day; NOMADS keeps ~2 days), NBS/NBE from S3 `LastModified` of `blend_nbstx`/`blend_nbetx`
  (166 cycles each, 7 days); constant = p99 + 10 min, raised to the observed maximum when larger, rounded up
  to the minute. **GFS MOS is unmeasured** (NOMADS `com/gfs_mos` listings came back empty; IEM AFOS
  `entered` equals the WMO header time): a conservative bound of 6 h (available at the next synoptic cycle
  time) is used, and its observed-p99 column is NaN.
* **AIGFS** (`noaa-nws-graphcastgfs-pds`, `aigfs.YYYYMMDD/CC/model/atmos/grib2/aigfs.tCCz.sfc.fFFF.grib2`,
  TMP 2 m, 6-hourly) from its first S3 day, 2026-04-16 (some early files absent). With the P2 lag (1,383 min)
  the D−1 cycles are the newest usable: cycles D−2 18Z and D−1 00/06/12/18Z at valid 18Z D and 00Z D+1.
  Before the archive (or before a cycle is available) AIGFS features are NaN with `has_aigfs = 0`. AIGEFS is
  not used (P2: re-copied objects, p99 lag > 3 days); experimental GraphCast-GFS is not used.
* **ECMWF AIFS** (`python -m sports.ingest.aifs_daily`): the open-data archive keeps only a few days, so AIFS
  cannot be backfilled; the logger fetches the `2t` message of each step by `.index` byte range, decodes the
  station points and stores them in `aifs_point_forecasts` with `available_at_ts = first_seen_ts` (a measured
  arrival). For daily live capture; not in the historical store.
* **Features (`build_features(..., m3=True)`):** per source the newest available run's daytime max, remaining
  max (LAMP/NBS), std dev (NBS/NBE), current-hour value (LAMP) and run-to-run jump; consensus over NBM / HRRR /
  GEFS / LAMP / GFS MOS / NBS / NBE / AIGFS: mean, median, std, range, count, mean revision, remaining-max
  consensus, upside over `M_t`, mean ensemble spread; availability indicators.

### 12.3 Event-driven snapshots (`ingest/events.py`, `ingest/kalshi_minute.py`)

* For each event and fixed anchor T (06/10/14/17 local), the event-driven snapshot is at
  `as_of = floor_minute(a) + 2 min` (1-2 minutes after `a`), `a` = the first information arrival with
  `as_of > T` and `as_of < T + 60 min`. Arrivals: `available_at_ts` of hourly METAR and SPECI rows and of each
  new HRRR / NBM / LAMP cycle. GFS MOS and AIGFS are inputs but not triggers (their constants are bounds, not
  arrival times); HFMETAR rows (every 5 min) are not triggers. The spine is point-in-time by construction and
  is rebuilt on every perturbed store in G1.
* **Quotes at arbitrary minutes:** Kalshi 1-minute candles (one 50-token call per market covering
  [first anchor − 5 min, last anchor + 70 min] local; kept only within [anchor − 5, anchor + 65] min; cached
  gzip-compressed). `market_quotes` takes the latest 1-min or 60-min candle at or before `as_of` (60-min on a
  tie), so fixed-clock quotes are exactly the Milestone-2 quotes. Volume / open interest stay 60-minute.

### 12.4 Models (`backtest/arena3.py`, `models/hurdle_bqn.py`)

Same walk-forward rules as §11.4. Models: market, EMOS+ (Milestone-2 design), LightGBM residual, CatBoost
residual and the Milestone-2 MLX net (all on the M3 feature set), **hurdle-BQN** (new) and the hybrid stack
(log-linear pool of the six, per decision hour). LightGBM direct is dropped (no market input; worst Milestone-2
rung).

### 12.5 Physical target geometry (`models/hurdle_bqn.py`, `contracts/cli_rounding.py`)

1. **Censored-at-`M_t` hurdle:** `T = M` with probability `pi`, else `T = M + E`, `E > 0`; so
   `P(T < M) = 0` exactly, plus a documented sensor-spike epsilon (0.002) spread over brackets wholly below
   `nws_round(M)` (8 of 3,639 Milestone-2 event-days, 0.22%, settled below it; §4.6).
2. **Exact 0.1 °C → whole °F rounding:** `r(t) = (9t + 1625) // 50`; bracket `[lo, hi]` holds the reported value
   iff `T in [e(lo), e(hi + 1))`, `e(k) = 9 (t_lo(k) − 0.5)/50 + 32`, `t_lo(k) = ceil((50k − 1625)/9)`; edges
   differ from `k − 0.5` by up to 0.09 °F and each integer owns 5 or 6 tenths. Features: tenths of °C until the
   reported value steps up, the °F gap, tenths owned, and per bracket the tenths needed to enter it, whether it
   holds `nws_round(M)` at its top edge, and its exact edges.
3. **Bernstein quantile network** for `E` (degree 8, monotone non-negative coefficients by cumulative
   softplus), CDF from 33 quantile levels with a 0.25 °F logistic kernel re-based to `F_E(0) = 0`;
   **residual over the market in log-odds** `z_i = a log p_mkt + b log p_dist + c_i(h, x_i)` with softmax
   (simplex coherence; Dirichlet calibration with learned per-bracket offsets); loss CE + RPS + 0.3 CE(p_dist).
4. **Online adaptive conformal calibration (ACI):** a temperature on the hurdle head's out-of-fold outputs,
   `log tau += 0.05 (err_d − 0.2)` per labelled day in date order (labels known at each block start), with
   `err_d` the expected miscoverage of the *randomised* 80% APS bracket set (exactly 20% for calibrated
   forecasts; a non-randomised set over-covers and would push toward over-sharpening — found on a development
   smoke run and fixed before any development scoring). The pre-ACI output is scored as a Bar-1 diagnostic.

### 12.6 Bar 2: multinomial Kelly, synoptic cap, Baker-McHale (`backtest/kelly.py`, `backtest/m3_score.py`)

* **Flat 1 contract** (primary conservative anchor): §1 rule at the frozen edge threshold.
* **Depth-capped multinomial Kelly:** per event snapshot, maximise `sum_j p_j log W_j` over YES and NO sizes of
  all brackets jointly (`scipy.optimize`, L-BFGS-B, analytic gradient; smooth fee inside the optimiser, exact
  whole-cent fee on the rounded-down sizes for P&L), bankroll $50 notional per event snapshot (not compounded),
  at most **10 contracts per bracket and side** (historical candles carry no depth), fresh quotes only.
  **Baker-McHale shrinkage:** `p <- m + s (p − m)`, `s = E^2 / (E^2 + V)`, `E^2 = sum (p_i − m_i)^2`, `V = sum`
  of across-model variances of the five base models' bracket probabilities. **Cross-city synoptic cap:**
  positions of all cities at the same (climate date, anchor) are scaled down together until their summed
  worst-case loss is <= $60.

### 12.7 Live shadow daemon (`python -m sports.shadow`, `src/sports/shadow/`)

Hard read-only paper mode: `ReadOnlySession` refuses every non-GET/HEAD request and every `/portfolio` path,
and the package contains no order-placement code. Each cycle records Kalshi public L2 books (optional
authenticated WebSocket with `KALSHI_API_KEY_ID` + `KALSHI_PRIVATE_KEY_PATH` when the optional `websockets` /
`cryptography` packages exist; public REST otherwise), IEM METAR/SPECI/HFMETAR rows with **first-seen** times
(a live latency measurement for §9 item 12), NBS runs, predictions of a free-data censored-normal model
(NBS max/std dev, HARD-conditioned on the running max), **taker fills that walk the displayed depth** (exact
whole-cent fee per level, at most 10 contracts per market and side per day, never beyond `p − theta`), and a
**passive maker** (quotes strictly inside the spread, filled only when the opposite side crosses them) with the
mandatory adverse-selection switch: every quote is cancelled and none placed during minutes **:51-:56** and
within 3 minutes of a scheduled HRRR / NBM / LAMP drop. Output: `data/shadow.duckdb` (git-ignored).

### 12.8 Commands

```
uv run python -m sports.ingest --cities NY CHI MIA AUS DEN --start-date 2024-12-19 --end-date 2026-12-18 --db data/sports.duckdb
uv run python -m sports.ingest.m3 --db data/sports.duckdb        # guidance, AIGFS, 1-min candles, 25-min re-stamp
uv run python -m sports.m3 dev --db data/sports.duckdb             # development only; writes configs/m3_frozen.json
git commit configs/m3_frozen.json                                   # the holdout run requires a clean tree
uv run python -m sports.m3 holdout --db data/sports.duckdb --report reports/milestone-3-alpha-and-shadow.md
uv run python -m sports.shadow --once                               # one live paper cycle
uv run python -m sports.ingest.aifs_daily                           # log the newest AIFS cycle
uv run pytest
```

---

## 13. Challenger v1.1 (development only; `src/sports/v11/`, report `reports/challenger-v1-1-dev.md`)

### 13.1 Guard (`v11/guard.py`)

Every v1.1 ingestion, feature build, fit, selection and benchmark calls the guard first: climate dates
`<= 2026-08-20`, timestamps `<= 2026-08-21 04:00 UTC`, stations KNYC / KMDW / KMIA / KAUS / KDEN and their
offices OKX / LOT / MFL / EWX / BOU only. Philadelphia and Los Angeles (`KXHIGHPHIL`, `KXHIGHLAX`, KPHL,
KLAX, WFO PHI / LOX) are refused by name (spatial out-of-sample set, untouched); holdout artifacts are
refused by file name. Violations raise `DevGuardViolation` (a `HoldoutViolation`). `data/sports.duckdb`
is only opened read-only and copied into the in-memory development store (`holdout.make_dev_store`).

### 13.2 New sources (`v11/ingest.py`; side store `data/v11_features.duckdb`, git-ignored)

| Source | Product | `available_at_ts` |
|---|---|---|
| NWS Area Forecast Discussion | IEM AFOS `AFD<WFO>` zip, offices of 13.1 | WMO header DDHHMM anchored to the IEM file time + 15 min |
| NBM qmd TMAX percentiles | NODD `blend.<D>/<CC>/qmd/...co.grib2`, CC 00/06/12, window ending 06Z D+1, q 10/25/50/75/90 | `init + 31,446 s` (`PUBLISH_LAG_SECONDS["NBM_QMD"]`) |

AFD rows form the point-in-time table `afd_products`; qmd rows join `nwp_point_forecasts` (source
`NBM_QMD`). Both are perturbed by G1 (`run.V11_TABLES` = the five M3 point-in-time tables + `afd_products`).
Verified but not ingested (cost or no point-in-time stamp): IEM 1-min ASOS (≈5.5-day publication delay),
IEM 5-min ASOS (404), GEFS perturbed members (~113K messages), ECMWF IFS ENS on AWS (throttled, ~80 GB),
AIGEFS (re-copied objects), AIFS ensemble (no history over most of the window).

### 13.3 Feature groups (`features/v11_names.py`, `v11/features.py`)

Composite feature-set names `m3+<group>...` resolve in `features.store.FEATURE_SETS`: `intra` (OLS
temperature slopes 30 min-3 h, time since and drop below the day's observed max, peaked flag, 3-h trends of
dew point / wind / altimeter / sky, ceiling, visibility, weather, solar geometry), `afd` (deterministic
lexicon flags of the newest discussion), `ens` (NBM qmd median / IQR / 10-90 width / Bowley skew / mass
below M_t, multi-source skew / MAD / MOS-minus-dynamical, bracket-edge distances, per-bracket qmd
probability conditioned on `T >= M_t`), `stn` (static station descriptors and walk-forward 30-day NBM
bias / error spread, CLI-high climate, diurnal range, peak hour), and `agn` (city-agnostic: implies
`stn`, drops `city_code` and the station-keyed onshore features, removes the CatBoost station categorical
and the EMOS+ city intercepts). `m2` / `m3` are unchanged and the M3 frozen configuration hash is
unchanged (tested). The Hurdle-BQN head can take its own feature set (`run.arena_config(hurdle_fs=)`).

### 13.4 Commands

```
uv run python -m sports.v11.ingest afd            # IEM AFOS, 5 development offices
uv run python -m sports.v11.ingest qmd            # NBM qmd percentiles, 3 processes
uv run python -m sports.v11.run --db <sports.duckdb> frame
uv run python -m sports.v11.run --db <sports.duckdb> step <name> <feature_set> [--agn] [--hurdle-fs FS]
uv run python -m sports.v11.analyze ablation s0_m3 <step>[@<reference>] ...
uv run python -m sports.v11.analyze final s0_m3 <v11 step> --extra <steps> --calib
uv run python -m sports.v11.run --db <sports.duckdb> g1 <feature_set>[:agn][:hurdle=FS] ...
uv run python -m sports.v11.report
SPORTS_DB=<sports.duckdb> uv run pytest
```

## 14. Challenger v1.2 (development only; `src/sports/v12/`, report `reports/challenger-v1-2-orthogonal-dev.md`)

Pre-registration: `configs/v12_preregistration.json` (committed and pushed before any v1.2 step was scored).

### 14.1 Guard (`v12/guard.py`)

Pure predicates, executed both on concrete values and symbolically by the Z3 suite
(`tests/formal/test_v12_formal.py`): `date_ordinal_allowed` (2024-12-18 <= d <= 2026-08-20),
`station_allowed` (KNYC / KMDW / KMIA / KAUS / KDEN; KPHL, KXHIGHPHIL, KLAX, KXHIGHLAX refused by name),
`pit_allowed` (`available_ts <= decision_ts`), `row_admissible` (all three), `lamp_available_s`
(cycle + 600 s) and `ifs_available_s` (00Z + 8 h 45 min, 12Z + 7 h 45 min). `assert_pit` refuses a feature
frame if any bulletin / cycle it used was available after its snapshot. The development store is built with
the filters inside each read (`v12.run.filtered_dev_store`), so no row after the development cutoff is
materialised.

### 14.2 Sources (`v12/ingest.py`; side stores `data/v12_lamp.duckdb`, `data/v12_ifs.duckdb`, git-ignored)

| Source | Product | `available_at_ts` |
|---|---|---|
| Hourly GFS LAMP | NOAA MDL archive `lmp_lavtxt.<YYYYMM>.<HH>30z.gz`, cycles 08:30-23:30Z; TMP, DPT, CLD, CIG for the five stations (others never parsed; 999 = missing) | cycle + 10 min |
| ECMWF IFS 0.25° oper | `<D>/<CC>z/ifs/0p25/oper/...-<S>h-oper-fc` (`.index` + byte ranges), CC 00/12, `mx2t3` covering 15-24Z of the climate date, `2t` / `2d` at 21Z; nearest grid point | 08:45Z (00Z) / 19:45Z (12Z) |

Raw `.gz` / GRIB bytes are held in memory only. Both tables are perturbed by G1 (`run.G1_TABLES`).

### 14.3 Feature groups (`features/v12_names.py`, `v12/features.py`)

`lamp` and `ifs` register in `features.v11_names.GROUPS` (composite names such as `m3+lamp+ifs+agn`);
the per-snapshot readers select the newest and the previous admissible bulletin / cycle. Head routes:
`FS:hurdle=m3` keeps the Hurdle-BQN on M3 inputs; `FS` feeds every head.

### 14.4 Commands

```
python -m sports.v12.ingest lamp | ifs | verify | clean-lamp
SPORTS_DATA_DIR=<root>/data python -m sports.v12.run frame
SPORTS_DATA_DIR=<root>/data python -m sports.v12.run steps NAME=FS[:agn][:hurdle=FS] ...
python -m sports.v12.analyze bitwise --diag <root>/data/diagnosis/m3_dev_fixed25m_eval.parquet
python -m sports.v12.analyze ablation
SPORTS_DATA_DIR=<root>/data python -m sports.v12.run g1 FS[:agn][:hurdle=FS] ...
python -m sports.v12.report
```
