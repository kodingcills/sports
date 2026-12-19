# Kalshi Weather Calibration Benchmark — v1 Specification

Status: v1 draft, synthesized from three probes run 2026-12-19:

| Probe | Path | Scope |
|---|---|---|
| P1 | `research/spikes/probe-1-kalshi/` | Kalshi public API, fees, settlement oracle vs NWS CLI |
| P2 | `research/spikes/probe-2-weather-archive/` | NOAA NODD archives, publish lag, IEM ASOS/HFMETAR/DSM/CLI |
| P3 | `research/spikes/probe-3-m4-math/` | M4 Pro stack, bracket-integration math |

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

| Metric | Definition | Unit |
|---|---|---|
| Brier | mean of `(p_yes − y)²` | per market |
| Log-loss | mean of `−[y·ln p + (1−y)·ln(1−p)]`, `p` clipped to `[ε, 1−ε]` (`ε` in config) | per market |
| CRPS | discrete CRPS (ranked probability score) over the event's bracket grid: `Σ_k (F(k) − 1[R ≤ k])²` at each bracket upper edge `k` | per event |
| Debiased ECE | binned ECE with the per-bin sampling-variance correction (debiased estimator); bin scheme and count in config | per market |

The market baseline is scored identically. Market probability = **mid** of the
latest closed candle (`(yes_bid_close + yes_ask_close)/2`), used as the
microprice proxy because historical candles carry no sizes (P1: "depth is not
in candles"). The mid is undefined when either side is empty (`yes_bid = 0`
or `yes_ask = 1`); such market rows are excluded from Bar 1 market scoring and
counted. For event-level CRPS, mids are renormalized to sum to 1 across the
event's brackets.

Win condition for Bar 1: a lower score than the market on the held-out fold,
reported with the market score side by side in `scorecard_runs`.

### Bar 2: simulated net P&L, crossing the real spread

* Quotes: real historical `yes_bid_close` / `yes_ask_close` of the latest
  closed candle with `available_at_ts = end_period_ts ≤ as_of_ts` (P1:
  historical candlesticks carry `yes_bid` and `yes_ask` OHLC at 1m/60m/1440m
  back to Aug 2021, 100% of sampled candles).
* Fills are taker only: buy YES at `yes_ask`; buy NO at `1 − yes_bid`
  (P1: "best yes ask = 1 − best no bid"). A side priced at ≥ $1 is untradeable.
* Fee per fill: exact quadratic taker fee (§4.5). Maker fee 0, settlement
  fee 0 (P1). No maker fills in v1.
* Positions are held to settlement and paid $1 per winning contract.
* Net P&L = Σ(payout − cost − fee). Trading rule and size are config.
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
| `kalshi_markets` | – | climate date and series from the event ticker; strike shape by `strike_type` |
| `kalshi_candles` | yes | `available_at_ts = end_period_ts`; `yes_bid_close ≤ yes_ask_close` |
| `settlement_exceptions` | – | only non-auto-pass oracle statuses |
| `decision_snapshots` | – | `market_mid` = mid iff both sides quoted; running max and its source null together |
| `model_predictions` | – | `p_yes ∈ [0,1]`; distribution and mixture parameters recorded |
| `scorecard_runs` | – | `run_id` = provenance hash (G4) |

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
| GEFS 0.25° (last member) | 237.4 | 250.2 | 253.0 | **263.0** | 15780 | yes |
| NBM core | 94.6 | 102.0 | 229.2 | **239.2** | 14352 | yes |
| NBM qmd | 447.4 | 481.7 | 514.1 | **524.1** | 31446 | yes |
| RRFS 3 km CONUS | 119.2 | 156.0 | 159.7 | **169.7** | 10182 | yes |
| AIGFS | 504.2 | 1356.5 | 1373.3 | **1383.3** | 82998 | no |
| AIGEFS | 457.1 | 2277.7 | 5042.3 | **5052.3** | 303138 | no (re-copied; 24/80 recent cycle-fxx > 24 h) |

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
* **Rounding unit — disagreement inside the evidence.** The formula text says
  centicent ($0.0001). The same schedule's General Trading Fees Table lists
  values equal to rounding up to a whole **cent** (1 contract at $0.50 →
  $0.02, not $0.0175; 100 at $0.05 → $0.34, not $0.3325). v1 default:
  **centicent** (`fees.CENTICENT`), per the formula text. `unit=fees.CENT`
  reproduces all 21 table rows exactly (tested). Bar 2 reports P&L under the
  default and records the unit in config. See §9.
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
* **1-min / 5-min ASOS** (`asos1min.py`): whole °F only, latest record
  ~5.5–5.6 days behind query time. **Offline backfill/validation only**:
  `available_at_ts ≥ obs day + 6 days`, never used in live snapshots.
  `asos5min.py` returns 404.
* `data=max_tmpf_6hr` is not returned by `asos.py`; parse `1snnn` from text.
* IEM latency snapshot (one query, 15:17 UTC): latest METAR 24–26 min old,
  latest HFMETAR 32 min old. This is one snapshot, not a lag distribution; the
  ingester must set `available_at_ts` per row (see §9).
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

---

## 7. Verification gates

A run may be written to `scorecard_runs` only if all four gates pass.

| Gate | Check | Executable |
|---|---|---|
| **G1 Leakage** | For every feature builder: copy the store, randomize every column except `available_at_ts` of every row with `available_at_ts > as_of_ts` (keys and timestamps included), or delete those rows; the feature matrix must be bit-for-bit identical (`frame_digest`). Vacuous runs (no future rows) are refused. Negative controls (availability from `init_ts`, from `obs_ts`, from a candle's start, and a whole-table statistic) must be caught. | `leakage.assert_future_perturbation_invariant`; `tests/test_leakage_invariance.py` |
| **G2 Oracle** | Labels from §4.7. Pass iff (a) CLI-version-before-settlement match rate ≥ 0.999 over comparable event-days **and** (b) every non-auto-pass event-day has a `settlement_exceptions` row. Both rates are reported exactly (rational). | `oracle.evaluate_oracle_gate`; `tests/test_kalshi_contracts.py` |
| **G3 Invariants** | Hypothesis properties of §5 and the fee model (fee ≥ raw and < raw + unit, on the unit grid, symmetric in `P ↔ 1−P`, monotone in `C`; YES+NO legs never jointly profit). Profile: derandomized, no example database. | `tests/test_bracket_math.py`, `tests/test_kalshi_contracts.py` |
| **G4 Provenance** | `run_id = sha256(canonical_json{git_sha, dataset_sha256, fold_spec_sha256, config_sha256})`. Refused unless `git status --porcelain --untracked-files=all` is empty. `scorecard_runs.run_id` is the primary key, so a run is recorded once. | `leakage.compute_run_provenance`, `leakage.hash_dataset` |

**G2 note — the 99.9% threshold vs P1's number.** P1 printed the first-final
match rate as "99.90%", but 9,535 / 9,545 = 0.998952…, which is **below**
0.999 (it rounds up to 99.90%). The first-final rate therefore fails a strict
0.999 gate by half an event-day. G2 gates on the pre-settlement-version rate
(9,540 / 9,545 = 0.999476…), which the contract terms permit, and always
reports the first-final rate next to it. Changing this rule is an open decision (§9).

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
5. **Fee rounding unit**: formula text (centicent) vs schedule table (cent). Default centicent; which one applies to fills is unverified (fills need auth).
6. [UNVERIFIED] IEM AFOS completeness: 19 event-days lack a numeric final CLI in IEM.
7. [UNVERIFIED] Scalar settlement payouts (0.99/0.01): cause and rule.
8. [UNVERIFIED] Non-US KXHIGH* series (°C) not audited; out of v1 scope.
9. **G2 threshold**: first-final rate 0.998952 < 0.999; v1 gates on the pre-settlement-version rate (§7). Needs an explicit decision.

From P2:

10. [UNVERIFIED] Isolated single-day `LastModified` rewrites between monthly samples (the every-day scan did not complete). Irrelevant to availability, which never uses `LastModified`.
11. [UNVERIFIED] Whether rewritten HRRR ≤ 2020-06 objects are byte-identical to the originals.
12. [UNVERIFIED] IEM METAR/HFMETAR revision after first ingest and the IEM ingest-lag distribution. Only one latency snapshot exists (METAR 24–26 min, HFMETAR 32 min old), so no observation lag constant is fixed; the ingester must record `available_at_ts` per row.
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
23. **Probes 2 and 3 do not line up on "hard" sources.** P3 maps `hf_asos` (true running max from 1-min/5-min ASOS) to HARD censoring, but P2 shows 1-min/5-min ASOS arrives ~5.5 days late in whole °F, so it cannot serve live snapshots. The live high-frequency source is 5-min HFMETAR. Whether a 5-min HFMETAR max equals the true running max (which would justify HARD) is unverified.
24. LightGBM needs Homebrew `libomp`; untested without it.

New in this spec:

25. The already-set atom is placed at the observed `M_t` in SOFT mode (the latent gap is ignored for the atom).
26. `p_already_set` has no fitted model yet; rung 2–4 must supply one and report the `p = 0` ablation.
27. Bar 1/Bar 2 design parameters (log-loss clip, ECE bins, trading rule, size) are config, not probe facts.
