# Pre-registration: place-versus-time diagnostic of the 17-city maker failure

Status: **FROZEN, NOT RUN** (2026-12-20). Machine-readable twin: `configs/place_vs_time_diag_frozen.json`. The code
checks the sha256 of both files before every stage and refuses to run if either changed after this commit.

Branch `diag-place-vs-time`, base `ec7d218` (head of `spatial-oos-17-cities`, which carries the taker-attribution
fix `5352779`). `main` is not touched. This is a **diagnostic, not a candidate**: no model, feature, threshold, cap,
fill-model or execution parameter changes, and nothing here may be promoted to a strategy.

## 1. Question

The pre-registered 17-city test (`03aaa04`, scored once) failed on money while its forecast edge transferred:
Component A lost −$121.55 [−$223.27, −$24.82] with 6.90c adverse selection per fill on 2026-08-21 .. 2026-12-18,
against +$157.67 and 2.39c/fill for the same model family on PHL / LAX over 2025-05-16 .. 2026-08-20. Place and
period are confounded. This diagnostic asks one question:

> Are the unseen cities' books more toxic (**PLACE**), or did Kalshi weather books in general get more toxic in late
> 2026 (**TIME**)?

## 2. What was read before freezing (and nothing else)

| Source | What was read | Why |
|---|---|---|
| This repo's committed reports | `oos_17_cities_report.md` / `_results.json`, `reports/spatial-oos-phl-lax.md`, `reports/candidate-v1-2-a-dev.md` | the published numbers this diagnostic compares against |
| Root checkout `data/cache/` (HTTP cache of the development ingest) | directory and file **names** (sources, stations, date ranges); one HRRR cache file of the five development stations (2026-01-01 00Z f015, 2 m temperature) to see the cache format | can the development cities be rebuilt from cache with the frozen ingest code |
| Root checkout `data/diagnosis/` | parquet **schemas and row counts** of `m3_dev_fixed25m_eval.parquet` / `m3_dev_candles_1m.parquet` (no values) | the development reference frame |
| 17-city worktree `data/spatial_oos17/` | parquet schema of `eval_oos17.parquet` (no values beyond the published report) | the late-window 13-city cell |

No Kalshi price, candle or settlement value and no weather or CLI value of the 13 older `KXHIGHT*` series on
2026-01-01 .. 2026-08-20, and none of KPHL / KLAX after 2026-08-20, has been downloaded or looked at by any branch.

## 3. Cells

Two arms as requested, plus the reference cells that make the comparison a 2 × 2 of place (familiar vs unseen
cities) × time (before vs after the 2026-08-19 training cutoff).

| Cell | Cities | Climate dates | Source | d1 probability status |
|---|---|---|---|---|
| **T7 = Arm T** (time) | 5 development (KNYC / KXHIGHNY, KMDW / KXHIGHCHI, KMIA / KXHIGHMIA, KAUS / KXHIGHAUS, KDEN / KXHIGHDEN) + KPHL / KXHIGHPHIL, KLAX / KXHIGHLAX | 2026-08-21 .. 2026-12-18 | new isolated stores (section 4) | out of sample in time for all 7 (every training label ≤ 2026-08-19); dev cities in-sample for place; PHL / LAX consumed but unseen by the model |
| T5 / T2 | the 5 development / PHL + LAX subsets of T7 | same | same | same |
| **P13 = Arm P** (place) | the 13 older unseen series: KXHIGHTLV, KXHIGHTATL, KXHIGHTHOU, KXHIGHTPHX, KXHIGHTNOLA, KXHIGHTSEA, KXHIGHTBOS, KXHIGHTOKC, KXHIGHTDAL, KXHIGHTDC, KXHIGHTSATX, KXHIGHTMIN, KXHIGHTSFO (the 17 minus KXHIGHTSAN, KXHIGHTSDF, KXHIGHTTTN, KXHIGHTEWR, which were listed only 2026-08-19 .. 08-28) | 2026-01-01 .. 2026-08-20 (each series from its first listed event, 2026-01-14 .. 2026-02-11) | new isolated store, never downloaded before | spatially out of sample; **temporally contemporaneous**: the model was trained on development-city labels of these same weather days (section 8) |
| **E5** (early, familiar) | the 5 development cities | 2025-05-16 .. 2026-08-20 | new isolated store rebuilt by the frozen ingest code from a copy-on-write clone of the root HTTP cache | **in-sample** (the artifact was fitted on these rows): d1 rows are computed for pipeline parity, reported once, flagged, and used in no contrast or rule |
| E5p | E5 restricted to P13's first .. last scored date | | | |
| E5s | E5 restricted to 2025-08-21 .. 2025-12-18 (same season one year earlier) | | | |
| **M5** (early, familiar, model reference) | the 5 development cities | 2025-05-16 .. 2026-08-20 | the frozen M3 development eval frame and its 1-minute candles (`data/diagnosis/`, read-only), sha256 recorded at first read | **out-of-fold** walk-forward M3 (city-aware sibling of d1; published M3 + Component A +$458.60, 2.50c/fill) |
| **L13** (late, unseen) | the same 13 series as P13 | 2026-08-21 .. 2026-12-18 | the consumed 17-city evaluation frame, 1-minute candles and predictions, read-only, accepted only with the sha256 values in `oos_17_cities_results.json` (eval `inputs.eval_sha256`, candles `inputs.candles_sha256`) | out of sample in place and time; recomputed by the same scorer, no new prediction |
| L17 | all 17 (published) | 2026-08-21 .. 2026-12-18 | `oos_17_cities_results.json` + erratum, as published | for reference only |

PHL / LAX before 2026-08-21 have no store any more; their published walk-forward `d1_m3_agn` + Component A numbers
(+$157.67 [+$97.11, +$219.16], 6,026 fills, 2.39c/fill) are quoted as context and enter no rule.

## 4. Data and ingest (frozen research ingest code, unchanged)

Each store holds only its own stations / series. Kalshi markets, hourly and 1-minute candles, IEM ASOS / HFMETAR /
METAR / SPECI, CLI, DSM, IEM MOS (LAMP, GFS MOS, NBS, NBE), NODD HRRR / GEFS / NBM, NOAA AIGFS, exactly as
`sports.spatial17.ingest` m1 + m3 run them (`run_ingest` + `run_m3_ingest`). Weather starts 37 days before the first
Kalshi date (as in the 17-city run: 2026-07-15 for 2026-08-21).

| Store | Stations / series | Weather climate dates | Kalshi climate dates | Cache |
|---|---|---|---|---|
| `dev5` | 5 development | 2025-04-09 .. 2026-12-18 | 2025-05-16 .. 2026-12-18 (frames split into E5 / T5 at 2026-08-20 / 08-21) | APFS clone of the root `data/cache/` (zero copy; the root cache is never written) |
| `phllax` | KPHL, KLAX (inside `unlock.scope()`) | 2026-07-15 .. 2026-12-18 | 2026-08-21 .. 2026-12-18 | new |
| `p13` | the 13 series of P13 (inside `unlock.scope17()`) | 2025-11-25 .. 2026-08-20 | 2026-01-01 .. 2026-08-20 | new |

AIGFS starts 2026-04-16 in the archive; earlier rows lack it, as the development training rows did.

Shared-IP safety: Kalshi candle calls ≤ 1.3 calls/s with the 350-unit bucket floor; stores are ingested one at a
time; a monitor samples both daemons' heartbeat files (read-only) every 20 s, sums their per-cycle `requests` /
`rate_limited` counts, logs them every 5 minutes, and pauses every outgoing request of the ingest for 10 minutes if
either daemon's 429 share over the last 5 minutes exceeds 1%. Neither daemon
(baseline PID 5445, challenger `com.sports.shadow.m3compa`) is signalled, restarted or written to; neither shadow
store is opened. Disk: watchdog stops ingest below 5 GiB free; each raw HTTP cache is deleted after its store is
built and verified.

## 5. Frozen model and pipeline (identical to the 17-city run)

* **Probabilities**: `m3_agn_hybrid_stack` (`d1_m3_agn`, model config sha256 `c2ff85ce…`), column `p_hybrid_stack`,
  from the live challenger's artifact copied read-only and accepted only with `train.parquet` = `eafc5d24…`,
  `stack.pkl` = `b36bbe97…`, training stations = the 5 development stations, train_end ≤ 2026-08-19.
* **Inference**: `agn_runtime.LiveAgnStack` (base models refitted once from the frozen `train.parquet` with frozen
  seeds, frozen stack weights and ACI τ 1.04077), run twice per store; the two fits must be bit-identical.
* **Features**: `agn_runtime.agn_features` on each store, fixed 06 / 10 / 14 / 17 local anchors, 25-minute lag spine;
  evaluation set by `arena_score.eval_frame` (oracle auto-pass, label, market coverage, every model present, one
  winner). Frames from different stores are concatenated only after scoring inputs are built per store.
* **Execution** (Component A, `configs/m3_agn_compA_shadow.json`): γ 0.02, half-spread max(1c, 1c + 4c r(1−r)), min
  edge 2c, ≤ 1 tick inside / ≤ 3 behind, two-sided, Jacobian skew on, simplex skew / router / toxicity off, 1
  contract per order, $3.00 event / 3 per bracket side / $12.00 date caps, **one book per city**, anchors 06 / 10 /
  14. Fill model `sports.v2.backtest.simulate` + `fill_extremes(tox=None)`: 60-minute rest, strict trade-through on
  1-minute prints, :52–:56 prints ignored, maker fee 0, held to settlement.
* **Dummy** (model-free): p_j = (yes_bid_j + yes_ask_j) / 2 where two-sided and fresh, else `p_market_j`, normalised,
  through the identical Component A books (`spatial17.score.dummy_frame`).
* **Flat taker**: 1 contract per market snapshot at 06 / 10 / 14, YES at the ask if p − ask ≥ 2c else NO at
  1 − bid if bid − p ≥ 2c, fresh quote required, whole-cent fee ⌈0.07 P(1 − P)⌉, held to settlement
  (`spatial17.score.taker_trades` with the attribution fix).
* **Scorer**: `sports.spatial17.score` functions (`maker_arrays`, `maker_metrics`, `taker_metrics`, `ll_ci`,
  `dummy_frame`), unchanged.

## 6. Metrics (every cell)

Event Δ log-loss of d1 vs Kalshi microprice (anchors 06 / 10 / 14 / 17); flat taker net P&L, stake, ROI; d1 +
Component A net P&L, stake, ROI, net c/fill, **adverse selection c/fill** (realised edge of all posted orders minus
realised edge of filled orders), fill rate, worst event; dummy (mid + A) net P&L and adverse selection; paired d1 + A
− dummy; time of day (06 / 10 / 14: maker P&L, adverse selection, fills; taker P&L); per-city table; **net P&L per
city-day** = Σ net P&L / number of (city, climate date) events in the evaluation set.

## 7. Bootstrap

Circular moving-block bootstrap over the ordered scored climate dates (cities pooled per date), block 7,
B = 2,000. Per cell: seed 20261220 (`sports.v2.backtest.BlockBoot`). Ratios (adverse selection per fill, c/fill,
ROI, per-city-day P&L) are ratios of resampled per-date sums. CIs are 2.5 / 97.5 percentiles.

* **Same-date contrasts** (cells on the same calendar window) are **paired**: one index matrix over the union of
  both cells' dates (seed 20261220), per-date sums of each cell on that axis, difference per draw.
* **Disjoint-date contrasts** are **independent**: each cell resampled on its own dates with its own matrix (seeds
  20261220 for the later cell, 20261221 for the earlier one), difference per draw.

## 8. Contrasts and the decision rule (frozen)

Toxicity metric **AS** = adverse selection per fill of the **dummy** mid + Component A maker (model-free, so it is
not affected by any cell's in-sample or contemporaneous model status). Money metric **$/cd** = Component A net P&L
per city-day.

| Id | Contrast | Kind | Pairing |
|---|---|---|---|
| τ | AS(T5) − AS(E5) | time, familiar cities | independent |
| τ$ | $/cd d1 + A (T5) − $/cd M3 + A (M5) | time, familiar cities, money (sibling OOF model in M5) | independent |
| π | AS(L13) − AS(T7) | place, late window | paired, 2026-08-21 .. 12-18 |
| π′ | AS(P13) − AS(E5p) | place, early window | paired, P13's dates |
| τ13 | AS(L13) − AS(P13) | time, unseen cities | independent |

**Verdict** (evaluated in this order; the four outcomes are mutually exclusive):

* **TIME** iff all of: τ 95% CI lower > 0; τ$ 95% CI upper < 0; π CI lower ≤ 0; π′ CI lower ≤ 0; τ13 point
  estimate > 0. (Familiar cities' books got more toxic and stopped paying after the cutoff, while on any given dates
  the unseen cities are not detectably more toxic, and the unseen cities also got worse over time.)
* **PLACE** iff all of: τ CI lower ≤ 0; Arm T (T7) d1 + A net P&L 95% CI lower > 0; π CI lower > 0 or π′ CI lower >
  0; Arm P (P13) d1 + A net P&L point estimate < 0. (Familiar cities did not get detectably more toxic and stayed
  profitable after the cutoff, and the unseen cities are more toxic than the familiar ones on the same dates.)
* **MIXED** iff τ CI lower > 0 and (π CI lower > 0 or π′ CI lower > 0) (both effects detected).
* **INCONCLUSIVE** otherwise.

Reported, not in the rule: the same contrasts on d1 + A adverse selection where both cells are out of sample (π with
d1 + A; τ with d1 + A (T5) vs M3 + A (M5)); seasonal τs = AS(T5) − AS(E5s); every contrast per anchor 06 / 10 / 14
and on dummy net P&L per city-day; T2 (PHL / LAX late) against their published early numbers (context only);
π against L17 (all 17, including the four thin series); E5 dummy vs M5 dummy (same cities and dates, two frame
builds: a consistency check of the rebuilt development store).

## 9. Known limitations (fixed now, reported later, not fixed)

1. **Arm P is not temporally out of sample.** The artifact was trained on development-city labels of the same
   weather days, which can flatter d1 on P13 (spatially correlated weather). That is why the toxicity rule rests on
   the model-free dummy; P13's d1 numbers are a best case.
2. **E5's d1 rows are in-sample** and enter nothing. The development money reference is M5 (out-of-fold M3, a
   sibling model with city intercepts), so τ$ mixes model and period.
3. **Component A's parameters were chosen on development data of E5's window**, so E5 / M5 execution numbers are
   in-sample for execution design; τ13 (no development data on either side) is the check.
4. **Season**: T (Aug – Dec) vs E (May 2025 – Aug 2026) and P (Jan – Aug) differ in season; τs is the same-season
   check for the familiar cities only.
5. **Multiplicity**: five contrasts, no correction; the rule needs several to agree.
6. Fill-model realism is inherited (snapshot quotes assumed live, no queue, our orders never move the book).

## 10. One shot, leakage gate, data consumption, trials

* **Leakage gate** (must pass before scoring is meaningful, reported with the verdict): artifact sha256 / training
  stations / train_end; each new store holds only its own stations and Kalshi dates; two fits bit-identical per
  store; G1 future-perturbation proof on each new store with both planted leaks (ASOS 1 h early, NWP 6 h early)
  caught: `dev5` and `phllax` at 2026-11-10 20:00Z and 22:00Z (as the 17-city run), `p13` at 2026-05-12 19:00Z
  (14:00 CDT) and 21:00Z (14:00 PDT / 17:00 EDT).
* **Scored exactly once**; the result goes to `data/placetime/placetime_ledger.json` and the root checkout's
  `data/placetime_ledger.json`, and scoring refuses to run while either entry exists.
* **Data consumption**: after this run the 13 older series' 2026-01-01 .. 2026-08-20 window is consumed, and so are
  KPHL / KLAX on 2026-08-21 .. 2026-12-18. The only untouched data left for any Kalshi city-day backtest are
  climate dates after 2026-12-18 (and KXHIGHTORL).
* **Trials**: no strategy is selected, but d1 + A is evaluated on new data, so this counts conservatively as **1**
  trial: 1,391 → **1,392**.
* **Isolation**: every byte lives in this checkout's git-ignored `data/placetime/`; the root store `sports.duckdb` is
  not opened; the root cache, `data/diagnosis/`, the live challenger artifact and the 17-city files are only read.
  Nothing under `data/`, no `*.duckdb` / `*.parquet` / `*.grib2` and no secret is committed.
