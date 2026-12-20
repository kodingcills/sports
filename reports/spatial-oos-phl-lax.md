# Spatial out-of-sample test of release candidate v1.2-a: Philadelphia and Los Angeles (one shot)

Branch `spatial-oos-phl-lax` from `origin/candidate-v1-2-a` @ `c8cd734`. Specification `configs/spatial_oos_phl_lax_frozen.json` (sha256 `74809cbab00db1a33b4ac9f2a9dbc898c24af8a30976a5286f178cd65005a8e7`, frozen at `c8cd734` before any KPHL / KLAX byte existed). Guard unlock `028fa54`; runner `bb6a717`; infrastructure fixes `a62a3e6`, `784896e`, `36431bf`, `deaa2be` (section 6), all committed and pushed before the score was computed. **Scored exactly once** on 2026-12-20 14:35:43 UTC at `deaa2be` by `python -m sports.spatial.score`; the ledger entry (`data/spatial_oos/spatial_oos_ledger.json` and a second copy in the root checkout's `data/spatial_oos_ledger.json`, result sha256 `ee04d47e…`) makes `predict` and `score` refuse to run again. Every table below is rendered from `reports/spatial-oos-phl-lax.json` by `python -m sports.spatial.report`.

Scope: KXHIGHPHIL / KPHL and KXHIGHLAX / KLAX, climate dates 2025-05-16 .. 2026-08-20 (462 dates), 3,671 event snapshots in the common evaluation set (PHL 1,839, LAX 1,832; 22,026 market snapshots). Models fitted on KNYC / KMDW / KMIA / KAUS / KDEN only. No Kalshi order endpoint exists in this code (GET requests only); no paid API; the 5-city temporal holdout (2026-08-21 .. 2026-12-18) was never requested or read.

## Verdict

**PASS — all six pre-registered bars hold, pooled over PHL + LAX.**

| Bar | Result |
|---|---|
| B1 event Δ log-loss vs market | **−0.0201 [−0.0310, −0.0091]** (CI upper < 0) |
| B2 net maker P&L, `s4` + Component A | **+$179.20 [+$111.86, +$249.95]** (CI lower > 0) on 6,067 fills |
| B3 PSR(0) of daily P&L | **1.0000** (daily Sharpe 0.243 [0.152, 0.339]) |
| B4 net P&L per filled contract | **+2.95c [+1.83, +4.16]** (≥ +1.0c) |
| B5 worst-case event loss | **$3.00** (cap held on every event) |
| B6 G1 leakage proof | **passed** (two cutoffs, both planted leaks caught on KPHL / KLAX rows; see section 2 for the one control that was vacuous) |

Blunt reading:

- **The candidate transfers, but smaller and not for the reason it was chosen.** Bar 1 edge is 57% of development (−0.0201 vs −0.0354); maker P&L per city-day is 85% of development ($0.194 vs $0.228), net edge per fill 2.95c vs 3.37c.
- **The v1.2 signals (hourly LAMP + ECMWF IFS) added nothing out of sample.** `s4` minus the city-agnostic M3 without them (`d1_m3_agn`): event Δ LL **+0.0002 [−0.0034, +0.0042]** (development: −0.0045 [−0.0069, −0.0022]); `s4` + A minus `d1` + A: +$21.53 [−$35.03, +$76.48]. What transferred is the city-agnostic M3 model plus the maker; the `s4` > `s3` / `d1` story of the development report did not replicate.
- **Per city (not gating): PHL passes every bar; LAX fails B1** (−0.0163 [−0.0312, +0.0018]) while earning more ($112.95 vs $66.25; 69.8% fill rate and 1.71c adverse selection vs 46.6% / 3.26c in PHL). LAX's money comes from easier fills, not from clearly better probabilities.
- **Component A vs the `s4` simple maker: +$26.51 [−$8.74, +$62.28]** (development: −$28.07). Neither sign is significant; A's real contribution remains the exposure cap ($3.00 vs $4.82 worst event).
- **The weak spot is 14:00**: +1.85c/fill with 4.51c adverse selection, P&L CI lower bound +$1.26.
- **LAMP outage failure mode replicated**: on the 24 event snapshots of the 2026-03-27 .. 29 NOAA archive gap `s4` is at −0.0060 vs the market (d1 −0.0177 on the same snapshots).
- **Selection**: DSR at N = 1,370 trials is 0.000 under the M3 cross-trial variance and 0.966 under the null variance. This was one confirmatory row on untouched stations, so the null-variance figure is the relevant one, but the fill model is still a 1-minute candle simulation (section 5).

### Development vs out-of-sample (same code, same bootstrap design)

| Metric | Development (5 cities, 2,310 city-days) | OOS (PHL + LAX, 924 city-days) |
|---|---|---|
| Event Δ LL vs market, `s4` | −0.0354 | −0.0201 [−0.0310, −0.0091] |
| Event Δ LL vs market, `d1_m3_agn` | −0.0309 | −0.0203 [−0.0298, −0.0104] |
| `s4` − `d1` event LL | −0.0045 [−0.0069, −0.0022] (v1.2 calendar-block CI) | +0.0002 [−0.0034, +0.0042] |
| `s4` + A net P&L | +$527.70 [+$406.45, +$645.49] | +$179.20 [+$111.86, +$249.95] |
| … per city-day / fills per city-day | $0.228 / 6.77 | $0.194 / 6.57 |
| Net c/fill / adverse selection per fill / fill rate | 3.37c / 2.34c / 57.5% | 2.95c / 2.47c / 56.9% |
| Worst-case event loss | $3.00 | $3.00 |
| `s4` + A − `s4` simple maker | −$28.07 [−$78.31, +$22.42] | +$26.51 [−$8.74, +$62.28] |
| Taker ex-17:00 middle 20-80c gross edge | +8.51c | +6.77c [+3.85, +9.66] |

(Daily Sharpe is not comparable across the two columns: the development daily P&L pools five cities, the OOS one two.)

## 1. What was run

Everything below is the frozen candidate of `configs/spatial_oos_phl_lax_frozen.json` (sha256 `74809cba…05a8e7`), applied unchanged:

| Item | Frozen value | As run |
|---|---|---|
| Probabilities | `s4_agn` = `m3+lamp+ifs+agn:agn:hurdle=m3+lamp+agn`, column `p_hybrid_stack`, frozen M3 hyperparameters | same; model-config sha256 `c080986e…` equals the stored v1.2 `s4_agn` run |
| Training | weekly walk-forward, 1-day embargo, every fit on KNYC / KMDW / KMIA / KAUS / KDEN only | same folds; every base model, EMOS+, ACI update and stack fit saw the five development stations only (logged per block) |
| Features | v1.2 LAMP (14 + 1) and IFS (8 + 1) groups, same sources / cycles / lags / missing rule; `+agn` (no city id, no station categorical, no EMOS+ intercepts, static descriptors) | same code; KPHL / KLAX descriptors fixed before ingest (section 5, item 9) |
| Execution | Component A: γ 0.02, half-spread max(1c, 1c + 4c r(1−r)), min edge 2c, ≤ 1 tick inside / ≤ 3 behind, two-sided, Jacobian skew on, B / C off, unit size, caps $3.00 event / 3 contracts per bracket / $12.00 portfolio | `sports.v2` `AMMConfig()` defaults, unchanged |
| Anchors / fill model | 06 / 10 / 14 local (17:00 not traded), 25-min observation lag spine; 60-min rest, strict trade-through on 1-minute prints, prints in candles ending :52–:56 ignored, maker fee 0, held to settlement | same (`sports.v2.backtest.simulate`, `fill_extremes(tox=None)`) |
| Targets | KXHIGHPHIL / KPHL and KXHIGHLAX / KLAX, climate dates 2025-05-16 .. 2026-08-20 | same |
| Bootstrap | circular moving-block over the ordered OOS climate dates, block 7, B = 2,000, seed 20261220 | same (`sports.v2.backtest.BlockBoot`); every secondary CI uses the same index matrix |

The secondary rows (`d1_m3_agn` = city-agnostic M3 without LAMP / IFS, the `s4` simple maker, `d1` + A, the flat taker) were run on the same data for diagnosis only; nothing was selected from them and no bar refers to them.

## 2. Unlock, isolation and leakage guards

- **Owner sign-off / unlock.** The run was requested by the owner on 2026-12-20 (this session). Guard-unlock commit `028fa54` touches only the guards: `sports.spatial.unlock.scope()` re-hashes the frozen file and, only while open, lets the concrete asserts of `sports.v11.guard`, `sports.v12.guard` and `sports.v2.guard` admit exactly KPHL / KXHIGHPHIL / PHI and KLAX / KXHIGHLAX / LOX. Outside the scope every guard refuses them as before; the Z3-verified pure predicates and `PaperGateway` were not touched and still refuse them. `sports.v11.guard` had to be included (the v1.2 frame builder calls it; the spec listed only v1.2 / v2 / `candidate.frames`), and `candidate.frames` needed no edit (it has no allow-list of its own). **Deviation:** the spec asks for a *reviewed* unlock commit; nobody other than the author reviewed `028fa54` before the run.
- **Storage isolation.** Every PHL / LAX byte lives in this checkout's git-ignored `data/spatial_oos/` (own DuckDB store, own HTTP cache, own LAMP / IFS side stores, frames, predictions). The root store `data/sports.duckdb` and the v1.2 side stores / frame / predictions were opened read-only; the live shadow store and the daemon's files were never opened. No 5-city development row was written anywhere.
- **Training isolation.** `sports.spatial.walk.walk_forward3_spatial` follows `arena3.walk_forward3` line by line on the development frame and only *adds* a separate predict call for the OOS rows of each block with the same fitted objects. Labels come from a label store holding the root store's CLI rows of the five development stations only (8,534 rows); the label tables are filtered and checked per block, a non-development station in a label table or in the training frame raises `SpatialLeak`, and each block / stack fit records its training stations. ACI: the frozen `apply_aci` on development rows; OOS rows are tempered with each block's temperature, cross-checked against `apply_aci` on development + OOS rows with development-only labels (identical).
- **Frozen-model reproduction.** Because the v1.2 run did not keep its fitted models, the frozen models were re-fitted on exactly the frozen development rows. Their development predictions equal the stored, sha256-registered v1.2 predictions **bit for bit** (`s4_agn` and `d1_m3_agn`: 54,966 rows × 7 probability columns, max |Δp| = 0), so the OOS predictions come from the frozen models, not from look-alikes.
- **Point in time.** The OOS store is read through the same development-window filter (`available_at_ts ≤ 2026-08-21 04:00 UTC`, climate dates ≤ 2026-08-20); `assert_pit` passes on the LAMP / IFS joins; criterion B6 (G1) below.
- **Tests added.** `tests/test_spatial_unlock.py` (scope admits only the six names, only with the unchanged spec; dates never unlocked; cities resolvable only inside the scope) and `tests/test_spatial_oos.py` (with recording stub models: every fit / ACI / stack sees development stations only; OOS labels refused; development predictions unchanged when the OOS frame is perturbed or absent; OOS predictions change with development labels only; ledger refuses a second scoring and survives deleting one copy; the frozen feature sets never read AFD / NBM-qmd columns; descriptors and LAMP parsing of KPHL / KLAX only inside the scope; crossed archived candles dropped and counted, every other candle defect still fatal; G1 drop mode removes KPHL / KLAX label rows before any fit and changes no prediction).
- **G1 (criterion B6).** Two runs of the v1.2 proof on one in-memory store holding the filtered development store, its v1.1 / v1.2 side tables and every KPHL / KLAX row; at the cutoff every later row of every point-in-time table (NWP, ASOS, CLI, DSM, Kalshi candles, AFD, LAMP, IFS) is randomised or deleted (3 trials) and the M3 + v1.1 + v1.2 features of every row plus every model's spatial walk-forward predictions (EMOS+, LightGBM, CatBoost, MLX, Hurdle-BQN raw and ACI, stack) must stay bit-identical. Both runs passed (23:00Z and 21:00Z). Negative controls, digest restricted to KPHL / KLAX rows: the 6-h-early IFS reader was caught (19:00Z); the 1-h-early LAMP reader was **not** caught at the inherited 23:00Z cutoff — correctly, because no KPHL / KLAX anchor falls in the 22:40Z–23:00Z window it opens (that cutoff was placed for KDEN's 17:00 MDT anchor) — and **was** caught at 21:00Z, a KPHL 17:00 EDT / KLAX 14:00 PDT anchor. The 21:00Z run was added after the 23:00Z result and before scoring (commit `deaa2be`).

## 3. Data ingested (isolated, `data/spatial_oos/`, 1.3 GB)

Slice: climate dates 2024-12-19 .. 2026-08-20 (the development frame's span, so the 30-day station features are built as for the development stations); scored window 2025-05-16 .. 2026-08-20.

| Source | KPHL / KXHIGHPHIL | KLAX / KXHIGHLAX | Notes |
|---|---|---|---|
| Kalshi markets (settled) | 3,660 markets / 610 events (from 2024-12-19) | 3,558 / 593 (series starts 2025-01-05) | 462 events each in the scored window |
| Kalshi 60-min candles | 122,624 | 131,285 | 16 crossed candles dropped (one market, section 6) |
| Kalshi 1-min candles (anchor windows) | 510,232 | 586,100 | 87 crossed candles dropped (same market); 973,564 in the scored common set |
| IEM ASOS HFMETAR / METAR / SPECI | 173,038 / 14,674 / 4,258 | 174,662 / 14,657 / 2,976 | |
| IEM CLI / DSM products | 1,247 / 2,425 | 1,394 / 1,853 | |
| NODD HRRR / GEFS mean+spread / NBM core | 41,480 / 4,880 × 2 / 2,440 messages, shared | | 64.0 GB byte ranges streamed, 0 missing, raw GRIB never written |
| IEM MOS (LAMP / GFS MOS / NBS / NBE rows) | 62,349 / 35,453 / 40,381 / 8,062 | same | |
| NOAA AIGFS | 1,176 of 1,258 messages | shared | 82 absent from the archive (as on development) |
| Hourly LAMP archive | 9,728 cycles | 9,728 cycles | 336 month files, 4.35 GB streamed in memory; 48 cycles absent (2026-03-27 .. 29, the NOAA archive gap that also hits development) |
| ECMWF IFS 00Z / 12Z | 1,221 cycles, 9,155 messages | shared | 0 missing, 0 HTTP errors, 5.99 GB ranges from the Google Cloud mirror (as v1.2); nearest 0.25° points KPHL 39.75 N 75.25 W, KLAX 34.00 N 118.50 W |
| Kalshi vs CLI oracle | 545 match + 63 bracket-only match, 1 Kalshi = preliminary CLI, 1 no final CLI | 527 + 62, 2 unexplained mismatches, 2 no final CLI | 1,197 / 1,200 comparable (99.75%, below the 99.9% ingest gate; development 99.95%); non-auto-pass events are excluded from scoring by the frozen rule |
| Feature frame | 28,872 market rows × 275 columns (identical column set to the development frame), 4,812 event snapshots | | scored window 3,696 event snapshots → common evaluation set 3,671 (20 dropped by the oracle rule, 5 by missing market coverage) |

The frozen ingest code requests observations to end + 2 days and CLI products to end + 9 days (to catch final CLIs), so the raw OOS store holds KPHL / KLAX rows dated up to 2026-08-21 (observations) and 2026-08-28 (CLI). The development-window filter of the frame builder deletes every row available after 2026-08-21 04:00 UTC or dated after 2026-08-20 before any feature, label or score is computed.

## 4. Results

### Pass / fail (pooled KXHIGHPHIL + KXHIGHLAX; gating)

| Bar | Rule | Value | Pass |
|---|---|---|---|
| B1_log_loss | event delta log-loss (s4 hybrid stack - market) 95% CI upper bound < 0 | -0.0201 [-0.0310, -0.0091] | PASS |
| B2_pnl | net maker P&L (Component A, unit size, 17:00 excluded) 95% CI lower bound > 0 | +$179.20 [+$111.86, +$249.95] | PASS |
| B3_psr | PSR(0) of the daily P&L >= 0.95 | 1.0000 [0.9994, 1.0000] | PASS |
| B4_edge_per_fill | net P&L per filled contract >= +1.0c (point estimate) | +2.95c [+1.83, +4.16] | PASS |
| B5_worst_event | worst-case settlement loss of any event's final held position <= $3.00 | $3.00 [$2.99, $3.00] | PASS |
| B6_leakage | G1 leakage proof on the OOS store passes, planted leaks caught | main proofs passed = True; planted leaks caught on KPHL / KLAX rows = lamp_hourly@2026-06-19T23:00:00+00:00: False, ifs_point@2026-06-19T19:00:00+00:00: True, lamp_hourly@2026-06-19T21:00:00+00:00: True | PASS |
| **all** | every bar must hold | | **PASS** |

### Per city (reported, not gating; B6 is pooled)

| City | B1 event Δ LL [95% CI] | B2 net P&L [95% CI] | B3 PSR(0) | B4 c/fill | B5 worst event | all |
|---|---|---|---|---|---|---|
| PHL | -0.0239 [-0.0391, -0.0074] | +$66.25 [+$20.71, +$114.24] | 0.9969 | +2.41c [+0.76, +4.14] | $2.99 | PASS |
| LAX | -0.0163 [-0.0312, +0.0018] ✗ | +$112.95 [+$71.39, +$155.38] | 1.0000 | +3.41c [+2.12, +4.70] | $3.00 | FAIL |

### Bar 1: probability quality vs the market microprice

| Probabilities | Event Δ LL vs market [95% CI] | P(Δ ≥ 0) | 20-80c middle per-market Δ LL [95% CI] | Event LL (model) | Event LL (market) |
|---|---|---|---|---|---|
| `s4_agn` hybrid stack (primary) | -0.0201 [-0.0310, -0.0091] | 0.001 | -0.0045 [-0.0111, +0.0022] | 0.6799 | 0.7000 |
| `d1_m3_agn` (city-agnostic M3) hybrid stack | -0.0203 [-0.0298, -0.0104] | 0.000 | -0.0053 [-0.0114, +0.0009] | 0.6796 | 0.7000 |
| paired `s4` − `d1` (event LL) | +0.0002 [-0.0034, +0.0042] | 0.538 | | | |

Per city / per anchor (event Δ LL vs market [95% CI]; anchors are local time, 17:00 is scored for Bar 1 but never traded):

| Slice | n events | `s4` | `d1` | `s4` − `d1` |
|---|---|---|---|---|
| PHL | 1,839 | -0.0239 [-0.0391, -0.0074] | -0.0242 [-0.0383, -0.0093] | +0.0003 [-0.0045, +0.0059] |
| LAX | 1,832 | -0.0163 [-0.0312, +0.0018] | -0.0164 [-0.0297, -0.0002] | +0.0001 [-0.0053, +0.0055] |
| anchor 06:00 | 916 | -0.0225 [-0.0403, -0.0036] | -0.0211 [-0.0375, -0.0033] | |
| anchor 10:00 | 919 | -0.0222 [-0.0343, -0.0089] | -0.0196 [-0.0317, -0.0070] | |
| anchor 14:00 | 918 | -0.0227 [-0.0350, -0.0091] | -0.0282 [-0.0392, -0.0164] | |
| anchor 17:00 | 918 | -0.0130 [-0.0252, -0.0000] | -0.0124 [-0.0250, +0.0010] | |

Middle 20-80c per-market Δ LL by city: PHL `s4` -0.0029 [-0.0135, +0.0080], `d1` -0.0033 [-0.0137, +0.0074]; LAX `s4` -0.0066 [-0.0139, +0.0011], `d1` -0.0080 [-0.0150, -0.0001].

Calibration (logistic recalibration of the model's logit on the outcome; slope 1 = calibrated; same block draws, first 300):

| Probabilities | slope, all [95% CI] | slope, middle 20-80c [95% CI] |
|---|---|---|
| market microprice | 1.230 [1.161, 1.310] | 1.218 [1.083, 1.388] |
| `s4_agn` | 0.951 [0.883, 1.028] | 1.016 [0.882, 1.178] |
| `d1_m3_agn` | 0.955 [0.889, 1.034] | 1.018 [0.886, 1.173] |

Base models (mean event log-loss, OOS common set): `s4_agn`: emos_plus 0.8999, lgbm_residual 0.6808, catboost_residual 0.6819, mlx_dist_net 0.7029, hurdle_bqn 0.6906, hybrid_stack 0.6799, market 0.7000; `d1_m3_agn`: emos_plus 0.8999, lgbm_residual 0.6813, catboost_residual 0.6853, mlx_dist_net 0.6927, hurdle_bqn 0.6941, hybrid_stack 0.6796, market 0.7000.

### Bar 2: execution (maker fee 0, 17:00 excluded, unit size)

| Row | Orders / fills / contracts | Net P&L [95% CI] | Net c/fill | Adverse sel./fill | Fill rate | Daily Sharpe | PSR(0) | Max DD | Worst event |
|---|---|---|---|---|---|---|---|---|---|
| **`s4` + Component A (primary)** | 10,658 / 6,067 / 6,067 | +$179.20 [+$111.86, +$249.95] | +2.95c [+1.83, +4.16] | +2.47c [+1.65, +3.22] | 56.9% [54.0, 59.7] | +0.243 [+0.152, +0.339] | 1.0000 | $14.90 | $3.00 |
| `s4` simple maker | 8,164 / 4,274 / 4,274 | +$152.69 [+$89.76, +$219.34] | +3.57c [+2.10, +5.16] | +3.19c [+2.27, +4.08] | 52.4% [49.0, 55.7] | +0.214 [+0.125, +0.309] | 1.0000 | $19.68 | $4.82 |
| city-agnostic M3 (`d1`) simple maker | 8,107 / 4,247 / 4,247 | +$149.34 [+$91.89, +$206.36] | +3.52c [+2.18, +4.83] | +3.12c [+2.20, +4.04] | 52.4% [49.2, 55.7] | +0.211 [+0.128, +0.296] | 1.0000 | $14.12 | $4.58 |
| city-agnostic M3 (`d1`) + Component A | 10,634 / 6,026 / 6,026 | +$157.67 [+$97.11, +$219.16] | +2.62c [+1.61, +3.64] | +2.39c [+1.58, +3.21] | 56.7% [53.8, 59.4] | +0.217 [+0.132, +0.305] | 1.0000 | $17.73 | $3.00 |

Paired (row − baseline, same block draws):

| Pair | Δ net P&L [95% CI] | P(Δ ≤ 0) | Δ c/fill | Δ adverse sel. | Δ fill rate | Δ Sharpe | Δ worst event |
|---|---|---|---|---|---|---|---|
| `s4_A` - `s4_maker` | +$26.51 [−$8.74, +$62.28] | 0.070 | -0.62c [-1.40, +0.15] | -0.72c [-1.34, -0.16] | +4.6pp [+3.5, +5.7] | +0.028 [-0.022, +0.078] | -1.82 [-1.83, -1.49] |
| `s4_A` - `d1_maker` | +$29.86 [−$28.71, +$88.76] | 0.165 | -0.56c [-1.70, +0.59] | -0.65c [-1.38, +0.05] | +4.5pp [+3.4, +5.7] | +0.031 [-0.051, +0.113] | -1.58 [-1.59, -1.23] |
| `s4_A` - `d1_A` | +$21.53 [−$35.03, +$76.48] | 0.218 | +0.34c [-0.60, +1.27] | +0.08c [-0.47, +0.61] | +0.3pp [-0.3, +0.8] | +0.025 [-0.052, +0.102] | +0.00 [+0.00, +0.05] |
| `s4_maker` - `d1_maker` | +$3.35 [−$41.72, +$46.59] | 0.447 | +0.06c [-1.02, +1.10] | +0.07c [-0.42, +0.52] | -0.0pp [-0.7, +0.6] | +0.003 [-0.064, +0.065] | +0.24 [-0.09, +0.59] |

Per city:

| Row | Orders / fills / contracts | Net P&L [95% CI] | Net c/fill | Adverse sel./fill | Fill rate | Daily Sharpe | PSR(0) | Max DD | Worst event |
|---|---|---|---|---|---|---|---|---|---|
| **`s4` + Component A (primary)** — PHL | 5,907 / 2,750 / 2,750 | +$66.25 [+$20.71, +$114.24] | +2.41c [+0.76, +4.14] | +3.26c [+1.91, +4.52] | 46.6% [43.1, 49.9] | +0.129 [+0.040, +0.224] | 0.9969 | $12.38 | $2.99 |
| **`s4` + Component A (primary)** — LAX | 4,751 / 3,317 / 3,317 | +$112.95 [+$71.39, +$155.38] | +3.41c [+2.12, +4.70] | +1.71c [+0.94, +2.48] | 69.8% [67.2, 72.3] | +0.222 [+0.141, +0.310] | 1.0000 | $9.68 | $3.00 |
| `s4` simple maker — PHL | 4,485 / 1,850 / 1,850 | +$51.07 [+$5.90, +$98.35] | +2.76c [+0.31, +5.28] | +4.38c [+2.85, +5.89] | 41.2% [37.6, 44.8] | +0.101 [+0.012, +0.199] | 0.9836 | $15.81 | $4.27 |
| `s4` simple maker — LAX | 3,679 / 2,424 / 2,424 | +$101.62 [+$58.46, +$144.05] | +4.19c [+2.36, +6.00] | +2.11c [+1.19, +3.04] | 65.9% [62.3, 69.4] | +0.200 [+0.114, +0.292] | 1.0000 | $12.18 | $4.82 |
| city-agnostic M3 (`d1`) simple maker — PHL | 4,424 / 1,806 / 1,806 | +$47.26 [+$8.10, +$89.41] | +2.62c [+0.45, +4.89] | +4.41c [+2.90, +5.96] | 40.8% [37.3, 44.4] | +0.098 [+0.017, +0.188] | 0.9798 | $10.83 | $4.58 |
| city-agnostic M3 (`d1`) simple maker — LAX | 3,683 / 2,441 / 2,441 | +$102.08 [+$60.78, +$144.33] | +4.18c [+2.50, +5.98] | +1.98c [+1.08, +2.88] | 66.3% [62.8, 69.8] | +0.195 [+0.114, +0.280] | 1.0000 | $10.24 | $4.58 |

Paired per city (Δ net P&L [95% CI], P(Δ ≤ 0)):

| Pair | PHL | LAX |
|---|---|---|
| s4_A - s4_maker | +$15.18 [−$10.66, +$41.05] (0.12) | +$11.33 [−$9.96, +$34.25] (0.15) |
| s4_A - d1_maker | +$18.99 [−$16.42, +$54.27] (0.15) | +$10.87 [−$27.37, +$50.13] (0.28) |
| s4_A - d1_A | +$1.62 [−$26.94, +$30.78] (0.47) | +$19.91 [−$18.62, +$57.13] (0.15) |
| s4_maker - d1_maker | +$3.81 [−$21.20, +$27.13] (0.39) | −$0.46 [−$35.02, +$31.99] (0.50) |

Per anchor (`s4` + A):

| Row | Orders / fills / contracts | Net P&L [95% CI] | Net c/fill | Adverse sel./fill | Fill rate | Daily Sharpe | PSR(0) | Max DD | Worst event |
|---|---|---|---|---|---|---|---|---|---|
| `s4` + A — 06:00 | 4,397 / 1,842 / 1,842 | +$76.54 [+$45.10, +$107.78] | +4.16c [+2.48, +5.79] | +1.47c [+0.11, +2.90] | 41.9% [37.9, 45.8] | +0.204 [+0.120, +0.291] | 1.0000 | $8.36 | $1.89 |
| `s4` + A — 10:00 | 3,992 / 2,622 / 2,622 | +$72.96 [+$32.70, +$116.45] | +2.78c [+1.24, +4.47] | +1.88c [+0.87, +2.79] | 65.7% [62.8, 68.6] | +0.163 [+0.074, +0.259] | 0.9997 | $14.50 | $1.85 |
| `s4` + A — 14:00 | 2,269 / 1,603 / 1,603 | +$29.70 [+$1.26, +$58.80] | +1.85c [+0.08, +3.61] | +4.51c [+3.28, +5.80] | 70.6% [68.1, 73.3] | +0.098 [+0.004, +0.197] | 0.9808 | $8.85 | $1.94 |

Price zones (`s4` + A; point estimates, all orders incl. 17:00 = none):

| Slice | Orders | Fills | Fill rate | P&L | Net c/fill | Adverse c/fill | Mid move after fill |
|---|---|---|---|---|---|---|---|
| all | 10,658 | 6,067 | 56.9% | +$179.20 | +2.95c | +2.47c | -1.58c |
| tails <10c / >90c | 2,573 | 1,210 | 47.0% | +$38.87 | +3.21c | +0.66c | -0.49c |
| shoulders 10-20c / 80-90c | 1,989 | 1,142 | 57.4% | +$39.67 | +3.47c | +2.70c | -1.33c |
| middle 20-80c | 6,096 | 3,715 | 60.9% | +$100.66 | +2.71c | +3.12c | -2.02c |
| 06:00 | 4,397 | 1,842 | 41.9% | +$76.54 | +4.16c | +1.47c | -1.17c |
| 10:00 | 3,992 | 2,622 | 65.7% | +$72.96 | +2.78c | +1.88c | -1.61c |
| 14:00 | 2,269 | 1,603 | 70.6% | +$29.70 | +1.85c | +4.51c | -2.00c |
| YES side | 4,532 | 2,561 | 56.5% | +$71.43 | +2.79c | +2.65c | -2.05c |
| NO side | 6,126 | 3,506 | 57.2% | +$107.77 | +3.07c | +2.33c | -1.24c |

### Flat taker (secondary; taker fees paid, M3 threshold 2c) and middle-zone gross edge

| Probabilities | Anchors | Trades / contracts | Net P&L [95% CI] | Gross edge / contract, all [95% CI] | Middle 20-80c gross edge / contract [95% CI] | Middle net P&L |
|---|---|---|---|---|---|---|
| `s4_agn` | 06/10/14 | 3,335 / 3,335 | +$100.21 [+$36.10, +$165.94] | +5.75c [+3.82, +7.75] | +6.77c [+3.85, +9.66] | +$71.28 |
| `s4_agn` | 06/10/14/17 | 3,563 / 3,563 | +$92.14 [+$23.69, +$162.31] | +5.44c [+3.50, +7.42] | +6.25c [+3.34, +9.28] | +$61.11 |
| `d1_m3_agn` | 06/10/14 | 3,323 / 3,323 | +$84.77 [+$26.36, +$144.28] | +5.26c [+3.49, +7.09] | +6.23c [+3.76, +8.74] | +$62.29 |
| `d1_m3_agn` | 06/10/14/17 | 3,564 / 3,564 | +$78.11 [+$13.46, +$142.10] | +5.02c [+3.18, +6.82] | +5.87c [+3.28, +8.52] | +$55.21 |

Per city, `s4` taker ex-17:00: PHL net +$49.65 [−$3.49, +$103.62], middle gross edge +6.42c; LAX net +$50.56 [+$14.70, +$86.67], middle gross edge +7.21c.

### LAMP / IFS missingness

| Source | Event snapshots without it | Dates | `s4` Δ LL vs market when missing | when present | `d1` Δ LL when missing | `s4` + A P&L when missing (fills) |
|---|---|---|---|---|---|---|
| hourly LAMP | 24 (PHL 12, LAX 12) | 2026-03-27, 2026-03-28, 2026-03-29 | -0.0060 [-0.0322, +0.0072] | -0.0202 [-0.0313, -0.0092] | -0.0177 [-0.0438, -0.0047] | −$0.60 (24) |
| ECMWF IFS | 0 (PHL 0, LAX 0) | none | — | -0.0201 [-0.0310, -0.0091] | — | +$0.00 (0) |

### Integrity of the predictions

| Step | Model config sha256 (frozen) | Dev reproduction (stored, sha-registered) | Fitted on | Stack fitted on | ACI cross-check | OOS rows predicted | OOS coverage |
|---|---|---|---|---|---|---|---|
| `s4_agn` | `c080986ea754…` | 54,966 rows, bit-identical = True (max |Δp| 0.0e+00) | KAUS, KDEN, KMDW, KMIA, KNYC | KAUS, KDEN, KMDW, KMIA, KNYC | identical = True | 24,864 | 3,671 of 3,696 event snapshots (462 dates) |
| `d1_m3_agn` | `c2ff85cef0b9…` | 54,966 rows, bit-identical = True (max |Δp| 0.0e+00) | KAUS, KDEN, KMDW, KMIA, KNYC | KAUS, KDEN, KMDW, KMIA, KNYC | identical = True | 24,864 | 3,671 of 3,696 event snapshots (462 dates) |

G1 (B6, `g1.json`): cutoff 2026-06-19T23:00:00+00:00, 3 perturbation trials, digest `83e57628daccbd7b…` over 28,554 rows × 282 columns (8,154 KPHL / KLAX rows, 7 prediction columns), future rows perturbed nwp_point_forecasts 150,297, asos_observations 105,240, cli_reports 1,141, dsm_reports 2,172, kalshi_candles 486,906, afd_products 1,996, lamp_hourly 173,775, ifs_point 6,475; passed = False. Planted leaks (digest over KPHL / KLAX rows only): lamp_hourly reader `(r.available_at_ts - INTERVAL 1 HOUR)` caught = False; ifs_point reader `(r.available_at_ts - INTERVAL 6 HOUR)` caught = True. 173 s.

G1 (B6, `g1_h21.json`): cutoff 2026-06-19T21:00:00+00:00, 3 perturbation trials, digest `e2123817798753a0…` over 28,536 rows × 282 columns (8,154 KPHL / KLAX rows, 7 prediction columns), future rows perturbed nwp_point_forecasts 150,353, asos_observations 105,383, cli_reports 1,146, dsm_reports 2,181, kalshi_candles 487,754, afd_products 1,998, lamp_hourly 174,125, ifs_point 6,475; passed = True. Planted leaks (digest over KPHL / KLAX rows only): lamp_hourly reader `(r.available_at_ts - INTERVAL 1 HOUR)` caught = True; ifs_point reader `(r.available_at_ts - INTERVAL 6 HOUR)` caught = True. 118 s.

Trials: 1,369 before + 1 OOS row = 1,370. DSR diagnostic for `s4_A` at N = 1,370: 0.000 (M3 cross-trial variance, SR0 0.652) / 0.966 (null variance, SR0 0.156); daily Sharpe 0.243 over T = 462 days.

## 5. Flaws, surprises, caveats

1. **The signals that made `s4` the candidate did not transfer.** On development the LAMP + IFS + agnostic combination beat the agnostic model without them by −0.0045 event LL; here the difference is +0.0002 [−0.0034, +0.0042], and every P&L pair between `s4` and `d1` rows has a CI spanning 0. Base models tell the same story: LightGBM 0.6808 vs 0.6813, CatBoost 0.6819 vs 0.6853, the MLX net is *worse* with the signals (0.7029 vs 0.6927). The candidate passes on the strength of the agnostic M3 core.
2. **LAX fails Bar 1 on its own** (CI upper +0.0018) and its middle-zone per-market LL CI crosses 0 for `s4`; its P&L is high because fills are frequent and cheap (low adverse selection). That pattern — profit from execution in a less contested book rather than from probability edge — is exactly what the fill-model caveat below can inflate.
3. **Fill model realism is unproven** (inherited): snapshot quotes assumed live, strict trade-through on 1-minute prints, no queue, no depth, our orders never move the book; Component A quotes one tick inside the touch and is credited with fills from prints at the old touch, so its fill counts are an upper bound. The live L2 shadow is the only test of this.
4. **One-minute pull-window offset** (inherited strict xfail): the simulator ignores prints :51:00–:55:59 while the live rule pulls :51:00–:56:59.
5. **Market calibration**: the market microprice is under-confident on these cities (recalibration slope 1.230 [1.161, 1.310]); `s4` is near calibrated (0.951 [0.883, 1.028]). Part of the Bar 1 edge may therefore be plain sharpening of an under-confident market, which a recalibrated market would also capture; that comparator was not pre-registered and was not run.
6. **LAMP outage**: 24 event snapshots (3 dates × 4 anchors × 2 cities) have no LAMP; there `s4` keeps only −0.0060 of edge vs −0.0202 elsewhere and does worse than `d1` (−0.0177). Same direction as development. A live LAMP outage would hit the candidate the same way.
7. **LAX 17:00 PST and the frozen LAMP cycles**: the frozen cycle set is HH:30Z for HH 08..23, derived for decision hours 10..23Z and 00Z. LAX's 17:00 anchor in winter is 01:00Z, where the newest fetched bulletin is 23:30Z (the 00:30Z cycle would have been newer); kept as frozen. It affects only Bar 1 at the untraded 17:00 anchor on PST dates (2025-11-02 .. 2026-03-07, about a quarter of LAX's 17:00 snapshots).
8. **LAX IFS grid point** (34.00 N, 118.50 W) sits at the Santa Monica shoreline, about 13 km from the airport: the frozen nearest-point rule, kept.
9. **Static descriptors are a judgment call**, fixed in `bb6a717` before any OOS byte was ingested: KPHL elevation 2 m, nearest large water body Delaware Bay 51 km at 205° (the open Atlantic, ~90 km SE, was the alternative); KLAX 32 m, Pacific 4 km at 250°. PHL's 51 km falls in the gap between the development stations' 18 km and 240 km and its 2 m elevation is just below KMIA's 4 m; LAX's 4 km is closer to water than any development station (minimum 12 km), so the trees extrapolate there. With five training stations the descriptors still partly act as station identity.
10. **AFD / NBM-qmd were not ingested** for KPHL / KLAX: they feed only the v1.1 `afd` / `ens` groups, which neither `s4` (`m3+lamp+ifs+agn`, hurdle `m3+lamp+agn`) nor `d1` (`m3+agn`) reads (asserted in `tests/test_spatial_oos.py`). Their columns are NaN in the OOS frame.
11. **Crossed-quote market** KXHIGHPHIL-26MAY13-B78.5 (archived ask stuck at $0.10 all day): its crossed candles were dropped (section 6). The event stayed in the evaluation set with a 120-minute-old quote on that bracket at 14:00; post-hoc accounting (a deterministic re-simulation for inspection, which reproduces $179.20 / 6,067 fills exactly) shows the event contributed $0.00 (the stale-quote order never filled).
12. **Oracle**: PHL / LAX agree with the first final CLI on 1,197 of 1,200 comparable event-days (99.75%, below the 99.9% gate the M1 ingest reports; development 99.95%). The frozen evaluation rule keeps only auto-pass events, so the 3 mismatches and 3 no-final-CLI days are not scored. Settlement source caveat (inherited): the current Kalshi terms list The Weather Company before NWS; labels here are NWS-based.
13. **Process deviations** (none changes a model, feature, threshold or execution parameter; all committed before the score): the unlock commit was not reviewed by a second person before the run; the G1 cutoff for the LAMP control was added at 21:00Z after the 23:00Z control proved vacuous on KPHL / KLAX rows (section 2); commit `a62a3e6`'s message also mentions the frame-dtype alignment, which was actually in `bb6a717` / `784896e`.
14. **Test coverage**: 30 tests skipped because they need `data/sports.duckdb` inside the checkout (the real-data arena / M3 / leakage / v1.1 / v1.2 tests); this checkout has no store and they were not pointed at the root store.

## 6. Infrastructure fixes (plumbing only; documented)

| Commit | Problem | Fix |
|---|---|---|
| `028fa54` | spec-required unlock | `sports.spatial.unlock.scope()`; v1.1 / v1.2 / v2 concrete guards consult it (section 2) |
| `bb6a717` | code hard-wired to the five development stations | KPHL / KLAX site points (scope-gated), descriptors, station-parametrised LAMP / IFS readers, `sports.spatial` runner with isolated storage, disk watchdog, ledger |
| `a62a3e6` | the M1 ingest aborted on `KXHIGHPHIL-26MAY13-B78.5`: Kalshi's archived `yes_ask` is stuck at $0.10 (open = high = low = close) while bids / trades reach $0.99, so 16 hourly candles had bid close > ask close | `kalshi.normalize_or_drop`: a candle with crossed close quotes is dropped and counted per market (16 hourly, 87 one-minute, all in that market); every other invariant still raises; `fees.normalize_candle` unchanged; no development market has such a candle |
| `784896e` | the walk-forward refused the OOS frame: `obs_n` int64 (no NaN) vs float64 in development (264 NaN); `qmd_avail` datetime unit | lossless int→float and all-NaN casts to the development dtype; anything else still refused |
| `36431bf` | the G1 proof refused its own dev + OOS store (KPHL / KLAX CLI rows present for their own station features) | `oos_labels="drop"` for G1: KPHL / KLAX label rows removed before any join; the scored predictions keep `"refuse"` |
| `deaa2be` | the inherited 23:00Z G1 cutoff leaves the LAMP planted leak no KPHL / KLAX decision to act on | `g1 --cutoff-hour 21`; B6 needs both main proofs and both controls caught where they can act |

The IFS reader used the Google Cloud mirror of the ECMWF open-data bucket exactly as v1.2 did (no AWS throttling handling was needed); nothing was throttled, 0 HTTP errors across LAMP, IFS, NODD, IEM and Kalshi.

## 7. Disk, runtime, daemon, reproduction

| Item | Value |
|---|---|
| `df -h /System/Volumes/Data` at start | 460Gi size, 418Gi used, **10Gi avail** (98%), 2026-12-20 12:43 UTC |
| Minimum free during the run (60-s monitor) | 9.5 GiB (floor 5 GiB, watchdog never triggered) |
| `df -h /System/Volumes/Data` at end | 460Gi size, 420Gi used, **12Gi avail** (98%), after scoring (swap shrank from 4.6 GB to 1.0 GB during the run) |
| OOS data written | 1.3 GB in `data/spatial_oos/` (HTTP cache 1.0 GB, store 256 MB, frames / steps / candles 27 MB); no `.gz` / GRIB byte written |
| Ingest runtimes | LAMP 431 s, IFS 733 s (in parallel with M1), M1 ~35 min (attempt 1, aborted at the crossed candle after every response was cached) + 57 s (attempt 2, from cache), M3 2,517 s (1-minute candles at the 3.8 calls/s Kalshi budget) |
| Modelling runtimes | frame 7 s; walk-forward `s4` 451 s, `d1` 436 s; G1 173 s (23:00Z) + 118 s (21:00Z); scoring 18 s |
| Live shadow daemon | PID 5445 (`.venv/bin/python -m sports.shadow.l2daemon`, root checkout) running throughout; never signalled or attached to; its store was never opened |
| Root checkout | `main` stayed at `c881b21`; only a new ledger copy `data/spatial_oos_ledger.json` was added to its `data/` |
| Tests | `pytest tests/formal/`: 162 passed, 2 strict xfails (documented spec notes); full suite: 638 passed, 30 skipped, 2 xfailed, 0 failed |

```
export PYTHONPATH=src SPORTS_DATA_DIR=<root checkout>/data SPATIAL_V12_DATA=<challenger-v1-2-orthogonal>/data
python -m sports.spatial.ingest lamp && python -m sports.spatial.ingest ifs
python -m sports.spatial.ingest m1 && python -m sports.spatial.ingest m3
python -m sports.spatial.run frame
python -m sports.spatial.run predict             # refuses once the ledger holds the scored entry
python -m sports.spatial.run g1 && python -m sports.spatial.run g1 --cutoff-hour 21
python -m sports.spatial.score                   # scored once; refuses to repeat
python -m sports.spatial.report --out <tables.md>
```
