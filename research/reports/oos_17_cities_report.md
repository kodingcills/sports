# 17-city spatial out-of-sample test of city-agnostic M3 + Component A (one shot)

Branch `spatial-oos-17-cities`. Pre-registration `research/specs/oos_17_cities_spec.md` + `configs/spatial_oos_17_cities_frozen.json` (commit `03aaa04`, sha256 `a46008d7…` / `e084f23c…`, pushed before any byte of the 17 cities existed). Unlock + ingest plumbing `86550af`; runner / scorer / tests `ee24b2f`, `dee34b8`. **Scored exactly once** on 2026-12-20 21:19:30 UTC at `dee34b8` by `python -m sports.spatial17.score`; ledger entries in `data/spatial_oos17/spatial_oos17_ledger.json` and the root checkout's `data/spatial_oos17_ledger.json` (result sha256 `db807d06…`, committed unmodified as `research/reports/oos_17_cities_results.json` in `939c5fa`); `score` refuses to run again. A taker-attribution bug found after scoring is corrected by a ledgered erratum (`5352779`, `research/reports/oos_17_cities_taker_erratum.json`); it changes no bar (section 4).

Scope: 17 unseen `KXHIGHT*` series / ASOS stations, climate dates **2026-08-21 .. 2026-12-18** (120 dates, 2,023 city-days), 7,868 event snapshots in the common evaluation set (47,208 market snapshots). Model: the live challenger's frozen artifact (trained on KNYC / KMDW / KMIA / KAUS / KDEN, climate dates ≤ 2026-08-19), applied with no refit. GET requests only; free public data only (Kalshi public API, IEM, NOAA NODD, NWS).

## Verdict

**FAIL. The probability edge transfers to all 17 cities. The money does not: no execution makes money on this tape.**

| Bar | Result |
|---|---|
| B1 event Δ log-loss vs market microprice | **−0.0223 [−0.0344, −0.0115]**, PASS |
| B2 flat 1-contract taker (fees + half-spread paid) | **−$46.60 [−$123.61, +$31.89]**, ROI −1.4% [−4.1%, +1.0%]: FAIL |
| B3 d1 + Component A maker | **−$121.55 [−$223.27, −$24.82]**, ROI −2.3% [−4.3%, −0.4%]; worst event $3.00 (cap held): FAIL |
| L leakage gate | artifact by sha256, development-only training, OOS-only store, two fits bit-identical, G1 at 20:00Z and 22:00Z with both planted leaks caught: PASS |
| H4 coastal weakness is systematic | Coastal − Inland Δ LL +0.0023 [−0.0080, +0.0129]: NOT CONFIRMED |
| H4b Pacific marine-layer weakness | Pacific coastal Δ LL −0.0173 [−0.0410, +0.0072]: CONFIRMED (no significant edge) |
| H5 forecasting alpha beyond spread capture | (d1 + A) − (mid + A) +$107.95 [−$3.43, +$220.53], P(Δ ≤ 0) 0.031: NOT CONFIRMED |
| H6 14:00 toxicity cliff | adverse selection 14:00 − 06:00 +5.49c [+3.63, +7.36], 14:00 − 10:00 +4.14c [+2.87, +5.40]: CONFIRMED |

Blunt reading:

- **The forecast generalises.** The edge is −0.0223 over 17 cities it never saw, at least as large as PHL / LAX (−0.0203), and on dates strictly later than every training label. It is significant at every anchor except 06:00, in each of the three regimes, and in 7 of 17 cities on their own (KDFW, KEWR, KHOU, KLAS, KOKC, KSAT, KTTN). The model is calibrated (slope 0.984), the market under-confident (1.201).
- **The forecast is not worth the cost of trading it.** The taker earns +2.25c per contract gross of the mid (+$109.69 [+$22.14, +$194.44], positive at 95%), then pays 1.48c of half-spread and 1.72c of whole-cent fees: −0.95c net. In the tradeable middle 20–80c the per-market edge is not significant (−0.0037 [−0.0099, +0.0025]). Most of the log-loss gain is sharpening tails the market under-prices, which a flat taker cannot harvest after costs.
- **Passive quoting is adversely selected here: 6.90c per fill, against 2.39c on PHL / LAX.** That is more than three times Component A's 2c minimum edge. The zero-weather mid + Component A dummy loses −$229.50 [−$301.33, −$151.97]. The model's information recovers about half of that (+$107.95, CI just touching 0) but not enough to make the book positive. Spread capture alone is a losing business on this tape, and the forecast does not rescue it.
- **14:00 is where it breaks, as on PHL / LAX.** Maker P&L is +$3.00 at 06:00, −$45.43 at 10:00 and −$79.12 at 14:00. Adverse selection runs 4.7c, 6.1c, 10.2c. The model's edge also grows through the day (Δ LL −0.0125 at 06:00 to −0.0320 at 17:00): it is most informative exactly when the book is most toxic. At 14:00 the model beats the dummy significantly (+$44.65 [+$7.56, +$82.65]), but both lose.
- **LAX was not a general coastal weakness; it looks like a Pacific one.** Atlantic / Gulf coastal cities have the strongest edge of any group (−0.0263). The three Pacific marine-layer stations have none that is significant (KSEA +0.0012, KSFO −0.0099, KSAN −0.0474 with a CI through 0). The "Mountain" pair is the weakest inland-type group (−0.0121; KPHX alone −0.0057, not significant).
- **The four thin, late-listed series are a trap.** KXHIGHTEWR / KXHIGHTTTN / KXHIGHTSAN / KXHIGHTSDF have the largest model edges (−0.033 to −0.072) and the worst fills: 17.3c, 22.4c, 12.1c and 8.2c of adverse selection per fill. Their books are thin and stale; the prints that cross a resting quote are informed.
- **Component A did worse than the plain M3 maker** (−$75.31 [−$137.56, −$13.48]). Quoting a tick inside buys 3.7 pp more fills, and they are toxic ones. The plain maker has no exposure cap, though, and its worst event was $5.19. The literal single 17-city book with a shared $12.00 cap loses less (−$71.97) only because the cap binds and it trades half as much.
- Nothing here can be re-run or re-tuned on this window: the 17 cities' 2026-08-21 .. 2026-12-18 tape is now consumed (ledger). Trials: the spec froze 1,370 before + 1; a concurrent branch (`feat-defensive-pull-and-portfolio-risk`) added 20 development trials shortly before this score, so the project-wide count is now **1,391**.

### Against PHL / LAX (same frozen model family; PHL / LAX used the v1.2 walk-forward on 2025-05-16 .. 2026-08-20)

| Metric | PHL + LAX (`d1_m3_agn` rows, secondary there) | 17 cities (this test) |
|---|---|---|
| City-days / event snapshots | 924 / 3,671 | 2,023 / 7,868 |
| Event Δ LL vs market | −0.0203 [−0.0298, −0.0104] | −0.0223 [−0.0344, −0.0115] |
| d1 + Component A net P&L | +$157.67 [+$97.11, +$219.16] | −$121.55 [−$223.27, −$24.82] |
| … fills / net c per fill / adverse sel. per fill / fill rate | 6,026 / +2.62c / 2.39c / 56.7% | 9,746 / −1.25c / 6.90c / 45.7% |
| d1 flat taker 06/10/14 | +$84.77 [+$26.36, +$144.28] | −$46.60 [−$123.61, +$31.89] |
| d1 simple maker | +$149.34 [+$91.89, +$206.36] | −$46.24 [−$128.11, +$40.96] |
| Worst event, Component A | $3.00 | $3.00 |

Place and period are confounded: PHL / LAX covered May 2025 – Aug 2026, this test covers Aug – Dec 2026 only (section 5).

## Six-part summary

1. **Which test completed.** The pre-registered, one-shot 17-city spatial (and temporal) out-of-sample test of the live challenger, city-agnostic M3 (`d1_m3_agn`) + Component A, scored once on 2026-12-20 at `dee34b8`.
2. **What it tested.** Whether the frozen production model, with zero retuning, no city-specific parameter and no label later than 2026-08-19, beats the Kalshi microprice (B1). Whether that edge pays as a flat taker after half-spread and whole-cent fees (B2), and as a capped Component A maker (B3). Where it works (B4 regimes / cities). How much of the maker P&L is forecasting rather than spread capture (B5 dummy). Whether the 14:00 toxicity cliff replicates (B6). All with a leakage gate.
3. **Exact results.** In the Verdict table above and in section 3 (pooled, per regime, per city, dummy ablation, time of day).
4. **Capital and profitability.** In section 3, *Capital and ROI*. Every row lost money; the maker lost 2.3% of $5,364.55 staked.
5. **Unanswered questions.** Section 5.
6. **What remains.** Section 6.

## 1. What was run (frozen, unchanged)

| Item | Frozen value (spec `03aaa04`) | As run |
|---|---|---|
| Probabilities | `m3_agn_hybrid_stack` (v1.2 step `d1_m3_agn`, `m3+agn`, model config `c2ff85ce…`), column `p_hybrid_stack` | the live challenger's artifact, copied read-only; `train.parquet` `eafc5d24…`, `stack.pkl` `b36bbe97…` (= frozen); trained on KNYC / KMDW / KMIA / KAUS / KDEN, climate dates ≤ 2026-08-19; ACI τ 1.04077 |
| Inference | `agn_runtime.LiveAgnStack` (the daemon's class): base models refitted once from `train.parquet`, frozen stack weights and τ | same; two independent fits, OOS predictions bit-identical |
| Features | `agn_runtime.agn_features` (M3 + v1.1), fixed 06 / 10 / 14 / 17 local anchors, 25-min observation lag | same code on the isolated batch store |
| Execution | Component A: γ 0.02, half-spread max(1c, 1c + 4c r(1−r)), min edge 2c, ≤ 1 tick inside / ≤ 3 behind, two-sided, Jacobian skew on, simplex skew / router / toxicity off, unit size, $3.00 event / 3 per bracket side / $12.00 date caps, one book per city | `sports.v2` `AMMConfig()` through `amm_config({"A"})`, asserted equal to the frozen values and to `configs/m3_agn_compA_shadow.json` |
| Fill model | 60-min rest, strict trade-through on 1-minute prints, prints in candles ending :52–:56 ignored, maker fee 0, held to settlement | `sports.v2.backtest.simulate` + `fill_extremes(tox=None)` |
| Taker (B2) | flat 1 contract, YES at ask if p − ask ≥ 2c else NO at 1 − bid if bid − p ≥ 2c, whole-cent taker fee, 06 / 10 / 14 | `v11.score.taker` |
| Dummy (B5) | p = bracket mid where two-sided and fresh, else `p_market`; identical per-city Component A books | `spatial17.score.dummy_frame` |
| Window | climate dates 2026-08-21 .. 2026-12-18; weather from 2026-07-15 | same |
| Bootstrap | circular moving-block over the ordered scored dates, block 7, B = 2,000, seed 20261220 | `sports.v2.backtest.BlockBoot`, one index matrix for every statistic |

## 2. Isolation and the leakage gate

- **Unlock**: `sports.spatial.unlock.scope17()` re-hashes both frozen files and only then admits exactly the 17 stations / series to the development guards. Outside it they are refused, PHL / LAX stay refused inside it, dates are never unlocked, and the Z3-verified pure predicates and `PaperGateway` are untouched (`tests/test_spatial17.py`). The OOS rows never pass a research date guard: they use the live challenger's feature path (`agn_features`, whose only skipped step is that guard) and the run asserts its own window.
- **Storage**: every byte of the 17 cities lives in this checkout's git-ignored `data/spatial_oos17/`. The store holds only the 17 stations / series, with Kalshi climate dates 2026-08-21 .. 2026-12-18 (asserted on every load). The root research store was never opened; the challenger's model directory was only read; neither shadow store was opened.
- **Model**: the artifact is accepted only with the frozen sha256 values, development-only training stations and `train_end` ≤ 2026-08-19. Nothing is fitted on an OOS row: the base models are refitted from the frozen development `train.parquet`, while stack weights and ACI τ are loaded. Two independent fits gave bit-identical OOS predictions on all 48,552 rows.
- **G1** (future perturbation on the OOS store): at 2026-11-10 20:00Z (14:00 CST anchors of KDFW / KHOU / KMSP / KMSY / KOKC / KSAT) and 22:00Z (14:00 PST and 17:00 EST anchors of 10 stations), every row available after the cutoff in `nwp_point_forecasts`, `asos_observations`, `cli_reports`, `dsm_reports` and `kalshi_candles` was randomised or deleted in 3 trials. The features and frozen predictions of the 136 event snapshots (all 17 stations) of the two days up to the cutoff stayed bit-identical. Both planted leaks were caught at both cutoffs: ASOS read 1 h early, NWP read 6 h early.

## 3. Results

*Flat-taker cells (B2, taker columns and rows) are the erratum's corrected values (`oos_17_cities_taker_erratum.json`); every other cell is the scored result as ledgered. Bars as scored {'B1_log_loss': True, 'B2_taker': False, 'B3_maker': False, 'L_leakage': True}, corrected {'B1_log_loss': True, 'B2_taker': False, 'B3_maker': False, 'L_leakage': True}.*

### Pass / fail (pooled over the 17 cities; gating)

| Bar | Rule | Value | Result |
|---|---|---|---|
| B1_log_loss | pooled event delta log-loss (d1 hybrid stack - market microprice) 95% CI upper < 0 | -0.0223 [-0.0344, -0.0115] | **PASS** |
| B2_taker | flat 1-contract taker (06/10/14, half-spread + whole-cent fees paid) net P&L 95% CI lower > 0 and ROI > 0 | P&L −$46.60 [−$123.61, +$31.89], ROI -1.4% [-4.1%, +1.0%] | **FAIL** |
| B3_maker | d1 + Component A (per-city books, 06/10/14) net P&L 95% CI lower > 0 and worst-case event loss <= $3.00 | P&L −$121.55 [−$223.27, −$24.82], worst event $3.00 | **FAIL** |
| L_leakage | artifact provenance, OOS-only store, two-fit determinism, G1 at both cutoffs with both planted leaks caught | artifact_sha256_frozen ✓, artifact_train_stations_dev_only ✓, artifact_train_end_le_2026_08_19 ✓, two_fits_bit_identical ✓, g1_main_both_cutoffs ✓, g1_planted_leaks_caught ✓ | **PASS** |
| **verdict** | B1, B2, B3 and L must all hold | | **FAIL** |

### Pre-registered decompositions (B4–B6; do not change the verdict)

| Hypothesis | Rule | Value | Result |
|---|---|---|---|
| H4_coastal_weakness_systematic | Coastal - Inland event delta LL 95% CI lower > 0 | +0.0023 [-0.0080, +0.0129] | **NOT CONFIRMED** |
| H4b_pacific_marine_layer_weakness | Pacific coastal subgroup event delta LL 95% CI upper >= 0 | -0.0173 [-0.0410, +0.0072] | **CONFIRMED** |
| H5_forecasting_alpha_beyond_spread_capture | paired (d1 + A) - (mid + A) net P&L 95% CI lower > 0 | +$107.95 [−$3.43, +$220.53] | **NOT CONFIRMED** |
| H6_14h_toxicity_cliff | d1 + A adverse selection per fill: 14:00 - 06:00 and 14:00 - 10:00 both 95% CI lower > 0 | 14:00 - 06:00: +5.49c [+3.63c, +7.36c]; 14:00 - 10:00: +4.14c [+2.87c, +5.40c] | **CONFIRMED** |

### Execution, pooled (anchors 06 / 10 / 14; unit size; held to settlement)

| Row | Orders / fills | Net P&L [95% CI] | Stake | ROI [95% CI] | Net c/fill | Adverse sel./fill | Fill rate | Daily Sharpe | Max DD | Worst event | Peak stake / date |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **d1 + Component A (B3)** | 21,326 / 9,746 | −$121.55 [−$223.27, −$24.82] | $5,364.55 | -2.3% [-4.3%, -0.4%] | -1.25c [-2.37c, -0.25c] | +6.90c [+5.46c, +8.65c] | 45.7% [44.1%, 47.4%] | -0.222 | $138.71 | $3.00 | $62.65 |
| mid + Component A (B5 dummy) | 23,195 / 10,506 | −$229.50 [−$301.33, −$151.97] | $4,738.50 | -4.8% [-6.3%, -3.2%] | -2.18c [-2.85c, -1.44c] | +7.09c [+5.69c, +8.63c] | 45.3% [43.7%, 46.9%] | -0.649 | $234.27 | $2.97 | $54.00 |
| d1 simple maker | 15,213 / 6,382 | −$46.24 [−$128.11, +$40.96] | $3,975.24 | -1.2% [-3.4%, +1.0%] | -0.72c [-2.11c, +0.61c] | +7.09c [+5.67c, +8.80c] | 42.0% [40.2%, 43.8%] | -0.093 | $81.32 | $5.19 | $52.90 |
| d1 + A, one shared $12 book | 11,462 / 4,990 | −$71.97 [−$134.97, −$8.27] | $2,724.97 | -2.6% [-5.0%, -0.3%] | -1.44c [-2.70c, -0.17c] | +6.25c [+4.31c, +8.30c] | 43.5% [41.8%, 45.3%] | -0.201 | $81.85 | $2.99 | $34.41 |

| Taker | Trades | Net P&L [95% CI] | Stake (cost + fees) | ROI [95% CI] | Fees | Half-spread paid | Net c/contract | Daily Sharpe | Max DD | Peak stake / date |
|---|---|---|---|---|---|---|---|---|---|---|
| **d1 flat taker, 06/10/14 (B2)** | 4,882 | −$46.60 [−$123.61, +$31.89] | $3,215.60 | -1.4% [-4.1%, +1.0%] | $84.17 | $72.12 | -0.95c [-2.68c, +0.63c] | -0.084 | $90.10 | $47.19 |
| d1 flat taker, all four anchors | 5,097 | −$46.00 [−$127.91, +$37.82] | $3,397.00 | -1.4% [-4.0%, +1.1%] | $86.93 | $76.97 | -0.90c [-2.67c, +0.71c] | -0.081 | $95.40 | $49.89 |
| d1 flat taker, middle 20–80c only | 3,419 | −$53.04 [−$131.88, +$22.95] | $2,001.04 | -2.7% [-6.8%, +1.1%] | $68.16 | $53.54 | -1.55c [-4.03c, +0.66c] | -0.109 | $95.95 | $27.77 |

Paired (same block draws):

| Pair | Δ net P&L [95% CI] | P(Δ ≤ 0) | Δ c/fill | Δ adverse sel. | Δ fill rate |
|---|---|---|---|---|---|
| d1_A - mid_A | +$107.95 [−$3.43, +$220.53] | 0.031 | +0.94c [-0.20c, +1.99c] | -0.19c [-0.86c, +0.55c] | +0.4pp [-0.3pp, +1.1pp] |
| d1_A - d1_maker | −$75.31 [−$137.56, −$13.48] | 0.993 | -0.52c [-1.34c, +0.32c] | -0.19c [-0.74c, +0.44c] | +3.7pp [+2.8pp, +4.8pp] |
| d1_A - d1_A_shared12 | −$49.58 [−$120.59, +$21.98] | 0.922 | +0.20c [-0.75c, +1.10c] | +0.65c [-0.19c, +1.50c] | +2.2pp [+1.3pp, +2.9pp] |

### Bar 4: regimes

| Regime | Cities | Event Δ LL [95% CI] | Taker P&L [95% CI] | Taker ROI | Maker (d1 + A) P&L [95% CI] | Maker ROI | Adverse sel./fill | Fills | Worst event | Dummy (mid + A) P&L [95% CI] | d1 + A − dummy [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Coastal | 7 | -0.0225 [-0.0375, -0.0076] | −$30.73 [−$96.88, +$32.01] | -2.1% [-6.8%, +2.2%] | −$57.98 [−$116.49, −$4.65] | -2.6% [-5.5%, -0.2%] | +7.64c [+5.64c, +9.96c] | 3,985 | $2.99 | −$84.98 [−$144.34, −$28.17] | +$27.00 [−$46.37, +$100.86] |
| Inland | 8 | -0.0248 [-0.0396, -0.0107] | +$9.38 [−$56.53, +$68.01] | +0.7% [-4.4%, +5.5%] | −$48.05 [−$115.80, +$18.77] | -2.0% [-5.0%, +0.8%] | +7.11c [+5.49c, +8.96c] | 4,430 | $2.99 | −$129.76 [−$171.95, −$85.73] | +$81.71 [+$18.63, +$139.37] |
| Mountain | 2 | -0.0121 [-0.0216, -0.0025] | −$25.25 [−$60.10, +$11.17] | -5.1% [-11.5%, +2.4%] | −$15.52 [−$47.01, +$18.43] | -2.1% [-6.4%, +2.6%] | +2.97c [+1.43c, +4.56c] | 1,331 | $3.00 | −$14.76 [−$35.16, +$8.09] | −$0.76 [−$34.27, +$32.24] |
| Pacific coastal | 3 | -0.0173 [-0.0410, +0.0072] | −$10.84 [−$54.08, +$30.07] | -1.8% [-8.8%, +5.2%] | −$9.40 [−$57.18, +$34.92] | -0.9% [-5.5%, +3.2%] | +6.79c [+4.59c, +9.27c] | 1,904 | $2.98 | −$10.75 [−$47.01, +$24.85] | +$1.35 [−$47.86, +$50.90] |
| Atlantic Gulf coastal | 4 | -0.0263 [-0.0385, -0.0150] | −$19.89 [−$59.63, +$20.56] | -2.4% [-7.4%, +2.3%] | −$48.58 [−$79.78, −$18.68] | -4.2% [-7.1%, -1.5%] | +8.44c [+6.14c, +10.95c] | 2,081 | $2.99 | −$74.23 [−$113.02, −$33.97] | +$25.65 [−$13.88, +$68.74] |

Coastal − Inland event Δ LL: +0.0023 [-0.0080, +0.0129]; Pacific coastal − other coastal: +0.0089 [-0.0123, +0.0317].

### Bar 4: per city

| City | Regime | Dates | Event snapshots | Event Δ LL [95% CI] | Taker P&L [95% CI] | Taker ROI | Maker P&L [95% CI] | Maker ROI | Adverse sel./fill | Fills | Worst event | Dummy P&L | d1 + A − dummy | B1 / B2 / B3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Atlanta (KATL) | Inland | 120 | 479 | -0.0140 [-0.0294, +0.0023] | +$6.52 [−$16.07, +$28.28] | +3.3% [-8.8%, +13.9%] | −$14.73 [−$43.35, +$12.82] | -3.9% [-11.8%, +3.4%] | +4.92c [+2.63c, +7.14c] | 676 | $2.99 | −$24.84 | +$10.11 [−$23.16, +$41.35] | ✗ / ✗ / ✗ |
| Boston (KBOS) | Coastal | 120 | 480 | -0.0148 [-0.0326, +0.0061] | −$0.94 [−$24.60, +$19.89] | -0.4% [-9.9%, +8.3%] | −$1.71 [−$21.49, +$17.86] | -0.5% [-6.4%, +5.3%] | +3.14c [+0.57c, +5.65c] | 548 | $2.97 | −$23.01 | +$21.30 [−$4.04, +$47.09] | ✗ / ✗ / ✗ |
| Dallas-Fort Worth (KDFW) | Inland | 120 | 480 | -0.0189 [-0.0319, -0.0032] | −$1.11 [−$26.14, +$20.29] | -0.5% [-11.7%, +10.8%] | +$6.18 [−$18.18, +$30.86] | +1.5% [-4.5%, +7.4%] | +2.89c [+0.73c, +4.82c] | 715 | $2.95 | −$15.90 | +$22.08 [−$3.15, +$45.81] | ✓ / ✗ / ✗ |
| Washington (KDCA) | Inland | 120 | 480 | -0.0107 [-0.0280, +0.0100] | −$0.22 [−$23.77, +$22.90] | -0.1% [-12.8%, +12.5%] | −$1.03 [−$20.73, +$19.20] | -0.3% [-6.3%, +5.3%] | +3.62c [+1.77c, +5.61c] | 614 | $2.89 | −$14.72 | +$13.69 [−$9.45, +$36.89] | ✗ / ✗ / ✗ |
| Newark (KEWR) | Coastal | 115 | 421 | -0.0650 [-0.1051, -0.0317] | +$1.16 [−$11.49, +$13.32] | +1.3% [-12.5%, +15.4%] | −$7.93 [−$19.18, +$4.49] | -5.8% [-14.3%, +3.5%] | +17.26c [+10.18c, +24.14c] | 308 | $2.41 | −$12.06 | +$4.13 [−$4.87, +$13.14] | ✓ / ✗ / ✗ |
| Houston Hobby (KHOU) | Coastal | 119 | 475 | -0.0215 [-0.0382, -0.0022] | −$8.64 [−$42.26, +$21.09] | -3.2% [-15.8%, +7.3%] | −$13.52 [−$39.41, +$10.18] | -3.5% [-10.6%, +2.7%] | +3.86c [+1.87c, +5.90c] | 686 | $2.98 | −$20.60 | +$7.08 [−$21.42, +$35.08] | ✓ / ✗ / ✗ |
| Las Vegas (KLAS) | Mountain | 120 | 480 | -0.0184 [-0.0300, -0.0064] | −$14.47 [−$38.52, +$11.00] | -5.9% [-15.4%, +4.7%] | −$5.79 [−$30.78, +$19.31] | -1.7% [-8.9%, +5.7%] | +2.82c [+0.81c, +4.84c] | 649 | $3.00 | −$0.97 | −$4.82 [−$30.16, +$21.62] | ✓ / ✗ / ✗ |
| Minneapolis (KMSP) | Inland | 119 | 474 | -0.0140 [-0.0303, +0.0033] | −$3.78 [−$31.53, +$22.16] | -1.9% [-15.6%, +10.9%] | −$21.19 [−$45.53, +$2.40] | -6.6% [-14.0%, +0.7%] | +5.17c [+1.89c, +8.50c] | 587 | $2.96 | −$17.91 | −$3.28 [−$28.00, +$19.91] | ✗ / ✗ / ✗ |
| New Orleans (KMSY) | Coastal | 120 | 477 | -0.0084 [-0.0284, +0.0131] | −$11.47 [−$38.27, +$15.67] | -4.8% [-16.6%, +6.9%] | −$25.42 [−$44.52, −$5.72] | -8.2% [-15.1%, -1.8%] | +6.71c [+4.28c, +9.61c] | 539 | $2.99 | −$18.56 | −$6.86 [−$29.40, +$15.43] | ✗ / ✗ / ✗ |
| Oklahoma City (KOKC) | Inland | 119 | 476 | -0.0272 [-0.0385, -0.0159] | +$14.78 [−$7.46, +$36.65] | +7.4% [-3.9%, +18.1%] | +$4.40 [−$14.15, +$21.31] | +1.2% [-3.8%, +5.6%] | +4.12c [+2.55c, +5.74c] | 669 | $2.98 | −$14.48 | +$18.88 [−$6.16, +$43.25] | ✓ / ✗ / ✗ |
| Phoenix (KPHX) | Mountain | 119 | 476 | -0.0057 [-0.0207, +0.0092] | −$10.78 [−$31.83, +$11.96] | -4.3% [-12.1%, +5.1%] | −$9.73 [−$28.16, +$10.93] | -2.5% [-7.5%, +2.7%] | +3.12c [+0.91c, +5.45c] | 682 | $3.00 | −$13.79 | +$4.06 [−$14.92, +$23.77] | ✗ / ✗ / ✗ |
| San Diego (KSAN) | Coastal | 114 | 413 | -0.0474 [-0.1108, +0.0097] | −$3.86 [−$16.86, +$8.30] | -3.6% [-15.0%, +7.7%] | +$4.26 [−$11.15, +$19.90] | +2.3% [-6.2%, +10.0%] | +12.10c [+5.21c, +19.66c] | 400 | $2.49 | +$5.34 | −$1.08 [−$10.06, +$7.75] | ✗ / ✗ / ✗ |
| San Antonio (KSAT) | Inland | 120 | 478 | -0.0167 [-0.0257, -0.0082] | +$0.63 [−$14.00, +$15.51] | +0.4% [-9.1%, +8.8%] | −$9.89 [−$26.49, +$6.38] | -3.1% [-8.4%, +2.0%] | +4.84c [+2.34c, +7.41c] | 583 | $2.73 | −$23.51 | +$13.62 [−$4.60, +$31.21] | ✓ / ✗ / ✗ |
| Louisville (KSDF) | Inland | 112 | 407 | -0.0328 [-0.1144, +0.0428] | −$8.06 [−$25.23, +$7.83] | -9.9% [-28.8%, +10.8%] | +$6.36 [−$11.93, +$23.58] | +4.5% [-8.5%, +17.1%] | +8.18c [+3.14c, +13.71c] | 323 | $2.50 | +$2.16 | +$4.20 [−$6.63, +$14.17] | ✗ / ✗ / ✗ |
| Seattle (KSEA) | Coastal | 120 | 478 | +0.0012 [-0.0203, +0.0274] | +$2.43 [−$21.84, +$26.04] | +1.0% [-9.1%, +11.3%] | −$4.26 [−$28.37, +$17.87] | -1.1% [-7.6%, +4.5%] | +3.53c [+1.66c, +5.60c] | 681 | $2.98 | −$10.67 | +$6.41 [−$21.29, +$34.16] | ✗ / ✗ / ✗ |
| San Francisco (KSFO) | Coastal | 120 | 480 | -0.0099 [-0.0283, +0.0122] | −$9.41 [−$38.95, +$14.71] | -3.7% [-14.7%, +6.2%] | −$9.40 [−$35.78, +$15.02] | -2.0% [-7.8%, +3.1%] | +3.32c [+1.88c, +5.08c] | 823 | $2.85 | −$5.42 | −$3.98 [−$36.02, +$26.91] | ✗ / ✗ / ✗ |
| Trenton (KTTN) | Inland | 115 | 414 | -0.0717 [-0.1187, -0.0331] | +$0.62 [−$9.28, +$10.67] | +1.2% [-19.6%, +20.0%] | −$18.15 [−$30.83, −$6.30] | -16.3% [-26.6%, -6.1%] | +22.40c [+15.23c, +29.56c] | 263 | $2.45 | −$20.56 | +$2.41 [−$6.24, +$8.77] | ✓ / ✗ / ✗ |

### Bar 6: time of day (local anchor)

| Anchor | Event Δ LL [95% CI] | d1 + A orders / fills | d1 + A P&L [95% CI] | Fill rate | Net c/fill | Adverse sel./fill [95% CI] | Dummy P&L [95% CI] | d1 + A − dummy | Taker P&L [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| 06:00 | -0.0125 [-0.0263, +0.0011] | 7,944 / 2,591 | +$3.00 [−$47.92, +$54.96] | 32.6% [30.1%, 35.1%] | +0.12c [-1.92c, +2.01c] | +4.72c [+2.56c, +7.08c] | −$26.55 [−$71.70, +$21.97] | +$29.55 [−$31.10, +$86.73] | −$16.08 [−$62.22, +$29.21] |
| 10:00 | -0.0171 [-0.0302, -0.0048] | 7,718 / 3,739 | −$45.43 [−$91.28, −$0.79] | 48.4% [46.7%, 50.2%] | -1.22c [-2.50c, -0.02c] | +6.07c [+4.53c, +7.83c] | −$79.18 [−$114.44, −$42.02] | +$33.75 [−$15.16, +$81.52] | −$7.59 [−$36.74, +$24.60] |
| 14:00 | -0.0275 [-0.0412, -0.0159] | 5,664 / 3,416 | −$79.12 [−$126.32, −$34.56] | 60.3% [58.0%, 62.4%] | -2.32c [-3.70c, -1.02c] | +10.21c [+8.74c, +11.95c] | −$123.77 [−$157.99, −$89.37] | +$44.65 [+$7.56, +$82.65] | −$22.93 [−$47.89, +$2.98] |
| 17:00 (Bar 1 only) | -0.0320 [-0.0425, -0.0231] | not traded | | | | | | | |

| Paired anchor difference (d1 + A) | Δ adverse sel./fill [95% CI] | Δ net c/fill [95% CI] | Δ P&L [95% CI] |
|---|---|---|---|
| 14:00 - 06:00 | +5.49c [+3.63c, +7.36c] | -2.43c [-4.60c, -0.13c] | −$82.12 [−$146.71, −$16.78] |
| 14:00 - 10:00 | +4.14c [+2.87c, +5.40c] | -1.10c [-2.78c, +0.67c] | −$33.69 [−$95.13, +$29.83] |
| 10:00 - 06:00 | +1.35c [-0.33c, +3.00c] | -1.33c [-2.99c, +0.47c] | −$48.43 [−$100.42, −$0.38] |

### Bar 1 detail

Event log-loss: model 0.6373, market 0.6596. Middle 20–80c per-market Δ LL -0.0037 [-0.0099, +0.0025].

| Probabilities | recalibration slope, all [95% CI] | slope, middle 20–80c [95% CI] |
|---|---|---|
| market microprice | 1.201 [1.173, 1.235] | 1.110 [1.033, 1.177] |
| d1 hybrid stack | 0.984 [0.950, 1.028] | 0.957 [0.888, 1.033] |

Base models (mean event log-loss): emos_plus 0.9599, lgbm_residual 0.6400, catboost_residual 0.6404, mlx_dist_net 0.6471, hurdle_bqn 0.6403, hybrid_stack 0.6373, market 0.6596.

### Zones (d1 + A; point estimates)

| Slice | Orders | Fills | Fill rate | P&L | Net c/fill | Adverse c/fill | Mid move after fill |
|---|---|---|---|---|---|---|---|
| all | 21,326 | 9,746 | 45.7% | −$121.55 | -1.25c | +6.90c | -3.86c |
| tails <10c / >90c | 3,836 | 1,313 | 34.2% | +$12.26 | +0.93c | +2.35c | -1.61c |
| shoulders 10-20c / 80-90c | 4,293 | 1,707 | 39.8% | +$11.65 | +0.68c | +8.86c | -3.32c |
| middle 20-80c | 13,197 | 6,726 | 51.0% | −$145.46 | -2.16c | +7.24c | -4.44c |
| 06:00 | 7,944 | 2,591 | 32.6% | +$3.00 | +0.12c | +4.72c | -2.01c |
| 10:00 | 7,718 | 3,739 | 48.4% | −$45.43 | -1.22c | +6.07c | -2.99c |
| 14:00 | 5,664 | 3,416 | 60.3% | −$79.12 | -2.32c | +10.21c | -6.22c |
| YES side | 10,111 | 4,517 | 44.7% | −$77.35 | -1.71c | +7.01c | -4.43c |
| NO side | 11,215 | 5,229 | 46.6% | −$44.20 | -0.85c | +6.83c | -3.37c |

### Leakage gate L and integrity

| Check | Result |
|---|---|
| artifact_sha256_frozen | ✓ |
| artifact_train_stations_dev_only | ✓ |
| artifact_train_end_le_2026_08_19 | ✓ |
| two_fits_bit_identical | ✓ |
| g1_main_both_cutoffs | ✓ |
| g1_planted_leaks_caught | ✓ |
| G1 @ 2026-11-10T20:00:00Z: 136 event snapshots, 17 stations, 3 trials, future rows {'nwp_point_forecasts': 39763, 'asos_observations': 37156, 'cli_reports': 286, 'dsm_reports': 490, 'kalshi_candles': 15591} | digest `e01018d07acfde66…`; asos_observations-1h: caught; nwp_point_forecasts-6h: caught |
| G1 @ 2026-11-10T22:00:00Z: 136 event snapshots, 17 stations, 3 trials, future rows {'nwp_point_forecasts': 39763, 'asos_observations': 37155, 'cli_reports': 286, 'dsm_reports': 490, 'kalshi_candles': 14245} | digest `3c01c6b403251e43…`; asos_observations-1h: caught; nwp_point_forecasts-6h: caught |

Coverage: event_snapshots_in_window 8092, oracle_auto_pass 8068, market_covered 7891, predicted_market 7891, predicted_emos_plus 8092, predicted_lgbm_residual 7891, predicted_catboost_residual 7891, predicted_mlx_dist_net 7891, predicted_hurdle_bqn 7891, predicted_hybrid_stack 7891, common_evaluation_set 7868, common_with_any_one_sided_bracket 7443, market_snapshots_in_common_set 47208, market_snapshots_two_sided_fresh 23251, label_vs_kalshi_result_disagreements 0, climate_dates 120.

DSR diagnostic (N = 1,371): d1_A: cross-trial 2.0130418112962446e-21, null 5.889068514040404e-09; mid_A: cross-trial 6.6377985549591e-40, null 1.9773542677137544e-22.


### Capital and ROI

Every row is a separate strategy over the same 120 dates; the stakes are not additive.

| Row | Filled contracts | Total stake | Peak stake on one date | Net P&L | ROI [95% CI] | Max drawdown |
|---|---|---|---|---|---|---|
| **d1 + Component A (B3)** | 9,746 | $5,364.55 | $62.65 | −$121.55 | −2.3% [−4.3%, −0.4%] | $138.71 |
| **d1 flat taker 06/10/14 (B2)** | 4,882 | $3,215.60 (incl. $84.17 fees) | $47.19 | −$46.60 | −1.4% [−4.1%, +1.0%] | $90.10 |
| mid + Component A dummy (B5) | 10,506 | $4,738.50 | $54.00 | −$229.50 | −4.8% [−6.3%, −3.2%] | $234.27 |
| d1 simple maker | 6,382 | $3,975.24 | $52.90 | −$46.24 | −1.2% [−3.4%, +1.0%] | $81.32 |

Stake = Σ cost of each filled contract (YES price, or 1 − price for NO), plus fees for the taker; all positions are held to settlement the next morning. Component A's caps bound the worst case at $3.00 per event, so at most 17 × $3.00 = $51.00 per climate date; the realised worst event was $3.00. The taker has no cap and risked up to $47.19 of premium on one date.

## 4. Erratum: taker attribution (found after scoring; no bar changes)

`score.taker_trades` at `dee34b8` read each 06 / 10 / 14 taker trade's climate date, city, regime and anchor from the unfiltered evaluation frame. `v11score.taker` numbers its trades in the hours-filtered, re-indexed frame. Every per-trade amount was right, so the pooled point estimates were right (P&L −$46.60, stake, fees, ROI). The per-date allocation was wrong, and with it the B2 bootstrap CI and the per-city / regime / anchor taker cells (four cities showed exactly $0.00).

The fix (`5352779`) indexes the filtered frame and asserts snapshot alignment; a regression test fails on the old code and passes on the new. `python -m sports.spatial17.erratum` recomputed **only** the taker blocks on the same sha-checked evaluation frame and the same bootstrap draws. It asserts that the trade count, contracts, stake, fees, half-spread, pooled P&L and the unaffected all-anchor block are unchanged, then re-evaluates B2. It writes an `erratum` entry (not a second score) to both ledgers. B2 as scored: −$46.60 [−$126.82, +$30.50]; corrected: −$46.60 [−$123.61, +$31.89]. **Every bar and hypothesis is unchanged.** The tables above show the corrected taker cells. The as-scored values stay in `oos_17_cities_results.json`.

## 5. Unanswered questions, flaws and caveats

1. **Place or period?** PHL / LAX made money with the same model family on May 2025 – Aug 2026; these 17 cities lose on Aug – Dec 2026. This test cannot say whether adverse selection is a property of these series (many listed only in 2026, several very thin) or of late-2026 Kalshi weather books in general (more competitive makers, faster takers). The only window that would separate them, the 5 development cities on the same dates, is the consumed M3 holdout. Recall its result: Bar 2 flat P&L was not significant there either.
2. **Fill-model realism** (inherited): snapshot quotes are assumed live; strict trade-through on 1-minute prints; no queue position, no depth; our orders never move the book. Component A is credited with fills one tick inside on prints at the old touch, so its fills are, if anything, optimistic, and the true maker result would be worse. Only the live L2 shadow measures this.
3. **Where the log-loss edge lives.** The event-level edge does not show up in the tradeable middle (per-market Δ LL −0.0037 [−0.0099, +0.0025]). The market's recalibration slope 1.201 against the model's 0.984 says part of B1 is plain sharpening of an under-confident market. A recalibrated microprice might capture that too; it was not pre-registered and was not run.
4. **Pacific coast.** KSEA, KSFO and KSAN together show no significant edge. Whether that is the marine layer (and the HRRR / NBM handling of it) or the descriptors extrapolating (KSEA 3 km, KSAN 7 km from water, closer than any training station) is untested.
5. **Feature availability differs slightly from development.** `dsm_max_f` is missing on 55% of OOS rows against 41% in development (DSM issuance timing per station); `hrrr_rem_max_f` on 7.4% against 1.7% (afternoon anchors of western stations near the HRRR horizon); `wind_gust_kt` +5 pp. No model input is all-missing; all 124 `m3+agn` inputs are present.
6. **Descriptor rounding slip, kept as frozen:** KHOU's water distance was frozen at 27 km. The named shore point gives 26.45 km, i.e. 26 km under the rule. A unit test records this as the single known deviation.
7. **Settlement source** (inherited): Kalshi's rules cite The Weather Company; labels are NWS CLI. The oracle agreed on 2,017 of 2,019 comparable city-days (99.90%). Events that fail the frozen auto-pass rule (24 event snapshots) are excluded, and 0 labels disagree with Kalshi's recorded result.
8. **Market coverage:** only 23,251 of 47,208 market snapshots (49%) had a two-sided fresh quote; 7,443 of 7,868 event snapshots had at least one one-sided bracket. These are thinner books than the development cities.
9. **Selection:** DSR at N = 1,371 (the frozen count; the project-wide count is 1,391 after 20 concurrent development trials) is ≈0 under both variances, as it must be at any N for a negative daily Sharpe (−0.222, PSR(0) 0.008).

## 6. What remains

- **The live L2 paper shadows** (baseline M4 and the challenger, now with dummy-midpoint telemetry) are the only test of the fill model and of whether the development cities' books have turned as toxic as these. They are the next evidence, not another backtest.
- **Any execution change must be a new pre-registered candidate**, dev-scored on development data only and tested on data nobody has seen. Examples: no 14:00 entries; minimum edge scaled to measured adverse selection; tails / shoulders only; skipping thin books by quote age or volume.
- **Untouched data still available:** the 13 older `KXHIGHT*` series' dates 2026-01-14 .. 2026-08-20 were never downloaded. They could serve as a spatial walk-forward OOS for a future candidate, though not for this one. Dates after 2026-12-18 accrue for all 17.
- **Period-versus-place**: compare live-shadow adverse selection and dummy spread capture on the 5 development cities from 2026-12-19 with this test's 6.90c / −$229.50.
- **Pacific marine layer**: a pre-registered diagnostic on development-style data (not on these dates) of HRRR / NBM bias under onshore flow.

## 7. Process deviations (none touches a model, feature, threshold or execution parameter)

| Deviation | Detail |
|---|---|
| Kalshi pacing | The spec allowed ≤ 2.0 calls/s. The first M1 attempt ran at 2.0/s for ~8 minutes, coinciding with a few daemon 429s, so I stopped my own ingest and restarted it from cache at 1.3 calls/s with a brake at 350 of 600 remaining units. |
| Artifact | Copied read-only from `data/shadow_l2_m3_compA/model/` and accepted by sha256. The v1.2 frame it was built from no longer exists, so it could not be rebuilt. |
| KHOU descriptor | 27 km frozen, 26 km by the rule (caveat 6). |
| Taker attribution | Erratum, section 4. |
| Challenger daemon restart | The challenger was stopped cleanly at 18:00:28Z ("stopped after 220 cycles") and relaunched as PID 62756 from the `prod-m3-comp-a-shadow-v2-telemetry` worktree with a new config. That was an external redeploy; this run never signalled, attached to or wrote to either daemon. |
| Raw cache deleted | The 790 MB HTTP response cache (raw Kalshi / IEM / NODD responses) was deleted after extraction, per the disk rule. The 400 MB store, frames, predictions, logs and ledger remain. A re-ingest would have to re-download. |
| Read before freeze | Series list, market listings (dates / counts / volume only), two development-city rate-limit probes, NWS / IEM station metadata (spec section 2). |

## 8. Data, disk, runtime, daemons

| Item | Value |
|---|---|
| Kalshi | 12,138 settled markets / 2,023 events (6,618 historical-tier, 6,432 live-tier listings, 912 in both), 455,297 hourly and 1,045,234 one-minute candles (anchor windows), 0 crossed candles, 0 errors |
| IEM | ASOS 834,604 rows (METAR / SPECI / HFMETAR), CLI 6,584, DSM 10,965, MOS (LAMP / GFS MOS / NBS / NBE) 676,981 rows |
| NODD / NOAA | HRRR 10,676, GEFS mean + spread 1,256 × 2, NBM core 628 messages (0 missing; 16.9 GB of byte ranges streamed, raw GRIB never written); AIGFS 1,476 of 1,570 (94 absent from the archive) |
| Oracle | 2,015 first-final matches + 2 bracket-only + 1 revision before settlement; 1 unexplained mismatch, 3 without a final CLI, 1 scalar settlement |
| Disk | 17.47 GiB free at start, ≥ 15.48 GiB throughout (watchdog floor 5 GiB never reached), 16 GiB at the end; `data/spatial_oos17/` 434 MB after cache cleanup |
| Runtime | M1 4,598 s (+ ~8 min aborted attempt), M3 6,329 s, frame ~3 min, predict 50 s (2 fits × 22 s), G1 29 s + 30 s, score 33 s, erratum ~15 s |
| Daemon 429s (heartbeat logs, read-only) | baseline: 0.00–0.13% of requests in the hours before the ingest, 0.12% (18Z), 0.39% (19Z), 0.71% (20Z, one-minute candles), 0.04% (21Z); challenger ≤ 0.13%. All retried by the daemons; no errors, no circuit trips, both running at the end (PIDs 5445, 62756) |
| Tests | `tests/test_spatial17.py` 44 passed (frozen-spec hashes, scope, registry, descriptors and their rule, regimes, Component A = frozen = live config, isolation, artifact tamper refusal, ledger, dummy, statistics, synthetic end-to-end score + report, taker attribution regression). Full suite: 667 passed, 30 skipped (they need `data/sports.duckdb` inside the checkout), 2 strict xfails (documented spec notes), 0 failed; `tests/formal/`: 171 passed, 2 xfailed |

## 9. Reproduction

```
export PYTHONPATH=src SPORTS_DATA_DIR=<root checkout>/data
python -m sports.spatial17.run artifact
python -m sports.spatial17.ingest m1 && python -m sports.spatial17.ingest m3
python -m sports.spatial17.run frame && python -m sports.spatial17.run predict
python -m sports.spatial17.run g1 --cutoff 2026-11-10T20:00:00 && python -m sports.spatial17.run g1 --cutoff 2026-11-10T22:00:00
python -m sports.spatial17.score --out research/reports/oos_17_cities_results.json      # scored once; refuses to repeat
python -m sports.spatial17.erratum                                                       # taker attribution erratum
python -m sports.spatial17.report --json research/reports/oos_17_cities_results.json --erratum research/reports/oos_17_cities_taker_erratum.json
```
