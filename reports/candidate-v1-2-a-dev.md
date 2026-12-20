# Release candidate v1.2-a: `s4` probabilities executed by Component A (development evaluation)

Branch `candidate-v1-2-a`, created from `origin/challenger-v1-2-orthogonal` @ `e2964d8` and merged with `origin/formal-verification` @ `95937f2` and `origin/challenger-v2` @ `50190fd`. The scoring run was pre-registered in `configs/candidate_v1_2_a_preregistration.json` (commit `285b490`, pushed before any row was scored). Rendered by `python -m sports.candidate.report` from `reports/candidate-v1-2-a-dev.json` (`python -m sports.candidate.run`), `reports/candidate-v1-2-a-posthoc.json` (`python -m sports.candidate.posthoc`) and `reports/candidate-v1-2-a-gate.json` (measured test results).

**Development data only, five development cities only.** Climate dates 2025-05-16 .. 2026-08-20 (462 dates, 9,161 event snapshots, 54,966 market snapshots), `KXHIGHNY`, `KXHIGHCHI`, `KXHIGHMIA`, `KXHIGHAUS`, `KXHIGHDEN`. Inputs: the frozen M3 development eval frame and its 1-minute candles (`data/diagnosis/`, root checkout, read-only) and the stored v1.2 walk-forward predictions (`s0_m3`, `s3_lamp_ifs`, `s4_agn`, `d1_m3_agn`, read through symlinks to the `challenger-v1-2-orthogonal` worktree; nothing re-downloaded, nothing refitted). Every file is checked against its pre-registered sha256; each step frame must hold exactly the M3 frame's snapshots with identical market columns (only probabilities differ); `s0_m3` is bit-identical to the M3 frame (max |Δp| = 0.0e+00). This run never opened `data/sports.duckdb` (the v1.2 real-data tests opened it `read_only=True`), never opened a `*holdout*` file, never touched a date after 2026-08-20, and holds no Philadelphia or Los Angeles row, request or descriptor. No order was sent anywhere.

## Verdict

- **Baselines reproduce exactly**: M3 simple maker $433.50 (20,987 orders / 11,056 fills), `s4` simple maker $555.77 (11,430 fills), M3 + Component A $458.60 (27,388 / 15,577); also `s3` maker $505.11 and `d1` maker $418.82; event Δ log-loss vs market -0.0309 / -0.0331 / -0.0354 (M3 / s3 / s4; targets −0.0309 / −0.0331 / −0.0354).
- **`s4` + Component A made +$527.70 [+$406.45, +$645.49]** on 15,637 fills (+3.37c/fill, daily Sharpe 0.422, PSR(0) 1.0000, worst event $3.00).
- **It does NOT beat the `s4` simple maker**: paired −$28.07 [−$78.31, +$22.42] (P(Δ ≤ 0) = 0.859). On `s4` probabilities Component A's extra fills (+4.5pp fill rate) are worth 1.5c/fill less, and the +$25 Component A gave on M3 probabilities turns into −$28. The two levers are not additive; one reading (untested) is that the better probability already captures part of what A's tighter, two-sided quoting captured on M3.
- vs the **M3 simple maker**: +$94.20 [+$0.12, +$188.74] (P(Δ ≤ 0) = 0.025; the CI lower bound is a hair above 0); vs **M3 + Component A**: +$69.10 [−$17.49, +$155.90] (P(Δ ≤ 0) = 0.054, CI includes 0). All of the gain over the M3 rows is the `s4` probability; none of it is Component A.
- **What Component A does buy is the risk cap**: realised worst-case event loss $3.00 (never above $3.00; asserted after every event) vs $4.95 for the `s4` simple maker, at equal daily Sharpe (-0.017 [-0.065, +0.028]) and equal max drawdown (−$0.44 [−$6.26, +$6.77]).
- **Gains are not broad across cities.** `s4` + A vs the M3 maker: only AUS has a CI above 0; CHI is flat (−$1.95); dropping AUS, NY or MIA alone puts the pooled CI across 0. `s4` + A vs the `s4` maker is negative in DEN with a CI below 0 (−$32.20) and ~0 elsewhere (section 4).
- **The `s4` over `s3` jump is concentrated**: AUS and DEN, the 06:00 anchor and (for log-loss) SON; CHI and MIA show none of it; the maker gain is spread thinly over dates (246 positive / 210 negative) with a point estimate whose CI includes 0 under this bootstrap (section 5). On the 3 LAMP-missing dates `s4` is worse than M3.
- **Fixed Kelly (diagnostic only)**: +$863.20 [+$675.38, +$1,045.39] on 27,369 contracts (10,326 fills) — the extra P&L is leverage (2.6 contracts per fill at +3.15c per contract, max drawdown $40.46 vs $14.42); daily Sharpe 0.464 vs 0.422 (Δ +0.042 [-0.035, +0.115]). As stated before scoring, the joint solve sizes two-sided brackets as locked spreads and the caps decide (18,931 of the admitted orders clipped). Not selectable, not part of the candidate.
- **Execution mode frozen for the spatial OOS spec: component A**, by the pre-registered rule — the `s4` simple maker is ineligible (development worst event $4.95 > $3.00), not because Component A earns more (it earns less here).
- **Unified formal gate passes**: `pytest tests/formal/` 162 passed, 2 strict xfails (documented spec notes), 0 failed; 677 Z3 obligations UNSAT (389 inherited + 288 new), state machine 72,194 states / 1,877,044 transitions, 28,551 Hypothesis examples; full suite 613 passed / 26 skipped / 2 xfailed / 0 failed.
- **Trials**: 1,367 + 2 new strategy rows (`s4_A`, `s4_A_kelly`) = **1,369**. DSR at N = 1,369: 0.000 for every row under the M3 cross-trial variance, 1.000 under the null variance — development screening numbers only.

## 1. Integration

| Step | Commit | Content |
|---|---|---|
| base | `e2964d8` | Challenger v1.2 (`s4_agn`: hourly LAMP + ECMWF IFS, city-agnostic) incl. its guard, ingest, 16 formal tests (29 Z3 obligations) |
| merge | `4cc24fc` | `formal-verification` `95937f2`: `MakerSimulator.step` cancel-before-fill fix, `simplex_normalize` +inf / overflow fix, 95 formal tests |
| merge | `1f09a67` | `challenger-v2` `50190fd`: `sports.v2` (AMM, simplex, state machine, guards, config, backtest), 41 formal tests (212 obligations, 72,194-state model check) |
| pre-registration | `285b490` | `sports.candidate` (guarded step-frame loader, fixed-Kelly sizer, scorer), optional `sizer` hook in `v2.backtest.simulate`, 20 new tests, `configs/candidate_v1_2_a_preregistration.json` |

Conflicts: **none textual**. The three branches share base `c881b21`; the only files more than one branch touched are `pyproject.toml` (z3-solver in the dev group), `uv.lock` (z3-solver 5.5.0.0) and the empty `tests/formal/__init__.py`, and all three made byte-identical edits. Semantic overlap was checked by hand: the `simplex_normalize` fix is bit-identical for every finite event (the stored predictions are not recomputed anyway) and `MakerSimulator` is the v1 shadow, used by no backtest and not by the running M4 L2 daemon. Only the Component A execution path is wired to `s4`: components B (simplex skew + router) and C (toxicity schedule) stay in the tree as challenger-v2 committed them but are switched off for every candidate row. Wiring: `sports.candidate.frames.load_step` swaps only the 7 probability columns of the M3 eval frame for the `s4_agn` ones; `sports.v2.backtest.simulate(..., sizer=None)` is unchanged by default (the M3 maker and M3 + A rows reproduce to the cent). The merge-state suite (before any candidate code) was 593 passed / 26 skipped / 2 xfailed, formal 150 passed / 2 xfailed.

## 2. Baseline reproduction

| Row | Target P&L | Got | Target orders | Got | Target fills | Got | Exact |
|---|---|---|---|---|---|---|---|
| M3 simple maker (`s0`) | $433.50 | $433.50 | 20,987 | 20,987 | 11,056 | 11,056 | yes |
| `s4` simple maker | $555.77 | $555.77 | — | 21,567 | 11,430 | 11,430 | yes |
| M3 + Component A | $458.60 | $458.60 | 27,388 | 27,388 | 15,577 | 15,577 | yes |
| `s3` simple maker | $505.11 | $505.11 | — | 21,271 | 11,250 | 11,250 | yes |
| `d1` (M3 + agn) simple maker | $418.82 | $418.82 | — | 21,213 | 11,199 | 11,199 | yes |

| Probabilities | Event Δ LL vs market (target) | Got |
|---|---|---|
| M3 (`s0`) | -0.0309 | -0.0309 |
| `s3_lamp_ifs` | -0.0331 | -0.0331 |
| `s4_agn` | -0.0354 | -0.0354 |
| `d1_m3_agn` | −0.0309 | -0.0309 |

No discrepancy. Point estimates match the published ones exactly; the CIs here use the challenger-v2 circular moving-block bootstrap for every row (the v1.2 report used consecutive calendar blocks), so some CIs differ slightly from the v1.2 report (e.g. `s4` − `s3` maker [−$15.45, +$114.32] here vs [−$3.20, +$106.60] there).

## 3. Head-to-head (development, maker fee 0, 17:00 excluded)

CIs: paired circular moving-block bootstrap over the 462 ordered climate dates (block 7 days, B = 2,000, seed 20261220; one index matrix for every row, slice and paired statistic). Net c/fill is per filled contract. Adverse selection per fill = realised edge of all posted orders − realised edge of filled orders. Worst-case event loss = largest settlement loss over the 6 outcomes of an event's final held position (max over events).

| Row | Orders / fills / contracts | Net P&L [95% CI] | Net c/fill | Adverse sel./fill | Fill rate | Daily Sharpe | PSR(0) | Max drawdown | Worst-case event loss |
|---|---|---|---|---|---|---|---|---|---|
| M3 simple maker (`s0`) | 20,987 / 11,056 / 11,056 | +$433.50 [+$319.92, +$540.47] | +3.92c [+2.93, +4.82] | +2.71c [+2.12, +3.33] | 52.7% [49.3, 56.0] | 0.353 [0.261, 0.444] | 1.0000 [1.0000, 1.0000] | $13.32 [$10.52, $26.43] | $5.09 [$4.94, $5.09] |
| `s4` simple maker | 21,567 / 11,430 / 11,430 | +$555.77 [+$439.78, +$665.00] | +4.86c [+3.89, +5.78] | +2.23c [+1.65, +2.84] | 53.0% [49.5, 56.3] | 0.439 [0.346, 0.531] | 1.0000 [1.0000, 1.0000] | $14.86 [$8.94, $24.35] | $4.95 [$4.72, $4.95] |
| M3 + Component A | 27,388 / 15,577 / 15,577 | +$458.60 [+$344.91, +$566.12] | +2.94c [+2.24, +3.61] | +2.50c [+1.96, +3.02] | 56.9% [53.9, 59.8] | 0.378 [0.282, 0.473] | 1.0000 [1.0000, 1.0000] | $13.31 [$10.04, $25.27] | $3.00 [$2.99, $3.00] |
| **`s4` + Component A** | 27,214 / 15,637 / 15,637 | +$527.70 [+$406.45, +$645.49] | +3.37c [+2.62, +4.10] | +2.34c [+1.81, +2.90] | 57.5% [54.4, 60.5] | 0.422 [0.325, 0.518] | 1.0000 [1.0000, 1.0000] | $14.42 [$8.86, $24.31] | $3.00 [$2.99, $3.00] |
| `s4` + A + fixed Kelly (diagnostic) | 19,300 / 10,326 / 27,369 | +$863.20 [+$675.38, +$1,045.39] | +3.15c [+2.44, +3.85] | +2.47c [+1.88, +3.08] | 53.5% [50.2, 56.8] | 0.464 [0.358, 0.574] | 1.0000 [1.0000, 1.0000] | $40.46 [$13.24, $43.83] | $3.00 [$3.00, $3.00] |
| `s3` simple maker | 21,271 / 11,250 / 11,250 | +$505.11 [+$387.61, +$621.13] | +4.49c [+3.48, +5.46] | +2.38c [+1.78, +2.99] | 52.9% [49.4, 56.2] | 0.410 [0.312, 0.509] | 1.0000 [1.0000, 1.0000] | $17.16 [$9.83, $29.77] | $4.95 [$4.73, $4.95] |
| `d1` (M3 + agn) simple maker | 21,213 / 11,199 / 11,199 | +$418.82 [+$303.99, +$533.02] | +3.74c [+2.77, +4.71] | +2.69c [+2.07, +3.35] | 52.8% [49.2, 56.3] | 0.342 [0.246, 0.436] | 1.0000 [1.0000, 1.0000] | $19.67 [$10.89, $35.31] | $4.98 [$4.87, $4.98] |

### 3a. Paired differences (row − baseline)

| Pair | Δ net P&L | P(Δ ≤ 0) | Δ c/fill | Δ adverse sel. | Δ fill rate | Δ Sharpe | Δ PSR(0) | Δ max DD | Δ worst event |
|---|---|---|---|---|---|---|---|---|---|
| `s4_A` − `m3_maker` | +$94.20 [+$0.12, +$188.74] | 0.025 | -0.55c [-1.25, +0.20] | -0.37c [-0.80, +0.04] | +4.8pp [+3.9, +5.7] | +0.069 [-0.009, +0.146] | +0.0000 [-0.0000, +0.0000] | +$1.10 [−$11.08, +$7.74] | −$2.09 [−$2.10, −$1.94] |
| `s4_A` − `s4_maker` | −$28.07 [−$78.31, +$22.42] | 0.859 | -1.49c [-1.93, -1.06] | +0.11c [-0.24, +0.47] | +4.5pp [+3.6, +5.4] | -0.017 [-0.065, +0.028] | +0.0000 [-0.0000, +0.0000] | −$0.44 [−$6.26, +$6.77] | −$1.95 [−$1.96, −$1.72] |
| `s4_A` − `m3_A` | +$69.10 [−$17.49, +$155.90] | 0.054 | +0.43c [-0.12, +0.99] | -0.16c [-0.45, +0.12] | +0.6pp [+0.2, +1.0] | +0.044 [-0.028, +0.116] | +0.0000 [-0.0000, +0.0000] | +$1.11 [−$10.79, +$8.43] | +$0.00 [−$0.01, +$0.00] |
| `s4_A_kelly` − `s4_A` | +$335.50 [+$209.62, +$467.62] | 0.000 | -0.22c [-0.75, +0.32] | +0.13c [-0.12, +0.39] | -4.0pp [-4.4, -3.5] | +0.042 [-0.035, +0.115] | +0.0000 [+0.0000, +0.0000] | +$26.04 [−$0.35, +$25.69] | +$0.00 [+$0.00, +$0.01] |
| `s4_A_kelly` − `m3_maker` | +$429.70 [+$256.09, +$604.64] | 0.000 | -0.77c [-1.66, +0.16] | -0.24c [-0.70, +0.22] | +0.8pp [-0.2, +1.9] | +0.110 [+0.005, +0.222] | +0.0000 [+0.0000, +0.0000] | +$27.14 [−$4.05, +$25.99] | −$2.09 [−$2.09, −$1.94] |
| `s4_A_kelly` − `s4_maker` | +$307.43 [+$166.99, +$448.23] | 0.000 | -1.71c [-2.41, -0.99] | +0.24c [-0.17, +0.64] | +0.5pp [-0.6, +1.6] | +0.024 [-0.066, +0.115] | +0.0000 [-0.0000, +0.0000] | +$25.60 [−$3.07, +$27.61] | −$1.95 [−$1.95, −$1.72] |
| `s4_A_kelly` − `m3_A` | +$404.60 [+$243.67, +$567.09] | 0.000 | +0.21c [-0.49, +0.92] | -0.03c [-0.40, +0.33] | -3.4pp [-4.0, -2.7] | +0.086 [-0.014, +0.188] | +0.0000 [+0.0000, +0.0000] | +$27.15 [−$4.28, +$28.33] | +$0.00 [+$0.00, +$0.01] |
| `s4_maker` − `m3_maker` | +$122.27 [+$50.87, +$196.04] | 0.000 | +0.94c [+0.28, +1.60] | -0.48c [-0.81, -0.15] | +0.3pp [-0.1, +0.7] | +0.086 [+0.023, +0.148] | +0.0000 [+0.0000, +0.0000] | +$1.54 [−$10.48, +$7.40] | −$0.14 [−$0.37, +$0.00] |
| `m3_A` − `m3_maker` | +$25.10 [−$29.96, +$79.76] | 0.198 | -0.98c [-1.46, -0.47] | -0.21c [-0.59, +0.14] | +4.2pp [+3.3, +5.1] | +0.025 [-0.023, +0.074] | +0.0000 [-0.0000, +0.0000] | −$0.01 [−$7.78, +$6.65] | −$2.09 [−$2.10, −$1.94] |
| `s4_maker` − `s3_maker` | +$50.66 [−$15.45, +$114.32] | 0.072 | +0.37c [-0.22, +0.93] | -0.15c [-0.40, +0.12] | +0.1pp [-0.2, +0.5] | +0.029 [-0.027, +0.085] | +0.0000 [-0.0000, +0.0000] | −$2.30 [−$10.92, +$3.60] | +$0.00 [−$0.10, +$0.09] |

PSR(0) is 1.0000 for every row (T = 462 daily P&Ls, Sharpe 0.34–0.46), so its differences carry no information; DSR at N = 1,369 is 0.000 (cross-trial variance 0.03803, SR0 = 0.652) / 1.000 (null variance, SR0 = 0.156) for every row.

Fixed-Kelly sizer: 6,864 event snapshots, 0 solver errors, 572 quotes sized 0 (not posted), 18,931 admitted orders clipped by Component A's caps; admitted sizes 1: 4,221, 2: 3,654, 3: 9,762, 4: 454, 5: 335, 6: 874. Sizes above 3 occur only where the held opposite side lets the net one-sided cap admit them; the realised worst event never exceeds $3.00.

## 4. Per-city breakdown

Net P&L [95% CI]:

| Row | NY | CHI | MIA | AUS | DEN |
|---|---|---|---|---|---|
| M3 simple maker (`s0`) | +$72.46 [+$25.62, +$116.77] | +$93.78 [+$34.62, +$146.41] | +$104.56 [+$53.17, +$154.98] | +$79.27 [+$28.33, +$128.29] | +$83.43 [+$29.92, +$133.09] |
| `s4` simple maker | +$95.30 [+$43.53, +$144.25] | +$89.20 [+$34.19, +$142.39] | +$123.80 [+$77.43, +$170.38] | +$121.98 [+$63.67, +$177.54] | +$125.49 [+$78.55, +$169.41] |
| M3 + Component A | +$96.32 [+$48.83, +$140.40] | +$88.62 [+$32.40, +$146.47] | +$116.52 [+$67.60, +$165.71] | +$94.53 [+$38.48, +$147.02] | +$62.61 [+$13.36, +$107.03] |
| **`s4` + Component A** | +$102.35 [+$55.19, +$147.72] | +$91.83 [+$36.71, +$146.89] | +$119.22 [+$77.50, +$161.50] | +$121.01 [+$60.85, +$178.45] | +$93.29 [+$48.30, +$134.57] |
| `s4` + A + fixed Kelly (diagnostic) | +$171.36 [+$99.65, +$242.75] | +$143.75 [+$66.13, +$220.98] | +$191.03 [+$113.44, +$268.18] | +$173.03 [+$84.03, +$256.43] | +$184.03 [+$101.42, +$260.70] |

Net c/fill / adverse selection per fill / daily Sharpe / worst event:

| Row | NY | CHI | MIA | AUS | DEN |
|---|---|---|---|---|---|
| M3 simple maker (`s0`) | +3.29c / 2.69c / 0.137 / $3.99 | +4.20c / 3.02c / 0.156 / $4.98 | +4.96c / 2.14c / 0.195 / $4.95 | +3.57c / 2.36c / 0.142 / $4.31 | +3.64c / 3.25c / 0.142 / $5.09 |
| `s4` simple maker | +4.17c / 2.20c / 0.167 / $4.65 | +3.85c / 2.90c / 0.149 / $4.36 | +5.67c / 2.31c / 0.229 / $4.95 | +5.30c / 1.39c / 0.208 / $4.31 | +5.36c / 2.27c / 0.222 / $4.70 |
| M3 + Component A | +3.12c / 2.14c / 0.184 / $2.99 | +2.76c / 2.87c / 0.155 / $2.99 | +4.13c / 1.96c / 0.223 / $3.00 | +2.90c / 1.71c / 0.169 / $2.95 | +1.96c / 3.77c / 0.109 / $3.00 |
| **`s4` + Component A** | +3.29c / 1.85c / 0.189 / $2.99 | +2.87c / 2.82c / 0.160 / $2.98 | +4.16c / 2.17c / 0.220 / $3.00 | +3.70c / 1.61c / 0.204 / $2.96 | +2.92c / 3.17c / 0.162 / $2.98 |

Paired per city (Δ net P&L [95% CI], P(Δ ≤ 0)):

| Pair | NY | CHI | MIA | AUS | DEN |
|---|---|---|---|---|---|
| `s4_A` − `m3_maker` | +$29.89 [−$16.19, +$71.32] (0.09) | −$1.95 [−$43.01, +$39.17] (0.51) | +$14.66 [−$22.98, +$51.30] (0.23) | +$41.74 [+$1.10, +$80.08] (0.02) | +$9.86 [−$31.21, +$51.33] (0.33) |
| `s4_A` − `s4_maker` | +$7.05 [−$16.03, +$30.40] (0.27) | +$2.63 [−$21.88, +$27.63] (0.42) | −$4.58 [−$30.90, +$20.90] (0.67) | −$0.97 [−$22.86, +$20.99] (0.51) | −$32.20 [−$56.21, −$7.29] (1.00) |
| `s4_A` − `m3_A` | +$6.03 [−$40.33, +$51.08] (0.40) | +$3.21 [−$35.53, +$42.62] (0.42) | +$2.70 [−$27.58, +$33.77] (0.45) | +$26.48 [−$10.61, +$62.94] (0.09) | +$30.68 [−$3.43, +$63.91] (0.04) |
| `s4_maker` − `s3_maker` | +$16.39 [−$17.96, +$48.84] (0.18) | −$9.33 [−$36.73, +$16.40] (0.76) | −$6.04 [−$29.45, +$17.42] (0.67) | +$17.39 [−$16.74, +$50.02] (0.18) | +$32.25 [+$3.49, +$60.84] (0.01) |

Leave-one-city-out (pooled Δ net P&L without the city [95% CI]):

| Pair | without NY | without CHI | without MIA | without AUS | without DEN |
|---|---|---|---|---|---|
| `s4_A` − `m3_maker` | +$64.31 [−$15.62, +$148.12] | +$96.15 [+$16.95, +$176.36] | +$79.54 [−$4.61, +$163.85] | +$52.46 [−$35.85, +$134.27] | +$84.34 [+$2.87, +$159.58] |
| `s4_A` − `s4_maker` | −$35.12 [−$83.07, +$11.36] | −$30.70 [−$76.72, +$14.59] | −$23.49 [−$72.54, +$27.82] | −$27.10 [−$76.03, +$18.56] | +$4.13 [−$38.73, +$44.77] |
| `s4_A` − `m3_A` | +$63.07 [−$6.11, +$133.09] | +$65.89 [−$2.50, +$136.28] | +$66.40 [−$15.76, +$145.59] | +$42.62 [−$34.91, +$119.20] | +$38.42 [−$44.78, +$117.83] |

Reading: the `s4` + A gain over the M3 maker is positive in 4 of 5 cities but significant only in AUS; CHI is flat. Removing AUS, NY or MIA alone makes the pooled CI include 0, so the pooled +$94 rests on the combination, not on a broad effect. Against the `s4` simple maker Component A loses everywhere except NY / CHI (small, n.s.), and significantly in DEN (−$32.20 [−$56.21, −$7.29]), where its net c/fill falls 2.44c; without DEN the pair is ~0 (+$4.13).

## 5. Why `s4` jumped over `s3`: where the interaction lives

`s4 − s3` isolates the city-agnostic switch with the two signals present; the interaction `(s4 − s3) − (d1 − s0)` subtracts what the same switch does without the signals (`d1` = M3 + agn). Simple maker ex-17:00 P&L and event log-loss (negative = `s4` better). Diagnostics on already-scored configurations.

| Slice | Event snapshots | Maker Δ `s4 − s3` | Maker interaction | Event LL Δ `s4 − s3` | Event LL interaction |
|---|---|---|---|---|---|
| all | 9,161 | +$50.66 [−$15.45, +$114.32] | +$65.34 [−$15.93, +$152.35] | -0.0023 [-0.0046, -0.0001] | -0.0024 [-0.0047, -0.0002] |
| city KXHIGHNY | 1,828 | +$16.39 [−$17.96, +$48.84] | −$0.44 [−$39.92, +$37.40] | -0.0024 [-0.0066, +0.0019] | -0.0011 [-0.0058, +0.0034] |
| city KXHIGHCHI | 1,829 | −$9.33 [−$36.73, +$16.40] | +$6.41 [−$32.96, +$42.90] | -0.0004 [-0.0050, +0.0041] | +0.0005 [-0.0037, +0.0052] |
| city KXHIGHMIA | 1,831 | −$6.04 [−$29.45, +$17.42] | −$7.82 [−$34.44, +$20.04] | +0.0007 [-0.0045, +0.0056] | +0.0001 [-0.0056, +0.0052] |
| city KXHIGHAUS | 1,835 | +$17.39 [−$16.74, +$50.02] | +$27.72 [−$13.96, +$69.75] | -0.0043 [-0.0104, +0.0013] | -0.0090 [-0.0147, -0.0030] |
| city KXHIGHDEN | 1,838 | +$32.25 [+$3.49, +$60.84] | +$39.47 [+$7.92, +$69.73] | -0.0052 [-0.0103, -0.0001] | -0.0024 [-0.0080, +0.0032] |
| season MAM | 2,145 | +$3.11 [−$29.04, +$39.43] | +$31.14 [−$11.68, +$80.83] | -0.0004 [-0.0050, +0.0044] | -0.0021 [-0.0073, +0.0031] |
| season JJA | 3,410 | +$29.39 [−$10.19, +$71.50] | +$27.62 [−$14.79, +$76.59] | -0.0025 [-0.0056, +0.0009] | -0.0022 [-0.0055, +0.0014] |
| season SON | 1,816 | +$11.54 [−$9.17, +$34.75] | +$2.67 [−$23.58, +$29.39] | -0.0051 [-0.0122, +0.0002] | -0.0059 [-0.0106, -0.0007] |
| season DJF | 1,790 | +$6.62 [−$27.24, +$45.49] | +$3.91 [−$41.57, +$50.95] | -0.0014 [-0.0075, +0.0037] | +0.0005 [-0.0053, +0.0063] |
| anchor 06:00 | 2,267 | +$26.04 [−$1.24, +$53.53] | +$34.91 [+$3.17, +$68.78] | -0.0055 [-0.0098, -0.0011] | -0.0085 [-0.0138, -0.0035] |
| anchor 10:00 | 2,299 | +$18.73 [−$21.24, +$57.52] | +$3.30 [−$52.77, +$56.50] | -0.0035 [-0.0076, +0.0007] | +0.0000 [-0.0052, +0.0051] |
| anchor 14:00 | 2,298 | +$5.89 [−$25.93, +$39.24] | +$27.13 [−$15.68, +$68.93] | +0.0008 [-0.0020, +0.0035] | -0.0003 [-0.0039, +0.0033] |
| anchor 17:00 | 2,297 | — (not traded) | — | -0.0012 [-0.0027, +0.0002] | -0.0008 [-0.0024, +0.0007] |

Concentration over dates (maker `s4 − s3` = +$50.66): 246 dates positive, 210 negative, 6 zero; the top 5 dates carry 48% of the net gain and the top 10% of dates 266% (gross positives far exceed the net: the per-date differences are mostly noise around a small mean). Largest dates: 2026-03-23 +$5.79, 2025-12-12 +$5.41, 2026-02-28 +$4.48, 2026-03-21 +$4.42, 2025-10-17 +$4.11; smallest: 2025-12-15 −$6.56, 2026-06-13 −$4.68, 2026-05-16 −$4.67, 2026-07-08 −$4.22, 2026-01-13 −$3.88.

Assessment (blunt): the `s4` advantage over `s3` is real on log-loss in pooled terms (−0.0023 [−0.0046, −0.0001] here) but it is **not broad**. It sits in AUS (event-LL interaction −0.0090, CI below 0) and DEN (maker +$32.25, CI above 0), at the 06:00 anchor (LL interaction −0.0085, maker interaction +$34.91, both CIs excluding 0) and in SON on log-loss; NY is mixed, CHI and MIA show nothing. The plausible mechanism — without a city id the trees must explain station differences through physical inputs, and LAMP / IFS are those inputs — fits a 06:00 effect (the anchor where the forecast matters most and the observed running maximum the least) and the two most physically distinctive stations (DEN downslope / elevation, AUS humidity / convection). But with five stations the static descriptors still identify each station, so 'agnostic' is not proven transfer, and an effect located in 2 of 5 cities is exactly the kind that may not carry to Philadelphia and Los Angeles.

### 5a. Post-hoc: the LAMP archive gap (2026-03-27 .. 2026-03-29)

Every LAMP cycle of these three dates is absent from the NOAA archive, so `s3` / `s4` run without LAMP features there (60 of 9,161 event snapshots). Post-hoc slice (written after the run; selects nothing):

| Probabilities | Event Δ LL vs market on gap dates (60) | on all other dates |
|---|---|---|
| m3 | -0.0967 | -0.0305 |
| s3_lamp_ifs | -0.0839 | -0.0328 |
| s4_agn | -0.0644 | -0.0352 |

| Row | P&L on gap dates (fills) | P&L on other dates (fills) |
|---|---|---|
| M3 simple maker (`s0`) | +$8.75 (100) | +$424.75 (10,956) |
| `s4` simple maker | +$4.77 (98) | +$551.00 (11,332) |
| M3 + Component A | +$7.74 (126) | +$450.86 (15,451) |
| **`s4` + Component A** | +$2.22 (116) | +$525.48 (15,521) |
| `s3` simple maker | +$5.41 (94) | +$499.70 (11,156) |

On the gap dates `s4` loses most of its edge over the market relative to M3 (−0.064 vs −0.097) and `s4` + A earns $2.22 vs $7.74 for M3 + A. Three dates are far too few for a conclusion, but the direction is the expected failure mode: a model trained with LAMP almost always present degrades when it is absent. Live, a LAMP outage is an operational risk the shadow must monitor (fallback to M3 probabilities is a candidate rule for a future pre-registration, not part of this candidate).

## 6. Unified formal verification gate

Toolchain: Python 3.12.13 (root .venv, read-only), z3-solver 5.5.0.0 from the uv cache on PYTHONPATH (no new wheel, no venv change), hypothesis 6.177.1, pytest 9.2.0. `pytest tests/formal/`: **162 passed, 2 xfailed, 0 failed** in 73 s. Z3 results were counted by wrapping `z3.Solver.check` / `z3.Fixedpoint.query` in a scratch pytest plugin (nothing in the repo changed); Hypothesis examples from `--hypothesis-show-statistics`.

| File | From | Tests | Passed | Z3 UNSAT obligations | Z3 SAT witnesses / negative controls | Hypothesis examples | Model check states / transitions |
|---|---|---|---|---|---|---|---|
| `test_z3_invariants.py` | formal-verification | 66 | 66 | 148 | 29 | 0 | — |
| `test_hypothesis_properties.py` | formal-verification | 29 | 27 + 2 xfail | 0 | 0 | 18,939 | — |
| `test_v2_formal.py` | challenger-v2 | 41 | 41 | 212 | 2 | 7,200 | 72,194 / 1,877,044 |
| `test_v12_formal.py` | challenger-v1-2-orthogonal | 16 | 16 | 29 | 5 | 1,212 | — |
| `test_candidate_formal.py` | candidate-v1-2-a (new) | 12 | 12 | 288 | 0 | 1,200 | — |
| **total** |  | 164 | 162 + 2 xfail | **677** | 36 | **28,551** | **72,194 / 1,877,044** |

The three inherited suites run together unchanged: 95 (formal-verification: 93 + 2 strict xfails) + 41 (challenger-v2: 212 obligations, 72,194 states, 1,877,044 transitions, 7,200 examples) + 16 (challenger-v1.2: 29 obligations) = 152 tests, 150 passed + 2 xfailed, 389 UNSAT obligations — identical to their branch results, so the merge caused no regression. New (`test_candidate_formal.py`): 288 UNSAT obligations proving that `amm.fits_caps` (production code on symbolic integers) bounds every subset / partial fill for order sizes 3..10 (the v2 suite covers 1..2), two Hypothesis properties of the Kelly sizer (whole contracts in [1, 10], every fill subset within $3.00 and the one-sided cap; zero size without edge at fee 0), and the frozen M4 Kelly settings.

**xfails (both strict, both pre-existing spec notes of `formal-verification`, neither touched here):**

- `test_floored_kelly_worst_case_loss_below_bankroll_counterexample`: strict xfail, spec note 3 of formal-verification: kelly.solve_event keeps wealth > 0 only for the continuous optimum; flooring a fractional hedge leg can push the worst-case loss above the bankroll (toy: $1.50 bankroll, cap 2 -> $1.532). Frozen M3 sizing, not changed; the candidate does not use Kelly (the diagnostic Kelly row is clipped by Component A's $3.00 cap, proven for sizes 1..10).
- `test_dev_simulator_cancel_window_matches_the_live_rule`: strict xfail, spec note 2 of formal-verification: the development simulator (dev_stats.maker_fills and sports.v2's M3 pull set) ignores 1-minute candles ending :52-:56, i.e. prints :51:00-:55:59, while the pre-registered live rule pulls :51:00-:56:59. Every maker row in this report, Component A included, inherits this one-minute offset.

Targeted regressions (test_candidate, test_v12, test_v12_leakage, test_real_data_v12, test_v2_backtest, test_shadow, test_shadow_m4, test_kalshi_contracts, test_m3_components, test_arena_components, test_leakage_invariance, test_bracket_math, test_v11, test_v11_leakage): **361 passed, 0 failed**. Full suite: **613 passed, 26 skipped, 2 xfailed, 0 failed** (119 s). Skipped: test_real_data_arena (8), test_real_data_m3 (9), test_real_data_leakage (6) need data/sports.duckdb inside the checkout and copy the 844 MB store to disk (the M3 and leakage ones also read dates after 2026-08-20); test_real_data_v11 (3) clones the whole store, holdout rows included, into memory. All four were deliberately not pointed at the root store. test_real_data_v12 (3) and the real-data test of test_v2_backtest ran against the root store opened read_only=True.

## 7. Trial count

- Before: **1,367** (through Challenger v1.2, diagnostic included).
- New strategy rows scored for the first time: `s4_A` (primary) and `s4_A_kelly` (diagnostic) = **2**.
- Not new: the five reproduced rows (M3 maker, `s4` maker, M3 + A, `s3` maker, `d1` maker), every per-city / season / anchor slice, leave-one-city-out and the LAMP-gap post-hoc slice (slices of scored rows, no new rule). No row was re-scored after a rule change.
- After: **1,369**.

## 8. Frozen spatial out-of-sample specification (not run)

`configs/spatial_oos_phl_lax_frozen.json`: candidate = `s4_agn` probabilities (frozen code `285b490`; every model fitted on the five development stations only) + **Component A** (unit size, M3 pull window, 17:00 excluded; selected by the pre-registered eligibility rule because the simple maker breaks the $3.00 bar), targets `KXHIGHPHIL` / KPHL and `KXHIGHLAX` / KLAX on climate dates 2025-05-16 .. 2026-08-20, all bars pooled: event Δ LL 95% CI < 0; net maker P&L 95% CI > 0; PSR(0) ≥ 0.95; ≥ +1.0c/fill; worst event loss ≤ $3.00; G1 leakage proof passing with planted leaks caught. Running it needs owner sign-off and then exactly one reviewed guard-unlock commit; it is scored once.

On development dates the candidate clears the analogous bars: event Δ LL -0.0354, P&L CI lower bound $406.45, PSR(0) 1.0000, +3.37c/fill, worst event $3.00 — but these are the dates every choice was made on.

## 9. Critical caveats

- **Component A adds nothing to `s4` on P&L.** The combined candidate is worth $28 less than the plain `s4` maker on these dates (CI includes 0). It is frozen for its exposure cap only. If the owner prefers P&L over the $3.00 cap, the honest alternative is the `s4` simple maker with the bar relaxed — that would be a new pre-registration, not a choice to make after seeing OOS data.
- **Everything here is in-sample screening.** M3, v1.1, v1.2 and v2 choices were all made on these 462 dates and 1,369 strategy rows have now been scored on them; DSR under the cross-trial variance is 0 for every row.
- **Why `s4` beat `s3` is not understood well enough.** The gain is an interaction found once, concentrated in AUS / DEN and the 06:00 anchor (section 5), and v1.1 found the agnostic switch slightly harmful with other inputs. Its size should be treated as optimistic; it may not transfer to two new stations.
- **LAMP is missing for 2026-03-27 .. 2026-03-29** (archive gap, 60 event snapshots); on those dates `s4` is worse than M3 (section 5a). Live LAMP outages would hit the candidate the same way.
- **Fill model realism is unproven.** All maker rows use historical 1-minute candles: snapshot quotes assumed live, fill only on a strictly better print, no queue position, no depth, our orders never move the book. Component A quotes one tick inside the touch and is credited with fills from prints at the old touch, so its fill counts are an upper bound. The live L2 shadow (PID 5445) has to establish realised fill rates, queue effects and adverse selection before any of these P&L numbers can be believed.
- **One-minute pull-window offset** (strict xfail above): the simulator ignores prints :51:00–:55:59 while the live rule pulls :51:00–:56:59; every maker row inherits it.
- **Fixed Kelly is not a strategy here**: its P&L is leverage under the caps, its drawdown is ~3x, and its two-sided sizing is degenerate by construction.
- **Settlement source**: the current Kalshi terms list The Weather Company before NWS; the historical labels are NWS-based (see SPEC open questions on CLI vs Kalshi disagreements).

## 10. Disk, daemon, reproduction

| Item | Value |
|---|---|
| `df -h /` start | /dev/disk3s1s1: 460Gi size, 13Gi used, 8.4Gi avail (61% capacity) at 2026-12-20 ~08:05 UTC (session start) |
| `df -h /` end | /dev/disk3s1s1: 460Gi size, 13Gi used, 8.5Gi avail (60% capacity) at 2026-12-20 08:45 UTC (before the final commit) |
| Net disk growth | ≈ 0: the worktree's `data/` holds only symlinks to the v1.2 worktree (0 B); the only new files are code, configs and reports (< 0.5 MB); no wheel installed, no venv created (root `.venv` read-only + z3 from the uv cache on PYTHONPATH); nothing re-downloaded |
| Live shadow daemon | PID 5445 (`.venv/bin/python -m sports.shadow.l2daemon`, root checkout) running throughout; elapsed 04:32:58 at the final check; never signalled, restarted or attached to |
| Stores | `data/sports.duckdb` opened only `read_only=True` (real-data tests); `data/shadow_l2/shadow_l2.duckdb` never opened |

```
export PYTHONPATH=src SPORTS_DATA_DIR=<root checkout>/data      # diagnosis frames; sports.duckdb read-only
ln -s <challenger-v1-2-orthogonal>/data/v12_cache/steps data/v12_cache/steps   # stored v1.2 predictions
python -m sports.candidate.run --out reports/candidate-v1-2-a-dev.json         # ~45 s
python -m sports.candidate.posthoc --out reports/candidate-v1-2-a-posthoc.json
PYTHONPATH=src:<dir with z3> python -m pytest tests/formal/ && python -m pytest
python -m sports.candidate.report --disk-start ... --disk-end ... --daemon ...
```

