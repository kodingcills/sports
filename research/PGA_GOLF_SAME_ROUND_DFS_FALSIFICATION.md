# PGA Tour same-round / same-wave Round Strokes and Birdies DFS correlation stacks: causal OOS falsification (2015-2026)

**Verdict: NO-GO once the lines know how hard the course is playing.** With strictly causal synthetic lines (golfer rolling scoring + prior-edition course history + par + round), 6 golfers in the same round all `Strokes MORE` returns **+39.1% [+18.7%, +60.2%]** and all `LESS` **+17.3% [+3.5%, +32.1%]** on PrizePicks 6-Flex at vigged 48.5% legs. But that profit is almost entirely **tournament-level course/setup/week difficulty that the synthetic line misses and real DFS books price**. After removing each tournament's realized mean residual (oracle course-difficulty stress test, leave-one-out version), the same stacks fall to **-14.4% [-20.8%, -7.8%]** (MORE) and **-20.0% [-25.6%, -14.5%]** (LESS). Within-round pairwise residual correlation drops from Pearson **0.148** to **0.056** after tournament demeaning. Birdies stacks are weaker still: causal 48.5% **+2.4% / +1.0%** (CIs span zero), leave-one-out oracle **-27.2% / -25.9%** (non-LOO oracle -23.4% / -28.1%). The oracle discrete-.5 Birdies MORE stack is +21.4%, but that regime has a 0.520 MORE leg rate; the equalized-leg exact regimes are all negative. The opposite-wave stack (3 AM LESS + 3 PM MORE) is strongly negative everywhere, because AM and PM waves share the same round conditions (cross-wave residual correlation ~0.11).

Capital: $0 live. Paid APIs: $0. BigQuery: $0.

## 1. Live board check (Dec 28, 2026, ~3:13 PM ET)

- PrizePicks `/leagues`: PGA (league 1), EUROGOLF (131), LPGA (256), LIVGOLF (228) all show `projections_count = 0`. `/projections?league_id=1` returned 0 projections.
- Underdog `/v1/over_under_lines`: no Golf/PGA players (sports present: CFB, NHL, FIFA, NFL, international basketball, NBA, CBB, CS).
- So 0 live golf props are posted today, consistent with the PGA offseason before The Sentry in January 2027. Standard vs goblin/demon counts cannot be logged until boards reopen.

## 2. Data

- Source: ESPN public PGA Tour scoreboard JSON (`site.api.espn.com/apis/site/v2/sports/golf/pga/scoreboard?dates=YYYY`), calendar years 2015-2026, parsed in memory (raw JSON never written to disk). Hole-by-hole scores give round strokes, round to-par (`displayValue`), and birdies (holes at -1). Per-round tee times are present from 2016 on (2015 tee times ~84% missing).
- Why not the Kaggle/GitHub CSVs: `stefanjenss/PGA_Tour_EDA` `PGA_Tour_Raw_Data.csv` (the robikscube 2015-2022 mirror) is **tournament-level** (one row per player-tournament, `hole_par` = 288), not round-level, so it cannot support same-round stacks. It was deleted.
- Cleaning: dropped Q-School, Zurich Classic (team), Barracuda (modified Stableford), and match-play cup events; kept rounds 1-4 only (dropped playoff holes); kept only complete 18-hole rounds (`n_holes == 18`), strokes in [57, 95], hole-sum equal to round strokes, round par (strokes - to-par) in [69, 73]. Duplicate `(event, round, player)` rows: 0.
- Birdies: counted from hole score-types only when the hole-level to-par reconciles with the round to-par; 1,454 rows (0.71%) have inconsistent hole score-types and are excluded from Birdies tests. ESPN's own per-round birdie stat is zeroed out for many rounds (notably 2015-2017 R4), so it was not used.
- Compact panel: `data/spl167/pga_rounds.parquet` (zstd), **204,023 player-rounds**, **528 tournaments**, 2,109 tournament-rounds, 2015-01-09 to 2026-12-03.
- Waves: for R1/R2 rounds played on a single tee-date, tee times sorted and split at the largest gap; a wave round requires a gap >= 60 min and each wave 30-70% of the field. 619 wave rounds in the full panel; multi-day (weather-delayed) rounds excluded from wave tests. Tee-time clock offsets for overseas events do not matter because only ordering within a round is used.
- Course key: tournament names normalized across sponsor renames (e.g., Northern Trust Open / Genesis Open / The Genesis Invitational). Rotating venues (U.S. Open, PGA Championship, THE CJ CUP, BMW, FedEx events) keep one key, so their prior-edition course history is noisy; the oracle stress test does not depend on course keys.

## 3. Causal design

- Chronological split by tournament start: IS = 211 tournaments before 2019-08-08, OOS = 317 tournaments from 2019-08-08 through Dec 2026 (OOS years 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026).
- Primary sample: golfer has >= 8 prior completed rounds. IS primary rows 75,911; OOS primary rows 115,310 across 1,266 tournament-round clusters and 317 tournament clusters.
- Golfer features: rolling mean score-to-par (and birdies) over the last 30 completed rounds, shrunk toward the causal global mean (k = 5), updated **only after the whole tournament finishes** (events starting the same day are updated together).
- Course features: mean score-to-par (birdies) of **prior editions** of the same tournament only, falling back to the causal global mean. Course par and round number (R2/R3/R4 dummies) included. **The realized field average of the current round or tournament is never a feature.**
- Lines: OLS fit on IS primary rows only.

| Line model | IS R2 | OOS R2 | OOS MAE | IS R2 no course history | OOS R2 no course history | discrete .5 OOS MORE rate |
|---|---:|---:|---:|---:|---:|---:|
| strokes | 0.103 | 0.121 | 2.40 | 0.056 | 0.046 | 0.515 |
| birdies | 0.051 | 0.067 | 1.37 | 0.021 | 0.022 | 0.515 |

Line models are weak (Strokes OOS R2 0.12, Birdies 0.07): golfer skill explains little of an 18-hole score, and course/setup/weather dominate. That is exactly why unmodeled course difficulty leaks into same-round correlation.

Line variants compared throughout:

- **causal**: IS-OLS with prior-edition course history (primary).
- **nocourse**: IS-OLS without any course history (naive; shows how much correlation is course baseline).
- **priorcourse**: causal prediction re-centred per tournament so the tournament's mean prediction equals par + prior-edition course mean to-par (course difficulty as known from history).
- **oracle**: causal residual minus the realized tournament mean residual (leave-one-out check also run). Removes tournament-level course/setup/week difficulty, leaving only round-to-round weather/pin variance within the tournament. This is the conservative bound for sharp DFS lines, which know the course, setup and forecast. It is slightly harsh because the tournament mean also averages the round-specific shocks (about 1/4 of each round's shock), but it is the right test of whether anything beyond course difficulty is left.

Leg regimes: `oos_exact_50`, `oos_exact_485` (primary, vigged), `oos_exact_470` set pooled-OOS residual quantiles (same convention as earlier DFS reports); `wy_exact_485` sets thresholds within each calendar year; `cal_disc_50` uses IS-calibrated discrete .5 lines (variant-adjusted consistently).

Slips: 25 random draws of 6 (or 5) distinct golfers per tournament-round, pooled. `PGA-WAVE-*` draws 6 golfers from the same AM or PM wave. `PGA-WAVE-DIFF` = 3 AM Strokes LESS + 3 PM Strokes MORE; `PGA-WAVE-DIFFREV` = 3 AM MORE + 3 PM LESS. `CTRL-6P` = 6 golfers from 6 different tournaments in the same calendar year. 95% CIs: 2,000-draw cluster bootstrap, clustered by tournament-round and separately by tournament (tournament-clustered CIs are the ones quoted; they are wider). Payouts: PP 6-Flex 25x/2x/0.4x, PP 6-Power 37.5x, PP 5-Flex 10x/2x/0.4x, UD 5-Insured 10x/2.5x.

## 4. Correlation and variance decomposition (primary OOS)

| Stat / line variant | within-round Pearson r | Spearman rho | tournament-demeaned r | tournament-demeaned rho | phi MORE (48.5) | phi LESS (48.5) | within-wave r | cross-wave r | var share: between tournaments | between rounds within tournament | within round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| strokes / causal | 0.148 | 0.141 | 0.055 | 0.053 | 0.095 | 0.092 | 0.133 | 0.115 | 0.097 | 0.058 | 0.845 |
| strokes / nocourse | 0.215 | 0.207 | 0.055 | 0.053 | 0.143 | 0.140 | 0.197 | 0.171 | 0.168 | 0.053 | 0.778 |
| strokes / priorcourse | 0.145 | 0.137 | 0.055 | 0.053 | 0.091 | 0.090 | 0.132 | 0.109 | 0.094 | 0.058 | 0.848 |
| strokes / oracle | 0.056 | 0.054 | 0.055 | 0.053 | 0.036 | 0.035 | 0.049 | 0.023 | 0.000 | 0.064 | 0.935 |
| birdies / causal | 0.093 | 0.091 | 0.030 | 0.029 | 0.065 | 0.065 | 0.083 | 0.078 | 0.064 | 0.038 | 0.898 |
| birdies / nocourse | 0.133 | 0.130 | 0.031 | 0.030 | 0.095 | 0.094 | 0.120 | 0.112 | 0.105 | 0.036 | 0.859 |
| birdies / priorcourse | 0.094 | 0.091 | 0.030 | 0.028 | 0.067 | 0.066 | 0.084 | 0.077 | 0.065 | 0.038 | 0.897 |
| birdies / oracle | 0.031 | 0.029 | 0.030 | 0.029 | 0.024 | 0.025 | 0.027 | 0.010 | 0.000 | 0.040 | 0.960 |

For Strokes with causal lines, about 9.7% of residual variance is between tournaments and only 5.8% is between rounds within a tournament. Most of the shared movement is the whole tournament playing harder or easier than the line expects, not day-to-day weather. AM wave mean residual -0.02 vs PM +0.25 strokes.

## 5. Main results: Strokes, primary OOS, vigged 48.5% legs

### Strokes / causal / oos_exact_485

| Slip | n slips | ROI | 95% CI (round clusters) | 95% CI (tournament clusters) | top-rung lift | beTop | beScale | all-rung haircut 0.85x / 0.75x / 0.65x / 0.55x | diff vs CTRL (tourn. CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| PGA-RND-6O | 31,650 | +39.1% | [+25.3, +55.1] | [+18.7, +60.2] | 3.35 | 16.03 | 0.719 | +18.2% / +4.3% / -9.6% / -23.5% | +78.4 [+59.4, +99.5] |
| PGA-RND-6U | 31,650 | +17.3% | [+7.0, +27.5] | [+3.5, +32.1] | 2.63 | 19.94 | 0.852 | -0.3% / -12.0% / -23.7% / -35.5% | +58.8 [+45.2, +71.9] |
| PGA-RND-6O PP6P | 31,650 | +63.5% | [+42.9, +84.4] | [+35.1, +93.8] | 3.35 | 22.93 | 0.612 | +39.0% / +22.6% / +6.3% / -10.1% | +110.7 [+84.1, +139.8] |
| PGA-RND-6U PP6P | 31,650 | +28.4% | [+14.2, +41.7] | [+10.4, +46.0] | 2.63 | 29.20 | 0.779 | +9.2% / -3.7% / -16.5% / -29.4% | +77.6 [+59.5, +96.4] |
| PGA-RND-5O PP5F | 31,650 | +5.1% | [-1.7, +12.3] | [-5.7, +16.0] | 2.35 | 9.20 | 0.952 | -10.7% / -21.2% / -31.7% / -42.2% | +37.5 [+28.0, +47.1] |
| PGA-RND-5U PP5F | 31,650 | -0.9% | [-6.8, +5.5] | [-9.9, +8.5] | 2.07 | 10.16 | 1.009 | -15.8% / -25.7% / -35.6% / -45.5% | +33.2 [+25.6, +41.2] |
| PGA-RND-5O UD5I | 31,650 | +2.9% | [-4.6, +10.7] | [-8.6, +14.6] | 2.35 | 9.53 | 0.971 | -12.5% / -22.8% / -33.1% / -43.4% | +40.4 [+30.5, +50.6] |
| PGA-RND-5U UD5I | 31,650 | -2.8% | [-8.6, +3.6] | [-11.9, +6.7] | 2.07 | 10.50 | 1.028 | -17.3% / -27.1% / -36.8% / -46.5% | +36.4 [+28.2, +45.1] |
| PGA-WAVE-6O | 20,550 | +32.3% | [+13.9, +51.7] | [+11.8, +55.2] | 3.10 | 16.98 | 0.756 | +12.5% / -0.7% / -14.0% / -27.2% |  |
| PGA-WAVE-6U | 20,550 | +15.5% | [-0.1, +32.1] | [-2.6, +36.2] | 2.61 | 20.42 | 0.865 | -1.8% / -13.3% / -24.9% / -36.4% |  |
| PGA-WAVE-DIFF | 10,275 | -34.0% | [-41.3, -26.3] | [-41.1, -25.8] | 1.18 | 47.10 | 1.515 | -43.9% / -50.5% / -57.1% / -63.7% |  |
| PGA-WAVE-DIFFREV | 10,275 | -55.9% | [-61.5, -50.2] | [-61.0, -50.7] | 0.70 | 86.13 | 2.269 | -62.5% / -66.9% / -71.4% / -75.8% |  |
| CTRL-6P-O | 31,650 | -39.3% | [-42.7, -35.9] | [-42.9, -35.5] | 1.08 | 52.87 | 1.647 | -48.4% / -54.5% / -60.5% / -66.6% |  |
| CTRL-6P-U | 31,650 | -41.4% | [-44.6, -37.9] | [-44.8, -37.7] | 1.04 | 55.58 | 1.708 | -50.2% / -56.1% / -61.9% / -67.8% |  |

### Strokes / nocourse / oos_exact_485

| Slip | n slips | ROI | 95% CI (round clusters) | 95% CI (tournament clusters) | top-rung lift | beTop | beScale | all-rung haircut 0.85x / 0.75x / 0.65x / 0.55x | diff vs CTRL (tourn. CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| PGA-RND-6O | 31,650 | +84.3% | [+65.2, +103.4] | [+54.4, +114.7] | 4.69 | 11.18 | 0.542 | +56.7% / +38.3% / +19.8% / +1.4% | +127.1 [+99.5, +156.3] |
| PGA-RND-6U | 31,650 | +60.5% | [+45.9, +75.3] | [+37.8, +83.9] | 3.88 | 13.02 | 0.623 | +36.4% / +20.3% / +4.3% / -11.7% | +99.4 [+77.1, +122.4] |
| PGA-RND-6O PP6P | 31,650 | +128.8% | [+102.1, +156.8] | [+88.6, +173.4] | 4.69 | 16.39 | 0.437 | +94.5% / +71.6% / +48.7% / +25.8% | +180.8 [+140.7, +223.9] |
| PGA-RND-6U PP6P | 31,650 | +89.3% | [+69.3, +108.1] | [+60.0, +121.2] | 3.88 | 19.81 | 0.528 | +60.9% / +42.0% / +23.1% / +4.1% | +138.0 [+107.8, +170.6] |
| PGA-RND-5O PP5F | 31,650 | +22.9% | [+13.3, +32.7] | [+7.4, +38.6] | 3.05 | 7.21 | 0.814 | +4.5% / -7.8% / -20.1% / -32.4% | +58.2 [+44.9, +72.6] |
| PGA-RND-5U PP5F | 31,650 | +18.6% | [+10.8, +26.2] | [+6.4, +31.2] | 2.73 | 7.46 | 0.843 | +0.8% / -11.0% / -22.9% / -34.8% | +47.6 [+36.3, +59.4] |
| PGA-RND-5O UD5I | 31,650 | +22.0% | [+12.9, +31.6] | [+6.9, +38.5] | 3.05 | 7.32 | 0.820 | +3.7% / -8.5% / -20.7% / -32.9% | +62.6 [+48.5, +77.1] |
| PGA-RND-5U UD5I | 31,650 | +18.1% | [+10.1, +26.0] | [+5.3, +30.6] | 2.73 | 7.53 | 0.847 | +0.4% / -11.4% / -23.3% / -35.1% | +52.0 [+41.0, +64.0] |
| PGA-WAVE-6O | 20,550 | +74.0% | [+47.0, +104.2] | [+38.7, +111.1] | 4.36 | 11.94 | 0.575 | +47.9% / +30.5% / +13.1% / -4.3% |  |
| PGA-WAVE-6U | 20,550 | +40.9% | [+22.0, +60.2] | [+18.6, +65.5] | 3.31 | 15.50 | 0.710 | +19.7% / +5.6% / -8.4% / -22.5% |  |
| PGA-WAVE-DIFF | 10,275 | -40.3% | [-46.7, -33.6] | [-47.1, -33.8] | 1.02 | 55.26 | 1.676 | -49.3% / -55.3% / -61.2% / -67.2% |  |
| PGA-WAVE-DIFFREV | 10,275 | -63.7% | [-68.1, -58.8] | [-68.5, -58.6] | 0.49 | 124.23 | 2.758 | -69.2% / -72.8% / -76.4% / -80.1% |  |
| CTRL-6P-O | 31,650 | -42.8% | [-46.2, -39.1] | [-46.7, -38.7] | 0.98 | 58.44 | 1.748 | -51.4% / -57.1% / -62.8% / -68.5% |  |
| CTRL-6P-U | 31,650 | -38.9% | [-42.3, -35.7] | [-42.8, -35.1] | 1.05 | 53.43 | 1.636 | -48.1% / -54.2% / -60.3% / -66.4% |  |

### Strokes / priorcourse / oos_exact_485

| Slip | n slips | ROI | 95% CI (round clusters) | 95% CI (tournament clusters) | top-rung lift | beTop | beScale | all-rung haircut 0.85x / 0.75x / 0.65x / 0.55x | diff vs CTRL (tourn. CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| PGA-RND-6O | 31,650 | +33.1% | [+19.4, +48.7] | [+14.1, +54.7] | 3.17 | 16.99 | 0.751 | +13.1% / -0.2% / -13.5% / -26.8% | +74.3 [+55.2, +94.4] |
| PGA-RND-6U | 31,650 | +25.5% | [+13.8, +37.2] | [+9.8, +42.9] | 2.89 | 18.21 | 0.797 | +6.7% / -5.9% / -18.4% / -31.0% | +66.0 [+50.6, +82.0] |
| PGA-RND-6O PP6P | 31,650 | +54.9% | [+34.4, +76.1] | [+27.5, +84.2] | 3.17 | 24.22 | 0.646 | +31.6% / +16.1% / +0.7% / -14.8% | +104.0 [+77.6, +132.1] |
| PGA-RND-6U PP6P | 31,650 | +40.9% | [+24.6, +57.3] | [+19.0, +64.3] | 2.89 | 26.62 | 0.710 | +19.7% / +5.7% / -8.4% / -22.5% | +90.3 [+69.7, +114.2] |
| PGA-RND-5O PP5F | 31,650 | -0.1% | [-6.9, +7.1] | [-10.4, +10.6] | 2.18 | 10.02 | 1.001 | -15.1% / -25.1% / -35.1% / -45.1% | +32.8 [+24.1, +42.5] |
| PGA-RND-5U PP5F | 31,650 | +0.1% | [-5.6, +6.6] | [-8.5, +9.5] | 2.10 | 9.98 | 0.999 | -14.9% / -24.9% / -34.9% / -44.9% | +32.2 [+24.2, +40.7] |
| PGA-RND-5O UD5I | 31,650 | -2.4% | [-9.5, +4.7] | [-12.5, +8.7] | 2.18 | 10.41 | 1.025 | -17.0% / -26.8% / -36.6% / -46.3% | +35.5 [+26.2, +45.8] |
| PGA-RND-5U UD5I | 31,650 | -1.9% | [-7.8, +4.9] | [-11.2, +7.9] | 2.10 | 10.34 | 1.020 | -16.6% / -26.5% / -36.3% / -46.1% | +34.8 [+26.3, +43.7] |
| PGA-WAVE-6O | 20,550 | +31.6% | [+12.1, +53.5] | [+8.0, +54.7] | 3.06 | 17.06 | 0.760 | +11.9% / -1.3% / -14.4% / -27.6% |  |
| PGA-WAVE-6U | 20,550 | +4.4% | [-9.9, +19.6] | [-12.8, +24.4] | 2.28 | 23.53 | 0.958 | -11.3% / -21.7% / -32.2% / -42.6% |  |
| PGA-WAVE-DIFF | 10,275 | -38.4% | [-45.2, -31.7] | [-45.2, -31.6] | 1.03 | 53.59 | 1.623 | -47.6% / -53.8% / -60.0% / -66.1% |  |
| PGA-WAVE-DIFFREV | 10,275 | -55.4% | [-60.9, -49.6] | [-61.2, -49.6] | 0.71 | 84.95 | 2.244 | -62.1% / -66.6% / -71.0% / -75.5% |  |
| CTRL-6P-O | 31,650 | -41.2% | [-44.5, -37.9] | [-45.1, -37.1] | 1.04 | 55.39 | 1.701 | -50.0% / -55.9% / -61.8% / -67.7% |  |
| CTRL-6P-U | 31,650 | -40.5% | [-44.0, -36.9] | [-44.3, -36.8] | 1.04 | 55.04 | 1.681 | -49.4% / -55.4% / -61.3% / -67.3% |  |

### Strokes / oracle / oos_exact_485

| Slip | n slips | ROI | 95% CI (round clusters) | 95% CI (tournament clusters) | top-rung lift | beTop | beScale | all-rung haircut 0.85x / 0.75x / 0.65x / 0.55x | diff vs CTRL (tourn. CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| PGA-RND-6O | 31,650 | -13.5% | [-21.1, -5.2] | [-20.4, -6.8] | 1.80 | 30.77 | 1.157 | -26.5% / -35.2% / -43.8% / -52.4% | +30.3 [+23.4, +38.0] |
| PGA-RND-6U | 31,650 | -18.4% | [-25.0, -11.5] | [-24.4, -12.4] | 1.63 | 33.69 | 1.225 | -30.6% / -38.8% / -47.0% / -55.1% | +23.3 [+16.8, +29.8] |
| PGA-RND-6O PP6P | 31,650 | -12.0% | [-22.5, -1.2] | [-21.6, -2.7] | 1.80 | 42.60 | 1.136 | -25.2% / -34.0% / -42.8% / -51.6% | +41.6 [+31.0, +52.4] |
| PGA-RND-6U PP6P | 31,650 | -20.6% | [-30.1, -11.7] | [-28.8, -12.5] | 1.63 | 47.24 | 1.260 | -32.5% / -40.5% / -48.4% / -56.3% | +30.0 [+20.4, +38.8] |
| PGA-RND-5O PP5F | 31,650 | -19.6% | [-24.2, -15.1] | [-23.1, -16.1] | 1.44 | 15.06 | 1.244 | -31.7% / -39.7% / -47.7% / -55.8% | +12.4 [+8.4, +16.3] |
| PGA-RND-5U PP5F | 31,650 | -20.4% | [-24.6, -16.1] | [-23.8, -16.8] | 1.41 | 15.39 | 1.256 | -32.3% / -40.3% / -48.2% / -56.2% | +12.3 [+8.6, +16.2] |
| PGA-RND-5O UD5I | 31,650 | -23.3% | [-28.0, -18.7] | [-26.9, -19.7] | 1.44 | 16.01 | 1.303 | -34.8% / -42.4% / -50.1% / -57.8% | +13.6 [+9.5, +17.7] |
| PGA-RND-5U UD5I | 31,650 | -24.2% | [-28.5, -19.8] | [-27.8, -20.4] | 1.41 | 16.40 | 1.319 | -35.6% / -43.2% / -50.7% / -58.3% | +13.5 [+9.4, +17.8] |
| PGA-WAVE-6O | 20,550 | -16.7% | [-25.4, -7.3] | [-25.1, -8.2] | 1.70 | 32.54 | 1.200 | -29.2% / -37.5% / -45.8% / -54.2% |  |
| PGA-WAVE-6U | 20,550 | -24.0% | [-31.5, -15.5] | [-31.9, -16.0] | 1.52 | 37.14 | 1.317 | -35.4% / -43.0% / -50.6% / -58.2% |  |
| PGA-WAVE-DIFF | 10,275 | -32.8% | [-39.9, -25.1] | [-40.6, -25.2] | 1.17 | 46.46 | 1.488 | -42.9% / -49.6% / -56.3% / -63.0% |  |
| PGA-WAVE-DIFFREV | 10,275 | -50.3% | [-56.4, -44.0] | [-56.0, -44.4] | 0.84 | 71.12 | 2.011 | -57.7% / -62.7% / -67.7% / -72.6% |  |
| CTRL-6P-O | 31,650 | -43.8% | [-47.1, -40.5] | [-47.1, -40.7] | 0.95 | 60.40 | 1.781 | -52.3% / -57.9% / -63.5% / -69.1% |  |
| CTRL-6P-U | 31,650 | -41.7% | [-44.8, -38.4] | [-44.8, -38.5] | 1.01 | 56.68 | 1.716 | -50.5% / -56.3% / -62.1% / -68.0% |  |

## 6. Strokes regime robustness (6-Flex)

| Line variant | regime | leg MORE / LESS rate | PGA-RND-6O | PGA-RND-6U | PGA-WAVE-6O | PGA-WAVE-6U | PGA-WAVE-DIFF |
|---|---|---|---|---|---|---|---|
| causal | oos_exact_50 | 0.500 / 0.500 | +53.1% [+30.9, +76.8] | +36.6% [+19.8, +53.2] | +46.0% [+22.0, +70.4] | +28.9% [+9.4, +49.3] | -30.8% [-37.5, -23.7] |
| causal | oos_exact_485 | 0.485 / 0.485 | +39.1% [+18.7, +60.2] | +17.3% [+3.5, +32.1] | +32.3% [+11.8, +55.2] | +15.5% [-2.6, +36.2] | -34.0% [-41.1, -25.8] |
| causal | oos_exact_470 | 0.470 / 0.470 | +27.9% [+8.9, +51.3] | +7.2% [-6.3, +21.0] | +14.5% [-5.3, +36.1] | +1.0% [-16.2, +18.4] | -45.3% [-51.5, -38.1] |
| causal | wy_exact_485 | 0.485 / 0.485 | +34.3% [+14.6, +54.1] | +22.3% [+8.7, +38.8] | +30.0% [+9.1, +52.3] | +9.0% [-7.1, +26.4] | -35.6% [-42.1, -28.7] |
| causal | cal_disc_50 | 0.515 / 0.485 | +70.9% [+47.4, +96.1] | +21.2% [+7.1, +36.2] | +63.0% [+39.7, +88.5] | +10.9% [-5.6, +29.0] | -22.0% [-29.4, -14.6] |
| nocourse | oos_exact_50 | 0.500 / 0.500 | +100.4% [+69.1, +133.4] | +81.5% [+57.2, +108.6] | +96.6% [+59.8, +136.8] | +58.7% [+35.4, +84.2] | -34.5% [-41.3, -27.2] |
| nocourse | oos_exact_485 | 0.485 / 0.485 | +84.3% [+54.4, +114.7] | +60.5% [+37.8, +83.9] | +74.0% [+38.7, +111.1] | +40.9% [+18.6, +65.5] | -40.3% [-47.1, -33.8] |
| nocourse | oos_exact_470 | 0.470 / 0.470 | +68.6% [+41.2, +100.1] | +45.4% [+25.5, +67.4] | +70.5% [+34.4, +107.7] | +21.5% [+1.8, +43.1] | -48.6% [-54.7, -42.2] |
| nocourse | wy_exact_485 | 0.485 / 0.485 | +80.8% [+52.9, +112.9] | +58.8% [+35.8, +84.0] | +69.9% [+36.8, +106.8] | +39.6% [+16.8, +63.5] | -41.4% [-48.0, -34.6] |
| nocourse | cal_disc_50 | 0.492 / 0.508 | +97.5% [+64.8, +131.5] | +92.2% [+66.9, +118.8] | +92.6% [+54.4, +133.1] | +71.5% [+45.7, +100.6] | -34.1% [-41.5, -26.7] |
| priorcourse | oos_exact_50 | 0.500 / 0.500 | +48.3% [+28.0, +71.3] | +40.5% [+23.5, +59.6] | +48.8% [+26.0, +76.4] | +20.9% [+1.4, +42.4] | -28.1% [-35.4, -20.6] |
| priorcourse | oos_exact_485 | 0.485 / 0.485 | +33.1% [+14.1, +54.7] | +25.5% [+9.8, +42.9] | +31.6% [+8.0, +54.7] | +4.4% [-12.8, +24.4] | -38.4% [-45.2, -31.6] |
| priorcourse | oos_exact_470 | 0.470 / 0.470 | +20.7% [+2.2, +40.7] | +11.4% [-2.6, +26.3] | +21.0% [-0.0, +44.6] | -0.7% [-18.7, +19.1] | -43.4% [-49.3, -37.0] |
| priorcourse | wy_exact_485 | 0.485 / 0.485 | +31.3% [+11.5, +51.9] | +25.4% [+10.1, +42.8] | +30.5% [+9.2, +54.9] | +4.7% [-13.0, +23.0] | -39.1% [-45.4, -32.6] |
| priorcourse | cal_disc_50 | 0.466 / 0.534 | +22.0% [+4.5, +42.3] | +73.5% [+54.2, +94.3] | +9.8% [-9.0, +31.0] | +51.0% [+31.0, +72.9] | -23.6% [-31.8, -15.4] |
| oracle | oos_exact_50 | 0.500 / 0.500 | -3.8% [-10.6, +3.2] | -6.0% [-12.6, +1.1] | -6.4% [-15.3, +3.3] | -15.1% [-23.2, -6.6] | -17.3% [-25.5, -8.9] |
| oracle | oos_exact_485 | 0.485 / 0.485 | -13.5% [-20.4, -6.8] | -18.4% [-24.4, -12.4] | -16.7% [-25.1, -8.2] | -24.0% [-31.9, -16.0] | -32.8% [-40.6, -25.2] |
| oracle | oos_exact_470 | 0.470 / 0.470 | -23.3% [-29.1, -16.9] | -26.2% [-31.6, -20.7] | -33.2% [-39.5, -26.5] | -33.8% [-41.2, -25.7] | -37.7% [-44.6, -30.5] |
| oracle | wy_exact_485 | 0.485 / 0.485 | -13.8% [-20.0, -7.2] | -18.7% [-24.8, -12.3] | -18.6% [-26.6, -10.4] | -26.7% [-34.4, -18.3] | -28.1% [-35.9, -19.8] |
| oracle | cal_disc_50 | 0.501 / 0.499 | +2.3% [-5.6, +10.2] | -0.9% [-7.9, +6.5] | +4.3% [-6.0, +15.5] | -8.4% [-19.7, +3.7] | -15.7% [-24.5, -6.6] |

Discrete .5 lines are asymmetric (causal OOS MORE rate 0.515), which inflates MORE stacks and deflates LESS stacks; the exact-quantile regimes equalize leg rates and are the fair comparison.

## 7. Birdies

| Line variant | regime | PGA-BIRD-6O (6 Birdies MORE) | PGA-BIRD-6U (6 Birdies LESS) | PGA-WAVE-6O | PGA-WAVE-6U |
|---|---|---|---|---|---|
| causal | oos_exact_50 | +19.5% [+6.6, +33.9] | +17.9% [+3.3, +34.3] | +10.2% [-4.9, +26.0] | +20.5% [+3.8, +38.5] |
| causal | oos_exact_485 | +2.4% [-9.3, +14.8] | +1.0% [-12.8, +15.6] | -9.4% [-22.3, +4.5] | +9.5% [-7.3, +29.3] |
| causal | oos_exact_470 | -10.2% [-20.9, +1.2] | -6.7% [-19.4, +6.6] | -20.3% [-33.2, -6.2] | -7.3% [-21.7, +7.6] |
| causal | wy_exact_485 | +4.7% [-7.1, +17.4] | +8.7% [-4.2, +22.9] | -7.7% [-21.6, +6.4] | +7.3% [-9.5, +24.4] |
| causal | cal_disc_50 | +32.2% [+18.5, +47.3] | +6.1% [-7.5, +21.5] | +19.0% [+4.0, +34.9] | +7.9% [-7.2, +25.0] |
| nocourse | oos_exact_50 | +44.5% [+26.0, +62.0] | +43.9% [+22.7, +66.8] | +27.7% [+8.0, +49.8] | +37.2% [+13.4, +62.8] |
| nocourse | oos_exact_485 | +23.1% [+7.7, +39.7] | +30.8% [+11.3, +52.7] | +16.2% [-2.8, +37.1] | +32.7% [+9.6, +56.9] |
| nocourse | oos_exact_470 | +10.0% [-4.2, +26.1] | +10.6% [-7.3, +28.2] | +9.3% [-10.7, +31.7] | +25.0% [+3.5, +47.4] |
| nocourse | wy_exact_485 | +29.8% [+14.1, +47.4] | +30.7% [+12.4, +49.9] | +12.8% [-3.9, +31.5] | +33.4% [+10.2, +59.4] |
| nocourse | cal_disc_50 | +71.9% [+49.4, +95.4] | +11.6% [-4.2, +29.8] | +26.4% [+7.6, +46.1] | +16.7% [-2.0, +37.1] |
| priorcourse | oos_exact_50 | +25.2% [+11.2, +40.2] | +17.4% [+1.7, +35.8] | -1.9% [-16.6, +14.4] | +24.6% [+7.0, +44.5] |
| priorcourse | oos_exact_485 | +10.0% [-4.0, +23.9] | +8.2% [-7.5, +25.1] | -10.8% [-24.6, +4.8] | +7.8% [-8.7, +24.2] |
| priorcourse | oos_exact_470 | +0.4% [-12.5, +13.9] | -5.7% [-18.0, +8.1] | -21.8% [-34.9, -8.3] | -7.5% [-20.9, +8.5] |
| priorcourse | wy_exact_485 | +11.2% [-2.3, +25.3] | +6.7% [-7.8, +21.9] | -10.3% [-24.3, +4.7] | +5.7% [-8.6, +22.5] |
| priorcourse | cal_disc_50 | +39.6% [+25.4, +55.7] | +6.1% [-7.7, +21.3] | +16.6% [+0.2, +34.0] | +9.2% [-6.6, +25.6] |
| oracle | oos_exact_50 | -13.2% [-18.8, -7.1] | -13.3% [-19.2, -7.4] | -19.3% [-26.9, -11.9] | -9.9% [-17.8, -1.4] |
| oracle | oos_exact_485 | -23.4% [-29.1, -17.8] | -28.1% [-33.4, -22.6] | -31.7% [-38.9, -24.1] | -24.7% [-31.7, -17.1] |
| oracle | oos_exact_470 | -37.1% [-41.4, -32.6] | -35.8% [-40.2, -31.2] | -39.0% [-45.9, -32.3] | -34.7% [-41.1, -27.7] |
| oracle | wy_exact_485 | -24.9% [-30.1, -19.7] | -29.4% [-34.3, -24.9] | -33.6% [-39.9, -27.2] | -26.9% [-34.7, -18.7] |
| oracle | cal_disc_50 | +21.4% [+10.8, +33.3] | -17.6% [-25.6, -8.9] | +11.3% [-1.8, +25.3] | -13.1% [-24.5, -0.3] |

## 8. Year-by-year stability (6-Flex, oos_exact_485)

| Year | Strokes causal 6O | Strokes causal 6U | Strokes oracle 6O | Strokes oracle 6U | Birdies causal 6O | Birdies causal 6U | Birdies oracle 6O | Birdies oracle 6U |
|---|---|---|---|---|---|---|---|---|
| 2019 | +8.9% [-38.4, +63.2] | -18.9% [-55.2, +23.9] | -20.9% [-43.1, +3.9] | -31.7% [-50.1, -10.9] | -16.2% [-58.6, +36.5] | -4.1% [-37.3, +31.7] | -50.6% [-65.3, -35.5] | -26.1% [-45.0, -6.7] |
| 2020 | +100.4% [+0.0, +229.9] | +43.7% [-2.0, +96.3] | -15.9% [-32.2, +1.7] | -10.7% [-24.7, +5.2] | +22.7% [-23.5, +78.2] | +33.6% [-20.0, +100.6] | -22.4% [-37.7, -5.6] | -34.1% [-53.8, -11.1] |
| 2021 | +24.3% [-16.3, +71.0] | +21.5% [-14.4, +63.8] | -14.1% [-31.9, +6.6] | -28.1% [-43.2, -10.4] | +9.9% [-20.2, +42.6] | -3.5% [-32.3, +33.7] | -23.5% [-39.6, -5.9] | -22.4% [-37.7, -6.1] |
| 2022 | +42.9% [-2.9, +90.0] | +22.7% [-12.2, +64.6] | -13.3% [-28.1, +1.8] | -20.3% [-32.0, -8.3] | +12.7% [-26.4, +59.6] | +21.8% [-18.3, +69.3] | -21.2% [-33.3, -7.6] | -25.0% [-38.6, -10.1] |
| 2023 | +19.2% [-17.6, +59.6] | +14.7% [-20.7, +55.0] | -12.9% [-29.0, +6.3] | -21.6% [-32.6, -10.2] | +4.6% [-22.5, +33.5] | +2.5% [-27.5, +36.2] | -33.6% [-45.4, -21.7] | -32.0% [-43.9, -19.1] |
| 2024 | +34.7% [-7.7, +82.4] | +35.6% [-3.6, +82.8] | -25.0% [-40.2, -8.8] | -8.3% [-22.7, +9.2] | -1.4% [-28.0, +31.9] | +10.9% [-24.5, +51.5] | -28.5% [-42.0, -13.3] | -27.9% [-38.4, -17.5] |
| 2025 | +80.5% [+21.9, +145.9] | +25.1% [-10.9, +65.2] | +6.5% [-18.0, +35.7] | -11.0% [-26.7, +5.6] | -1.5% [-27.7, +26.4] | +6.3% [-23.4, +40.4] | -27.2% [-41.7, -11.5] | -13.7% [-29.1, +1.1] |
| 2026 | +3.8% [-21.8, +31.5] | +4.6% [-28.8, +41.5] | -20.4% [-34.3, -4.6] | -13.6% [-29.2, +3.2] | -13.4% [-36.0, +12.4] | -6.5% [-29.8, +21.2] | -29.8% [-41.1, -17.6] | -34.1% [-43.8, -23.4] |

Oracle Strokes 6O is negative in 7 of 8 OOS years (2025 +6.5%, CI spans zero). 2019 OOS is a partial year (from Aug 8).

## 9. Subsets and extra stress tests (Strokes, 6-Flex, oos_exact_485)

| Subset | causal 6O | causal 6U | oracle 6O | oracle 6U |
|---|---|---|---|---|
| R1R2 | +28.8% [+8.3, +53.5] | +20.0% [+3.6, +37.7] | -20.1% [-28.2, -11.8] | -25.2% [-32.6, -17.4] |
| R3R4 | +48.6% [+22.8, +76.9] | +31.3% [+13.5, +50.9] | -8.3% [-19.7, +4.0] | -10.5% [-20.7, +0.8] |
| single_course | +41.5% [+20.8, +63.4] | +22.3% [+6.5, +38.3] | -14.2% [-21.5, -6.2] | -19.4% [-25.3, -13.5] |

Causal adjustment using only **earlier rounds of the same tournament** (known before later rounds; R2-R4 OOS only):

| Residual | 6O ROI | 6U ROI | within-round r |
|---|---|---|---|
| causal, R2-R4 | +44.5% [+21.6, +67.5] | +20.0% [+4.4, +35.6] | 0.155 |
| minus mean field residual of earlier rounds of same tournament | +23.2% [+6.8, +39.7] | +13.1% [-0.0, +26.5] | 0.125 |
| oracle tournament-demeaned, R2-R4 | -19.5% [-26.2, -12.4] | -24.6% [-30.5, -18.3] | 0.045 |

Leave-one-out oracle (tournament mean excludes the golfer's own residual), full OOS:

| Stat | LOO tournament oracle 6O | LOO tournament oracle 6U | r | LOO round-mean removed 6O (sanity) |
|---|---|---|---:|---|
| strokes | -14.4% [-20.8, -7.8] | -20.0% [-25.6, -14.5] | 0.056 | -45.1% |
| birdies | -27.2% [-32.2, -21.6] | -25.9% [-31.6, -19.8] | 0.030 | -47.3% |

Earlier rounds of the same tournament predict the current round's field residual (corr 0.573), and adjusting for them cuts the causal 6O from +44.5% to +23.2% on R2-R4, but leaves it positive: prior rounds only partly reveal how the course is playing relative to what books know. The oracle, which removes the full tournament-level component, turns it negative.

## 10. Interpretation and flaws

- The hypothesis was that same-round golfers share weather/setup shocks that DFS correlation rules might not haircut because they are not teammates. The shared shock is real, but most of it is **tournament-level**: the course and setup play harder or easier than prior editions for the whole week. DFS books set round-specific lines using course history, setup and weather forecasts, so they already price most of that. What remains after removing tournament-level difficulty (within-round r ~0.05) is too small to beat 6-Flex vig: oracle 6-Flex ROI is -13% to -20% for Strokes and about -26% for Birdies.
- Even the causal positive result is thin on haircut margin: Strokes causal 6O beScale 0.719 (survives a ~28% all-rung haircut), 6U 0.852, and 5-pick variants are ~0%. Correlation haircuts on same-event legs would likely remove it.
- Synthetic lines, not archived PrizePicks/Underdog golf lines. Real lines could be sharper (worse for us) than the causal synthetic lines, which is why the oracle bound matters.
- The oracle uses realized tournament outcomes, so it is a diagnostic bound, not a tradable line. It slightly over-removes because the tournament mean includes part of each round's own shock; the leave-one-out version gives the same conclusion.
- Tee times are missing for most of 2015, so wave tests effectively start in 2016. Wave labels come from the largest tee-time gap, which can misclassify unusual tee sheets.
- Multi-course rotation events (Farmers, Pebble Beach, AT&T/American Express, RSM) mix courses within a round; excluding them (single_course) does not change the result.

## 11. Capital, disk, what's left

- $0 live capital, $0 paid APIs, $0 BigQuery.
- `data/spl167/` holds the compact parquet plus small result summaries, well under 2 MB; raw downloads deleted.
- Unanswered: actual signed-in correlation-adjusted multipliers for same-tournament golf legs, and real archived golf prop lines. Neither is likely to rescue a stack that is negative once course difficulty is priced.
- PGA same-round / same-wave Strokes and Birdies stacks are closed as NO-GO. Remaining DFS correlation leads stay CS2, LoL/Dota 2, Soccer passes, UFC and Valorant, all pending the signed-in multiplier check.

Reproduce: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/pga_golf_same_round_dfs_falsification.py` (reads `data/spl167/pga_rounds.parquet`, writes `data/spl167/results_summary.json.gz`).
