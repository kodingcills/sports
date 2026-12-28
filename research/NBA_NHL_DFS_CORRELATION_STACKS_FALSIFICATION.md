# NBA & NHL Same-Game DFS Pick'em Correlation Stacks: Multi-Season Offline Falsification

Date: Dec 28, 2026 (ET). Cost: `$0` live capital, `$0` paid APIs, `$0` BigQuery. No orders placed; `src/` untouched.
Script: `research/nba_nhl_dfs_correlation_stacks_falsification.py`. Compact cache (`1.84 MB` total, gitignored) in `data/spl149/`.

## Verdict: CONDITIONAL for NHL Top-Line/PP1 6-Pick Scoring Stacks (`NHL-B3`), NO-GO for NHL Goalie+Shooters (`Family A`), NO-GO for NBA (`Family C`)

- **NHL Family B (Same-Team Top-Line / PP1 Scoring Stack — `CONDITIONAL`):** Same-team NHL scoring correlations are large and stable across all five seasons (`C1 pts + W1 pts`: OOS `phi = +0.204 [+0.183, +0.227]`, `rho = +0.299`; `C1 pts + D1 pts`: `phi = +0.179 [+0.155, +0.203]`, `rho = +0.234`). On held-out 2024–2026 OOS (`3,234` games), the two-team-legal **2-game 3+3 6-pick Flex stack `NHL-B3` (`2x(C1_pts_O + W1_pts_O + D1_pts_O)`)** returned **`+26.8% [+13.7%, +41.4%]`** at IS-calibrated `exact_50` (`p = 0.505`, `2.24x` all-hit lift, **`+54.6% [+35.4%, +73.5%]`** vs cross-game uncorrelated control), **`+13.6% [+0.9%, +27.1%]`** on IS-calibrated discrete `.5` lines (`p = 0.490`), and **`+13.0% [+0.8%, +27.4%]`** at vig-penalized `exact_485` (`p = 0.490`). Under a zero-drift exact-OOS `50.03%` marginal check, `NHL-B3` returned **`+21.5% [+8.2%, +34.9%]`** and was positive in every OOS season (`2024–25`: `+28.0%`, `2025–26`: `+13.9%`, `2026–27 YTD`: `+23.6%`).
  - **Tighter haircut ceiling than NFL:** `NHL-B3` breaks even at a 6-pick top rung of **`17.79x–18.91x`** (vs `25.0x` base, or **`0.789–0.823`** proportional scale across all rungs) at `50%` legs, and **`20.87x–22.20x`** at `48.5–49.0%` legs. By comparison, the NFL 6-pick legal stack (`9104ade`) broke even at `11.00x` (`14.73x` without same-player WR yds+rec). This stays **CONDITIONAL** until live signed-in PrizePicks/Underdog multiplier quotes confirm that 6-pick correlated NHL points stacks pay above `~19x–21x` on standard `~50%` legs.
- **NHL Family A (Goalie Saves + Opposing Shooters — `NO-GO`):** Physical shot-volume correlation is real and stable (`G saves O + opp SOG1/2/3 O`: OOS `phi = +0.154` to `+0.187`, `rho = +0.241` to `+0.255`; anti-correlation control `NHL-A_ANTI` cratered to `-38.0% [-41.6%, -33.9%]`). However, **opposing goalies are negatively correlated (`phi = -0.086 [-0.125, -0.050]`, `rho = -0.148`)** because shot share is zero-sum, causing every same-game dual-goalie stack (`NHL-A1/A2/A3`) to lose `-2.0%` to `-12.8%`. Removing the opposing goalie via a 2-game `3+3` stack (`NHL-A6`: `2x(G+2oSOG)`) yields only `+6.5% [-5.7%, +19.2%]` (`+2.4% [-9.9%, +14.6%]` zero-drift `50.0%`, `beTop = 24.16x`), turns negative at `48.5%` (`-6.2%` to `-9.7%`), and dies under even a `15%` top-rung haircut (`-4.5%` to `-8.1%`).
- **NBA Family C (PG Assists + Teammate Scorers + Opp Shootout — `NO-GO`):** Confirmed on `5,331` regular-season games (`7x` larger than `9104ade`). Distinct-player NBA correlations are stable but too weak (`PG ast + SC1 pts`: OOS `phi = +0.086 [+0.059, +0.113]`, `rho = +0.126`; `SC1 + SC2`: `+0.020`; cross-team `SC1 + oSC1`: `+0.033`). Every template (`0/8`) is negative in `exact_50` (`-15.2%` to `-26.6%`) and `exact_485` (`-23.9%` to `-40.3%`); even at zero-drift exact-OOS `50.00%` legs, `NBA-C1 (5p)` is `-9.9% [-17.0%, -2.8%]` and `NBA-C2 (6p)` is `-0.6% [-15.4%, +15.2%]` (`beTop = 25.20x`).

---

## 1. Data, Calendar Split & Leak-Free Methodology

| Sport | Source (Free Public) | Total Games | IS (2022–23 & 2023–24) | OOS (2024–25, 2025–26, 2026–27 YTD) | Cache Size |
|---|---|---|---|---|---|
| **NHL** | ESPN NHL boxscores + `data/spl109/nhl_games.parquet` official starter reconciliation | `5,858` (`11,716` team-games) | `2,624` games (`2022-10-07`..`2024-04-18`) | `3,234` games (`2024-10-04`..`2026-12-26`) | `1.10 MB` |
| **NBA** | sportsdataverse ESPN NBA regular-season player boxscores (`season_type == 2`) | `5,331` (`10,662` team-games) | `2,384` games (`2022-10-28`..`2024-04-14`) | `2,947` games (`2024-10-22`..`2026-12-27`) | `0.73 MB` |

**Anti-leakage & DFS-rule controls:**
1. **Strictly causal role assignment:** All roles (`G`, `SOG1–3`, `C1`, `W1`, `D1`, `PG`, `SC1–2`) use only rolling prior-15-game means strictly shifted before `game_date` (minimum `5` prior games). All same-team legs are strictly distinct players (PrizePicks/Underdog standard-slip compliant).
2. **Zero goalie pull-survivorship bias:** Starting goalies are reconciled against official NHL pre-game starters (`h_starter_sv`/`a_starter_sv`) and are **never** filtered on post-game `TOI` (a pulled starter grades as a loss on Saves MORE). Skaters/NBA players require `TOI > 0` / `minutes > 0`, matching DFS DNP void rules.
3. **Home/away balanced 2-game slips & cross-game controls:** Two-game `3+3` / `3+2` stacks pair `Home(game i) + Away(game i+1)` and `Away(game i) + Home(game i+1)` symmetrically to eliminate home-ice marginal drift. Cross-game uncorrelated controls take the exact same leg roles from `len(legs)` distinct games on the same date.
4. **Four calibration regimes (all parameters fit on IS ONLY):**
   - `exact_50`: Causal residual `actual - prior15_mean` thresholded at IS 50.0th percentile + IS boundary tie-breaker.
   - `exact_485`: Same, forced to a vig-penalized **`48.5%`** IS marginal hit rate.
   - `cal_disc_50`: Realistic discrete `.5` line (`floor(prior15_mean + delta_IS) + 0.5`) with `delta_IS` chosen on IS so IS hit rate `<= 50.0%`.
   - `raw_causal`: Unshifted prior-15 median rounded to `.5` (or `0.5`/`1.5` for NHL points/assists, cross-checked against live Dec 28 PrizePicks/Underdog boards in `data/spl147/snapshot_2.json.gz`).
5. **Inference:** All ROI and `(correlated - control)` 95% CIs use `2,000` game-date-clustered bootstrap resamples.

---

## 2. Empirical Pairwise Correlation Matrix (IS vs OOS, `exact_50`)

| Pair | IS `phi` | IS `rho` (resid) | OOS `n` | OOS `phi` [95% CI] | OOS `rho` (resid) | OOS Joint Lift |
|---|---:|---:|---:|---|---:|---:|
| **NHL G saves O + opp SOG1 O** | +0.193 | +0.273 | 6,331 | **+0.187 [+0.164, +0.212]** | +0.255 | 1.186 |
| **NHL G saves O + opp SOG2 O** | +0.164 | +0.232 | 6,331 | **+0.173 [+0.147, +0.198]** | +0.252 | 1.170 |
| **NHL G saves O + opp SOG3 O** | +0.184 | +0.246 | 6,331 | **+0.154 [+0.130, +0.180]** | +0.241 | 1.158 |
| NHL G saves U + opp SOG1 O (anti) | -0.192 | -0.273 | 6,331 | -0.187 [-0.209, -0.163] | -0.255 | 0.816 |
| **NHL G saves O + opp G saves O** | -0.044 | -0.109 | 6,196 | **-0.086 [-0.125, -0.050]** | **-0.148** | **0.913** |
| NHL opp SOG1 O + opp SOG2 O | +0.026 | +0.036 | 6,468 | +0.030 [+0.004, +0.056] | +0.061 | 1.029 |
| **NHL C1 pts O + W1 pts O (same team)** | +0.231 | +0.322 | 6,468 | **+0.204 [+0.183, +0.227]** | **+0.299** | **1.200** |
| **NHL C1 pts O + D1 pts O (same team)** | +0.157 | +0.226 | 6,468 | **+0.179 [+0.155, +0.203]** | **+0.234** | **1.178** |
| NHL C1 pts O + D1 ast O (same team) | +0.125 | +0.197 | 6,468 | +0.135 [+0.112, +0.158] | +0.202 | 1.131 |
| NHL W1 pts O + D1 ast O (same team) | +0.123 | +0.214 | 6,468 | +0.130 [+0.108, +0.153] | +0.183 | 1.123 |
| NHL C1 pts O + opp C1 pts O (cross) | -0.014 | -0.015 | 6,468 | -0.001 [-0.034, +0.033] | -0.008 | 0.999 |
| NBA PG ast O + SC1 pts O (same team) | +0.090 | +0.139 | 5,894 | +0.086 [+0.059, +0.113] | +0.126 | 1.090 |
| NBA PG ast O + SC2 pts O (same team) | +0.084 | +0.123 | 5,894 | +0.076 [+0.051, +0.102] | +0.122 | 1.082 |
| NBA SC1 pts O + SC2 pts O (same team) | +0.010 | +0.001 | 5,894 | +0.020 [-0.005, +0.044] | +0.015 | 1.021 |
| NBA SC1 pts O + opp SC1 pts O (cross) | +0.039 | +0.041 | 5,894 | +0.033 [-0.005, +0.070] | +0.048 | 1.034 |
| NBA PG ast O + opp PG ast O (cross) | +0.045 | +0.044 | 5,894 | +0.022 [-0.013, +0.055] | +0.036 | 1.023 |

---

## 3. Out-of-Sample Slip ROI, Cross-Game Control Lift & Haircut Ceilings

Base payout tables: `PP_6_Flex` (`25x / 2x / 0.4x`), `PP_5_Flex` (`10x / 2x / 0.4x`), `UD_5_Ins` (`10x / 2.5x`), `PP_4_Pow` (`10x`), `PP_4_Flex` (`6x / 1.5x`), `PP_3_Pow` (`6x`), `PP_3_Flex` (`3x / 1x`).

### 3A. IS-Calibrated `exact_50` (OOS 2024–2026)

| Template | Payout | Slips | Avg `p` | All-Hit Lift | OOS ROI [95% CI] | Diff vs Uncorr. Ctrl [95% CI] | BE Top Rung | BE All-Rung Scale | Top `0.85x` ROI | Top `0.75x` ROI |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| **NHL-B3 6p (2-game 3+3): `2x(C1+W1+D1pts)`** | `PP_6_Flex` | 6,438 | 0.505 | **2.24x** | **+26.8% [+13.7%, +41.4%]** | **+54.6% [+35.4%, +73.5%]** | **17.79x** | **0.789** | **+12.8%** | **+3.6%** |
| **NHL-B2b 6p: `C1+W1+D1pts + opp`** | `PP_6_Flex` | 3,234 | 0.505 | 1.96x | **+15.9% [+0.7%, +31.1%]** | +51.6% [+35.1%, +68.8%] | 20.11x | 0.863 | +3.7% | -4.4% |
| NHL-B2 6p: `C1+W1+D1ast + opp` | `PP_6_Flex` | 3,234 | 0.508 | 1.85x | +13.8% [+0.1%, +30.3%] | +46.5% [+30.3%, +64.0%] | 20.68x | 0.879 | +1.8% | -6.1% |
| NHL-B4 5p (2-game 3+2): `(C1+W1+D1)+(C1+W1)` | `PP_5_Flex` | 6,438 | 0.505 | 1.81x | +5.7% [-0.7%, +12.8%] | +33.7% [+24.7%, +42.7%] | 9.04x | 0.946 | -3.2% | -9.2% |
| NHL-B4 5p (2-game 3+2) | `UD_5_Ins` | 6,438 | 0.505 | 1.81x | +3.7% [-3.4%, +11.1%] | +36.8% [+27.4%, +46.0%] | 9.37x | 0.964 | -5.2% | -11.2% |
| NHL-B1 5p: `C1+W1+D1ast+oC1+oW1` | `PP_5_Flex` | 6,468 | 0.507 | 1.60x | +0.4% [-6.4%, +7.6%] | +26.2% [+18.9%, +33.7%] | 9.92x | 0.996 | -7.6% | -13.0% |
| NHL-B6 3p (same-team diag): `C1+W1+D1pts` | `PP_3_Pow` | 6,468 | 0.505 | 1.46x | +12.3% [+7.1%, +18.1%] | +41.4% [+33.7%, +48.9%] | 5.34x | 0.890 | -4.5% | -15.8% |
| NHL-A6 6p (2-game 3+3): `2x(G+2oSOG)` | `PP_6_Flex` | 6,164 | 0.504 | 1.78x | +6.5% [-5.7%, +19.2%] | +31.9% [+13.7%, +48.4%] | 22.80x | 0.939 | -4.5% | -11.9% |
| NHL-A5 3p: `G+2oSOG` (2-team legal) | `PP_3_Pow` | 6,331 | 0.504 | 1.36x | +4.4% [-1.0%, +9.8%] | +20.6% [+12.7%, +28.8%] | 5.75x | 0.958 | -11.2% | -21.7% |
| NHL-A3 6p: `G+2oSOG+oG+2SOG` | `PP_6_Flex` | 3,098 | 0.504 | 1.66x | -2.0% [-15.6%, +12.4%] | +28.0% [+11.3%, +45.4%] | 25.74x | 1.020 | -12.2% | -18.9% |
| NHL-A4 4p: `G+3oSOG` | `PP_4_Pow` | 6,331 | 0.500 | 1.56x | -2.5% [-9.4%, +4.9%] | +23.3% [+12.9%, +34.0%] | 10.26x | 1.026 | -17.2% | -26.9% |
| NHL-A1 5p: `G+3oSOG+oG` | `PP_5_Flex` | 6,196 | 0.500 | 1.31x | -12.8% [-18.3%, -7.2%] | +6.3% [-0.7%, +13.7%] | 13.14x | 1.147 | -19.0% | -23.0% |
| NHL-A2 6p: `G+3oSOG+oG+SOG1` | `PP_6_Flex` | 6,196 | 0.501 | 1.41x | -12.6% [-22.4%, -1.9%] | +11.7% [-4.0%, +27.6%] | 30.67x | 1.144 | -21.0% | -26.5% |
| NHL-A_ANTI 5p: `G_U+3oSOG+oG_U` | `PP_5_Flex` | 6,196 | 0.501 | 0.61x | **-38.0% [-41.6%, -33.9%]** | — | 29.77x | 1.612 | -40.8% | -42.8% |
| NBA-C2 6p: `PGast+SC1+SC2 + opp` | `PP_6_Flex` | 2,947 | 0.485 | 1.75x | -15.2% [-28.7%, -0.8%] | +20.8% [+3.1%, +37.2%] | 31.67x | 1.179 | -23.7% | -29.4% |
| NBA-C1 5p: `PGast+SC1+SC2+oSC1+oPGast` | `PP_5_Flex` | 5,894 | 0.486 | 1.46x | -18.3% [-24.8%, -11.7%] | +15.4% [+8.3%, +22.6%] | 14.63x | 1.224 | -24.2% | -28.2% |
| NBA-C3 6p (2-game 3+3): `2x(PGast+SC1+SC2)` | `PP_6_Flex` | 5,878 | 0.485 | 1.41x | -26.6% [-35.8%, -16.9%] | +19.5% [+4.8%, +32.9%] | 39.49x | 1.363 | -33.5% | -38.1% |

### 3B. Vig-Penalized `exact_485`, Discrete `.5` (`cal_disc_50`) & Zero-Drift Exact-OOS Sensitivity

| Template | Regime | Avg `p` | All-Hit Lift | OOS ROI [95% CI] | BE Top Rung | BE All Scale | Top `0.85x` ROI |
|---|---|---:|---:|---|---:|---:|---:|
| **NHL-B3 6p (`2x(C1+W1+D1pts)`)** | IS `exact_485` | 0.490 | 2.36x | **+13.0% [+0.8%, +27.4%]** | **21.02x** | 0.885 | +0.8% |
| **NHL-B3 6p (`2x(C1+W1+D1pts)`)** | IS `cal_disc_50` | 0.490 | 2.39x | **+13.6% [+0.9%, +27.1%]** | **20.87x** | 0.880 | +1.4% |
| **NHL-B3 6p (`2x(C1+W1+D1pts)`)** | Zero-drift OOS `50.0%` | 0.5003 | 2.25x | **+21.5% [+8.2%, +34.9%]** | **18.91x** | 0.823 | +8.2% |
| **NHL-B3 6p (`2x(C1+W1+D1pts)`)** | Zero-drift OOS `48.5%` | 0.4853 | 2.39x | +8.8% [-3.7%, +22.1%] | 22.20x | 0.920 | -3.0% |
| NHL-B2b 6p (`C1+W1+D1pts + opp`) | IS `exact_485` | 0.490 | 2.10x | +3.5% [-10.3%, +18.2%] | 23.78x | 0.966 | -7.3% |
| NHL-A6 6p (`2x(G+2oSOG)`) | IS `exact_485` | 0.490 | 1.82x | -6.2% [-17.8%, +5.8%] | 27.48x | 1.066 | -15.7% |
| NHL-A6 6p (`2x(G+2oSOG)`) | Zero-drift OOS `50.0%` | 0.5001 | 1.78x | +2.4% [-9.9%, +14.6%] | 24.16x | 0.977 | -8.1% |
| NBA-C1 5p (`PGast+SC1+SC2+oSC1+oPGast`) | Zero-drift OOS `50.0%` | 0.5000 | 1.46x | -9.9% [-17.0%, -2.8%] | 12.17x | 1.110 | — |
| NBA-C2 6p (`PGast+SC1+SC2 + opp`) | Zero-drift OOS `50.0%` | 0.5000 | 1.78x | -0.6% [-15.4%, +15.2%] | 25.20x | 1.006 | — |

**Per-season OOS stability for `NHL-B3` (zero-drift `exact_50`):**
- `2024–25` (`n = 2,604`): `p = 0.498`, lift `2.51x`, ROI **`+28.0% [+7.9%, +48.6%]`**, `beTop = 17.70x`
- `2025–26` (`n = 2,614`): `p = 0.501`, lift `2.04x`, ROI **`+13.9% [-6.0%, +36.5%]`**, `beTop = 20.68x`
- `2026–27 YTD` (`n = 1,220`): `p = 0.504`, lift `2.17x`, ROI **`+23.6% [-5.3%, +56.5%]`**, `beTop = 18.30x`

---

## 4. Practical Caveats & Next Gate

1. **Live correlation multiplier check is the sole decisive gate:** Both surviving correlation leads—NFL (`9104ade`, 6-pick breakeven `11.00x`/`14.73x`) and NHL `NHL-B3` (6-pick breakeven `17.79x–18.91x` at `50%`, `20.87x–22.20x` at `48.5–49.0%`)—can be verified in 30 seconds at `$0` inside a signed-in PrizePicks or Underdog account by building one 6-pick slip and reading the quoted payout before submitting.
2. **NHL `points` line granularity (`raw_causal` warning):** Unshifted `raw_causal` lines (`0.5` if prior-15 mean `< 1.0`, else `1.5`) averaged only `p = 0.401` on `NHL-B3` (ROI `-45.8%`), because moving a top scorer from `0.5` to `1.5` points drops hit rate below `40%`. On live Dec 28 boards (`data/spl147/snapshot_2.json.gz`), PrizePicks listed `19` standard NHL `points` (`0.5`) legs and Underdog listed `13` (`0.5`), while high-scoring stars are often pushed to `demon`/`goblin` tiers or variable multipliers. Only standard `~50%`-implied legs (or legs whose sharp Pinnacle/consensus fair probability is `>= 49–50%`) qualify.
3. **Closed tracks:** NBA correlation stacking (`5,331` games) and NHL goalie+shooters stacking (`Family A`) are cleanly falsified and closed.
