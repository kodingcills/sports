# Live NHL-B3 Board Eligibility Audit & Multi-Season MLB Batting-Order DFS Correlation Stacks Falsification

Date: Dec 28, 2026 (ET). Cost: `$0` live capital, `$0` paid APIs, `$0` BigQuery. No orders placed; `src/` untouched.
Script: `research/nhl_board_and_mlb_dfs_correlation_falsification.py`. Compact cache (`1.0 MB` total, gitignored) in `data/spl150/`.

## Executive Verdict

1. **Part 1 — Live NHL-B3 Board Eligibility Audit: `NO-GO` (KILLED BY LIVE BOARD STRUCTURE).**
   - Across all **14 NHL teams** on today's 7-game slate (Mon Dec 28, 2026), **`0 / 14` teams** on PrizePicks and **`0 / 14` teams** on Underdog have a `C + W + D` trio of standard `1.0x` `Points` legs, and only **`1 / 14` teams** (`WSH`: 2 centers + 2 wings, 0 defensemen) even has `>= 3` standard `Points` legs of any position.
   - Because `NHL-B3` (`a99d2bc`) requires **2 distinct teams (2 games)** with 3 standard `1.0x` `Points` legs each, **zero `NHL-B3` slips can be constructed on tonight's 7-game slate**.
   - PrizePicks and Underdog systematically fence off top-line/PP1 scorers: of the **42 true `C1 / W1 / D1` stars** across the 14 teams, **`28 / 42` (`66.7%`)** have their `0.5` Points line locked in PrizePicks **`goblin`** (discounted payout) with `1.5` in **`demon`**, `8 / 42` are `demon`-only, `1 / 42` unlisted, and only **`5 / 42` (`11.9%`)** are standard `0.5`. On Underdog, **`35 / 42` (`83.3%`)** are `variable_mult`-only, `4 / 42` unlisted, and only **`3 / 42` (`7.1%`)** are standard `1.0x/1.0x`.
   - **`NHL-B3` is closed.**

2. **Part 2 — Multi-Season MLB Batting-Order DFS Correlation Stacks (`11,699` games, `2022–2026`): `NO-GO` on `TB`, `H`, `5-pick`, and vigged/haircut `HRR` (marginal `beTop = 19.4x–22.2x` on unhaircut `1-game 4+2 HRR` only).**
   - Same-team MLB top-of-order correlation is real and stable for `H+R+RBI` (`HRR`, OOS `phi = +0.145` to `+0.163`, `rho = +0.200` to `+0.214`) and `Runs` (`R`, `phi = +0.141` to `+0.211`), beating cross-game uncorrelated controls (`MLB-C`: `-33.2%`) by `+44%` to `+50%`.
   - However, **the correlation ceiling is too thin for real DFS pricing**:
     - `Total Bases (TB)` and `Hits (H)` stacks fail outright (`phi = +0.030` to `+0.050`; OOS ROI `-14.2%` to `-39.5%` across all 4 regimes).
     - `Runs (R)` stacks look strong at continuous `50%` (`+14.2%` to `+23.8%`) but **collapse on discrete `.5` lines (`cal_disc_50`: `-15.4%` to `-15.7%`, `p = 0.441`)**, the same low-count `0.5` discretization trap that killed `NHL-B3`.
     - The strongest MLB template (**`MLB-A6_4plus2_HRR_6p`**, 1-game `Bat1-4 + opp Bat1-2` on `H+R+RBI` MORE) posts **`+16.2% [+7.3%, +24.9%]`** at `exact_50` (`beTop = 20.19x`) and **`+19.4% [+10.6%, +28.8%]`** at zero-drift `oos_exact_50` (`beTop = 19.43x`), **but drops to `+8.6% [+0.1%, +17.3%]` (`beTop = 22.22x`, `-3.0%` at a `15%` top-rung haircut) on discrete `.5` lines and `+2.1% [-6.0%, +10.3%]` (`beTop = 24.26x`, `-8.7%` at a `15%` haircut) at vig-penalized `48.5%` legs.**
     - Compared to **NFL 6-pick Flex (`9104ade`, `beTop = 11.00x–14.73x`, surviving `40%+` haircuts)**, MLB `HRR` has almost no haircut cushion and is off-season until March 2027.

---

## Part 1: Live NHL-B3 Board Eligibility Audit (Mon Dec 28, 2026)

### 1.1 Slate & Data Sources
- **Slate:** 7 NHL games / 14 teams (`VGK@MIN`, `DET@BUF`, `NSH@FLA`, `EDM@WSH`, `TBL@CAR`, `SJS@WPG`, `LAK@VAN`).
- **Board snapshots:** `data/spl147/snapshot_{0,1,2}.json.gz` (10:02, 10:07, 10:12 AM ET) plus 1 polite fresh midday PrizePicks check (11:05 AM ET, HTTP 200; Underdog returned HTTP 426 on the unauthenticated midday probe). PrizePicks standard `Points` count was identical across all 4 checks (**`19`**); Underdog was `14 / 13 / 13` across T0/T1/T2.
- **Roster/role reconciliation:** Official NHL API (`/v1/schedule/2026-12-28` + `/v1/club-stats/{team}/now` for all 14 teams). `100%` of standard `Points` legs matched cleanly (`0` unmatched).

### 1.2 Full-Slate Tier Breakdown (T2, 10:12 AM ET)

| Venue | Stat | Total | Standard (`1.0x`) | Goblin (Discounted) | Demon / Variable-Mult | Standard Share |
|---|---|---:|---:|---:|---:|---:|
| **PrizePicks** | **Points** | `491` | **`19`** (all `0.5`) | `48` (all `0.5`) | `424` (`0.5: 187, 1.5: 123, 2.5: 95, 3.5: 19`) | **`3.9%`** |
| **PrizePicks** | Assists | `389` | `14` | `8` | `367` | `3.6%` |
| **PrizePicks** | Goals | `295` | `0` | `0` | `295` | `0.0%` |
| **PrizePicks** | Shots on Goal | `491` | `59` | `120` | `312` | `12.0%` |
| **PrizePicks** | Saves | `27` | `3` | `12` | `12` | `11.1%` |
| **Underdog** | **Points** | `112` | **`13`** (all `0.5`) | — | `99` (`0.5: 86, 1.5: 13`) | **`11.6%`** |
| **Underdog** | Assists | `112` | `6` | — | `106` | `5.4%` |
| **Underdog** | Shots on Goal | `102` | `22` | — | `80` | `21.6%` |
| **Underdog** | Saves | `1` | `0` | — | `1` | `0.0%` |

### 1.3 Per-Team Standard `Points` Eligibility & True `C1/W1/D1` Tiering (All 14 Teams)

| Team | PP Std Pts (`C/W/D`) | UD Std Pts (`C/W/D`) | Eligible `>=3` / `C+W+D`? | True `C1` / `W1` / `D1` (Season PPG, Pinnacle `0.5` Shin Fair `p`, PP Tier) |
|---|---:|---:|---|---|
| `VGK` | `2` (`1C, 1W`) | `1` (`1W`) | No / No | Eichel (`1.15`, `66.6%`, `goblin`), Marner (`1.22`, `goblin`), Theodore (`0.36`, `36.4%`, `demon`) |
| `MIN` | `0` | `0` | No / No | Eriksson Ek (`0.80`, `55.2%`, `goblin`), Kaprizov (`1.51`, `goblin`), Q. Hughes (`1.26`, `goblin`) |
| `DET` | `2` (`1C, 1D`) | `1` (`1D`) | No / No | Larkin (`0.60`, unlisted), Raymond (`0.97`, `62.6%`, `goblin`), Edvinsson (`0.62`, `demon`) |
| `BUF` | `0` | `0` | No / No | Thompson (`1.16`, `goblin`), Benson (`1.11`, `61.6%`, `goblin`), Dahlin (`0.97`, `66.3%`, `goblin`) |
| `NSH` | `1` (`1W`) | `1` (`1W`) | No / No | Stamkos (`1.05`, `60.1%`, `goblin`), Forsberg (`1.10`, `62.6%`, `goblin`), Josi (`1.00`, `57.1%`, `goblin`) |
| `FLA` | `2` (`1C, 1D`) | `1` (`1C`) | No / No | Reinhart (`0.95`, `64.3%`, `goblin`), Tkachuk (`1.31`, `goblin`), **S. Jones** (`0.97`, `51.6%`, `standard`) |
| `EDM` | `0` | `0` | No / No | McDavid (`2.12`, `goblin`), Podkolzin (`0.78`, `42.9%`, `demon`), Bouchard (`1.43`, `62.6%`, `goblin`) |
| `WSH` | **`4`** (`2C, 2W`) | **`4`** (`2C, 2W`) | **Yes (any 3) / No (`0D`)** | **Strome** (`0.83`, `52.2%`, `std`), **Leonard** (`0.86`, `51.6%`, `std`), C. Hutson (`0.97`, `57.5%`, `goblin`) |
| `TBL` | `1` (`1D`) | `0` | No / No | Guentzel (`1.05`, `57.1%`, `goblin`), Kucherov (`1.29`, `goblin`), **Carlson** (`0.76`, `47.3%`, `std`) |
| `CAR` | `2` (`1W, 1D`) | `2` (`1W, 1D`) | No / No | Aho (`1.32`, `67.1%`, `goblin`), Blake (`1.03`, `58.4%`, `goblin`), **Gostisbehere** (`0.78`, `50.5%`, `std`) |
| `SJS` | `1` (`1C`) | `0` | No / No | Celebrini (`1.41`, `goblin`), Stenberg (`0.82`, `55.8%`, `goblin`), Orlov (`0.56`, `demon`) |
| `WPG` | `1` (`1C`) | `1` (`1C`) | No / No | Scheifele (`1.07`, `goblin`), Connor (`1.20`, `goblin`), Morrissey (`0.60`, `58.4%`, `goblin`) |
| `LAK` | `2` (`1W, 1D`) | `1` (`1W`) | No / No | Turcotte (`0.32`, `demon`), Panarin (`1.38`, `goblin`), Gustafsson (`0.61`, `demon`) |
| `VAN` | `1` (`1C`) | `1` (`1C`) | No / No | Pettersson (`0.93`, `demon`), Boeser (`0.82`, `55.2%`, `goblin`), Hronek (`0.60`, `43.8%`, `demon`) |

### 1.4 Pinnacle Fair Probabilities on Standard `Points 0.5` Legs
Across the `18` Pinnacle-matched PrizePicks standard `Points 0.5` legs (all `19` standard legs are `0.5`; `Alexander Wennberg` had no Pinnacle quote), Pinnacle Shin-devigged fair Over probabilities ranged from **`47.35%`** (`John Carlson`, `Brandt Clarke`, `Mats Zuccarello` at `-105/-130`) to **`52.65%`** (`Jonathan Marchessault` at `-130/-105`), with a mean of **`49.94%`**. Meanwhile, every `>55%` star (`55.2%–67.1%+`) was pushed into `goblin`/`variable_mult`, and every `1.5` Points line was pushed into `demon`/`variable_mult`. **Verdict: live board structure decisively kills `NHL-B3`.**

---

## Part 2: Multi-Season MLB Batting-Order DFS Correlation Stacks Falsification

### 2.1 Data, Calendar Split & Leak-Free QC
- **Source:** Official free MLB Stats API (`statsapi.mlb.com/api/v1/schedule` + `/game/{pk}/boxscore`), 5 complete regular seasons (**`2022–2026`**, `12,148` final games, `218,583` starting batter rows, compacted to **`0.90 MB`** in `data/spl150/mlb_box.parquet`).
- **Pre-game starter extraction (no substitution bias):** Extracted strictly from `players[*].battingOrder in {"100", "200", ..., "900"}` rather than the end-of-game `battingOrder` array (which replaces pulled starters with pinch hitters in `18,064 / 24,296` team-games). Batting orders `1..9` are published 2–3 hours before first pitch (100% causal).
- **Panel:** Requiring `>= 5` prior starts (`shift(1)` strictly causal rolling 15-game mean) for slots `1..4` on both teams yields **`11,699` games (`23,398` team-games)**:
  - **IS (`2022–2023`):** `4,535` games (`9,070` team-games, `2022-04-13` to `2023-10-01`).
  - **OOS (`2024–2026`):** `7,164` games (`14,328` team-games, `2024-03-20` to `2026-09-27`).
- **4-regime calibration (identical to `a99d2bc`):** IS-calibrated `exact_50`, vig-penalized `exact_485`, IS-calibrated discrete `.5` `cal_disc_50`, and zero-drift `oos_exact_50`. All CIs are 2,000-draw date-clustered bootstraps.

### 2.2 OOS Pairwise Correlations (`2024–2026`, `n = 14,328` Team-Games)

| Stat | `B1+B2` `phi` (`rho`) | `B1+B3` `phi` (`rho`) | `B2+B3` `phi` (`rho`) | `B3+B4` `phi` (`rho`) | `B1+B4` `phi` (`rho`) | Opp `B1+oB1` `phi` |
|---|---|---|---|---|---|---|
| **`HRR` (H+R+RBI)** | `+0.150` (`+0.204`) | `+0.152` (`+0.200`) | `+0.145` (`+0.206`) | **`+0.163` (`+0.214`)** | `+0.106` (`+0.155`) | `+0.015 [-0.009, +0.038]` |
| **`R` (Runs)** | **`+0.211` (`+0.267`)** | `+0.141` (`+0.191`) | `+0.198` (`+0.261`) | `+0.174` (`+0.234`) | `+0.060` (`+0.099`) | `+0.005 [-0.018, +0.029]` |
| **`TB` (Total Bases)** | `+0.030` (`+0.046`) | `+0.043` (`+0.049`) | `+0.033` (`+0.060`) | `+0.050` (`+0.075`) | `+0.030` (`+0.050`) | `-0.003 [-0.026, +0.023]` |
| **`H` (Hits)** | `+0.044` (`+0.067`) | `+0.043` (`+0.067`) | `+0.049` (`+0.078`) | `+0.046` (`+0.082`) | `+0.036` (`+0.058`) | `+0.015 [-0.009, +0.039]` |

*Key finding:* Cross-team batting correlation (`B1+oB1`, `B2+oB2`) is statistically indistinguishable from zero across every stat — opposing-team "shootout" correlation does not exist once marginal skill is removed; all lift in `4+2` and `3+3` slips comes strictly from within-lineup clustering.

### 2.3 Held-Out OOS Slip Performance (`2024–2026`)

| Template (Payout) | `exact_50` ROI [95% CI] (`beTop`, `0.85x` hc) | `cal_disc_50` ROI (`beTop`, `0.85x` hc) | `exact_485` ROI (`beTop`, `0.85x` hc) | `oos_exact_50` ROI (`beTop`, `0.85x` hc) | Diff vs `MLB-C` (`exact_50`) |
|---|---|---|---|---|---|
| **`MLB-A6_4plus2_HRR_6p`** (`PP_6_Flex`) | **`+16.2% [+7.3%, +24.9%]`** (`20.19x`, `+3.6%`) | `+8.6% [+0.1%, +17.3%]` (`22.22x`, `-3.0%`) | `+2.1% [-6.0%, +10.3%]` (`24.26x`, `-8.7%`) | `+19.4% [+10.6%, +28.8%]` (`19.43x`, `+6.3%`) | `+49.4% [+37.3%, +60.8%]` |
| **`MLB-B1_3plus3_HRR_6p`** (`PP_6_Flex`) | `+12.1% [+2.7%, +21.9%]` (`21.25x`, `0.0%`) | `+5.7% [-3.9%, +15.4%]` (`23.13x`, `-5.7%`) | `-1.8% [-10.9%, +7.7%]` (`25.66x`, `-12.2%`) | `+15.9% [+6.1%, +25.8%]` (`20.26x`, `+3.3%`) | `+45.3% [+32.8%, +57.4%]` |
| **`MLB-A1_HRR_6p`** (`2g 3+3`, `PP_6_Flex`) | `+10.9% [+2.7%, +18.8%]` (`21.56x`, `-1.0%`) | `+2.8% [-5.1%, +10.9%]` (`24.04x`, `-8.1%`) | `-3.0% [-10.2%, +4.9%]` (`26.10x`, `-13.1%`) | `+14.7% [+6.8%, +23.0%]` (`20.55x`, `+2.3%`) | `+44.1% [+33.3%, +55.8%]` |
| **`MLB-A3_R_6p`** (`2g 3+3`, `PP_6_Flex`) | `+14.2% [+5.5%, +22.6%]` (`20.74x`, `+1.7%`) | **`-15.4%`** (`p=0.441`, `31.39x`) | `+5.7% [-2.4%, +14.1%]` (`23.14x`, `-5.8%`) | `+22.3% [+13.6%, +31.2%]` (`18.77x`, `+8.9%`) | `+47.0% [+36.4%, +57.4%]` |
| **`MLB-B3_3plus3_R_6p`** (`PP_6_Flex`) | `+14.8% [+3.9%, +26.1%]` (`20.62x`, `+2.1%`) | **`-15.7%`** (`p=0.441`, `31.52x`) | `+5.0% [-5.2%, +15.6%]` (`23.37x`, `-6.5%`) | `+23.8% [+12.8%, +34.7%]` (`18.52x`, `+10.0%`) | `+47.6% [+35.2%, +60.3%]` |
| **`MLB-A8_4plus1_HRR_5p`** (`PP_5_Flex`) | `+3.4% [-1.0%, +7.8%]` (`9.40x`, `-5.1%`) | `-2.0% [-6.3%, +2.2%]` (`10.38x`) | `-5.6% [-9.4%, -1.7%]` (`11.12x`) | `+5.1% [+0.9%, +9.5%]` (`9.11x`, `-3.6%`) | `+30.0% [+24.3%, +35.4%]` |
| **`MLB-A5_HRR_5p_PP`** (`2g 3+2`) | `-5.1% [-9.0%, -0.9%]` (`11.01x`) | `-10.2%` (`12.21x`) | `-13.7%` (`13.09x`) | `-2.2%` (`10.42x`) | `+21.5% [+16.0%, +26.8%]` |
| **`MLB-A5_HRR_5p_UD`** (`UD_5_Ins`) | `-7.7% [-12.1%, -3.2%]` (`11.53x`) | `-13.1%` (`12.82x`) | `-16.6%` (`13.76x`) | `-4.8%` (`10.91x`) | `+23.7% [+18.1%, +29.3%]` |
| **`MLB-A2_TB_6p`** (`2g 3+3`) | `-21.3% [-28.0%, -14.5%]` (`35.62x`) | `-25.9%` (`38.94x`) | `-31.2%` (`43.40x`) | `-16.9%` (`32.82x`) | `+10.7% [+0.9%, +20.2%]` |
| **`MLB-A7_4plus2_TB_6p`** | `-28.7% [-34.6%, -22.3%]` (`41.85x`) | `-32.4%` (`45.38x`) | `-37.4%` (`50.73x`) | `-24.0%` (`37.95x`) | `+3.3% [-6.7%, +13.2%]` |
| **`MLB-B2_3plus3_TB_6p`** | `-28.5% [-36.3%, -20.6%]` (`41.46x`) | `-32.3%` (`44.97x`) | `-39.5%` (`53.56x`) | `-25.6%` (`39.09x`) | `+3.5% [-7.5%, +13.6%]` |
| **`MLB-A4_H_6p`** (`2g 3+3`) | `-14.2% [-21.3%, -7.4%]` (`31.47x`) | `-29.6%` (`41.80x`) | `-24.8%` (`38.04x`) | `-19.3%` (`34.42x`) | `+9.2% [-1.0%, +19.4%]` |
| **`MLB-C_Ctrl_HRR_6p`** (Control) | `-33.2% [-41.8%, -23.8%]` (`46.19x`) | `-38.7%` (`52.72x`) | `-43.1%` (`58.96x`) | `-30.8% [-39.6%, -21.3%]` (`43.79x`) | — |

- **Per-season stability (`exact_50`):** `MLB-A6_4plus2_HRR_6p` was positive in all 5 seasons (`2022: +2.8%`, `2023: +16.4%`, `2024: +24.6%`, `2025: +19.0%`, `2026: +4.9%`), as was `MLB-A1_HRR_6p` (`+10.4%`, `+13.0%`, `+12.9%`, `+16.4%`, `+3.3%`), confirming the underlying `HRR` correlation is genuine—just too small to survive typical DFS correlation haircuts (`-4.8%` at `0.75x`, `-8.7%` at `0.85x` on `48.5%` legs).
- **Coors Field diagnostic (`MLB-A9_Coors_4plus2_HRR_6p`, `n = 478`):** Returned `+124.4%` ONLY because players' rolling 15-game means include road games, inflating Coors marginal hit rates to **`p = 58.7%`** (real sportsbooks/DFS apps price Coors lines up to `50%`). Crucially, the Coors all-hit lift (**`1.69x`**) was **lower** than league-wide `MLB-A6` (**`2.22x`**), proving Coors does not amplify binary correlation.

---

## Cross-Sport DFS Correlation Stack Verdict Summary

| Sport / Lead | Best Legal 6-Pick Stack | OOS `exact_50` ROI | Breakeven Top Rung (`25x` base) | Live Board Status | Overall Verdict |
|---|---|---:|---:|---|---|
| **NFL (`9104ade`)** | `QB+WR1+WR2+oppWR1+...` | `+84.0%` | **`11.00x` (`14.73x` distinct)** | Needs signed-in multiplier quote | **ONLY SURVIVING HIGH-MARGIN LEAD** |
| **NHL (`a99d2bc` + Part 1)** | `NHL-B3 2x(C1+W1+D1 pts)` | `+26.8%` | `17.79x–18.91x` | **KILLED (`0/14` `C+W+D`, `1/14` `>=3` std)** | **`NO-GO` (CLOSED)** |
| **MLB (Part 2)** | `MLB-A6 4+2 HRR` | `+16.2%` | `19.43x–22.22x` (`24.26x` at `48.5%`) | Off-season (Opening Day Mar 2027) | **`NO-GO` / SUB-THRESHOLD** |
| **NBA (`a99d2bc`)** | `NBA-C2 PG+SC1+SC2` | `-15.2%` | `25.20x+` | Not needed | **`NO-GO` (CLOSED)** |
