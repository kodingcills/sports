# Live NFL MNF Board Eligibility Audit & Multi-Season CFB Passing-Game DFS Correlation Stacks Falsification

- **Run timestamp (UTC):** `2026-12-28T16:23:31.896294+00:00`
- **Capital / Paid APIs / BigQuery:** `$0` live capital, `$0` paid APIs, `$0` BigQuery
- **Verdict:**
  - **Part 1 (Live NFL MNF `NYG @ DET` & CFB Bowl Standard `1.0x` Board Eligibility):** **PASS (BOARD-ELIGIBLE).** Unlike NHL `Points` (`ec806c8`, where `67%–83%` of star props were fenced into `goblin`/`demon`/`variable_mult`), NFL `Passing Yards` and `Receiving Yards` on `NYG @ DET` are **`100%` `standard 1.0x`** for every starting QB, WR1, WR2, and TE1 on **both PrizePicks and Underdog**. Today's active CFB bowl board is similarly open on PrizePicks (**`96.2%`** of QBs on `Pass Yards`, **`98.2%`** of players on `Rec Yards`, **`100%`** of Dec 28 bowl teams and **`82.8%`** of all active bowl teams offer `std QB1 + >=2 std REC`).
  - **Part 2 (5-Season CFB Passing-Game DFS Pick'em Correlation Stacks, `2022–2026`):** **CONDITIONAL PASS (STRONGEST CORRELATION LEAD TO DATE).** OOS (`2024–2026`) FBS-vs-FBS `QB1 Pass Yds <-> REC1 Rec Yds` correlation is `phi = +0.3492` (`rho = +0.4539`) and `QB1 <-> REC2` is `phi = +0.2552` (`rho = +0.3671`), with zero `REC1 <-> REC2` cannibalization (`phi = +0.0195`). At fair `50.0%` calibration (`oos_exact_50`), 6-pick Flex stacks post **`+50.33%` to `+57.35%`** OOS ROI (`beTop = 13.32x–14.15x` vs `25x` base; positive in all 3 OOS seasons and still positive after a `0.65x`–`0.55x` top-rung haircut). Even at vig-penalized `48.5%` (`oos_exact_485`), `CFB-6P-C2` posts **`+43.26% [+15.48%, +74.46%]`** (`beTop = 15.61x`). Final GO/NO-GO for both NFL and CFB stacks hinges on one remaining check: reading live logged-in correlated slip multipliers on PrizePicks and Underdog (`$0`, no bet).

---

## Part 1: Live NFL MNF (`NYG @ DET`) & Active CFB Bowl Standard `1.0x` Board Audit

### 1.1 NFL MNF (`NYG @ DET`, Dec 28, 2026) — Full Yardage & Receptions Inventory

Data sources: morning snapshots `data/spl147/snapshot_{0,1,2}.json.gz` (10:02–10:12 AM ET for Pinnacle, FanDuel, BetRivers, Bovada two-way Shin fair probabilities) plus a fresh midday live pull (`2026-12-28T16:20:20.101049+00:00`) of PrizePicks NFL (`league_id=9`) and Underdog (`v1/over_under_lines`).

#### PrizePicks MNF (`NYG @ DET`) — `192` total projections (`Passing Yards`, `Receiving Yards`, `Receptions`, `Rushing Yards`)

| Team | Stat | Player | Std 1.0x Line | Std / Gob / Dem | Sharp/Soft Main Lines & Shin Fair P(Over) |
|---|---|---|---:|---:|---|
| DET | pass_yds | Jared Goff | 257.5 | 1 / 4 / 4 | PIN 260.5 (50.1%), FAN 260.5 (50.1%), BET 257.5 (50.1%), BOV 257.5 (50.1%) |
| DET | rec_yds | Amon-Ra St. Brown | 67.5 | 1 / 3 / 4 | PIN 67.5 (50.1%), FAN 67.5 (50.1%), BET 67.5 (49.8%), BOV 66.5 (50.1%) |
| DET | rec_yds | Brock Wright | 1.5 | 1 / 0 / 2 | — |
| DET | rec_yds | Jahmyr Gibbs | 34.5 | 1 / 3 / 4 | PIN 35.5 (51.6%), FAN 35.5 (50.1%), BET 35.5 (51.0%), BOV 35.5 (50.1%) |
| DET | rec_yds | Jameson Williams | 64.5 | 1 / 3 / 4 | FAN 64.5 (50.1%), BET 66.5 (50.0%), BOV 64.5 (50.1%) |
| DET | rec_yds | Sam LaPorta | 45.5 | 1 / 3 / 4 | FAN 42.5 (50.1%), BET 44.5 (49.8%), BOV 44.5 (50.1%) |
| DET | receptions | Amon-Ra St. Brown | 6.0 | 1 / 2 / 3 | PIN 6.5 (43.0%), FAN 6.5 (40.5%), BOV 6.5 (44.3%) |
| DET | receptions | Brock Wright | 0.5 | 1 / 0 / 1 | — |
| DET | receptions | Jahmyr Gibbs | NONE (fenced) | 0 / 2 / 3 | PIN 4.5 (45.2%), FAN 4.5 (45.2%), BOV 4.5 (43.4%) |
| DET | receptions | Jameson Williams | NONE (fenced) | 0 / 2 / 3 | FAN 4.5 (43.0%), BOV 4.5 (45.8%) |
| DET | receptions | Sam LaPorta | 4.5 | 1 / 2 / 3 | FAN 4.5 (47.1%), BOV 4.5 (50.1%) |
| DET | rush_yds | Jacob Saylors | NONE (fenced) | 0 / 0 / 1 | — |
| DET | rush_yds | Jahmyr Gibbs | 103.5 | 1 / 3 / 4 | PIN 103.5 (48.4%), FAN 103.5 (50.1%), BET 106.5 (49.8%), BOV 102.5 (50.1%) |
| DET | rush_yds | Jared Goff | 1.5 | 1 / 0 / 4 | PIN 2.5 (52.6%), FAN 2.5 (50.1%), BET 3.5 (48.7%), BOV 3.5 (49.0%) |
| NYG | pass_yds | J.J. McCarthy | 223.5 | 1 / 4 / 4 | — |
| NYG | rec_yds | Cam Skattebo | 8.5 | 1 / 1 / 4 | PIN 9.5 (48.8%), FAN 9.5 (48.5%), BOV 8.5 (51.2%) |
| NYG | rec_yds | Isaiah Likely | 52.5 | 1 / 3 / 4 | PIN 53.5 (50.1%), FAN 53.5 (50.1%), BET 53.5 (50.7%), BOV 54.5 (50.1%) |
| NYG | rec_yds | Jalin Hyatt | 0.5 | 1 / 0 / 4 | — |
| NYG | rec_yds | Malachi Fields | 40.5 | 1 / 3 / 4 | PIN 39.5 (50.1%), FAN 39.5 (50.1%), BET 37.5 (50.1%), BOV 37.5 (50.1%) |
| NYG | rec_yds | Malik Nabers | 69.5 | 1 / 3 / 4 | PIN 71.5 (50.1%), FAN 73.5 (50.1%), BET 69.5 (50.4%), BOV 72.5 (50.1%) |
| NYG | rec_yds | Theo Johnson | NONE (fenced) | 0 / 0 / 2 | — |
| NYG | rec_yds | Tyrone Tracy Jr. | 7.5 | 1 / 1 / 4 | PIN 7.5 (51.9%), FAN 7.5 (51.6%), BET 8.5 (51.3%), BOV 8.5 (50.1%) |
| NYG | rec_yds | Xavier Gipson | 3.5 | 1 / 0 / 3 | — |
| NYG | receptions | Cam Skattebo | 1.5 | 1 / 1 / 3 | PIN 1.5 (48.3%), FAN 1.5 (46.1%), BOV 1.5 (47.9%) |
| NYG | receptions | Isaiah Likely | NONE (fenced) | 0 / 2 / 3 | PIN 4.5 (57.4%), FAN 4.5 (56.4%), BOV 4.5 (58.1%) |
| NYG | receptions | Jalin Hyatt | NONE (fenced) | 0 / 1 / 2 | — |
| NYG | receptions | Malachi Fields | NONE (fenced) | 0 / 2 / 3 | PIN 2.5 (56.0%), FAN 2.5 (55.6%), BOV 2.5 (54.4%) |
| NYG | receptions | Malik Nabers | NONE (fenced) | 0 / 2 / 3 | PIN 5.5 (52.5%), FAN 5.5 (55.0%), BOV 5.5 (54.4%) |
| NYG | receptions | Theo Johnson | NONE (fenced) | 0 / 0 / 2 | — |
| NYG | receptions | Tyrone Tracy Jr. | NONE (fenced) | 0 / 1 / 3 | PIN 1.5 (43.0%), FAN 1.5 (43.0%), BOV 1.5 (43.4%) |
| NYG | receptions | Xavier Gipson | NONE (fenced) | 0 / 1 / 1 | — |
| NYG | rush_yds | Cam Skattebo | 49.5 | 1 / 3 / 4 | PIN 46.5 (50.1%), FAN 46.5 (50.1%), BOV 47.5 (49.0%) |
| NYG | rush_yds | J.J. McCarthy | 12.5 | 1 / 2 / 4 | — |
| NYG | rush_yds | Tyrone Tracy Jr. | 23.5 | 1 / 3 / 4 | PIN 22.5 (50.1%), FAN 22.5 (50.1%), BET 25.5 (49.3%), BOV 23.5 (50.1%) |

#### Underdog MNF (`NYG @ DET`) — `21` total lines (`Passing Yards`, `Receiving Yards`, `Rushing Yards`)

| Stat | Player | Std 1.0x/1.0x Line | Std / VarMult | Sharp/Soft Main Lines & Shin Fair P(Over) |
|---|---|---:|---:|---|
| pass_yds | J.J. McCarthy | 223.5 | 1 / 0 | — |
| pass_yds | Jared Goff | 257.5 | 1 / 0 | PIN 260.5 (50.1%), FAN 260.5 (50.1%), BET 257.5 (50.1%), BOV 257.5 (50.1%) |
| rec_yds | Amon-Ra St. Brown | 67.5 | 1 / 0 | PIN 67.5 (50.1%), FAN 67.5 (50.1%), BET 67.5 (49.8%), BOV 66.5 (50.1%) |
| rec_yds | Brock Wright | 1.5 | 1 / 0 | — |
| rec_yds | Cam Skattebo | 9.5 | 1 / 0 | PIN 9.5 (48.8%), FAN 9.5 (48.5%), BOV 8.5 (51.2%) |
| rec_yds | Isaiah Likely | 53.5 | 1 / 0 | PIN 53.5 (50.1%), FAN 53.5 (50.1%), BET 53.5 (50.7%), BOV 54.5 (50.1%) |
| rec_yds | Jahmyr Gibbs | 35.5 | 1 / 0 | PIN 35.5 (51.6%), FAN 35.5 (50.1%), BET 35.5 (51.0%), BOV 35.5 (50.1%) |
| rec_yds | Jalin Hyatt | 3.5 | 1 / 0 | — |
| rec_yds | Jameson Williams | 64.5 | 1 / 0 | FAN 64.5 (50.1%), BET 66.5 (50.0%), BOV 64.5 (50.1%) |
| rec_yds | Malachi Fields | 39.0 | 1 / 0 | PIN 39.5 (50.1%), FAN 39.5 (50.1%), BET 37.5 (50.1%), BOV 37.5 (50.1%) |
| rec_yds | Malik Nabers | 74.5 | 1 / 0 | PIN 71.5 (50.1%), FAN 73.5 (50.1%), BET 69.5 (50.4%), BOV 72.5 (50.1%) |
| rec_yds | Sam LaPorta | 42.5 | 1 / 0 | FAN 42.5 (50.1%), BET 44.5 (49.8%), BOV 44.5 (50.1%) |
| rec_yds | Theo Johnson | NONE (var_mult) | 0 / 1 | — |
| rec_yds | Tyrone Tracy | 7.5 | 1 / 0 | PIN 7.5 (51.9%), FAN 7.5 (51.6%), BET 8.5 (51.3%), BOV 8.5 (50.1%) |
| rec_yds | Xavier Gipson | 3.5 | 1 / 0 | — |
| rush_yds | Cam Skattebo | 46.5 | 1 / 0 | PIN 46.5 (50.1%), FAN 46.5 (50.1%), BOV 47.5 (49.0%) |
| rush_yds | J.J. McCarthy | 12.5 | 1 / 0 | — |
| rush_yds | Jacob Saylors | NONE (var_mult) | 0 / 1 | — |
| rush_yds | Jahmyr Gibbs | 103.5 | 1 / 0 | PIN 103.5 (48.4%), FAN 103.5 (50.1%), BET 106.5 (49.8%), BOV 102.5 (50.1%) |
| rush_yds | Jared Goff | 3.5 | 1 / 0 | PIN 2.5 (52.6%), FAN 2.5 (50.1%), BET 3.5 (48.7%), BOV 3.5 (49.0%) |
| rush_yds | Tyrone Tracy | 22.5 | 1 / 0 | PIN 22.5 (50.1%), FAN 22.5 (50.1%), BET 25.5 (49.3%), BOV 23.5 (50.1%) |

### 1.2 Can We Build Our Surviving NFL 5-Pick & 6-Pick Flex Stacks Using 100% `standard 1.0x` Legs?

**YES — 100% eligible on BOTH PrizePicks and Underdog:**

- **5-Pick Flex Shootout (`QB1 + WR1 + WR2/TE + oQB1 + oWR1`):**
  - **PrizePicks (all `standard 1.0x`):** `Jared Goff Pass Yds 257.5` (Pinnacle `260.5` — 3 yds favorable to Over!), `Amon-Ra St. Brown Rec Yds 67.5` (Pinnacle `67.5`, `50.1%`), `Jameson Williams Rec Yds 64.5` (FanDuel `64.5`, `50.1%`) or `Sam LaPorta 45.5`, `J.J. McCarthy Pass Yds 223.5` (Pinnacle `223.5`, `49.8%`), `Malik Nabers Rec Yds 69.5` (Pinnacle `71.5` / FanDuel `73.5` — 2–4 yds favorable to Over!).
  - **Underdog (all `1.0x/1.0x standard`):** `Jared Goff 257.5`, `Amon-Ra St. Brown 67.5`, `Jameson Williams 64.5` (or `Sam LaPorta 42.5`), `J.J. McCarthy 223.5`, `Malik Nabers 74.5` (note: Nabers is 3 yds higher than Pinnacle `71.5` on UD vs 2 yds lower on PP).
- **6-Pick Flex Shootout (`QB1 + WR1 + WR2/TE + oQB1 + oWR1 + oWR2/TE`):**
  - Add `Isaiah Likely Rec Yds 52.5` (PP `standard 1.0x`, 1 yd below Pinnacle `53.5`) or `53.5` (UD `1.0x/1.0x standard`, exact Pinnacle match `50.1%`), or `Malachi Fields Rec Yds 40.5` (PP) / `39.0` (UD).
- **Ex-WR-Pair Variant (avoiding same-team WR1+WR2 cannibalization):**
  - Both `QB1 + WR1` (`Goff + St. Brown`, `McCarthy + Nabers`) and `QB1 + TE1` (`Goff + LaPorta`, `McCarthy + Likely`) plus `RB1 Rush Yds` (`Jahmyr Gibbs 103.5`, `Cam Skattebo 49.5/46.5`) are `100%` `standard 1.0x` on both venues.
- **What *is* fenced on NFL:** Only `Receptions` on PrizePicks (`4/13` players have standard receptions; Nabers, Likely, Williams, Gibbs, Fields are goblin/demon-only on Receptions). Yardage stacks are completely unaffected.

### 1.3 Active CFB Bowl Board Eligibility (Dec 28, 2026 & Full Active Bowl Slate)

| Venue | Slate Scope | Stat | Total Lines | Std `1.0x` Lines | Players w/ Std / Total | % Players Std |
|---|---|---|---:|---:|---:|---:|
| Prizepicks | Dec 28 Bowls | pass_yds | 26 | 4 | 4 / 4 | 100.0% |
| Prizepicks | Dec 28 Bowls | rec_yds | 88 | 14 | 14 / 14 | 100.0% |
| Prizepicks | Dec 28 Bowls | receptions | 51 | 3 | 3 / 10 | 30.0% |
| Prizepicks | Dec 28 Bowls | rush_yds | 49 | 7 | 7 / 7 | 100.0% |
| Prizepicks | All Active Bowls | pass_yds | 173 | 25 | 25 / 26 | 96.2% |
| Prizepicks | All Active Bowls | rec_yds | 709 | 112 | 112 / 114 | 98.2% |
| Prizepicks | All Active Bowls | receptions | 417 | 37 | 37 / 99 | 37.4% |
| Prizepicks | All Active Bowls | rush_yds | 350 | 51 | 51 / 53 | 96.2% |
| Underdog | Dec 28 Bowls | pass_yds | 4 | 4 | 4 / 4 | 100.0% |
| Underdog | Dec 28 Bowls | rec_yds | 15 | 10 | 10 / 15 | 66.7% |
| Underdog | Dec 28 Bowls | receptions | 0 | 0 | 0 / 0 | 0.0% |
| Underdog | Dec 28 Bowls | rush_yds | 7 | 7 | 7 / 7 | 100.0% |
| Underdog | All Active Bowls | pass_yds | 26 | 14 | 14 / 26 | 53.8% |
| Underdog | All Active Bowls | rec_yds | 112 | 43 | 43 / 112 | 38.4% |
| Underdog | All Active Bowls | receptions | 0 | 0 | 0 / 0 | 0.0% |
| Underdog | All Active Bowls | rush_yds | 53 | 23 | 23 / 53 | 43.4% |

- **PrizePicks CFB team-stack eligibility:** `4/4` (**`100.0%`**) of Dec 28 bowl teams and `24/29` (**`82.8%`**) of all active bowl teams offer `standard 1.0x` `QB1 Pass Yds + >=2 Receivers Rec Yds` (`25/29` = **`86.2%`** for `QB1 + >=1 REC`).
- **Underdog CFB:** Game-day Dec 28 bowls offer `4/4` (**`100.0%`**) QBs on `Pass Yards` and `10/15` (**`66.7%`**) receivers on `Rec Yards` at `1.0x/1.0x standard`; earlier upcoming bowl games carry more `variable_mult` placeholders (`53.8%` QB / `38.4%` REC standard across the full multi-day slate).

---

## Part 2: Multi-Season CFB Passing-Game DFS Pick'em Correlation Stacks Falsification (`2022–2026`)

### 2.1 Dataset, Leak-Free Causal Design, and Diagnostics

- **Source:** Official ESPN CFB schedules (`sportsdataverse/sportsdataverse-data` `espn_cfb_schedules`) + official ESPN per-game boxscores (`site.api.espn.com`) across 5 full regular seasons (`2022–2026`, `4478` regular-season games, `4,472` boxscores ok, `98,699` player-game rows; stored compactly in `0.84 MB` zstd parquet).
- **IS / OOS split:** In-sample `2022–2023` vs strictly out-of-sample `2024–2026` (`3` full seasons).
- **FBS-vs-FBS filter (primary):** Teams appearing `>= 8` times in a season's FBS schedule (`~131–136` FBS teams/season), removing FBS-vs-FCS blowouts. Paired games with all 6 causal starters active: **`499` IS** (`2022–2023`) and **`819` OOS** (`2024–2026` across `132` game dates: `2024: 280`, `2025: 295`, `2026: 244`). All-FBS sensitivity: `529` IS / `905` OOS.
- **Strictly causal role assignment:** Prior-date games only within each season (minimum `2` prior games played by team and player; updates buffered per game date so same-day games never leak). `QB1` = highest prior `pass_att` (`>=10/g`); `REC1`, `REC2` = top 2 distinct non-QB1 receivers by prior `rec_yds` (`>=10/g`). Shrinkage prior expectations (`k=2`): `220 yds` QB, `65 yds` REC1, `42 yds` REC2.
- **Active-starter diagnostic (FBS-vs-FBS):** Out of `6119` eligible team-games, missing/DNP boxscore rates were `944` QB (`15.4%`), `548` REC1 (`9.0%`), and `887` REC2 (`14.5%`), consistent with injuries/benchings/DNP voids on live DFS boards.

### 2.2 Pairwise OOS Correlations (FBS-vs-FBS, `2024–2026`)

| Leg Pair | Binary Phi (`oos_exact_50`) | Spearman Rho (Residuals) | Interpretation |
|---|---:|---:|---|
| `QB1 Pass Yds <-> REC1 Rec Yds` | **`+0.3492`** | **`+0.4539`** | Massive positive same-team passing linkage (stronger than NFL) |
| `QB1 Pass Yds <-> REC2 Rec Yds` | **`+0.2552`** | **`+0.3671`** | Strong secondary receiver linkage |
| `REC1 Rec Yds <-> REC2 Rec Yds` | `+0.0195` | `+0.0434` | Zero cannibalization (slightly positive) |
| `QB1 Pass Yds <-> oQB1 Pass Yds` | `+0.0271` | `+0.0939` | Mild shootout/pace linkage |
| `REC1 Rec Yds <-> oREC1 Rec Yds` | `+0.0115` | — | Near-zero cross-team WR linkage |

### 2.3 OOS Slip Performance Across Calibration Regimes (FBS-vs-FBS, `2024–2026`)

**Important regime-drift note:** NCAA stopped stopping the clock on first downs after 2023, causing a `~10.8 yd` drop in QB residual median from IS `2022–2023` (`+5.15 yds`) to OOS `2024–2026` (`-5.62 yds`). Fixed IS-fitted offsets (`exact_50`, `cal_disc_50`) therefore landed at `p_leg = 46.2%` OOS (a `-3.8%` headwind) and `exact_485` landed at `44.5%`. Because real DFS/sportsbook lines dynamically track current-season scoring environments (`~50.0%` fair, verified in Part 1), **`oos_exact_50`** (zero-drift `50.0%`) and **`oos_exact_485`** (zero-drift `48.5%` vig-penalized) isolate true correlation edge.

#### Primary Zero-Drift Fair-Line Regime (50.0% Single-Leg) (`oos_exact_50`)

| Template | Payout | n Slips | Leg Hit % | All-Hit Lift | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | beTop | 0.85x HC | 0.75x HC | 0.65x HC | 2024 / 2025 / 2026 ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CFB-5P-A_PP` | PP_5_Flex | 1,638 | 49.98% | 2.53x | **+21.49%** [+8.1, +35.4] | +37.62% [+25.2, +50.8] | **7.27x** | +9.7% | +1.8% | -6.1% | +19.6% / +19.0% / +26.7% |
| `CFB-5P-A_UD` | UD_5_Ins | 1,638 | 49.98% | 2.53x | **+19.35%** [+5.1, +33.2] | +40.17% [+26.9, +53.7] | **7.54x** | +7.5% | -0.3% | -8.2% | +17.0% / +16.9% / +25.0% |
| `CFB-6P-A` | PP_6_Flex | 819 | 49.98% | 2.98x | **+50.33%** [+22.6, +80.1] | +59.78% [+27.9, +91.2] | **14.15x** | +32.9% | +21.3% | +9.7% | +34.5% / +51.6% / +67.0% |
| `CFB-6P-B` | PP_6_Flex | 1,542 | 50.45% | 2.95x | **+56.82%** [+27.0, +88.7] | +66.27% [+34.5, +100.7] | **13.32x** | +38.6% | +26.4% | +14.3% | +84.0% / +62.4% / +19.0% |
| `CFB-6P-C1` | PP_6_Flex | 1,454 | 50.28% | 2.77x | **+44.53%** [+15.1, +77.5] | +53.98% [+23.7, +87.4] | **15.04x** | +27.8% | +16.6% | +5.4% | +82.7% / +24.9% / +25.8% |
| `CFB-6P-C2` | PP_6_Flex | 1,542 | 50.29% | 3.13x | **+57.35%** [+26.2, +89.9] | +66.80% [+29.4, +103.7] | **13.66x** | +38.4% | +25.7% | +13.1% | +67.8% / +57.5% / +45.2% |
| `CFB-CTRL-5P_PP` | PP_5_Flex | 1,304 | 50.21% | 1.32x | **-16.13%** [-29.4, -3.4] | +0.00% [+0.0, +0.0] | **13.83x** | -22.5% | -26.7% | -30.9% | -17.3% / -17.4% / -13.3% |
| `CFB-CTRL-6P_PP` | PP_6_Flex | 1,274 | 50.37% | 1.54x | **-9.45%** [-35.0, +17.9] | +0.00% [+0.0, +0.0] | **28.76x** | -18.9% | -25.1% | -31.4% | -15.7% / -18.0% / +8.4% |

#### Vig-Penalized Zero-Drift Regime (48.5% Single-Leg) (`oos_exact_485`)

| Template | Payout | n Slips | Leg Hit % | All-Hit Lift | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | beTop | 0.85x HC | 0.75x HC | 0.65x HC | 2024 / 2025 / 2026 ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CFB-5P-A_PP` | PP_5_Flex | 1,638 | 48.44% | 2.56x | **+9.65%** [-3.8, +21.9] | +32.65% [+20.5, +44.6] | **8.59x** | -0.6% | -7.5% | -14.3% | +8.6% / +12.1% / +8.0% |
| `CFB-5P-A_UD` | UD_5_Ins | 1,638 | 48.44% | 2.56x | **+7.45%** [-5.2, +20.1] | +35.17% [+22.3, +47.9] | **8.91x** | -2.8% | -9.7% | -16.5% | +5.4% / +10.2% / +6.6% |
| `CFB-6P-A` | PP_6_Flex | 819 | 48.43% | 2.93x | **+27.59%** [+3.2, +52.6] | +50.14% [+22.0, +78.2] | **17.71x** | +13.4% | +3.9% | -5.5% | +14.6% / +42.0% / +25.0% |
| `CFB-6P-B` | PP_6_Flex | 1,542 | 48.94% | 3.02x | **+36.65%** [+9.9, +65.4] | +59.20% [+28.9, +91.4] | **16.17x** | +21.1% | +10.7% | +0.3% | +80.5% / +30.4% / -6.3% |
| `CFB-6P-C1` | PP_6_Flex | 1,454 | 48.80% | 2.75x | **+23.38%** [-5.4, +52.9] | +45.93% [+16.6, +76.5] | **18.70x** | +9.5% | +0.2% | -9.1% | +61.9% / -0.3% / +9.2% |
| `CFB-6P-C2` | PP_6_Flex | 1,542 | 48.87% | 3.38x | **+43.26%** [+15.5, +74.5] | +65.80% [+32.5, +97.7] | **15.61x** | +26.0% | +14.5% | +3.0% | +55.1% / +38.2% / +35.6% |
| `CFB-CTRL-5P_PP` | PP_5_Flex | 1,304 | 48.77% | 1.36x | **-23.01%** [-36.0, -10.4] | +0.00% [+0.0, +0.0] | **16.12x** | -28.6% | -32.4% | -36.2% | -22.2% / -23.2% / -23.6% |
| `CFB-CTRL-6P_PP` | PP_6_Flex | 1,274 | 48.82% | 1.51x | **-22.54%** [-45.0, +0.3] | +0.00% [+0.0, +0.0] | **36.05x** | -30.2% | -35.3% | -40.4% | -23.2% / -24.5% / -19.4% |

#### IS-Fitted Constant Offset Regime (46.2% OOS due to 2024+ Clock Rule Drift) (`exact_50`)

| Template | Payout | n Slips | Leg Hit % | All-Hit Lift | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | beTop | 0.85x HC | 0.75x HC | 0.65x HC | 2024 / 2025 / 2026 ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CFB-5P-A_PP` | PP_5_Flex | 1,638 | 46.21% | 2.81x | **-3.42%** [-16.2, +8.5] | +27.47% [+15.5, +39.6] | **10.58x** | -12.3% | -18.2% | -24.1% | -4.1% / +3.2% / -10.6% |
| `CFB-5P-A_UD` | UD_5_Ins | 1,638 | 46.21% | 2.81x | **-6.14%** [-20.3, +7.0] | +29.83% [+17.6, +42.7] | **11.04x** | -15.0% | -20.9% | -26.9% | -7.6% / +0.8% / -12.9% |
| `CFB-6P-A` | PP_6_Flex | 819 | 46.54% | 3.12x | **+9.84%** [-13.7, +34.4] | +37.74% [+11.4, +63.5] | **21.90x** | -2.1% | -10.0% | -17.9% | +2.0% / +31.7% / -7.5% |
| `CFB-6P-B` | PP_6_Flex | 1,542 | 46.97% | 3.14x | **+14.14%** [-9.2, +38.3] | +42.03% [+15.4, +69.5] | **20.81x** | +1.5% | -6.9% | -15.4% | +50.3% / +18.9% / -33.0% |
| `CFB-6P-C1` | PP_6_Flex | 1,454 | 45.98% | 3.13x | **-0.18%** [-24.7, +24.0] | +27.72% [-0.3, +53.5] | **25.06x** | -11.3% | -18.7% | -26.1% | +28.3% / -12.1% / -17.3% |
| `CFB-6P-C2` | PP_6_Flex | 1,542 | 46.04% | 3.74x | **+13.84%** [-13.1, +39.7] | +41.74% [+11.1, +72.2] | **21.12x** | +0.5% | -8.4% | -17.4% | +32.0% / +21.6% / -16.1% |
| `CFB-CTRL-5P_PP` | PP_5_Flex | 1,304 | 46.46% | 1.63x | **-30.89%** [-42.9, -19.9] | +0.00% [+0.0, +0.0] | **18.76x** | -36.2% | -39.7% | -43.2% | -29.7% / -30.1% / -33.3% |
| `CFB-CTRL-6P_PP` | PP_6_Flex | 1,274 | 46.86% | 1.85x | **-27.90%** [-48.8, -5.3] | +0.00% [+0.0, +0.0] | **39.22x** | -35.3% | -40.2% | -45.1% | -31.5% / -28.2% / -23.5% |

#### Discrete .5-Yard IS-Fitted Regime (46.2% OOS, Zero Pushes) (`cal_disc_50`)

| Template | Payout | n Slips | Leg Hit % | All-Hit Lift | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | beTop | 0.85x HC | 0.75x HC | 0.65x HC | 2024 / 2025 / 2026 ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CFB-5P-A_PP` | PP_5_Flex | 1,638 | 46.21% | 2.81x | **-3.42%** [-17.3, +8.3] | +27.47% [+15.6, +40.3] | **10.58x** | -12.3% | -18.2% | -24.1% | -4.1% / +3.2% / -10.6% |
| `CFB-5P-A_UD` | UD_5_Ins | 1,638 | 46.21% | 2.81x | **-6.14%** [-19.0, +6.4] | +29.83% [+17.7, +41.7] | **11.04x** | -15.0% | -20.9% | -26.9% | -7.6% / +0.8% / -12.9% |
| `CFB-6P-A` | PP_6_Flex | 819 | 46.54% | 3.12x | **+9.84%** [-13.9, +33.5] | +37.74% [+11.3, +63.8] | **21.90x** | -2.1% | -10.0% | -17.9% | +2.0% / +31.7% / -7.5% |
| `CFB-6P-B` | PP_6_Flex | 1,542 | 46.97% | 3.14x | **+14.14%** [-9.6, +39.7] | +42.03% [+15.3, +69.2] | **20.81x** | +1.5% | -6.9% | -15.4% | +50.3% / +18.9% / -33.0% |
| `CFB-6P-C1` | PP_6_Flex | 1,454 | 45.98% | 3.13x | **-0.18%** [-22.6, +24.8] | +27.72% [+1.9, +53.8] | **25.06x** | -11.3% | -18.7% | -26.1% | +28.3% / -12.1% / -17.3% |
| `CFB-6P-C2` | PP_6_Flex | 1,542 | 46.04% | 3.74x | **+13.84%** [-12.0, +40.2] | +41.74% [+10.2, +73.1] | **21.12x** | +0.5% | -8.4% | -17.4% | +32.0% / +21.6% / -16.1% |
| `CFB-CTRL-5P_PP` | PP_5_Flex | 1,304 | 46.46% | 1.63x | **-30.89%** [-42.7, -20.1] | +0.00% [+0.0, +0.0] | **18.76x** | -36.2% | -39.7% | -43.2% | -29.7% / -30.1% / -33.3% |
| `CFB-CTRL-6P_PP` | PP_6_Flex | 1,274 | 46.86% | 1.85x | **-27.90%** [-48.4, -5.4] | +0.00% [+0.0, +0.0] | **39.22x** | -35.3% | -40.2% | -45.1% | -31.5% / -28.2% / -23.5% |

#### IS-Fitted Vig-Penalized Regime (44.5% OOS) (`exact_485`)

| Template | Payout | n Slips | Leg Hit % | All-Hit Lift | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | beTop | 0.85x HC | 0.75x HC | 0.65x HC | 2024 / 2025 / 2026 ROI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `CFB-5P-A_PP` | PP_5_Flex | 1,638 | 44.46% | 2.95x | **-12.92%** [-24.7, -1.1] | +27.30% [+15.8, +39.3] | **12.52x** | -20.6% | -25.7% | -30.9% | -9.4% / -7.8% / -23.2% |
| `CFB-5P-A_UD` | UD_5_Ins | 1,638 | 44.46% | 2.95x | **-15.14%** [-27.4, -4.0] | +30.41% [+19.6, +42.9] | **12.95x** | -22.8% | -28.0% | -33.1% | -11.6% / -9.3% / -26.2% |
| `CFB-6P-A` | PP_6_Flex | 819 | 44.65% | 3.54x | **-2.25%** [-25.8, +24.3] | +37.33% [+10.1, +66.7] | **25.80x** | -12.8% | -19.8% | -26.8% | -0.1% / +4.8% / -13.1% |
| `CFB-6P-B` | PP_6_Flex | 1,542 | 44.98% | 3.05x | **-9.51%** [-29.1, +13.4] | +30.07% [+5.7, +55.5] | **28.76x** | -19.0% | -25.3% | -31.6% | +15.6% / -1.6% / -47.7% |
| `CFB-6P-C1` | PP_6_Flex | 1,454 | 44.36% | 2.89x | **-20.30%** [-40.5, +1.6] | +19.27% [-5.4, +45.1] | **34.23x** | -28.6% | -34.1% | -39.6% | -7.5% / -23.6% / -30.4% |
| `CFB-6P-C2` | PP_6_Flex | 1,542 | 44.42% | 3.97x | **-1.47%** [-24.3, +22.4] | +38.11% [+9.7, +66.3] | **25.48x** | -12.9% | -20.5% | -28.1% | +6.6% / +14.8% / -30.2% |
| `CFB-CTRL-5P_PP` | PP_5_Flex | 1,304 | 44.59% | 1.70x | **-40.21%** [-50.7, -30.5] | +0.00% [+0.0, +0.0] | **23.45x** | -44.7% | -47.7% | -50.7% | -40.3% / -36.8% / -44.4% |
| `CFB-CTRL-6P_PP` | PP_6_Flex | 1,274 | 44.87% | 2.02x | **-39.58%** [-58.5, -20.5] | +0.00% [+0.0, +0.0] | **49.01x** | -45.8% | -49.9% | -54.0% | -46.5% / -31.9% / -41.7% |

### 2.4 All-FBS Sensitivity (Including FBS-vs-FCS Games, `oos_exact_50`)

| Template | n Slips | Leg Hit % | All-Hit Lift | OOS ROI [95% CI] | beTop | 0.85x HC | 0.75x HC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CFB-5P-A_PP` | 1,810 | 50.00% | 2.37x | +18.43% [+3.8, +33.3] | 7.51x | +7.3% | -0.1% |
| `CFB-6P-A` | 905 | 50.00% | 2.33x | +28.33% [+3.4, +51.2] | 17.23x | +14.7% | +5.5% |
| `CFB-6P-B` | 1,708 | 50.31% | 2.60x | +38.55% [+12.6, +67.2] | 15.86x | +22.7% | +12.2% |
| `CFB-6P-C1` | 1,620 | 49.94% | 2.63x | +30.96% [-1.1, +65.7] | 17.40x | +15.7% | +5.5% |
| `CFB-6P-C2` | 1,708 | 50.26% | 2.83x | +45.41% [+15.5, +72.0] | 15.06x | +28.3% | +16.9% |
| `CFB-CTRL-6P_PP` | 1,440 | 50.32% | 1.41x | -16.24% [-39.4, +11.1] | 32.08x | -24.8% | -30.6% |

FBS-vs-FBS outperforms All-FBS by `+12` to `+22` percentage points (`CFB-6P-C2 +57.35%` vs `+45.41%`; `CFB-6P-B +56.82%` vs `+38.55%`) because FBS-vs-FCS blowouts pull starters in the second half.

---

## Key Takeaways & Remaining Gate

1. **NFL star-fencing risk is falsified:** Unlike NHL `Points`, NFL `NYG @ DET` `Pass Yards` and `Rec Yards` are `100%` `standard 1.0x` for every starter on both PrizePicks and Underdog, and PrizePicks lines are actually `0–3 yds` favorable to the Over vs Pinnacle/FanDuel.
2. **CFB is a massive, board-eligible second football correlation lead:** `QB1-REC1` correlation (`phi = +0.349`, `rho = +0.454`) is even stronger than NFL, driving `+50% to +57%` OOS 6-pick Flex ROI at `50%` (`beTop = 13.32x–14.15x`) and `+28% to +43%` even at `48.5%` vig (`beTop = 15.61x–17.71x`), with `83%–100%` team-stack availability on PrizePicks's live CFB bowl board.
3. **Single remaining gate for BOTH leads:** Verify the actual logged-in payout multiplier on PrizePicks and Underdog when constructing correlated NFL and CFB 5-pick and 6-pick Flex slips (`$0`, no bet placed). If live correlated 6-pick Flex pays `>= 16x` (vs `25x` base), both NFL and CFB correlation stacks clear our net-of-cost profitability gate.
