# Soccer DFS Pick'em Correlation Stacks — Live Board Eligibility & Multi-Season Falsification

**Date:** 2026-12-28 (ET)  
**Cost:** `$0` live capital, `$0` paid APIs, `$0` BigQuery  
**Disk footprint (`data/spl153/`):** `0.58 MB` (`top5_passing_2022_2026.parquet` `0.47 MB`, `top5_gk_shots_2025_2026.parquet` `0.11 MB`)  

## Executive Verdict

- **Part 1 — Live Soccer DFS Board Eligibility:** **MIXED / PRIZEPICKS-ONLY FOR PASSES; NO-GO FOR SHOTS & UNDERDOG.**
  - **Underdog FIFA (`815` lines across `10` games):** **NO-GO (`0 / 815` standard `1.0x/1.0x` two-way lines).** Every single Underdog FIFA line is one-way `higher`-only `variable_mult`, and `Passes Attempted` is not offered at all.
  - **PrizePicks Shots & Shots On Target (`1077` Shots, `771` SoT across SOCCER + EPL):** **NO-GO (fenced like NHL).** Only `1 / 1077` Shots and `0 / 771` Shots On Target are `standard`; the rest are goblins/demons. This kills `SOC-GK-1` (`Goalie Saves + opposing Shots`) on live boards.
  - **PrizePicks `Passes Attempted`:** **100% `standard 1.0x` when posted (`6/6`, 0 goblins, 0 demons)** — on the earliest upcoming match (`Mel Victory vs Wellington`, ~15h out), **both teams** have `3` standard `Passes Attempted` legs (`47.5, 35.5, 14.5` vs `50.5, 34.5, 16.5`), making `SOC-PASS-1` (`3 MORE + 3 LESS`) 100% buildable as `standard 1.0x`. Later matches (`5` EPL + `5` EFL Championship >24h out) had `0` Passes posted yet.
- **Part 2 — 5-Season Top-5 European League Possession-Conservation (`SOC-PASS`) Backtest (`2,822` OOS matches, `2,009` IS matches):**
  - **SOC-PASS-1 (`1g 3 MORE + 3 LESS` on 6-pick Flex):** **`+169.74%` `[+145.57%, +197.27%]`** at `oos_exact_50` (`6.01x` all-hit lift, **`beTop = 6.92x`** vs `25x`, **`beScale = 0.371x`**, diff vs cross-game control `+204.49%` `[+178.26%, +229.25%]`).
  - At vig-penalized **`48.5%`** single-leg hit rate (`oos_exact_485`, both Over and Under penalized to `48.5%`): **`+151.51%` `[+125.49%, +178.48%]`** (**`beTop = 7.62x`**, **`beScale = 0.398x`**). On IS-calibrated discrete `.5` lines (`cal_disc_50`): **`+168.31%` `[+141.16%, +195.31%]`** (`beTop = 6.94x`).

---

## Part 1: Live Soccer DFS Board Eligibility Audit

### 1A. PrizePicks SOCCER (`league_id=82`, 6 games, 1821 lines, 44 standard)

| Stat Type | Total | Standard | Goblin | Demon | Std Line Range | All Line Range |
|---|---:|---:|---:|---:|---|---|
| Shots | 660 | 1 | 218 | 441 | 2.5–2.5 | 0.5–8.5 |
| Shots On Target | 486 | 0 | 55 | 431 | — | 0.5–4.5 |
| Goals | 257 | 0 | 0 | 257 | — | 0.5–1.5 |
| Goal + Assist | 192 | 0 | 3 | 189 | — | 0.5–0.5 |
| Assists | 183 | 0 | 0 | 183 | — | 0.5–0.5 |
| Goalie Fantasy Score | 12 | 12 | 0 | 0 | 9.5–10.5 | 9.5–10.5 |
| Goalie Saves | 12 | 12 | 0 | 0 | 2.0–4.0 | 2.0–4.0 |
| Passes Attempted | 6 | 6 | 0 | 0 | 14.5–50.5 | 14.5–50.5 |
| Shots Assisted | 5 | 5 | 0 | 0 | 0.5–1.5 | 0.5–1.5 |
| Tackles | 3 | 3 | 0 | 0 | 2.0–3.5 | 2.0–3.5 |
| Attempted Dribbles | 3 | 3 | 0 | 0 | 1.5–2.0 | 1.5–2.0 |
| Clearances | 2 | 2 | 0 | 0 | 7.5–7.5 | 7.5–7.5 |

### 1B. PrizePicks EPL (`league_id=14`, 5 games, 1472 lines, 12 standard)

| Stat Type | Total | Standard | Goblin | Demon | Std Line Range | All Line Range |
|---|---:|---:|---:|---:|---|---|
| Shots | 417 | 0 | 132 | 285 | — | 0.5–7.5 |
| Shots On Target | 285 | 0 | 37 | 248 | — | 0.5–3.5 |
| Goals | 168 | 0 | 0 | 168 | — | 0.5–2.5 |
| Goal + Assist | 156 | 0 | 1 | 155 | — | 0.5–2.5 |
| Tackles | 138 | 0 | 0 | 138 | — | 1.5–3.5 |
| Assists | 133 | 0 | 0 | 133 | — | 0.5–0.5 |
| Fouls | 132 | 0 | 0 | 132 | — | 1.5–2.5 |
| Goalie Saves | 37 | 6 | 12 | 19 | 2.5–3.5 | 1.5–6.5 |
| Goalie Fantasy Score | 6 | 6 | 0 | 0 | 9.5–10.5 | 9.5–10.5 |

### 1C. Underdog FIFA (10 games, 815 lines, 0 standard 1.0x/1.0x)

| Stat Type | Total | Standard 1.0x | Variable Mult | Two-Way | One-Way | Line Range |
|---|---:|---:|---:|---:|---:|---|
| Goals + Assists | 185 | 0 | 185 | 0 | 185 | 0.5–0.5 |
| Goals | 145 | 0 | 145 | 0 | 145 | 0.5–0.5 |
| Assists | 128 | 0 | 128 | 0 | 128 | 0.5–0.5 |
| Shots on Target | 106 | 0 | 106 | 0 | 106 | 0.5–1.5 |
| Cards | 82 | 0 | 82 | 0 | 82 | 0.5–0.5 |
| Shots Attempted | 77 | 0 | 77 | 0 | 77 | 1.5–3.5 |
| 1H Goals | 49 | 0 | 49 | 0 | 49 | 0.5–0.5 |
| Saves | 18 | 0 | 18 | 0 | 18 | 2.5–4.5 |
| Fouls Committed | 16 | 0 | 16 | 0 | 16 | 1.5–1.5 |
| Fouls Drawn | 9 | 0 | 9 | 0 | 9 | 1.5–1.5 |

---

## Part 2: Multi-Season Soccer Correlation Stacks Falsification

### 2A. Dataset & Causal Design
- **Source:** `worldfootballR_data` FBref player match stats (`passing`, `keeper`, `summary`) across all Top-5 European leagues (`ENG, ESP, GER, ITA, FRA`), seasons `2021-22` through `2025-26` (through Sep 2025).
- **Starter reconstruction (zero minutes leakage):** Exact `11` starters reconstructed on **`13,186 / 13,212` (`99.80%`)** team-matches; `26` non-11 edge cases dropped.
- **Data quality & matchup-adjusted lines:** Dropped `1,487` matches with missing FBref passing data (pass_att == 0). Pre-game expected lines are fit strictly on IS (2022-2023) via OLS on (player_rolling10, team_for, opp_for, team_agn, opp_agn, league_avg), lifting OOS R^2 from 0.253 to 0.359 (Home P1) and 0.283 to 0.379 (Away P1) so pre-game matchup variance is removed before measuring correlation.
- **Passing panel:** `4,831` causal-eligible matches (`IS 2022–2023`: `2,009`, `OOS 2024–2026`: `2,822`; OOS by season `{'2024': 1667, '2025': 1014, '2026': 141}`; OOS by league `{'ENG': 641, 'ESP': 616, 'FRA': 478, 'GER': 495, 'ITA': 592}`).

### 2B. OOS Pairwise Correlation Structure (Possession Conservation Physics)

| Pair | Binary `phi` (`oos_exact_50`) | Spearman `rho` (residuals) |
|---|---:|---:|
| Same-team `P1 <-> P2` | `+0.293` | `+0.410` |
| Same-team `P1 <-> P3` | `+0.266` | `+0.375` |
| Same-team `P2 <-> P3` | `+0.249` | `+0.358` |
| Opposing-team `H_P1 <-> A_P1` (same dir) | `-0.215` | `-0.278` |
| Opposing-team `H_P1 <-> A_P2` (same dir) | `-0.201` | `-0.271` |
| Opposing-team `H_P2 <-> A_P2` (same dir) | `-0.176` | `-0.268` |
| Oriented `H_P1 MORE <-> A_P1 LESS` | `+0.215` | `+0.278` |

### 2C. OOS Stack Performance Across Calibration Regimes (2024–2026 Top-5 Leagues)

#### Zero-Drift Fair 50% (oos_exact_50)

| Template | n | Leg HR | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | Lift | beTop | beScale | Top 0.85x | Top 0.75x | Top 0.65x | Top 0.55x | Prop 0.75x |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SOC-PASS-1 (1g 3O+3U HomeO) | 2,822 | 50.00% | +169.74% [+145.57%, +197.27%] | +204.49% [+178.26%, +229.25%] | 6.01x | 6.92x | 0.371x | +134.53% | +111.05% | +87.58% | +64.10% | +102.31% |
| SOC-PASS-1-SYM (1g 3O+3U AwayO) | 2,822 | 50.00% | +159.96% [+135.83%, +184.73%] | +194.71% [+161.11%, +225.19%] | 5.74x | 7.16x | 0.385x | +126.34% | +103.93% | +81.52% | +59.11% | +94.97% |
| SOC-PASS-2 (2g 3+3 TeamO) | 1,334 | 49.93% | +34.32% [+7.81%, +59.91%] | +69.07% [+42.22%, +95.42%] | 2.57x | 16.36x | 0.745x | +19.42% | +9.49% | -0.45% | -10.38% | +0.74% |
| SOC-PASS-3 (2g 4+2 Hybrid) | 1,334 | 50.02% | +45.16% [+19.03%, +74.12%] | +79.91% [+53.13%, +107.76%] | 2.78x | 14.61x | 0.689x | +28.85% | +17.98% | +7.11% | -3.76% | +8.87% |
| SOC-PASS-5P (PP 5-Flex) | 2,822 | 50.00% | +60.45% [+49.21%, +72.43%] | +82.22% [+72.38%, +91.88%] | 3.73x | 4.81x | 0.623x | +42.97% | +31.31% | +19.65% | +7.99% | +20.34% |
| SOC-PASS-5P (UD 5-Ins) | 2,822 | 50.00% | +60.97% [+48.85%, +72.89%] | +87.06% [+76.78%, +97.89%] | 3.73x | 4.77x | 0.621x | +43.48% | +31.82% | +20.16% | +8.50% | +20.73% |
| SOC-CTRL-6P (Cross-Game) | 2,319 | 50.00% | -34.75% [-48.07%, -18.99%] | — | 0.94x | 48.70x | 1.533x | -40.25% | -43.91% | -47.58% | -51.24% | -51.06% |
| SOC-CTRL-5P (Cross-Game) | 2,449 | 50.00% | -21.76% [-30.08%, -12.68%] | — | 1.08x | 16.42x | 1.278x | -26.85% | -30.24% | -33.63% | -37.02% | -41.32% |

#### Vig-Penalized 48.5% Both Sides (oos_exact_485)

| Template | n | Leg HR | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | Lift | beTop | beScale | Top 0.85x | Top 0.75x | Top 0.65x | Top 0.55x | Prop 0.75x |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SOC-PASS-1 (1g 3O+3U HomeO) | 2,822 | 48.51% | +151.51% [+125.49%, +178.48%] | +200.46% [+176.43%, +224.98%] | 6.69x | 7.62x | 0.398x | +118.82% | +97.03% | +75.23% | +53.44% | +88.63% |
| SOC-PASS-1-SYM (1g 3O+3U AwayO) | 2,822 | 48.51% | +135.04% [+111.80%, +159.06%] | +183.99% [+156.16%, +211.72%] | 6.14x | 8.14x | 0.425x | +105.01% | +84.99% | +64.96% | +44.94% | +76.28% |
| SOC-PASS-2 (2g 3+3 TeamO) | 1,334 | 48.41% | +20.22% [-3.74%, +44.86%] | +69.18% [+46.45%, +93.93%] | 2.74x | 19.26x | 0.832x | +7.01% | -1.80% | -10.60% | -19.41% | -9.83% |
| SOC-PASS-3 (2g 4+2 Hybrid) | 1,334 | 48.48% | +29.85% [+4.49%, +57.88%] | +78.80% [+54.87%, +105.26%] | 2.95x | 17.19x | 0.770x | +15.51% | +5.96% | -3.60% | -13.16% | -2.61% |
| SOC-PASS-5P (PP 5-Flex) | 2,822 | 48.51% | +50.29% [+38.98%, +61.80%] | +84.44% [+75.20%, +93.42%] | 4.02x | 5.35x | 0.665x | +34.08% | +23.27% | +12.46% | +1.65% | +12.72% |
| SOC-PASS-5P (UD 5-Ins) | 2,822 | 48.51% | +50.51% [+39.26%, +62.42%] | +89.16% [+79.40%, +98.80%] | 4.02x | 5.33x | 0.664x | +34.30% | +23.49% | +12.69% | +1.88% | +12.89% |
| SOC-CTRL-6P (Cross-Game) | 2,319 | 48.51% | -48.95% [-60.56%, -35.54%] | — | 0.76x | 74.36x | 1.959x | -52.67% | -55.15% | -57.63% | -60.11% | -61.71% |
| SOC-CTRL-5P (Cross-Game) | 2,449 | 48.51% | -34.14% [-41.66%, -25.73%] | — | 0.91x | 23.94x | 1.518x | -37.82% | -40.27% | -42.72% | -45.17% | -50.61% |

#### IS-Fitted Continuous (exact_50)

| Template | n | Leg HR | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | Lift | beTop | beScale | Top 0.85x | Top 0.75x | Top 0.65x | Top 0.55x | Prop 0.75x |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SOC-PASS-1 (1g 3O+3U HomeO) | 2,822 | 49.76% | +164.59% [+137.95%, +191.08%] | +202.90% [+178.86%, +225.50%] | 6.05x | 7.07x | 0.378x | +130.17% | +107.22% | +84.28% | +61.33% | +98.44% |
| SOC-PASS-1-SYM (1g 3O+3U AwayO) | 2,822 | 50.24% | +159.17% [+135.17%, +185.16%] | +197.49% [+163.68%, +230.37%] | 5.54x | 7.10x | 0.386x | +125.82% | +103.58% | +81.34% | +59.11% | +94.38% |
| SOC-PASS-2 (2g 3+3 TeamO) | 1,334 | 50.24% | +31.89% [+6.46%, +58.34%] | +70.21% [+47.67%, +92.78%] | 2.38x | 16.66x | 0.758x | +17.55% | +7.99% | -1.56% | -11.12% | -1.08% |
| SOC-PASS-3 (2g 4+2 Hybrid) | 1,334 | 49.51% | +39.39% [+11.26%, +66.86%] | +77.70% [+53.30%, +103.92%] | 2.81x | 15.45x | 0.717x | +23.92% | +13.62% | +3.31% | -7.00% | +4.54% |
| SOC-PASS-5P (PP 5-Flex) | 2,822 | 49.72% | +57.08% [+45.51%, +68.75%] | +84.61% [+75.21%, +93.43%] | 3.72x | 4.95x | 0.637x | +40.12% | +28.82% | +17.52% | +6.21% | +17.81% |
| SOC-PASS-5P (UD 5-Ins) | 2,822 | 49.72% | +57.60% [+45.57%, +70.23%] | +89.51% [+80.26%, +99.40%] | 3.72x | 4.90x | 0.635x | +40.64% | +29.34% | +18.04% | +6.73% | +18.20% |
| SOC-CTRL-6P (Cross-Game) | 2,319 | 49.76% | -38.32% [-53.16%, -22.09%] | — | 0.91x | 52.77x | 1.621x | -43.49% | -46.94% | -50.39% | -53.84% | -53.74% |
| SOC-CTRL-5P (Cross-Game) | 2,449 | 49.72% | -27.53% [-36.05%, -18.72%] | — | 0.91x | 19.91x | 1.380x | -31.69% | -34.47% | -37.25% | -40.02% | -45.65% |

#### IS-Fitted Discrete .5 Lines (cal_disc_50)

| Template | n | Leg HR | OOS ROI [95% CI] | Diff vs Ctrl [95% CI] | Lift | beTop | beScale | Top 0.85x | Top 0.75x | Top 0.65x | Top 0.55x | Prop 0.75x |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SOC-PASS-1 (1g 3O+3U HomeO) | 2,822 | 49.97% | +168.31% [+141.16%, +195.31%] | +189.65% [+164.13%, +213.03%] | 6.00x | 6.94x | 0.373x | +133.36% | +110.07% | +86.77% | +63.47% | +101.23% |
| SOC-PASS-1-SYM (1g 3O+3U AwayO) | 2,822 | 50.15% | +160.57% [+136.47%, +186.05%] | +181.91% [+146.44%, +217.48%] | 5.64x | 7.09x | 0.384x | +126.95% | +104.54% | +82.13% | +59.71% | +95.43% |
| SOC-PASS-2 (2g 3+3 TeamO) | 1,334 | 50.39% | +35.79% [+11.24%, +61.52%] | +57.12% [+32.35%, +83.93%] | 2.43x | 15.99x | 0.736x | +20.89% | +10.96% | +1.02% | -8.91% | +1.84% |
| SOC-PASS-3 (2g 4+2 Hybrid) | 1,334 | 49.74% | +40.13% [+12.31%, +67.40%] | +61.47% [+34.27%, +88.16%] | 2.73x | 15.27x | 0.714x | +24.67% | +14.37% | +4.06% | -6.25% | +5.10% |
| SOC-PASS-5P (PP 5-Flex) | 2,822 | 49.92% | +59.08% [+46.99%, +71.16%] | +85.46% [+76.23%, +94.96%] | 3.71x | 4.85x | 0.629x | +41.86% | +30.38% | +18.89% | +7.41% | +19.31% |
| SOC-PASS-5P (UD 5-Ins) | 2,822 | 49.92% | +59.73% [+47.66%, +71.99%] | +90.92% [+81.08%, +100.90%] | 3.71x | 4.80x | 0.626x | +42.51% | +31.02% | +19.54% | +8.06% | +19.80% |
| SOC-CTRL-6P (Cross-Game) | 2,319 | 49.97% | -21.34% [-38.42%, -2.45%] | — | 1.30x | 35.53x | 1.271x | -28.94% | -34.00% | -39.07% | -44.14% | -41.00% |
| SOC-CTRL-5P (Cross-Game) | 2,449 | 49.92% | -26.39% [-35.08%, -17.49%] | — | 0.99x | 18.62x | 1.358x | -30.98% | -34.04% | -37.10% | -40.17% | -44.79% |

### 2D. OOS Stability of SOC-PASS-1 (1g 3 MORE + 3 LESS) by Season and League

| Slice | n | oos_exact_50 ROI | beTop (50%) | oos_exact_485 ROI | beTop (48.5%) |
|---|---:|---:|---:|---:|---:|
| Season 2024 | 1,667 | +181.86% | 6.63x | +160.83% | 7.36x |
| Season 2025 | 1,014 | +149.92% | 7.53x | +136.53% | 8.12x |
| Season 2026 | 141 | +169.08% | 6.66x | +149.08% | 7.48x |
| League ENG | 641 | +192.26% | 6.04x | +172.45% | 6.58x |
| League ESP | 616 | +153.05% | 7.54x | +138.86% | 8.23x |
| League FRA | 478 | +130.63% | 8.57x | +123.14% | 9.09x |
| League GER | 495 | +210.87% | 5.67x | +189.45% | 6.24x |
| League ITA | 592 | +159.93% | 7.47x | +133.18% | 8.57x |

### 2E. SOC-GK-1 (2-Game 3+3 GK Saves + Opposing Shooters, Completeness Check)

- **Panel:** 807 IS team-sides, 987 OOS team-sides (264 disjoint 2-game OOS pairs across Top-5 leagues, 2024-25 & 2025-26).
- **OOS residual Spearman rho:** GK Saves <-> oSH1 Shots +0.315, GK Saves <-> oSH2 Shots +0.239, GK Saves <-> oSH1 SoT +0.317, GK Saves <-> oSH2 SoT +0.246, oSH1 <-> oSH2 Shots +0.130.

| Regime | Template | n | Leg HR | OOS ROI [95% CI] | Lift | beTop | beScale |
|---|---|---:|---:|---|---:|---:|---:|
| oos_exact_50 | SOC-GK-1 (2g 3+3 GK+Shots) | 264 | 53.98% | +16.82% [-39.84%, +94.33%] | 1.24x | 19.45x | 0.856x |
| oos_exact_50 | SOC-GK-1-SOT (2g 3+3 GK+SoT) | 264 | 53.60% | +38.48% [-16.31%, +97.73%] | 1.61x | 14.84x | 0.722x |
| oos_exact_485 | SOC-GK-1 (2g 3+3 GK+Shots) | 264 | 52.21% | +4.92% [-49.49%, +77.43%] | 1.32x | 23.14x | 0.953x |
| oos_exact_485 | SOC-GK-1-SOT (2g 3+3 GK+SoT) | 264 | 51.20% | +25.68% [-26.02%, +84.55%] | 1.91x | 17.47x | 0.796x |
| cal_disc_50 | SOC-GK-1 (2g 3+3 GK+Shots) | 264 | 56.69% | +42.27% [-15.62%, +120.32%] | 1.15x | 13.84x | 0.703x |
| cal_disc_50 | SOC-GK-1-SOT (2g 3+3 GK+SoT) | 264 | 58.27% | +78.41% [+14.32%, +153.93%] | 1.30x | 9.08x | 0.561x |

## Unanswered Questions & Next Steps
1. **Live PrizePicks correlation multiplier haircut on Passes Attempted 3 MORE + 3 LESS:** Requires a signed-in slip check ($0, no bet) alongside NFL and CFB.
2. **Matchday-morning EPL/Top-5 posting breadth:** Passes Attempted was posted 100% standard (3 per side) on the match ~15h out but not yet posted on EPL/Championship matches >24h out; verify 2–6h before EPL kickoff.
3. **Single-leg line sharpness on Soccer Passes Attempted:** Two-way sportsbook baselines for player passes are scarce, so actual PrizePicks single-leg calibration could differ from 48.5%.
