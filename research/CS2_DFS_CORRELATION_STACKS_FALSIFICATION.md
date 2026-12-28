# CS2 / CS:GO MAPS 1-2 Kills DFS Correlation-Stack Falsification

**Date:** 2026-12-28 (ET)  
**Cost:** $0 live capital, $0 paid APIs, $0 BigQuery  
**Disk footprint (`data/spl155/`):** 1.8 MB (all raw downloads deleted)  

## Executive Verdict

- **CONDITIONAL PASS — STRONGEST ROLE-INVARIANT SAME-GAME STACK FOUND (SUBJECT TO LIVE CORRELATION-MULTIPLIER CHECK).**
- **Primary Multi-Year Causal OOS Backtest (HLTV CS:GO MR15, 2018-2020, n = 8,852 BO3 matches):**
  - **`CS-ROUND-O` (1-game `3 TeamA MORE + 3 TeamB MORE`, PrizePicks 6-pick Flex 25x/2x/0.4x):** **`+95.45% [+82.44%, +109.06%]`** at 48.5% vigged legs (`5.12x` lift, **`beTop = 10.68x`** vs 25x, **`beScale = 0.512x`** — survives up to a **48.8% all-rung haircut**). Still **`+78.34% [+65.58%, +91.54%]`** at heavy 47.0% vig (`beTop = 12.06x`, `beScale = 0.561x`), **`+112.61%`** at 50.0%, and **`+114.07%`** on strictly IS-calibrated discrete `.5` lines (`cal_disc_50`). Positive in **all 3 OOS years** (`2018: +83.1%`, `2019: +107.1%`, `2020: +95.9%`).
  - **Completely role-invariant:** On `7,723` full 5v5 OOS matches at 48.5% legs, **Top-3 fraggers (`p1-p3`) return `+98.33%`** (`beTop = 10.51x`) and **Bottom-3 fraggers (`p3-p5`) return `+98.29%`** (`beTop = 10.51x`). Unlike Soccer Passes (where dropping defenders halved ROI), every CS player plays the exact same round count.
  - **Sharp OVER vs UNDER asymmetry & Dominance failure:** `CS-ROUND-U` (all 6 LESS) is weak and fragile (**`+10.57% [+1.85%, +19.01%]`** at 48.5%, `beTop = 21.48x`; goes negative at 47.0% vig). **`CS-DOM-1` (`3 TeamA MORE + 3 TeamB LESS`) is NO-GO** (**`-21.94% [-29.32%, -14.58%]`** at 48.5%, symmetric `CS-DOM-1B: -18.53%`) because opposing-team kill residuals are **positively** correlated (`opp_phi = +0.066`, `rho = +0.123`), not negatively correlated.
  - **5-pick & 2-game topologies:** `CS-5P-O` clears cleanly on both PrizePicks 5-Flex (**`+22.15% [+16.44%, +27.91%]`**, `beTop = 7.37x`) and Underdog 5-Insured (**`+20.71% [+15.05%, +26.65%]`**, `beTop = 7.54x`), while `CS-5P-U` is NO-GO (`-1.64%` / `-3.10%`). Same-team-only 2-game `CS-2G-O` is **not robust on its own** (`+9.09% [-3.46%, +21.49%]` at 48.5%, CI includes 0).
- **Direct CS2 (MR12) Real-Line Validation (Dec 10-21, 2026, n = 121 matches) & MR12 vs MR15 Variance Audit:**
  - **CS2 MR12 amplifies the round-count correlation mechanism relative to CS:GO MR15.** Cutting regulation from 30 rounds (MR15) to 24 rounds (MR12) while keeping 6-round OT blocks increased single-map round-count CV by **+13-14%** (`0.1966` MR15 -> `0.2248` CS2 2025 / `0.2227` CS2 Dec 2026), increased 2-map CV by **+11.5%** (`0.1427` -> `0.1591`), and raised OT frequency by **+43%** (`8.99%` -> `12.89%` single-map; `11.42%` -> `18.08%` 2-map >reg).
  - On **real market-set Dec 2026 CS2 MR12 `kills_maps_1_2` pre-match lines** (`n = 121` non-demon matches, `O_HR = 49.2%`, `U_HR = 50.3%`), residual correlation is even stronger than in MR15 (**`same_phi = +0.303 / rho = +0.421`**, **`opp_phi = +0.184 / rho = +0.248`**), driving **`CS-ROUND-O` to `+254.05% [+71.91%, +425.22%]`** (`9.50x` lift, `beTop = 5.79x`), `CS-ROUND-U` to `+124.30% [+31.02%, +210.68%]`, and confirming `CS-DOM-1` as **NO-GO (`-51.24%`)**.

---

## 1. Data Sources, Coverage & MR12 vs MR15 Separation

No free multi-year (2024-2026) CS2 MR12 per-player Map 1 + Map 2 archive exists publicly (commercial archives such as the full 2017-2026 `citoapi`/`aidancoit9203` feed are paid and excluded under the $0 rule). We therefore strictly separate and combine three verified free public sources:

1. **Part 1 — Multi-Year HLTV CS:GO (MR15) BO3 Panel (`mateusdmachado/csgo-professional-matches`):**
   - `players.csv` + `results.csv` filtered to `best_of == 3`, non-null `m1_kills` and `m2_kills`, and exact 10 unique starters (5 per team, 2 teams) per `match_id`.
   - Coverage: **`17,381` clean 5v5 BO3 matches** (`2015-10-07` to `2020-02-27`), `9,580` unique players, `3,221` unique teams, `0%` missingness on `m12_kills = m1_kills + m2_kills`.
   - Strictly causal day-batched eligibility (`>= 3` prior BO3 matches in rolling-10 window): `14,236` matches (`>= 3v3`) and `11,868` full `5v5` matches.
   - Chronological split: **IS = 2015-2017 (`5,384` matches)** | **OOS = 2018-2020 (`8,852` matches**: `2018: 4,058`, `2019: 4,293`, `2020: 501`; `7,723` full 5v5 OOS).
2. **Part 2 — Direct CS2 (MR12) Real Pre-Match Prop Lines (`aidancoit9203/cs2-player-props-dataset`, CC BY 4.0 30-day preview):**
   - `5,000` rows across `141` pro CS2 MR12 BO3 matches (`2026-12-10` to `2026-12-21`), pairing actual pre-match Over/Under lines (`kills_maps_1_2` and `headshots_maps_1_2`) with realized Map 1 + Map 2 stats.
   - Deduplicating per `(match_id, player_id)` (non-demon lines, priority `standard > normal > balanced`) yields **`121` matches with `>= 3v3` `kills_maps_1_2` lines** (`50` on `standard`-only; `96` on `headshots_maps_1_2`).
3. **Part 3 — CS2 (MR12) vs CS:GO (MR15) Map Round-Count Archives:**
   - CS:GO MR15 (`results.csv`, `27,961` maps / `11,743` Map 1+2 pairs), CS2 MR12 2025 (`gabrieldsl/cs2-2025-professional-matches`, `4,600` pro maps), and CS2 MR12 Dec 2026 (`aidancoit9203/cs2-dataset` `cs2_maps_30d.parquet`, `1,836` completed maps / `708` Map 1+2 pairs).

---

## 2. Part 1: Multi-Year HLTV CS:GO (MR15) Causal OOS Backtest

### Causal Line Construction & Diagnostics
- Deterministic alphabetical team ordering (`team_A < team_B`) eliminates winner-ordering bias (OOS symmetry check: `mean(A_p1) = 38.280` vs `mean(B_p1) = 38.049`).
- Players within each team are ranked by strictly prior rolling-10 `m12_kills` mean (`p1` highest to `p5` lowest).
- Slot-level OLS fitted on **IS (2015-2017) only** using `[1, player_mean, a_for, b_for, a_agn, b_agn, map1_avg, map2_avg, lg_avg]`. Matchup+map OLS improves OOS $R^2$ over naive rolling means across every slot (`A_p1`: `-0.020 -> +0.023`, `A_p5`: `+0.002 -> +0.036`).
- **Physical mechanism check:** OOS kill residuals correlate at **`Spearman rho = +0.483 to +0.512`** with realized `Map 1 + Map 2` total rounds (`n = 6,745` matched OOS BO3s).

### Pairwise Residual Correlation Matrix (OOS Full 5v5, n = 7,723)

| Pair Group | Mean Binary `phi` (50% Over) | Mean Spearman `rho` (Residuals) |
|---|---:|---:|
| Same-team Top-3 (`p1-p3`) | **+0.2089** | **+0.3424** |
| Same-team Bottom-3 (`p3-p5`) | **+0.2064** | **+0.3305** |
| Opposing-team Top-3 (`A1-3 <-> B1-3`) | **+0.0656** | **+0.1230** |
| Opposing-team Bottom-3 (`A3-5 <-> B3-5`) | **+0.0738** | **+0.1232** |
| Specific: `A1 <-> A2` | +0.1946 | +0.3299 |
| Specific: `A1 <-> B1` | +0.0548 | +0.1131 |
| Specific: `A4 <-> A5` | +0.1936 | +0.3156 |
| Specific: `A4 <-> B4` | +0.0900 | +0.1381 |

### Topology Results — Vigged `oos_exact_485` (48.5% Both Sides, n = 8,852 OOS Matches)

| Topology | Payout | n | Leg HR | ROI [95% Date-Clustered CI] | vs Cross-Game Ctrl | Lift | `beTop` | `beScale` | All-Rung 0.75x | All-Rung 0.65x |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| **`CS-ROUND-O`** (1g 3A_O+3B_O) | PP 6Flex | 8,852 | 48.5% | **+95.45% [+82.44%, +109.06%]** | +136.8% [+124.1%, +150.0%] | 5.12x | **10.68x** | **0.512x** | **+46.6%** | **+27.0%** |
| `CS-ROUND-U` (1g 3A_U+3B_U) | PP 6Flex | 8,852 | 48.5% | +10.57% [+1.85%, +19.01%] | +52.3% [+42.6%, +62.2%] | 2.31x | 21.48x | 0.904x | -17.1% | -28.1% |
| `CS-DOM-1` (1g 3A_O+3B_U) | PP 6Flex | 8,852 | 48.5% | -21.94% [-29.32%, -14.58%] | +19.4% [+9.8%, +28.7%] | 1.48x | 36.42x | 1.281x | -41.5% | -49.3% |
| `CS-DOM-1B` (1g 3A_U+3B_O) | PP 6Flex | 8,852 | 48.5% | -18.53% [-25.69%, -10.94%] | +22.8% [+12.7%, +33.4%] | 1.60x | 33.92x | 1.227x | -38.9% | -47.0% |
| **`CS-5P-O`** (1g 3A_O+2B_O) | PP 5Flex | 8,852 | 48.5% | **+22.15% [+16.44%, +27.91%]** | +55.2% [+49.7%, +60.6%] | 3.13x | **7.37x** | **0.819x** | -8.4% | -20.6% |
| **`CS-5P-O`** (1g 3A_O+2B_O) | UD 5Ins | 8,852 | 48.5% | **+20.71% [+15.05%, +26.65%]** | +58.9% [+53.2%, +64.7%] | 3.13x | **7.54x** | **0.828x** | -9.5% | -21.5% |
| `CS-5P-U` (1g 3A_U+2B_U) | PP 5Flex | 8,852 | 48.5% | -1.64% [-5.91%, +2.95%] | +33.4% [+28.9%, +38.1%] | 1.89x | 10.32x | 1.017x | -26.2% | -36.1% |
| `CS-5P-U` (1g 3A_U+2B_U) | UD 5Ins | 8,852 | 48.5% | -3.10% [-7.64%, +1.38%] | +36.6% [+32.0%, +41.2%] | 1.89x | 10.61x | 1.032x | -27.3% | -37.0% |
| `CS-2G-O` (2g 3A_O+3A_O) | PP 6Flex | 4,235 | 48.5% | +9.09% [-3.46%, +21.49%] | +50.4% [+37.3%, +64.4%] | 2.38x | 22.06x | 0.917x | -18.2% | -29.1% |
| `CS-2G-U` (2g 3A_U+3A_U) | PP 6Flex | 4,235 | 48.5% | +19.28% [+5.56%, +34.22%] | +61.0% [+45.9%, +76.5%] | 2.72x | 19.56x | 0.838x | -10.5% | -22.5% |
| `CTRL-6-O` (Shuffled 6-game) | PP 6Flex | 8,287 | 48.5% | -41.36% [-48.07%, -34.15%] | — | 1.05x | 55.33x | 1.705x | -56.0% | -61.9% |

### Cross-Regime & Multi-Year Stability (`CS-ROUND-O`, `CS-ROUND-U`, `CS-5P-O`)

| Regime | Leg HR | `CS-ROUND-O` ROI [95% CI] (`beTop` / `beScale`) | `CS-ROUND-U` ROI [95% CI] | `CS-5P-O` (PP) ROI [95% CI] |
|---|---:|---|---|---|
| `oos_exact_50` | 50.0% | **+112.61% [+99.07%, +126.53%]** (9.55x / 0.470x) | +21.77% [+12.68%, +31.31%] | +31.74% [+25.90%, +38.00%] |
| `cal_disc_50` (IS-only `.5`) | 50.1% | **+114.07% [+100.31%, +128.07%]** (9.47x / 0.467x) | +22.32% [+13.54%, +31.23%] | +32.11% [+25.92%, +38.26%] |
| `oos_exact_485` | 48.5% | **+95.45% [+82.44%, +109.06%]** (10.68x / 0.512x) | +10.57% [+1.85%, +19.01%] | +22.15% [+16.44%, +27.91%] |
| `oos_exact_470` (Heavy Vig) | 47.0% | **+78.34% [+65.58%, +91.54%]** (12.06x / 0.561x) | -1.35% [-9.20%, +6.78%] | +12.71% [+7.05%, +18.55%] |

- **Year-by-year OOS (`48.5%`):** `CS-ROUND-O` is strongly positive in all three years: `2018` (`n=4,058`) **`+83.07%`**, `2019` (`n=4,293`) **`+107.10%`**, `2020` (`n=501`) **`+95.93%`**. `CS-DOM-1` is negative in all three years (`-16.6%`, `-25.9%`, `-30.6%`).
- **Role/Rank Invariance (Full 5v5 OOS, `n=7,723`, `48.5%`):**
  - `TOP3 (p1-p3)` `CS-ROUND-O`: **`+98.33% [+84.51%, +113.02%]`** (`lift = 5.21x`, `beTop = 10.51x`, `beScale = 0.504x`)
  - `BOT3 (p3-p5)` `CS-ROUND-O`: **`+98.29% [+85.50%, +111.79%]`** (`lift = 5.21x`, `beTop = 10.51x`, `beScale = 0.504x`)

---

## 3. Part 2: Direct CS2 (MR12) Real Pre-Match Prop-Line Validation (Dec 2026)

Evaluated directly on actual pre-match market lines (`2026-12-10` to `2026-12-21`, integer pushes conservatively scored as losses):

| Subset | n (Dates) | Over / Under HR (Push) | Same-Team `phi` (`rho`) | Opp-Team `phi` (`rho`) | `CS-ROUND-O` ROI [95% CI] (`lift` / `beTop`) | `CS-ROUND-U` ROI [95% CI] | `CS-DOM-1` ROI |
|---|---:|---:|---:|---:|---|---|---:|
| **Kills (All Non-Demon)** | 121 (11) | 49.2% / 50.3% (0.5%) | **+0.303 (+0.421)** | **+0.184 (+0.248)** | **+254.05% [+71.91%, +425.22%]** (9.50x / 5.79x) | +124.30% [+31.02%, +210.68%] | -51.24% |
| Kills (`standard` only) | 50 (10) | 45.7% / 53.3% (1.0%) | +0.236 (+0.346) | +0.222 (+0.207) | +130.40% [-37.05%, +343.44%] (9.13x / 8.70x) | +189.20% [+30.95%, +386.20%] | -84.00% |
| Headshots (All Non-Demon) | 96 (11) | 48.3% / 50.7% (1.0%) | +0.172 (+0.240) | +0.118 (+0.174) | +110.62% [-41.07%, +257.52%] (6.06x / 9.83x) | +65.62% [-19.28%, +165.37%] | -53.12% |

---

## 4. Part 3: Empirical CS2 (MR12) vs CS:GO (MR15) Round-Count Variance

| Dataset / Regime | Scope | n | Mean Rounds | Std | **CV (`std/mean`)** | p10 / p50 / p90 | OT Rate (`>reg`) | Blowout Rate |
|---|---|---:|---:|---:|---:|---|---:|---:|
| CS:GO MR15 (2015-2020) | 1 Map | 27,961 | 26.20 | 5.15 | **0.1966** | 20 / 26 / 30 | 8.99% | 23.36% |
| CS2 MR12 (2025 Pro) | 1 Map | 4,600 | 21.94 | 4.93 | **0.2248** (+14.3%) | 17 / 21 / 29 | **12.89%** (+43%) | 21.80% |
| CS2 MR12 (Dec 2026) | 1 Map | 1,836 | 21.62 | 4.82 | **0.2227** (+13.3%) | 16 / 21 / 28 | **12.31%** (+37%) | 24.46% |
| CS:GO MR15 (2015-2020) | Maps 1+2 | 11,743 | 52.35 | 7.47 | **0.1427** | 44 / 52 / 62 | 11.42% (`>60`) | 12.37% (`<=44`) |
| CS2 MR12 (Dec 2026) | Maps 1+2 | 708 | 43.18 | 6.87 | **0.1591** (+11.5%) | 35 / 42 / 52 | **18.08%** (`>48`) | 14.97% (`<=36`) |

**Why MR12 strengthens `CS-ROUND-O`:** Regulation shrank by 20% (30 -> 24 rounds) while overtime stayed 6 rounds per OT block. Consequently, overtime occurs ~1.4x more often and each OT adds +25% to map length (vs +20% in MR15), inflating upper-tail round-count variance and driving stronger joint OVER hits across all 6 players.

---

## 5. Honest Limitations, Flaws & Remaining Gate

1. **Unverified live correlation multiplier (HARD GATE):** Neither PrizePicks nor Underdog publishes its same-game correlation-adjusted slip multiplier publicly. A same-match `3 MORE + 3 MORE` CS2 Kills slip is an obvious correlation pattern; if PrizePicks haircuts the payout below `beScale = 0.512x` (MR15 conservative) or blocks 6-player same-match CS2 slips, the edge vanishes.
2. **No fallback to 2-game same-team-only (`CS-2G-O`):** Unlike Soccer Passes (where 2-game hybrid stacks remained solidly positive), CS2 `CS-2G-O` is only `+9.09% [-3.46%, +21.49%]` at 48.5% — the large cushion lives specifically in the same-match cross-team `CS-ROUND-O` topology.
3. **Sample size on real CS2 MR12 lines (`n = 121`, 11 dates):** Wide date-clustered CIs (`[+71.9%, +425.2%]`). Multi-year `n = 8,852` precision comes from CS:GO MR15, which is structurally conservative on round-count CV.
4. **Next step:** Verify the exact live signed-in PrizePicks and Underdog slip multipliers on (a) Soccer `SOC-PASS-1` (`3 MORE + 3 LESS`) and (b) CS2 `CS-ROUND-O` (`3 MORE + 3 MORE` `MAPS 1-2 Kills`) before any live capital ($0 gate remains intact).
