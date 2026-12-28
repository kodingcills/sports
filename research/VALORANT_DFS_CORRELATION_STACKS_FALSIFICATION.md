# Valorant (`VCT / Challengers`) MAPS 1-2 Kills DFS Correlation Stacks — Causal OOS Falsification

**Verdict:** **CONDITIONAL PASS** (`VAL-ROUND-O` 6-pick Flex at vigged `48.5%` legs: **+50.92% [+33.48%, +68.71%]** all OOS, `beTop = 14.51x`, `beScale = 0.663x`; Franchised VCT Tier-1 `2023-2026`: **+45.80% [+17.63%, +76.23%]** `beTop = 15.07x`, `beScale = 0.686x`).

---

## 1. Dataset Coverage & Causal Split

- **Source:** Public Kaggle `ryanluong1/valorant-champion-tour-2021-2023-data` (VCT 2021-2026 Data, updated Dec 6, 2026; VLR.gg pro scoreboards).
- **Raw clean 5v5 BO3/BO5 M1+M2 panel:** `10,136` series (`13,527` unique players, `3,440` unique teams, `2021-2026`, exact 10 starters playing both completed Map 1 and Map 2, `Side == 'both'`).
- **Causal rolling eligibility (`>= 3` prior series per player, tournament-round batched):** `6,149` series (`3v3+`), `4,638` full `5v5` series.
- **Chronological split (40% IS / 60% OOS by monotonic VLR `match_id`, cutoff `39492`):**
  - **IS:** `2,460` series ({'2021': 2460})
  - **OOS:** `3,689` series across `1,535` `(year, tournament, stage, match_type)` clusters ({'2021': 87, '2022': 2258, '2023': 216, '2024': 367, '2025': 448, '2026': 313})
  - **OOS Franchised VCT Tier-1 (`2023-2026`):** `1,344` series (`1,080` full `5v5`)
  - **OOS All VCT Tier-1 (`2021-2026`):** `1,571` series; **OOS Challengers:** `2,118` series
- **Strictly IS-fitted OLS expected `m12_kills` model:** `IS R2 = 0.1345` (`MAE = 6.21`), `OOS R2 = 0.1055` (`MAE = 6.15`).

---

## 2. Primary OOS Topology Results (All OOS, Vigged `48.5%` Legs)

| Topology | Payout | n Slips | Mean Leg HR | OOS ROI | 95% Cluster CI | Lift | `beTop` | `beScale` | ROI @ 0.75x Scale | Diff vs Cross-Game Ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| `VAL-ROUND-O` | PP 6-Flex | 3,689 | 48.50% | **+50.92%** | [+33.48%, +68.71%] | 3.73x | 14.51x | 0.663x | +13.19% | +94.84% [+74.79%, +114.63%] |
| `VAL-ROUND-U` | PP 6-Flex | 3,689 | 48.50% | **-6.13%** | [-19.87%, +6.97%] | 1.83x | 27.57x | 1.065x | -29.60% | +33.87% [+18.55%, +49.60%] |
| `VAL-DOM-1` | PP 6-Flex | 3,689 | 48.50% | **-19.11%** | [-30.33%, -7.31%] | 1.60x | 34.15x | 1.236x | -39.33% | +24.81% [+10.62%, +40.23%] |
| `VAL-DOM-1B` | PP 6-Flex | 3,689 | 48.50% | **-25.11%** | [-34.93%, -15.11%] | 1.35x | 39.25x | 1.335x | -43.83% | +14.89% [-1.20%, +29.73%] |
| `VAL-5P-O-PP` | PP 5-Flex | 3,689 | 48.50% | **+5.00%** | [-3.31%, +13.66%] | 2.42x | 9.23x | 0.952x | -21.25% | +39.73% [+31.16%, +49.18%] |
| `VAL-5P-O-UD` | UD 5-Ins | 3,689 | 48.50% | **+2.67%** | [-5.56%, +11.21%] | 2.42x | 9.59x | 0.974x | -23.00% | +43.07% [+33.45%, +52.76%] |
| `VAL-5P-U-PP` | PP 5-Flex | 3,689 | 48.50% | **-11.66%** | [-18.42%, -4.86%] | 1.52x | 12.87x | 1.132x | -33.75% | +20.97% [+12.86%, +29.09%] |
| `VAL-5P-U-UD` | UD 5-Ins | 3,689 | 48.50% | **-12.98%** | [-20.26%, -5.63%] | 1.52x | 13.19x | 1.149x | -34.74% | +24.83% [+16.54%, +33.46%] |
| `VAL-2G-O` | PP 6-Flex | 1,790 | 48.54% | **+0.09%** | [-20.36%, +19.65%] | 2.14x | 24.97x | 0.999x | -24.93% | +44.01% [+22.81%, +67.19%] |
| `VAL-2G-42-O` | PP 6-Flex | 1,790 | 48.77% | **-16.16%** | [-32.66%, +2.41%] | 1.66x | 32.23x | 1.193x | -37.12% | +27.76% [+8.00%, +48.50%] |
| `CTRL-6P-O` | PP 6-Flex | 3,512 | 48.50% | **-43.92%** | [-51.98%, -33.90%] | 0.92x | 61.72x | 1.783x | -57.94% | — |

### Calibration & Vig Sensitivity (`VAL-ROUND-O`, All OOS)

| Regime | Mean Leg HR | OOS ROI | 95% Cluster CI | Lift | `beTop` | `beScale` |
|---|---:|---:|---|---:|---:|---:|
| `oos_exact_50` (50.0% legs) | 49.99% | **+70.22%** | [+51.59%, +90.69%] | 3.56x | 12.36x | 0.587x |
| `cal_disc_50` (IS-calibrated .5 lines) | 49.47% | **+60.60%** | [+42.61%, +80.58%] | 3.54x | 13.30x | 0.623x |
| `oos_exact_485` (48.5% vigged, primary) | 48.50% | **+50.92%** | [+33.48%, +68.71%] | 3.73x | 14.51x | 0.663x |
| `oos_exact_470` (47.0% heavy vig) | 47.00% | **+33.20%** | [+16.69%, +50.62%] | 3.92x | 17.15x | 0.751x |

---

## 3. Tier-1 Franchised VCT (`2023-2026`) & Year-by-Year OOS Stability (`48.5%` Legs)

| Slice | n Slips | `VAL-ROUND-O` ROI | 95% Cluster CI | Lift | `beTop` | `beScale` |
|---|---:|---:|---|---:|---:|---:|
| **VCT Tier-1 Franchised (`2023-2026`)** | 1,344 | **+45.80%** | [+17.63%, +76.23%] | 3.54x | 15.07x | 0.686x |
| All VCT Tier-1 OOS (`2021-2026`) | 1,571 | **+38.66%** | [+14.33%, +66.30%] | 3.32x | 16.07x | 0.721x |
| Challengers OOS (`2021-2022`) | 2,118 | **+47.15%** | [+24.38%, +71.17%] | 3.60x | 14.91x | 0.680x |
| Year `2021` OOS | 87 | +16.09% | [-66.52%, +119.49%] | 2.72x | 20.33x | 0.861x |
| Year `2022` OOS | 2,258 | +47.30% | [+25.96%, +71.05%] | 3.61x | 14.92x | 0.679x |
| Year `2023` OOS | 216 | +89.26% | [+5.13%, +182.22%] | 4.91x | 11.23x | 0.528x |
| Year `2024` OOS | 367 | +26.65% | [-17.12%, +78.29%] | 2.93x | 18.01x | 0.790x |
| Year `2025` OOS | 448 | +47.72% | [+0.99%, +99.51%] | 3.63x | 14.82x | 0.677x |
| Year `2026` OOS | 313 | +40.32% | [-8.71%, +96.64%] | 3.41x | 15.99x | 0.713x |

---

## 4. Role Sensitivity (Top-3 vs Bottom-3 Fraggers, Full `5v5` OOS at `48.5%`)

| Subset & Slot Group | n Slips | `VAL-ROUND-O` ROI | 95% Cluster CI | `beTop` | `beScale` | Empirical Agent Roles |
|---|---:|---:|---|---:|---:|---|
| All OOS 5v5 — Top-3 (p1-p3) | 2,883 | **+48.12%** | [+29.31%, +69.15%] | 14.87x | 0.675x | {'Controller': 0.1989, 'Duelist': 0.3428, 'Initiator': 0.2359, 'Sentinel': 0.2224} |
| All OOS 5v5 — Bottom-3 (p3-p5) | 2,883 | **+56.43%** | [+37.13%, +75.23%] | 13.93x | 0.639x | {'Controller': 0.3286, 'Duelist': 0.0899, 'Initiator': 0.3864, 'Other': 0.0001, 'Sentinel': 0.1951} |
| VCT T1 2023-2026 5v5 — Top-3 (p1-p3) | 1,080 | **+54.26%** | [+21.10%, +89.57%] | 14.15x | 0.648x | — |
| VCT T1 2023-2026 5v5 — Bottom-3 (p3-p5) | 1,080 | **+74.43%** | [+40.63%, +109.11%] | 12.24x | 0.573x | — |

---

## 5. Pairwise Residual Correlations & MR12 Round-Variance Benchmark

- **All OOS Top-3:** `same_phi = +0.1685`, `opp_phi = +0.0453`, `same_rho = +0.2605`, `opp_rho = +0.0713`, `Spearman(resid, m12_rounds) = +0.4604` (`Pearson = +0.4896`).
- **VCT Tier-1 2023-2026 Top-3:** `same_phi = +0.1443`, `opp_phi = +0.0645`, `same_rho = +0.2250`, `opp_rho = +0.0935`, `Spearman(resid, m12_rounds) = +0.4568`.

### Empirical Round-Count Variance: Valorant MR12 (2-Round OT) vs CS2 MR12 (6-Round OT) vs CS:GO MR15

| Format & Sample | n | Mean Rounds | Std | CV | p10 / p50 / p90 | OT Rate | Blowout Rate |
|---|---:|---:|---:|---:|---|---:|---:|
| Valorant All MR12 (2021-2026, 1-Map) | 26,883 | 20.319 | 3.853 | **0.1896** | 15 / 20 / 24 | 9.03% | 24.93% |
| Valorant VCT T1 MR12 (2023-2026, 1-Map) | 3,613 | 21.208 | 3.624 | **0.1709** | 17 / 21 / 26 | 10.88% | 15.22% |
| CS2 2025 MR12 (6-rd OT, 1-Map) | 4,600 | 21.935 | 4.931 | **0.2248** | 17 / 21 / 29 | 12.89% | 21.80% |
| CS2 Dec 2026 MR12 (6-rd OT, 1-Map) | 1,836 | 21.624 | 4.815 | **0.2227** | 16 / 21 / 28 | 12.31% | 24.46% |
| CS:GO MR15 (2015-2020, 1-Map) | 27,961 | 26.198 | 5.150 | **0.1966** | 20 / 26 / 30 | 8.99% | 23.36% |
| Valorant All MR12 (2021-2026, 2-Map M1+M2) | 10,136 | 40.491 | 5.885 | **0.1453** | 33 / 40 / 48 | 16.42% | 20.09% |
| Valorant VCT T1 MR12 (2023-2026, 2-Map M1+M2) | 1,393 | 42.390 | 5.155 | **0.1216** | 36 / 42 / 49 | 20.75% | 7.68% |
| CS2 Dec 2026 MR12 (6-rd OT, 2-Map M1+M2) | 708 | 43.177 | 6.871 | **0.1591** | 35 / 42 / 52 | 18.08% | 14.97% |
| CS:GO MR15 (2015-2020, 2-Map M1+M2) | 11,743 | 52.350 | 7.468 | **0.1427** | 44 / 52 / 62 | 11.42% | 12.37% |

---

## 6. Key Limitations & Next Gate

1. **Live correlation-adjusted slip multiplier (hard gate):** Must verify live signed-in PrizePicks and Underdog correlated payouts on `VAL-ROUND-O` when VCT 2027 restarts in January, alongside CS2 `CS-ROUND-O`, Soccer `SOC-PASS-1`, and CFB `T4`/`T2`.
2. **Synthetic IS-fitted lines vs real sportsbook lines:** Multi-year historical pro Valorant prop lines are not publicly archived; symmetric `48.5%` / `47.0%` vig stress and IS-calibrated `.5` lines mirror `e91c264`.
3. **2-round OT vs 6-round OT:** Valorant's 2-round OT blocks (`14-12`, `15-13`) produce a tighter upper tail than CS2's 6-round OT blocks (`16-14`, `19-17`), directly quantifying the MR12 structural difference.
