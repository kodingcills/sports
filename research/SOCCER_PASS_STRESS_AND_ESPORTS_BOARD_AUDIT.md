# Soccer Passes-Attempted Stress Tests & Live Esports DFS Board Audit

**Date:** 2026-12-28 (ET)  
**Cost:** $0 live capital, $0 paid APIs, $0 BigQuery  
**Data:** Part 1 reuses `data/spl153/top5_passing_2022_2026.parquet` only (zero historical downloads). Part 2 is one polite public snapshot.  
**Disk footprint (`data/spl154/`):** 0.108 MB  

## Executive Verdict

- **Part 1 — Soccer `SOC-PASS-1` survives the live-board position mix, but the edge roughly halves.** The original top-3-passer slip reproduces exactly (+151.5% at 48.5% legs) and its slots are ~72-77% defenders. On the live-board-matched **1 DEF + 1 MID + 1 FWD** mix (`SOC-PASS-DMF`), the 1-game 3 MORE + 3 LESS 6-pick Flex is **+69.0% [+46.2%, +92.1%]** at 48.5% legs (beTop **12.30x** vs 25x, beScale 0.592x) and +96.0% [+72.9%, +120.2%] at 50%. Still positive with CI > 0, but with a much smaller cushion against correlation haircuts and line vig: CONDITIONAL, weaker than the headline.
- **No-defender 2 MID + 1 FWD:** +31.0% [+9.2%, +54.3%] at 48.5% (beTop 17.07x). Positive, but fragile: it goes negative under a 35% top-rung haircut and its CI includes 0 once single-leg hit rate drops to 47.0%.
- **Random 3 outfield starters (5 seeds, per-match average):** +44.5% [+31.6%, +57.2%] at 48.5% (seed range +42.5% to +46.9%); +61.8% at 50%. Any 3 posted outfield starters carry a possession-conservation edge, but less than the defender-heavy top-3.
- **Exclusions:** early-exit matches (red-card/injury proxy) and big possession-mismatch matches do not drive the lift; excluding them leaves ROI essentially unchanged.
- **Line-vig stress:** DMF stays positive at a 45.5% single-leg hit rate (+27.5%, CI lower +7.4%); point-estimate breakeven ~41.5%, CI lower bound crosses 0 at ~44.0%. TOP3 breakeven ~35.0% (CI 37.0%).
- **Part 2 — Esports:** PrizePicks CS2 posted 40 lines (2 matches), **100% standard** (20 MAPS 1-2 Kills + 20 MAPS 1-2 Headshots), with 5/5 standard Kills on every team, so a 3 MORE + 3 MORE Maps 1-2 Kills stack is standard-buildable on both matches. Underdog CS posted 15 lines on 1 match (WXM vs Morningstar): Kills 8/10 standard, Headshots 3/5 standard; WXM has 5/5 standard Kills but Morningstar only 3/5, so the 3+3 Kills stack is buildable on Underdog only by using exactly those 3 Morningstar players. Dota2 on PrizePicks posted 10 standard MAP 4 Kills lines (single map). LoL, VAL, COD, R6, RL, APEX had 0 projections.

## Part 1: Soccer `SOC-PASS-1` Stress Tests

### Design
- Same causal panel as `11cf466`: strictly pre-match prior-10-start player means (min 3 prior starts), IS-only (2022-23) OLS matchup adjustment on (player mean, team_for, opp_for, team_agn, opp_agn, league_avg), OOS 2024-26.
- Regimes: `oos_exact_50` and `oos_exact_485` (zero-drift OOS residual thresholds; both MORE and LESS penalized at 48.5%). 2,000-draw date-clustered bootstrap 95% CIs. Payouts: PrizePicks 6-pick Flex 25x/2x/0.4x, 5-pick Flex 10x/2x/0.4x.
- Position groups from FBref `Pos`: DEF = CB/RB/LB/WB, MID = CM/DM/AM/LM/RM, FWD = FW/LW/RW. Slot order p1/p2/p3 = DEF/MID/FWD for DMF, MID1/MID2/FWD for NO-DEF, descending prior mean otherwise.
- Eligible OOS matches: TOP3 2,822, DMF 2,578, NO-DEF 2,458 (DMF/NO-DEF drop matches where a team lacks a qualifying starter in a required position group).

### Position composition of each mix (OOS, home side)

| Mix | Slot | DEF | MID | FWD | Median passes |
|---|---|---:|---:|---:|---:|
| TOP3 | p1 | 74.5% | 24.8% | 0.7% | 58.0 |
| TOP3 | p2 | 76.4% | 22.6% | 0.9% | 54.0 |
| TOP3 | p3 | 71.9% | 26.2% | 1.9% | 50.0 |
| DMF | p1 | 100.0% | 0.0% | 0.0% | 58.0 |
| DMF | p2 | 0.0% | 100.0% | 0.0% | 50.0 |
| DMF | p3 | 0.0% | 0.0% | 100.0% | 27.0 |
| NO-DEF | p1 | 0.0% | 100.0% | 0.0% | 50.0 |
| NO-DEF | p2 | 0.0% | 100.0% | 0.0% | 41.0 |
| NO-DEF | p3 | 0.0% | 0.0% | 100.0% | 26.0 |

### Stress 1-3: 1-game 3 MORE + 3 LESS by position mix

| Mix | Regime | n | Leg HR | 6-Flex ROI [95% CI] | AwayO ROI | 5-Flex ROI [95% CI] | Lift | beTop | beScale | Top 0.75x | Top 0.55x | Prop 0.75x | Prop 0.55x |
|---|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| TOP3 | oos_exact_50 | 2,822 | 50.00% | +169.7% [+142.8%, +195.6%] | +160.0% | +60.5% [+49.4%, +72.1%] | 6.01x | 6.92x | 0.371x | +111.1% | +64.1% | +102.3% | +48.4% |
| TOP3 | oos_exact_485 | 2,822 | 48.51% | +151.5% [+126.0%, +176.9%] | +135.0% | +50.3% [+38.8%, +61.9%] | 6.69x | 7.62x | 0.398x | +97.0% | +53.4% | +88.6% | +38.3% |
| DMF | oos_exact_50 | 2,578 | 50.00% | +96.0% [+72.9%, +120.2%] | +89.8% | +36.2% [+24.6%, +47.8%] | 4.12x | 10.09x | 0.510x | +55.7% | +23.5% | +47.0% | +7.8% |
| DMF | oos_exact_485 | 2,578 | 48.49% | +69.0% [+46.2%, +92.1%] | +65.7% | +23.7% [+12.3%, +35.1%] | 4.18x | 12.30x | 0.592x | +35.0% | +7.9% | +26.7% | -7.1% |
| NO-DEF | oos_exact_50 | 2,458 | 50.00% | +50.8% [+27.0%, +74.5%] | +49.2% | +13.6% [+2.7%, +24.6%] | 2.97x | 14.05x | 0.663x | +21.8% | -1.4% | +13.1% | -17.1% |
| NO-DEF | oos_exact_485 | 2,458 | 48.49% | +31.0% [+9.2%, +54.3%] | +34.1% | +4.2% [-6.5%, +15.0%] | 3.00x | 17.07x | 0.763x | +6.6% | -13.0% | -1.8% | -28.0% |
| RAND3 (5-seed avg) | oos_exact_50 | 2,822 | — | +61.8% [+48.5%, +75.3%] | +55.4% | — | — | 12.86x | 0.618x | — | — | — | — |
| RAND3 (5-seed avg) | oos_exact_485 | 2,822 | — | +44.5% [+31.6%, +57.2%] | +40.8% | — | — | 15.07x | 0.692x | — | — | — | — |

Per-seed RAND3 6-Flex ROI: oos_exact_50: s1 +62.6%, s2 +62.5%, s3 +62.8%, s4 +61.9%, s5 +59.1%; oos_exact_485: s1 +42.9%, s2 +46.9%, s3 +44.8%, s4 +42.5%, s5 +45.6%. RAND3 slot composition is ~43% DEF / 34% MID / 23% FWD.

OOS binary phi (HomeO legs, `oos_exact_50`):

| Mix | p1<->p2 | p1<->p3 | p2<->p3 | H p1 vs A p1 (same dir) |
|---|---:|---:|---:|---:|
| TOP3 | +0.293 | +0.266 | +0.249 | -0.215 |
| DMF | +0.251 | +0.105 | +0.120 | -0.216 |
| NO-DEF | +0.186 | +0.115 | +0.085 | -0.129 |

### Stress 4a: early-exit (red-card proxy) and possession-mismatch exclusions

`data/spl153/` has no card columns and keeps starters only, so red cards are proxied by any starter (incl. GK) finishing with <= 30 minutes (and <= 45 as a looser check). Possession mismatch = |rolling team passes-for difference|, split at IS terciles.

| Mix | Regime | Slice | n | ROI [95% CI] | beTop |
|---|---|---|---:|---|---:|
| TOP3 | oos_exact_50 | all | 2,822 | +169.7% [+141.7%, +196.8%] | 6.92x |
| TOP3 | oos_exact_50 | no_early_exit_30 | 2,420 | +167.5% [+138.7%, +199.5%] | 7.07x |
| TOP3 | oos_exact_50 | early_exit_30_only | 402 | +183.4% [+116.2%, +261.8%] | 6.09x |
| TOP3 | oos_exact_50 | no_early_exit_45 | 1,234 | +173.6% [+133.3%, +215.1%] | 6.84x |
| TOP3 | oos_exact_50 | early_exit_45_only | 1,588 | +166.7% [+132.3%, +202.5%] | 6.99x |
| TOP3 | oos_exact_50 | mismatch_low | 1,032 | +198.6% [+155.6%, +247.5%] | 6.36x |
| TOP3 | oos_exact_50 | mismatch_mid | 855 | +171.8% [+127.3%, +216.3%] | 6.64x |
| TOP3 | oos_exact_50 | mismatch_high | 935 | +136.0% [+96.8%, +173.7%] | 8.05x |
| TOP3 | oos_exact_50 | excl_mismatch_high | 1,887 | +186.5% [+153.6%, +218.8%] | 6.48x |
| TOP3 | oos_exact_50 | more_on_stronger | 2,822 | +154.0% [+127.5%, +179.6%] | 7.47x |
| TOP3 | oos_exact_50 | more_on_weaker | 2,822 | +175.7% [+151.7%, +200.4%] | 6.64x |
| TOP3 | oos_exact_485 | all | 2,822 | +151.5% [+123.6%, +177.7%] | 7.62x |
| TOP3 | oos_exact_485 | no_early_exit_30 | 2,420 | +152.4% [+123.8%, +182.1%] | 7.69x |
| TOP3 | oos_exact_485 | early_exit_30_only | 402 | +146.3% [+78.2%, +215.4%] | 7.18x |
| TOP3 | oos_exact_485 | no_early_exit_45 | 1,234 | +155.3% [+116.2%, +194.1%] | 7.58x |
| TOP3 | oos_exact_485 | early_exit_45_only | 1,588 | +148.6% [+115.4%, +185.0%] | 7.65x |
| TOP3 | oos_exact_485 | mismatch_low | 1,032 | +181.9% [+138.1%, +229.5%] | 6.95x |
| TOP3 | oos_exact_485 | mismatch_mid | 855 | +153.0% [+111.0%, +195.0%] | 7.33x |
| TOP3 | oos_exact_485 | mismatch_high | 935 | +116.6% [+78.6%, +154.3%] | 8.96x |
| TOP3 | oos_exact_485 | excl_mismatch_high | 1,887 | +168.8% [+136.6%, +201.3%] | 7.11x |
| TOP3 | oos_exact_485 | more_on_stronger | 2,822 | +127.6% [+101.9%, +152.8%] | 8.56x |
| TOP3 | oos_exact_485 | more_on_weaker | 2,822 | +159.0% [+136.2%, +182.6%] | 7.27x |
| DMF | oos_exact_50 | all | 2,578 | +96.0% [+71.2%, +120.1%] | 10.09x |
| DMF | oos_exact_50 | no_early_exit_30 | 2,216 | +89.4% [+63.7%, +116.5%] | 10.55x |
| DMF | oos_exact_50 | early_exit_30_only | 362 | +136.5% [+67.3%, +205.2%] | 7.96x |
| DMF | oos_exact_50 | no_early_exit_45 | 1,138 | +95.5% [+62.3%, +130.8%] | 10.11x |
| DMF | oos_exact_50 | early_exit_45_only | 1,440 | +96.3% [+64.0%, +128.9%] | 10.08x |
| DMF | oos_exact_50 | mismatch_low | 953 | +93.7% [+54.8%, +133.8%] | 10.11x |
| DMF | oos_exact_50 | mismatch_mid | 785 | +108.6% [+62.5%, +155.5%] | 9.49x |
| DMF | oos_exact_50 | mismatch_high | 840 | +86.7% [+48.9%, +127.2%] | 10.72x |
| DMF | oos_exact_50 | excl_mismatch_high | 1,738 | +100.5% [+70.7%, +132.8%] | 9.82x |
| DMF | oos_exact_50 | more_on_stronger | 2,578 | +89.8% [+66.6%, +113.3%] | 10.62x |
| DMF | oos_exact_50 | more_on_weaker | 2,578 | +96.0% [+73.5%, +120.6%] | 10.00x |
| DMF | oos_exact_485 | all | 2,578 | +69.0% [+46.5%, +92.0%] | 12.30x |
| DMF | oos_exact_485 | no_early_exit_30 | 2,216 | +64.4% [+39.5%, +89.2%] | 12.80x |
| DMF | oos_exact_485 | early_exit_30_only | 362 | +96.6% [+36.0%, +162.7%] | 9.79x |
| DMF | oos_exact_485 | no_early_exit_45 | 1,138 | +64.6% [+33.1%, +99.2%] | 12.75x |
| DMF | oos_exact_485 | early_exit_45_only | 1,440 | +72.4% [+44.3%, +102.4%] | 11.97x |
| DMF | oos_exact_485 | mismatch_low | 953 | +70.2% [+33.5%, +110.3%] | 12.14x |
| DMF | oos_exact_485 | mismatch_mid | 785 | +70.2% [+29.4%, +116.1%] | 12.19x |
| DMF | oos_exact_485 | mismatch_high | 840 | +66.5% [+30.5%, +104.9%] | 12.60x |
| DMF | oos_exact_485 | excl_mismatch_high | 1,738 | +70.2% [+41.9%, +99.9%] | 12.16x |
| DMF | oos_exact_485 | more_on_stronger | 2,578 | +64.9% [+42.9%, +88.3%] | 12.78x |
| DMF | oos_exact_485 | more_on_weaker | 2,578 | +69.8% [+48.3%, +91.1%] | 12.15x |

### Stress 4b: 2-game topologies

| Mix | Regime | Template | n pairs | ROI [95% CI] | Lift | beTop | beScale | Top 0.75x |
|---|---|---|---:|---|---:|---:|---:|---:|
| TOP3 | oos_exact_50 | 2g_3+3_TeamO | 1,334 | +55.5% [+25.0%, +85.6%] | 3.10x | 13.62x | 0.643x | +25.0% |
| TOP3 | oos_exact_50 | 2g_4+2_Hybrid | 1,334 | +56.3% [+29.7%, +83.0%] | 3.10x | 13.45x | 0.640x | +25.8% |
| TOP3 | oos_exact_485 | 2g_3+3_TeamO | 1,334 | +42.4% [+13.0%, +70.9%] | 3.39x | 15.41x | 0.702x | +14.8% |
| TOP3 | oos_exact_485 | 2g_4+2_Hybrid | 1,334 | +42.3% [+17.0%, +68.0%] | 3.40x | 15.44x | 0.703x | +14.6% |
| DMF | oos_exact_50 | 2g_3+3_TeamO | 1,211 | +13.0% [-12.7%, +40.1%] | 2.11x | 21.06x | 0.885x | -7.6% |
| DMF | oos_exact_50 | 2g_4+2_Hybrid | 1,211 | +52.0% [+22.0%, +85.0%] | 3.08x | 14.15x | 0.658x | +22.0% |
| DMF | oos_exact_485 | 2g_3+3_TeamO | 1,211 | -5.4% [-29.3%, +20.8%] | 2.04x | 27.03x | 1.057x | -21.9% |
| DMF | oos_exact_485 | 2g_4+2_Hybrid | 1,211 | +42.3% [+12.9%, +73.9%] | 3.53x | 15.68x | 0.703x | +14.0% |
| NO-DEF | oos_exact_50 | 2g_3+3_TeamO | 1,148 | +3.7% [-20.7%, +31.4%] | 1.76x | 23.66x | 0.964x | -13.7% |
| NO-DEF | oos_exact_50 | 2g_4+2_Hybrid | 1,148 | +17.4% [-8.6%, +44.1%] | 1.96x | 19.74x | 0.852x | -3.3% |
| NO-DEF | oos_exact_485 | 2g_3+3_TeamO | 1,148 | -6.7% [-29.5%, +17.3%] | 1.92x | 27.66x | 1.072x | -22.5% |
| NO-DEF | oos_exact_485 | 2g_4+2_Hybrid | 1,148 | +7.9% [-16.4%, +33.6%] | 2.14x | 22.42x | 0.927x | -11.2% |

2-game pairs are drawn with this run's RNG seed, so TOP3 2-game numbers differ from `11cf466` (e.g. +55.5% vs +34.3% at 50%); the pairing is random within date in both.

### Stress 5: single-leg line-vig stress

| Mix | Target leg HR | Realized leg HR | 6-Flex ROI [95% CI] | beTop | beScale | AwayO ROI | 5-Flex ROI | Top 0.75x | Prop 0.75x |
|---|---:|---:|---|---:|---:|---|---|---:|---:|
| TOP3 | 0.500 | 50.00% | +169.7% [+143.7%, +196.6%] | 6.92x | 0.371x | +160.0% | +60.5% | +111.1% | +102.3% |
| TOP3 | 0.485 | 48.51% | +151.5% [+125.3%, +178.8%] | 7.62x | 0.398x | +135.0% | +50.3% | +97.0% | +88.6% |
| TOP3 | 0.470 | 46.99% | +124.1% [+97.8%, +150.2%] | 8.79x | 0.446x | +115.8% | +38.3% | +76.2% | +68.1% |
| TOP3 | 0.455 | 45.50% | +104.7% [+79.5%, +129.9%] | 10.01x | 0.489x | +98.5% | +26.9% | +61.0% | +53.5% |
| TOP3 | 0.440 | 44.01% | +89.7% [+65.9%, +115.2%] | 11.10x | 0.527x | +80.9% | +19.0% | +49.3% | +42.2% |
| TOP3 | 0.420 | 41.99% | +64.2% [+41.9%, +87.5%] | 13.39x | 0.609x | +64.2% | +5.2% | +29.6% | +23.1% |
| TOP3 | 0.400 | 40.01% | +37.6% [+18.2%, +59.0%] | 16.71x | 0.727x | +38.8% | -7.4% | +9.3% | +3.2% |
| DMF | 0.500 | 50.00% | +96.0% [+71.3%, +120.7%] | 10.09x | 0.510x | +89.8% | +36.2% | +55.7% | +47.0% |
| DMF | 0.485 | 48.49% | +69.0% [+45.2%, +90.2%] | 12.30x | 0.592x | +65.7% | +23.7% | +35.0% | +26.7% |
| DMF | 0.470 | 47.01% | +53.2% [+30.8%, +75.3%] | 14.11x | 0.653x | +48.1% | +15.5% | +22.7% | +14.9% |
| DMF | 0.455 | 45.50% | +27.5% [+7.4%, +47.9%] | 17.97x | 0.784x | +35.1% | +3.3% | +3.1% | -4.3% |
| DMF | 0.440 | 43.99% | +16.4% [-2.8%, +36.8%] | 20.41x | 0.859x | +22.4% | -4.1% | -5.9% | -12.7% |
| DMF | 0.420 | 42.01% | +0.6% [-16.1%, +17.5%] | 24.81x | 0.994x | +8.3% | -14.8% | -18.6% | -24.6% |
| DMF | 0.400 | 39.99% | -18.2% [-33.2%, -3.0%] | 32.58x | 1.223x | -11.6% | -26.4% | -33.3% | -38.7% |
| NO-DEF | 0.500 | 50.00% | +50.8% [+28.6%, +75.2%] | 14.05x | 0.663x | +49.2% | +13.6% | +21.8% | +13.1% |
| NO-DEF | 0.485 | 48.49% | +31.0% [+9.0%, +54.3%] | 17.07x | 0.763x | +34.1% | +4.2% | +6.6% | -1.8% |
| NO-DEF | 0.470 | 46.99% | +18.6% [-2.1%, +40.5%] | 19.70x | 0.844x | +23.5% | -3.5% | -3.3% | -11.1% |
| NO-DEF | 0.455 | 45.48% | +4.8% [-13.8%, +24.0%] | 23.42x | 0.954x | +9.4% | -10.4% | -14.0% | -21.4% |
| NO-DEF | 0.440 | 44.02% | -7.8% [-25.9%, +12.5%] | 28.01x | 1.085x | -0.6% | -18.8% | -24.1% | -30.9% |
| NO-DEF | 0.420 | 41.99% | -27.1% [-41.8%, -11.5%] | 38.86x | 1.371x | -13.8% | -30.9% | -39.3% | -45.3% |
| NO-DEF | 0.400 | 39.99% | -41.6% [-55.3%, -27.3%] | 53.40x | 1.712x | -27.4% | -37.4% | -50.7% | -56.2% |

| Mix | Leg HR where ROI = 0 | Leg HR where CI lower = 0 |
|---|---:|---:|
| TOP3 | 35.0% | 37.0% |
| DMF | 41.5% | 44.0% |
| NO-DEF | 44.5% | 47.0% |

### Stability (1-game 3O+3U HomeO)

| Mix | Regime | Slice | n | ROI | beTop |
|---|---|---|---:|---:|---:|
| TOP3 | oos_exact_50 | 2024 | 1,667 | +181.9% | 6.63x |
| TOP3 | oos_exact_50 | 2025 | 1,014 | +149.9% | 7.53x |
| TOP3 | oos_exact_50 | 2026 | 141 | +169.1% | 6.66x |
| TOP3 | oos_exact_50 | lg_ENG | 641 | +192.3% | 6.04x |
| TOP3 | oos_exact_50 | lg_ESP | 616 | +153.1% | 7.54x |
| TOP3 | oos_exact_50 | lg_FRA | 478 | +130.6% | 8.57x |
| TOP3 | oos_exact_50 | lg_GER | 495 | +210.9% | 5.67x |
| TOP3 | oos_exact_50 | lg_ITA | 592 | +159.9% | 7.47x |
| TOP3 | oos_exact_485 | 2024 | 1,667 | +160.8% | 7.36x |
| TOP3 | oos_exact_485 | 2025 | 1,014 | +136.5% | 8.12x |
| TOP3 | oos_exact_485 | 2026 | 141 | +149.1% | 7.48x |
| TOP3 | oos_exact_485 | lg_ENG | 641 | +172.4% | 6.58x |
| TOP3 | oos_exact_485 | lg_ESP | 616 | +138.9% | 8.23x |
| TOP3 | oos_exact_485 | lg_FRA | 478 | +123.1% | 9.09x |
| TOP3 | oos_exact_485 | lg_GER | 495 | +189.5% | 6.24x |
| TOP3 | oos_exact_485 | lg_ITA | 592 | +133.2% | 8.57x |
| DMF | oos_exact_50 | 2024 | 1,552 | +99.4% | 9.87x |
| DMF | oos_exact_50 | 2025 | 938 | +94.9% | 10.17x |
| DMF | oos_exact_50 | 2026 | 88 | +46.8% | 14.70x |
| DMF | oos_exact_50 | lg_ENG | 619 | +103.1% | 9.44x |
| DMF | oos_exact_50 | lg_ESP | 577 | +70.3% | 11.92x |
| DMF | oos_exact_50 | lg_FRA | 419 | +92.3% | 10.67x |
| DMF | oos_exact_50 | lg_GER | 453 | +119.6% | 8.58x |
| DMF | oos_exact_50 | lg_ITA | 510 | +98.4% | 10.24x |
| DMF | oos_exact_485 | 2024 | 1,552 | +73.6% | 11.87x |
| DMF | oos_exact_485 | 2025 | 938 | +63.6% | 12.82x |
| DMF | oos_exact_485 | 2026 | 88 | +44.1% | 15.30x |
| DMF | oos_exact_485 | lg_ENG | 619 | +83.6% | 11.01x |
| DMF | oos_exact_485 | lg_ESP | 577 | +39.2% | 15.57x |
| DMF | oos_exact_485 | lg_FRA | 419 | +56.1% | 13.80x |
| DMF | oos_exact_485 | lg_GER | 453 | +96.0% | 10.01x |
| DMF | oos_exact_485 | lg_ITA | 510 | +71.3% | 12.46x |

## Part 2: Live Esports DFS Board Eligibility Audit

Snapshot: 2026-12-28 11:55:35 EST (PrizePicks leagues HTTP 200, Underdog HTTP 200).

| PP league | projections_count | status | lines |
|---|---:|---|---:|
| CS2 (265) | 40 | ok | 40 |
| LoL (121) | 0 | listed_zero_projections | 0 |
| COD (145) | 0 | listed_zero_projections | 0 |
| VAL (159) | 0 | listed_zero_projections | 0 |
| R6 (274) | 0 | listed_zero_projections | 0 |
| Dota2 (174) | 10 | ok | 10 |
| RL (161) | 0 | listed_zero_projections | 0 |
| APEX (268) | 0 | listed_zero_projections | 0 |

### PrizePicks CS2

| Stat | Total | Standard | Goblin | Demon |
|---|---:|---:|---:|---:|
| MAPS 1-2 Kills | 20 | 20 | 0 | 0 |
| MAPS 1-2 Headshots | 20 | 20 | 0 | 0 |

| Match (start ET) | Team | Stat | Lines (player: line [odds]) | Standard |
|---|---|---|---|---:|
| Lynn Vision5star46384.9166666667 (2026-12-28T22:00:00.000-05:00) | 5star | MAPS 1-2 Kills | NEUZ: 29.5 [standard], clouden: 27.5 [standard], ariucle: 25.5 [standard], AccuracyTG: 26.5 [standard], Aapestt: 24.5 [standard] | 5/5 |
| Lynn Vision5star46384.9166666667 (2026-12-28T22:00:00.000-05:00) | Lynn Vision | MAPS 1-2 Kills | Westmelon: 27.5 [standard], z4kr: 30.5 [standard], Starry: 31.5 [standard], EmiliaQAQ: 28.5 [standard], C4LLM3SU3: 29.5 [standard] | 5/5 |
| Lynn Vision5star46384.9166666667 (2026-12-28T22:00:00.000-05:00) | 5star | MAPS 1-2 Headshots | NEUZ: 19 [standard], clouden: 14 [standard], ariucle: 15.5 [standard], AccuracyTG: 9 [standard], Aapestt: 16 [standard] | 5/5 |
| Lynn Vision5star46384.9166666667 (2026-12-28T22:00:00.000-05:00) | Lynn Vision | MAPS 1-2 Headshots | Westmelon: 16.5 [standard], z4kr: 9.5 [standard], Starry: 18.5 [standard], EmiliaQAQ: 18.5 [standard], C4LLM3SU3: 14.5 [standard] | 5/5 |
| WXMMorningstar46385 (2026-12-29T00:00:00.000-05:00) | Morningstar | MAPS 1-2 Kills | Freeman: 27.5 [standard], buster: 30.5 [standard], fineshine52: 31.5 [standard], kenz1: 30.5 [standard], Apraki: 26.5 [standard] | 5/5 |
| WXMMorningstar46385 (2026-12-29T00:00:00.000-05:00) | WXM | MAPS 1-2 Kills | tutu: 25.5 [standard], Kinatie: 31.5 [standard], 1romma: 27.5 [standard], outccc: 28.5 [standard], Liesr: 31.5 [standard] | 5/5 |
| WXMMorningstar46385 (2026-12-29T00:00:00.000-05:00) | Morningstar | MAPS 1-2 Headshots | Freeman: 13.5 [standard], buster: 14.5 [standard], fineshine52: 10.5 [standard], kenz1: 18.5 [standard], Apraki: 15.5 [standard] | 5/5 |
| WXMMorningstar46385 (2026-12-29T00:00:00.000-05:00) | WXM | MAPS 1-2 Headshots | tutu: 15.5 [standard], Kinatie: 13.5 [standard], 1romma: 16.5 [standard], outccc: 16.5 [standard], Liesr: 17 [standard] | 5/5 |

### PrizePicks Dota2

| Stat | Total | Standard | Goblin | Demon |
|---|---:|---:|---:|---:|
| MAP 4 Kills | 10 | 10 | 0 | 0 |

| Match (start ET) | Team | Stat | Lines (player: line [odds]) | Standard |
|---|---|---|---|---:|
| LEGIONNAVI46384.5833333333 (2026-12-28T14:00:00.000-05:00) | NAVI | MAP 4 Kills | gotthejuice: 8.5 [standard], Niku: 8.5 [standard], pma: 7 [standard], daze: 4.5 [standard], Riddys: 3.5 [standard] | 5/5 |
| LEGIONNAVI46384.5833333333 (2026-12-28T14:00:00.000-05:00) | LEGION | MAP 4 Kills | Darklord^: 6 [standard], Copy: 6.5 [standard], Malik: 4.5 [standard], Zayac: 3 [standard], Xakoda: 3 [standard] | 5/5 |

### Underdog Esports

Underdog sport game counts in snapshot: {'NFL': 2, 'NBA': 4, 'CBB': 6, 'CFB': 17, 'NHL': 7, 'FIFA': 10, 'CS': 1, 'INTLBASKETBALL': 9}

| Sport / Stat | Standard 1.0x/1.0x | Variable mult |
|---|---:|---:|
| CS | Kills on Maps 1+2 | 8 | 2 |
| CS | Headshots on Maps 1+2 | 3 | 2 |

| Match | Side | Player | Stat | Line | Options | Standard |
|---|---|---|---|---:|---|---|
| WXM vs MRN | home | fineshine52 | Kills on Maps 1+2 | 31.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | home | fineshine52 | Headshots on Maps 1+2 | 10.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | home | buster | Kills on Maps 1+2 | 29.5 | higher 0.95, lower 1.04 | no |
| WXM vs MRN | home | buster | Headshots on Maps 1+2 | 13.5 | higher 0.91, lower 1.05 | no |
| WXM vs MRN | home | Freeman | Kills on Maps 1+2 | 29.5 | higher 1.05, lower 0.91 | no |
| WXM vs MRN | home | Freeman | Headshots on Maps 1+2 | 15.5 | higher 1.05, lower 0.91 | no |
| WXM vs MRN | away | 1romma | Kills on Maps 1+2 | 25.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | away | tutu | Kills on Maps 1+2 | 26.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | away | outccc | Kills on Maps 1+2 | 28.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | away | Liesr | Kills on Maps 1+2 | 30.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | home | kenz1 | Kills on Maps 1+2 | 30.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | away | Kinatie | Kills on Maps 1+2 | 31.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | home | ApraKi | Kills on Maps 1+2 | 27.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | home | kenz1 | Headshots on Maps 1+2 | 18.5 | higher 1.0, lower 1.0 | yes |
| WXM vs MRN | home | ApraKi | Headshots on Maps 1+2 | 15.5 | higher 1.0, lower 1.0 | yes |

### Esports buildability

- **PrizePicks CS2: PASS (standard-buildable).** 40/40 lines standard, 0 goblin, 0 demon. 5star vs Lynn Vision (22:00 ET) and Morningstar vs WXM (00:00 ET): every team has 5/5 standard MAPS 1-2 Kills, so 3 players Team A MORE + 3 players Team B MORE is buildable on both matches. Headshots are also 100% standard.
- **Underdog CS: PARTIAL PASS.** 1 match (WXM vs Morningstar, 00:00 ET). WXM (away) 5/5 Kills standard; Morningstar (home) 3/5 standard (fineshine52, kenz1, ApraKi) with buster (0.95/1.04) and Freeman (1.05/0.91) on variable multipliers. A 3+3 standard Kills stack is buildable, but only with those exact 3 Morningstar players.
- **PrizePicks Dota2:** 10/10 MAP 4 Kills standard (LEGION vs NAVI, 14:00 ET), 5 per team; single-map kills, not a maps 1-2 round-count stack.
- **Not live:** LoL, VAL, COD, R6, RL, APEX had 0 PrizePicks projections; Underdog had no LoL/VAL/Dota/COD lines.
- Board eligibility only. No historical CS2 round/kill panel was tested, so there is no evidence yet that the round-count correlation produces +EV after correlation haircuts.

## Caveats & Unanswered Questions

- Live correlated-slip multipliers on PrizePicks for Passes Attempted 3 MORE + 3 LESS still need the signed-in check ($0, no bet). DMF beScale is 0.592 at 48.5% (vs 0.398 for TOP3), so an all-rung correlation scale below ~0.59 wipes out the DMF edge.
- The live PrizePicks position mix is inferred from posted lines (47.5/35.5/14.5 and 50.5/34.5/16.5) and was not verified against player positions; DMF is the best proxy, and the actual posted mix may differ by match.
- Zero-drift OOS thresholds are a calibration device, not real posted lines; discrete .5 PrizePicks lines and true single-leg sharpness on soccer passes remain unmeasured (no Pinnacle two-way baseline).
- Early-exit proxy (<= 30 min) mixes red cards, injuries and early tactical substitutions; true red-card flags are not on disk.
- Backtest is Top-5 European leagues through Sep 2025; the live passes board seen was an A-League match, a different league.
- Esports: one snapshot, 2 CS2 matches; correlation haircuts on same-match MORE+MORE esports stacks and historical joint hit rates are untested.
