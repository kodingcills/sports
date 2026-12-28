# CS2 Hybrids / Power Plays and Tennis + Soccer Live Board Audit

**Date:** 2026-12-28 (ET)
**Cost:** $0 live capital, $0 paid APIs, $0 BigQuery, zero new historical downloads (reuses cached data/spl155/ panels)
**Disk footprint (data/spl156/):** ~106 KB (one compact results_summary.json)

## Executive Verdict

- **Power Plays do NOT rescue CS2 from correlation haircuts; they make it worse.** On the multi-year CS:GO MR15 OOS panel (n = 8,852), the same-match 4-pick Power (10x) stacks are positive at 48.5% legs but only tolerate a **~12.6% payout cut** (beMult 8.74x vs 10x), versus **48.8%** tolerance for the 6-pick Flex CS-ROUND-O (beScale 0.512x). 3-pick and 2-pick Power Plays are **NO-GO** at list payouts.
- **2-/3-game cross-team hybrids are NOT a fallback.** CS-2G-42-O +9.22% [-4.50%, +22.88%], CS-2G-33-CROSS +1.79% [-9.81%, +14.90%], CS-3G-222-O **-29.96% [-41.39%, -17.03%]** at 48.5%. Spreading legs across matches dilutes the round-count correlation that creates the edge.
- **Real Dec 2026 CS2 MR12 lines:** Headshots 3+3 6-Flex point estimate +110.62% but CI crosses zero; mixed Kills+Headshots stacks stay positive in point estimate (+85% to +126%) but only the pure-Kills reference has a CI above zero. 4-pick Power 3A+1B on real Kills lines: +85.95% [+2.74%, +156.95%]. All real-line samples are small (50-121 matches, 10-11 dates).
- **Tennis: NO-GO.** PrizePicks TENNIS had 8 lines on a single match (Zverev vs Djokovic); only one player's Total Games Won was standard. Underdog had no tennis.
- **Soccer Passes Attempted: unchanged.** Still only Mel Victory vs Wellington (A-League), 6/6 standard. No EPL or Championship match has posted Passes Attempted. Position check: Mel Victory's three legs are 1 MID + 2 ATT (no defender), Wellington's are 2 MID + 1 DEF.

## 1. Part 1A: CS:GO MR15 Multi-Year Causal OOS (IS 2015-17 n=5,384; OOS 2018-20 n=8,852)

Identical causal panel, IS-only slot OLS and leg calibration as the prior CS2 falsification (e91c264). The CS-ROUND-O reference reproduces exactly (+95.45% at 48.5%). Pairwise OOS phi at 48.5%: same-team mean +0.204, opposing-team mean +0.070.

Definitions: Power Plays are all-or-nothing. beMult = 1 / P(all legs hit); beScale = beMult / list payout. For 6-Flex, beTop is the breakeven top-rung multiplier and beScale is the breakeven proportional scale across all rungs (same conventions as before). 95% CIs are date-clustered (2,000 draws).

### Power Plays, vigged 48.5% legs

| Topology | Payout | n | ROI [95% CI] | Lift | beMult | beScale |
|---|---|---:|---|---:|---:|---:|
| CS-ROUND-O (ref, 3A+3B) | PP 6-Flex 25x | 8,852 | +95.45% [+82.90%, +108.50%] | 5.12x | 10.68x | 0.512x |
| **CS-4P-PWR-O** (2A+2B) | PP 4-Power 10x | 8,852 | **+14.44% [+7.28%, +21.73%]** | 2.07x | **8.74x** | **0.874x** |
| **CS-4P-PWR-31O** (3A+1B) | PP 4-Power 10x | 8,852 | **+14.32% [+7.57%, +21.52%]** | 2.07x | **8.75x** | **0.875x** |
| CS-4P-PWR-31O pooled w/ mirror (1A+3B) | PP 4-Power 10x | 17,704 | +14.61% [+8.81%, +20.78%] | 2.07x | 8.73x | 0.873x |
| **CS-3P-PWR-O** (2A+1B) | PP 3-Power 5x | 8,852 | **-17.98% [-22.08%, -13.82%]** | 1.44x | **6.10x** | 1.219x (vs 5x) |
| **CS-3P-PWR-O** (2A+1B) | UD 3-Standard 6x | 8,852 | **-1.58% [-6.29%, +3.28%]** | 1.44x | **6.10x** | 1.016x (vs 6x) |
| CS-3P-PWR-O pooled orientations | PP 5x / UD 6x | 17,704 | -18.21% / -1.85% | 1.43x | 6.11x | 1.223x / 1.019x |
| CS-3P-PWR-SAME (3A, same team) | PP 5x / UD 6x | 8,852 | -10.70% [-14.78%, -6.64%] / +7.16% [+2.50%, +11.66%] | 1.57x | 5.60x | 1.120x / 0.933x |
| **CS-2P-PWR-OPP** (1A+1B) | PP 2-Power 3x | 8,852 | **-25.17% [-27.80%, -22.44%]** | 1.06x | **4.01x** | **1.336x** |
| **CS-2P-PWR-SAME** (2A) | PP 2-Power 3x | 8,852 | **-14.39% [-17.18%, -11.54%]** | 1.21x | **3.50x** | **1.168x** |
| CS-2P-PWR-SAME (2B) | PP 2-Power 3x | 8,852 | -13.21% [-15.99%, -10.26%] | 1.23x | 3.46x | 1.152x |

### Power Plays across regimes

| Topology | 50.0% legs ROI (beMult / beScale) | 48.5% legs ROI (beMult / beScale) | 47.0% legs ROI (beMult / beScale) |
|---|---|---|---|
| CS-4P-PWR-O | +22.91% [+15.77%, +29.90%] (8.14x / 0.814) | +14.44% [+7.28%, +21.73%] (8.74x / 0.874) | +4.04% [-2.38%, +10.89%] (9.61x / 0.961) |
| CS-4P-PWR-31O pooled | +23.98% [+18.09%, +29.80%] (8.07x / 0.807) | +14.61% [+8.81%, +20.78%] (8.73x / 0.873) | +5.23% [-0.69%, +11.20%] (9.50x / 0.950) |
| CS-3P-PWR-O pooled, PP 5x | -12.76% (5.73x / 1.146) | -18.21% (6.11x / 1.223) | -24.31% (6.61x / 1.321) |
| CS-3P-PWR-O pooled, UD 6x | +4.69% [+0.27%, +9.08%] (5.73x / 0.955) | -1.85% [-6.27%, +2.39%] (6.11x / 1.019) | -9.17% (6.61x / 1.101) |
| CS-2P-PWR-OPP | -20.97% (3.80x / 1.265) | -25.17% (4.01x / 1.336) | -29.20% (4.24x / 1.412) |
| CS-2P-PWR-SAME (2A) | -10.09% (3.34x / 1.112) | -14.39% (3.50x / 1.168) | -19.37% (3.72x / 1.240) |

Year by year at 48.5%: CS-4P-PWR-O +11.63% / +15.77% / +25.75% (2018/2019/2020); CS-4P-PWR-31O pooled +10.89% / +17.87% / +16.77%; CS-3P-PWR-O pooled PP -19.23% / -17.71% / -14.17%; CS-2P-PWR-OPP -26.07% / -24.04% / -27.54%.

**Why Power is weaker:** an all-or-nothing payout only monetizes the joint all-hit event. The 6-Flex also pays 2x on 5/6 and 0.4x on 4/6, and correlation raises those partial-hit rates too. Same-team pairs (phi ~0.20) carry more correlation than cross-team pairs (phi ~0.07), which is why same-team 2-pick and 3-pick beat their cross-team versions, but none of the 2-/3-pick versions clears its list payout with margin.

### 2-/3-game cross-team hybrids (PrizePicks 6-Flex)

| Topology | n slips | 50.0% ROI [95% CI] | 48.5% ROI [95% CI] (beTop / beScale) | 47.0% ROI [95% CI] |
|---|---:|---|---|---|
| **CS-2G-42-O** (M1 2A+2B, M2 1A+1B) | 4,235 | +20.91% [+7.89%, +34.20%] | **+9.22% [-4.50%, +22.88%]** (22.15x / 0.916x) | -6.96% [-18.02%, +4.61%] |
| CS-2G-42-O swapped roles | 4,235 | +13.18% [-0.25%, +27.34%] | +0.98% [-11.66%, +13.28%] (24.66x / 0.990x) | -10.00% |
| **CS-2G-33-CROSS** (2A+1B per match) | 4,235 | +12.25% [-0.94%, +25.12%] | **+1.79% [-9.81%, +14.90%]** (24.39x / 0.982x) | -11.93% [-23.70%, -0.47%] |
| CS-2G-33-CROSS mirror (1A+2B per match) | 4,235 | +11.49% [-2.48%, +24.78%] | -0.46% [-13.59%, +13.47%] | -12.80% |
| **CS-3G-222-O** (1A+1B from each of 3 matches) | 2,689 | -19.15% [-32.73%, -4.72%] | **-29.96% [-41.39%, -17.03%]** (42.14x / 1.428x) | -37.27% [-48.84%, -24.16%] |
| CS-2G-O ref (3A + 3A, same team) | 4,235 | +24.44% | +8.09% [-4.55%, +20.42%] | -4.65% |
| CS-3G-222-SAME ref (2A x3) | 2,689 | +4.03% | -8.00% [-22.55%, +5.86%] | -17.96% |

Match pairing is a random same-date pairing, so the 2-game reference differs slightly from the prior run's pairing (+8.09% vs +9.09%). Year by year at 48.5%: CS-2G-42-O +9.35% / +9.85% / +2.68%; CS-2G-33-CROSS +10.35% / -6.27% / +2.01%; CS-3G-222-O -33.23% / -27.29% / -26.27%.

## 2. Part 1B: Real Dec 2026 CS2 MR12 Pre-Match Lines

Non-demon lines, deduplicated per (match, player) with priority standard > normal > balanced; pushes scored as losses; players ranked within team by line value.

### Headshots (headshots_maps_1_2), n = 96 matches, 11 dates

Over HR 48.3%, Under HR 50.7%; same-team phi +0.172, opposing-team phi +0.118.

| Topology | Payout | ROI [95% CI] | Lift | beMult / beScale |
|---|---|---|---:|---|
| CS-HS-ROUND-O (3A+3B) | 6-Flex | +110.62% [-40.18%, +260.60%] | 6.06x | 9.83x / 0.475x |
| CS-HS-ROUND-U (3A_U+3B_U) | 6-Flex | +65.62% [-18.54%, +169.31%] | 3.20x | 12.40x / 0.604x |
| CS-HS-4P-PWR-O (2A+2B) | 4-Power 10x | +14.58% [-62.04%, +100.00%] | 2.16x | 8.73x / 0.873x |
| CS-HS 3-pick (2+1 pooled) | PP 3-Power 5x | -14.06% [-57.75%, +30.68%] | 1.55x | 5.82x / 1.164x |
| CS-HS 2-pick (1A+1B) | PP 2-Power 3x | -3.12% [-31.09%, +23.53%] | 1.21x | 3.10x / 1.032x |

### Mixed Kills + Headshots, 6 distinct players, n = 96 matches with both markets

Kills Over HR 47.9%, Headshots Over HR 49.1%. Cross-stat phi between distinct players: same team +0.220, opposing teams +0.114. Same player Kills-vs-Headshots phi +0.571 (why legs must be distinct players).

| Topology | ROI [95% CI] | Lift | beTop / beScale |
|---|---|---:|---|
| REF pure Kills 3A+3B (same subset) | +162.71% [+6.20%, +327.33%] | 8.10x | 7.64x / 0.381x |
| REF pure Headshots 3A+3B (same subset) | +85.42% [-30.99%, +209.46%] | 4.56x | 11.33x / 0.539x |
| CS-MIX-KH-O: per team p1,p2 Kills + p3 Headshots | +85.00% [-34.09%, +207.91%] | 5.96x | 11.40x / 0.541x |
| CS-MIX-KH-O: per team p1 Kills + p2,p3 Headshots | +89.58% [-28.86%, +206.55%] | 4.85x | 10.67x / 0.527x |
| CS-MIX-KH-O: Team A 3 Kills + Team B 3 Headshots (pooled swap) | +126.35% [-2.21%, +260.54%] | 6.06x | 8.83x / 0.442x |
| CS-MIX-KH 4-Power: per team p1 Kills + p2 Headshots | +35.42% [-41.75%, +108.70%] | 2.80x | 7.38x / 0.738x |

Mixing stat types keeps a positive point estimate, but it lands between pure Headshots and pure Kills rather than preserving the full Kills lift, and no mixed CI clears zero.

### Power Plays and hybrids on real Kills lines

| Topology | Kills all non-demon (n=121) ROI [95% CI], beMult/beScale | Kills standard only (n=50) ROI [95% CI] |
|---|---|---|
| CS-ROUND-O 6-Flex | +254.05% [+80.41%, +429.30%], 5.79x / 0.282x | +130.40% [-53.10%, +360.73%] |
| CS-4P-PWR-O (2A+2B) 10x | +48.76% [-12.00%, +109.30%], 6.72x / 0.672x | +0.00% [-72.22%, +76.47%] |
| CS-4P-PWR-31O pooled 10x | +85.95% [+2.74%, +156.95%], 5.38x / 0.538x | +40.00% [-38.60%, +136.39%] |
| CS-3P-PWR-O pooled PP 5x | +5.37% [-29.08%, +36.06%], 4.75x / 0.949x | -10.00% [-47.68%, +33.07%] |
| CS-3P-PWR-O pooled UD 6x | +26.45% [-14.66%, +62.50%], 4.75x / 0.791x | +8.00% [-40.00%, +62.00%] |
| CS-2P-PWR-OPP 3x | -10.74% [-37.93%, +8.73%], 3.36x / 1.120x | -4.00% [-37.10%, +31.25%] |
| CS-2P-PWR-SAME pooled 3x | -10.74% [-32.43%, +12.16%], 3.36x / 1.120x | -28.00% [-59.62%, +6.26%] |
| CS-2G-42-O 6-Flex | +6.21% [-88.57%, +165.69%] (58 pairs) | +26.09% (23 pairs) |
| CS-2G-33-CROSS 6-Flex | +46.55% [-86.05%, +219.39%] (58 pairs) | -60.00% (23 pairs, zero 6/6 hits) |
| CS-3G-222-O 6-Flex | -6.84% [-86.25%, +175.19%] (38 triples) | +92.86% (14 triples) |

## 3. Part 2: Afternoon Live Board Snapshot (2026-12-28 12:12:53 ET, one pass)

### Tennis
- **PrizePicks TENNIS (league 5): 8 lines, one match** (Zverev vs Djokovic, 1:00 PM ET). Total Games Won: Djokovic 10.5 standard, Zverev 12.5 **demon**. Break Points Won: Zverev 2.5 standard, Djokovic 2.5 demon. Fantasy Score: Zverev 20.5 standard. Total Games 23 standard (match-level). Total Sets 2.5 and Total Tie Breaks 0.5 demons. No Aces or Double Faults posted. **NO-GO**: a both-players Total Games Won OVER stack is not buildable at standard 1.0x.
- **Underdog: no tennis** in the feed (sports present: NFL, NBA, CBB, CFB, NHL, FIFA, CS, INTLBASKETBALL).

### Soccer Passes Attempted
- **PrizePicks SOCCER (82): 1,821 lines, 6 games.** Passes Attempted 6/6 standard (100%), all on Mel Victory vs Wellington (A-League, 3:00 AM ET Dec 29):
  - Mel Victory: Jordi Valadon 47.5 (MID), Guillermo May 35.5 (ATT), Charles Nduka 14.5 (ATT) -> 1 MID + 2 ATT, **no defender**.
  - Wellington: Alex Rufer 50.5 (MID), Bryce Duke 34.5 (MID), Corban Piper 16.5 (DEF) -> 2 MID + 1 DEF.
  - SOC-PASS-1 is still buildable, but only Wellington has a defender leg. The prior stress test found no-defender mixes fragile (+31.0% at 48.5%, CI hits zero at 47.0%), so the Mel Victory side is the weaker half.
- **PrizePicks EPL (14): 1,473 lines, 5 games** (Brighton-Spurs, Hull-Leeds, Everton-Man City on Dec 29; Forest-Newcastle, Man Utd-Sunderland on Dec 30). **0 Passes Attempted.** Five Championship games on SOCCER (Dec 29) also have 0 Passes Attempted.
- Shots / SoT remain goblin/demon fenced (SOCCER Shots 1/660 standard).

## 4. Honest Limitations

1. The live correlation-adjusted multiplier is still unverified for every topology. Power Plays are not a hedge against it: their haircut tolerance (~12.6% at 48.5%) is far thinner than 6-Flex CS-ROUND-O (~48.8%).
2. Real MR12 samples are small (10-11 dates), so real-line CIs are wide.
3. MR15 results are a conservative proxy for MR12 (MR12 has higher round-count CV).
4. Power Play payouts assumed at list (10x / 5x / 6x / 3x) with no same-game adjustment.
5. Tennis snapshot is a single exhibition-window match; a tour-week board could look different.

## 5. Next

- Signed-in $0 slip-multiplier check for CS2 CS-ROUND-O 6-Flex and Soccer SOC-PASS-1 remains the hard gate.
- Re-poll Soccer Passes Attempted 2-6h before EPL kickoff (Dec 29 afternoon ET) to see whether EPL Passes post near matchday.

