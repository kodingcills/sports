# Dota 2 Kills / Last Hits / Assists DFS correlation stacks: causal OOS falsification

Date: 2026-12-28. Capital: $0 live, $0 paid APIs, $0 BigQuery. Live `src/` untouched.
Script: `research/dota2_dfs_correlation_stacks_falsification.py`. Full numbers: `data/spl159/results_summary.json.gz`.

## Data

- Source: OpenDota public SQL Explorer (`matches` joined to `player_matches`, `leagues` for tier), all league matches 2023-01-01 .. 2026-12-28, pulled month by month (48 queries, burst 429s retried). 108,125 matches / 1,081,250 player rows.
- Cleaning: exactly 10 players, no anonymous/null account_id (7 dropped), both team ids present (5,226 dropped), duration >= 600 s (151 dropped). 102,821 clean maps.
- **Maps 1-2 series panel**: BO3/BO5 (`series_type` 1 or 2), Game 1 and Game 2 completed, identical 5 account_ids per team in both games. 43,227 series -> 7,321 with < 2 games, 21 team-pair mismatches, 2,094 lineup changes dropped -> **33,791 series** (BO3 33,121 / BO5 670; 2023: 10,382, 2024: 9,087, 2025: 9,333, 2026: 4,989). Stat = Game 1 + Game 2 per player.
- **Single-map panel**: every clean league map, **102,821 maps** (2023: 29,603, 2024: 28,462, 2025: 29,222, 2026: 15,534).
- Team A = radiant team in Game 1 (series) or radiant (single map); Team B = the other team.
- Tiers (OpenDota `leagues.tier`): series professional 23,770 / premium 1,745 / excluded 8,276. "excluded" appears only from 2024 and grows in 2025-2026 while "professional" shrinks, so it looks like a labeling change rather than a clean amateur flag. Two universes are reported: ALL and PREM_PRO (premium + professional).
- Dota role labels are not in this pull. Trios are chosen causally per team: **CORE3_LH** = top 3 of 5 by causal rolling last_hits mean (proxy for pos 1/2/3 cores), **TOP3_KILLS** = top 3 by causal rolling kills mean, **BOT3_LH** = bottom 3 by causal rolling last_hits (support-inclusive). ALL5 is used for correlation diagnostics only (5+5 legs is not a DFS product).
- Disk: `data/spl159/` = 8.8 MB (series panel 2.2 MB, single-map panel 6.2 MB, results 0.7 MB gz). Raw pull and temporary files deleted. This is above the 3 MB target: the single-map panel holds 102,821 maps x 10 players and did not compress further with zstd-19, brotli or xz.

## Method

- Chronological split: IS = 2023-2024, OOS = 2025-2026.
- Day-batched causal rolling player mean (last 10 events, >= 3 prior events for all 10 players), causal rolling team stat for & against, causal league mean; matchup OLS per side x causal rank slot fitted on IS only. Mirrors the LoL study (574bc8d).
- Causal-eligible: series 29,385 of 33,791 (ALL IS 16,395 / OOS 12,990; PREM_PRO IS 15,031 / OOS 6,335). Single maps: ALL IS 50,607 / OOS 39,738; PREM_PRO IS 47,098 / OOS 21,173.
- Causal favourite: higher causal rolling win rate (last 20), tie-break higher causal team stat-for.
- Legs: `oos_exact_50`, `oos_exact_485` (primary, both sides vigged), `oos_exact_470`, `cal_disc_50` (IS-median residual, discrete .5 line).
- Payouts: PrizePicks 6-Flex 25x/2x/0.4x, PrizePicks 5-Flex 10x/2x/0.4x, Underdog 5-Insured 10x/2.5x. 2,000-draw date-clustered 95% CIs. Cross-game shuffled controls within date (ROI about -34% to -48%). `beTop` = top-rung multiplier at ROI 0; `beScale` = proportional all-rung scale at ROI 0.

## Descriptive

Mean Maps 1-2 team kills 57.2. Team that won both Maps 1-2 averaged 71.7 kills; team that lost both averaged 41.4. 28.8% of series had one team win both Maps 1-2; 43.1% split. Mean Maps 1-2 duration 67.5 min. Single map: mean duration 34.1 min, mean team kills 29.1.

## Correlations (OOS residuals, CORE3_LH)

| Panel | Stat | Universe | same-team phi / rho | opp-team phi / rho | team-total A vs B phi | team-total vs duration rho |
|---|---|---|---|---|---|---|
| M12 | Kills | ALL | +0.192 / +0.218 | -0.074 / -0.090 | -0.162 | +0.262 |
| M12 | Kills | PREM_PRO | +0.273 / +0.298 | -0.091 / -0.109 | -0.176 | +0.315 |
| M12 | Last Hits | ALL | +0.522 / +0.472 | +0.545 / +0.492 | +0.804 | +0.544 |
| M12 | Last Hits | PREM_PRO | +0.615 / +0.597 | +0.629 / +0.603 | +0.850 | +0.695 |
| M12 | Assists | ALL | +0.611 / +0.611 | -0.072 / -0.105 | -0.099 | +0.297 |
| M12 | Assists | PREM_PRO | +0.655 / +0.662 | -0.064 / -0.099 | -0.085 | +0.369 |
| MAP | Kills | ALL | +0.214 / +0.268 | -0.067 / -0.097 | -0.140 | +0.313 |
| MAP | Kills | PREM_PRO | +0.265 / +0.325 | -0.078 / -0.113 | -0.153 | +0.343 |
| MAP | Last Hits | ALL | +0.566 / +0.521 | +0.588 / +0.536 | +0.831 | +0.645 |
| MAP | Last Hits | PREM_PRO | +0.635 / +0.617 | +0.651 / +0.625 | +0.864 | +0.777 |
| MAP | Assists | ALL | +0.624 / +0.645 | -0.052 / -0.109 | -0.071 | +0.361 |
| MAP | Assists | PREM_PRO | +0.657 / +0.684 | -0.043 / -0.100 | -0.058 | +0.395 |

Last-hits residual vs duration Spearman (M12 ALL): +0.36 to +0.49 per core. Kills residual vs win margin (A minus B): A cores +0.36 to +0.46, B cores -0.36 to -0.46 (single map similar). Reading, same as LoL: last hits follow game length and move together across teams; kills follow who wins and are mildly anti-correlated across teams; assists are very strongly correlated within a team (shared assists) and weakly anti-correlated across teams. Support-inclusive BOT3_LH has weaker last-hits and kills correlation, but stronger same-team assists correlation (M12 ALL +0.703).

## Results, primary regime oos_exact_485, CORE3_LH, PrizePicks 6-Flex unless noted

### Maps 1-2 Last Hits

| Stack | ALL ROI [95% CI] | ALL beTop / beScale | PREM_PRO ROI [95% CI] | PREM_PRO beTop / beScale |
|---|---|---|---|---|
| DOTA-LEN-O (3A MORE + 3B MORE) | **+238.2% [+223.1, +253.6]** | 5.48x / 0.296 | **+355.4% [+331.0, +379.7]** | 4.0x / 0.220 |
| DOTA-LEN-U (3A LESS + 3B LESS) | **+278.9% [+261.5, +296.1]** | 5.06x / 0.264 | **+390.4% [+366.6, +415.2]** | 3.9x / 0.204 |
| DOTA-SNOW-1 (3A MORE + 3B LESS) | -72.9% | n/a | -76.8% | n/a |
| DOTA-5P-LEN-O PP 5-Flex | +88.3% [+82.5, +94.4] | 4.07x / 0.531 | +133.0% [+123.4, +143.4] | 3.2x / 0.429 |
| DOTA-5P-LEN-U PP 5-Flex | +97.9% [+90.5, +105.6] | 3.98x / 0.505 | +141.9% | 3.3x / 0.413 |
| DOTA-2G-33-TEAMO | +61.1% [+47.1, +75.2] | 13.31x / 0.621 | +106.8% [+84.6, +129.6] | 9.9x / 0.484 |
| DOTA-2G-42-HYB-LEN-O | +89.6% [+74.4, +104.6] | 10.79x / 0.527 | +144.6% [+118.7, +170.8] | 8.1x / 0.409 |
| DOTA-2G-42-HYB-LEN-U | +87.5% [+71.9, +103.2] | 10.88x / 0.533 | +157.4% | 7.6x / 0.389 |

At 47.0% legs: ALL LEN-O +215.0%, LEN-U +253.7%; PREM_PRO LEN-O +326.2%, LEN-U +358.9%. Discrete IS-calibrated .5: ALL LEN-O +293.3% (OVER leg HR 51.9%), LEN-U +263.0%. Positive in both OOS years (ALL LEN-O 2025 +206%, 2026 +299%). BOT3_LH (supports included) is much weaker: ALL LEN-O +68.8% (beScale 0.592), LEN-U +96.5% (0.509).

### Maps 1-2 Assists

| Stack | ALL ROI [95% CI] | ALL beTop / beScale | PREM_PRO ROI [95% CI] | PREM_PRO beTop / beScale |
|---|---|---|---|---|
| DOTA-SNOW-1 | **+161.3% [+148.9, +173.9]** | 7.4x / 0.383 | **+179.0% [+160.4, +197.4]** | 7.0x / 0.358 |
| DOTA-SNOW-B (3B MORE + 3A LESS) | +164.2% | 7.4x / 0.379 | +187.7% | 6.8x / 0.348 |
| DOTA-SNOW-FAV | **+167.6% [+154.4, +181.2]** | 7.2x / 0.374 | **+204.5% [+186.6, +223.6]** | 6.2x / 0.328 |
| DOTA-LEN-O | +91.8% [+81.0, +103.0] | 11.1x / 0.521 | +118.2% [+101.7, +134.8] | 9.6x / 0.458 |
| DOTA-LEN-U | +52.3% [+42.6, +62.3] | 14.4x / 0.657 | +69.9% | 12.6x / 0.588 |
| DOTA-5P-SNOW-FAV PP 5-Flex | +49.6% [+44.3, +55.1] | 5.4x / 0.669 | +61.9% | 4.9x / 0.618 |
| DOTA-2G-33-TEAMO | +104.6% [+89.3, +120.3] | 10.0x / 0.489 | +132.9% [+109.6, +156.6] | 8.6x / 0.429 |
| DOTA-2G-42-HYB-SNOW-FAV | +23.8% [+12.4, +35.4] | 18.5x / 0.808 | +19.5% [+3.6, +35.6] | 19.3x / 0.837 |

At 47.0%: ALL SNOW-1 +137.9%, SNOW-FAV +142.1%. Discrete .5: ALL SNOW-1 +210.3%, SNOW-FAV +194.3%. BOT3_LH is stronger for assists: ALL SNOW-FAV +225.8% (beScale 0.307), PREM_PRO +277.8% (0.265). Both orientations (A-MORE and B-MORE) agree, so no side artifact.

### Maps 1-2 Kills

| Stack | ALL ROI [95% CI] | ALL beTop / beScale | PREM_PRO ROI [95% CI] | PREM_PRO beTop / beScale |
|---|---|---|---|---|
| DOTA-SNOW-1 | +28.4% [+20.2, +36.5] | 17.57x / 0.779 | +51.3% [+37.9, +65.4] | 14.10x / 0.661 |
| DOTA-SNOW-FAV | +30.1% [+22.1, +38.7] | 17.24x / 0.769 | +65.0% [+51.8, +79.2] | 12.41x / 0.606 |
| DOTA-LEN-O | -18.9% [-25.2, -12.2] | 33.6x / 1.233 | -3.0% [-13.8, +7.8] | 26.1x / 1.031 |
| DOTA-LEN-U | -38.6% [-43.6, -33.8] | 53.0x / 1.629 | -30.7% | 43.3x / 1.442 |
| DOTA-5P-SNOW-FAV PP 5-Flex | +1.2% [-2.7, +5.1] | 9.79x / 0.988 | +19.6% [+13.8, +26.0] | 7.29x / 0.836 |
| DOTA-2G-33-TEAMO | -3.0% [-12.6, +7.3] | 26.1x / 1.031 | +19.0% [+2.9, +35.4] | 19.7x / 0.840 |
| DOTA-2G-42-HYB-SNOW-FAV | -1.5% [-11.2, +7.7] | 25.5x / 1.015 | +14.3% [-1.3, +29.1] | 20.7x / 0.875 |

At 47.0%: ALL SNOW-1 +11.0% (beScale 0.901), SNOW-FAV +14.4%. TOP3_KILLS trio is similar (ALL SNOW-FAV +34.6%, beScale 0.743; PREM_PRO +69.9%, 0.589). BOT3_LH kills snowball is NO-GO (ALL SNOW-1 -10.7%). Year split ALL SNOW-1: 2025 +20%, 2026 +44%.

### Single-map (matches the live PrizePicks MAP 4 Kills board)

| Stat / stack | ALL ROI [95% CI] | ALL beTop / beScale | PREM_PRO ROI [95% CI] | PREM_PRO beTop / beScale |
|---|---|---|---|---|
| Kills 1m 3A MORE + 3B LESS (SNOW-1) | +35.3% [+30.6, +40.1] | 16.1x / 0.739 | +58.6% [+51.5, +66.0] | 12.9x / 0.631 |
| Kills 1m 3B MORE + 3A LESS (SNOW-B) | +44.9% [+39.7, +50.2] | 14.7x / 0.690 | +69.9% [+62.2, +77.8] | 11.9x / 0.589 |
| Kills 1m SNOW-FAV | +38.9% [+34.0, +44.0] | 15.5x / 0.720 | +71.4% [+63.3, +79.9] | 11.5x / 0.584 |
| Kills 1m 3A MORE + 3B MORE (LEN-O) | -11.4% [-15.7, -7.0] | 29.6x / 1.128 | -1.6% [-7.6, +4.4] | 25.6x / 1.017 |
| Kills 1m LEN-U | -41.4% | 59.6x / 1.707 | -37.1% | 52.4x / 1.590 |
| Kills 5P SNOW-FAV PP 5-Flex | +8.5% [+5.6, +11.4] | 8.6x / 0.922 | +23.7% | 6.8x / 0.809 |
| Last Hits 1m LEN-O | +271.3% [+260.6, +281.9] | 4.9x / 0.269 | +374.3% [+358.6, +390.6] | 3.8x / 0.211 |
| Last Hits 1m LEN-U | +323.3% [+311.6, +335.2] | 4.5x / 0.236 | +418.5% [+404.6, +433.6] | 3.7x / 0.193 |
| Last Hits 1m SNOW-1 | -74.4% | n/a | -79.1% | n/a |
| Assists 1m SNOW-1 | +183.6% [+176.2, +191.1] | 6.5x / 0.353 | +207.4% [+196.6, +218.3] | 6.0x / 0.325 |
| Assists 1m SNOW-FAV | +185.4% [+177.9, +193.1] | 6.4x / 0.350 | +223.3% [+212.7, +234.1] | 5.5x / 0.309 |
| Assists 1m LEN-O | +89.4% [+83.5, +95.6] | 11.3x / 0.528 | +110.6% | 10.1x / 0.475 |

Single-map kills at 47.0%: ALL SNOW-1 +18.0%, SNOW-FAV +21.5%; PREM_PRO SNOW-1 +37.9%, SNOW-FAV +48.5%. Discrete .5: ALL SNOW-1 +59.6%, PREM_PRO SNOW-FAV +91.3%. Single-map structure matches Maps 1-2 closely; single-map last hits and assists are slightly stronger.

## Verdict

- **CONDITIONAL PASS (historical, synthetic lines): Dota Last Hits same-direction stacks**, Maps 1-2 and single map, both MORE or both LESS, core trio. beScale about 0.19-0.30 on 6-Flex, in the same range as LoL CS (0.16-0.19). Requires the 3 core players; support-inclusive trios lose most of it.
- **CONDITIONAL PASS: Dota Assists snowball** (3 MORE one team + 3 LESS the other), Maps 1-2 and single map. beScale about 0.31-0.38 for cores, about 0.25-0.31 for support-inclusive trios. Same-team 2-series assists stacks (2G-33-TEAMO) also pass on paper (beScale 0.43-0.49).
- **WEAK / likely NO-GO after haircuts: Dota Kills snowball.** Positive with CI above zero, but beScale 0.77-0.78 on ALL (tolerates only ~22% all-rung cut) and 0.58-0.66 on PREM_PRO. Clearly weaker than LoL kills snowball (0.48-0.57) and CS2 CS-ROUND-O (0.512). Single-map kills (today's MAP 4 Kills board) is the same story: ALL beScale 0.69-0.74, PREM_PRO 0.58-0.63.
- **NO-GO: Kills both-MORE / both-LESS, Last Hits snowball (opposite directions), kills support-inclusive trios, kills 5-pick and 2-game hybrids on ALL.**

## Honest flaws

1. Lines are synthetic (OOS residual quantiles or IS-calibrated discrete lines), not real PrizePicks/Underdog lines. The live correlation-adjusted multiplier for same-game slips is unknown and is the hard gate.
2. The exact-quantile regimes set thresholds from the OOS residual distribution (same convention as the CS2 and LoL studies). The discrete IS-calibrated regime is the fully causal line check and agrees in direction for all three stats.
3. Core trio is a causal last-hits rank proxy, not true position labels. If books post a support on a Last Hits or Kills leg, the edge shrinks (BOT3_LH results).
4. Board eligibility for Dota Last Hits and Assists was not checked here; earlier today PrizePicks posted standard MAP 4 Kills. Whether Last Hits / Assists are offered as standard two-way legs, and whether 6 legs from one series are allowed, is unknown.
5. OpenDota tier labels shift over time ("excluded" grows in 2025-2026), so PREM_PRO is a noisier subset in OOS than in IS.
6. Assists snowball profit comes mostly from strong within-team assists correlation; it needs both sides of the same stat offered on the same map/series.

## Left

- Live PrizePicks/Underdog Dota board audit: which of Kills / Last Hits / Assists (Maps 1-2 and single map) are standard two-way legs.
- Signed-in correlated-slip multiplier for Dota Last Hits both-MORE/both-LESS and Assists snowball.
- Compare Dota vs LoL head to head on the same payout and haircut grid once live multipliers are known.

