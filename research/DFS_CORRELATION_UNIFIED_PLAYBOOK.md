# Unified DFS Correlation Playbook: Live-Board Capacity Audit + Kelly / Drawdown / Confirmation Sample Size

Date: 2026-12-28 (ET). Capital: $0 live, $0 paid APIs, $0 BigQuery. Live `src/` untouched. Runtime 11s.

Script: `research/dfs_correlation_unified_playbook.py`. Compact cache: `data/spl168/` (gitignored).

## 1. Live-board capacity (afternoon snapshot)

Snapshot window: 2026-12-28 15:36:58 EST to 2026-12-28 15:45:23 EST (PrizePicks projections pulled league by league and paced because of HTTP 429s; Underdog one pull).

PrizePicks leagues with projections: NBA (7): 3848, CFB (15): 3188, NFL (9): 2703, SOCCER (82): 2195, NHL (8): 2058, EPL (14): 1947, CBB (20): 1264, NFL1H (35): 759, NHL1P (227): 667, NFL1Q (245): 566, NBA1Q (192): 497, NBA1H (84): 220, CFB1H (184): 92, CS2 (265): 40, WCBB (176): 23, CFB2H (150): 8.

| Target | PrizePicks | Underdog | Buildable now? |
|---|---|---|---|
| Dota 2 (174) Last Hits / Assists | 0 projections (league listed with projections_count 0); Last Hits/Assists lines: 0 | no Dota sport on UD feed | No |
| CS2 (265) MAPS 1-2 Kills | 2 matches, **2 full 3v3** (5star/Lynn Vision std Kills per team [5, 5] @ 2026-12-28T22:00; Morningstar/WXM std Kills per team [5, 5] @ 2026-12-29T00:00) | WXM vs MRN home: std 3 / adjusted 2; WXM vs MRN away: std 3 / adjusted 2 | Yes on PP (2 matches) |
| Soccer (82) Passes Attempted | 6 standard Passes Attempted across 1/7 games; games with >=3 std on both teams: 1. Mel Victory vs Wellington @ 2026-12-29T03:00: 6 std [Wellington: Alex Rufer (Midfielder, 50.5), Bryce Duke (Midfielder, 34.5), Corban Piper (Defender, 16.5); Mel Victory: Jordi Valadon (Midfielder, 47.5), Guillermo May (Attacker, 35.5), Charles Nduka (Attacker, 14.5)]. Teams with >=1 DEF on passes: Wellington | UD FIFA passes lines: 0 | Partly |
| EPL (14) Passes Attempted | 3 standard Passes Attempted across 1/5 games; games with >=3 std on both teams: 0. Hull vs Leeds @ 2026-12-29T14:30: 3 std [Leeds: Tarik Muharemovic (Defender, 83.5), Jayden Bogle (Defender, 37.5), Dominic Calvert-Lewin (Attacker, 20.5)]. Teams with >=1 DEF on passes: Leeds | UD FIFA passes lines: 0 | No |
| CFB (15) Passing T4/T2 | 19 games; 28 team sides with std Pass/Rec Yds; std QB + >=2 std REC: 24; std QB + >=1 std REC: 25; Dec 28 sides trio-eligible 2/2 | 16 matches, 29 team sides, std QB + >=2 std REC: 11 | Yes on PP |
| LoL (121) / Valorant (159) / UFC (12) / COD (145) / RL (161) | UFC 0 lines, LoL 0 lines, COD 0 lines, VAL 0 lines, RL 0 lines | UD esports besides CS: none; MMA/UFC lines: 0 | No |

Underdog rows by sport: NFL 1678, CFB 1621, NHL 963, FIFA 888, NBA 600, INTLBASKETBALL 327, CBB 296, CS 15.

Other active boards: CBB (20) 1307 PP lines. NBA, NHL and NFL are active but none of the 7 leads lives there.

## 2. Distributions used

Primary regime for every lead: `oos_exact_485` (both sides vigged, 48.5% leg hit rate). Payouts: PrizePicks 6-Flex 25x / 2x / 0.4x; 6-Power 37.5x only if 6/6.

| Lead | Variant | n OOS slips | Source | p6 | p5 | p4 | p0-3 | ROI from distribution |
|---|---|---:|---|---:|---:|---:|---:|---:|
| LoL CS | CS both-MORE ALL carry (primary) | 2,569 | data/spl158 stats/cs/ALL/CARRY/LOL-FIESTA-O oos_exact_485 hit_dist | 0.1942 | 0.1316 | 0.1105 | 0.5636 | +416.3% |
| LoL CS | CS both-MORE TIER1 carry | 721 | data/spl158 stats/cs/TIER1/CARRY/LOL-FIESTA-O oos_exact_485 hit_dist | 0.2344 | 0.1040 | 0.0860 | 0.5756 | +510.2% |
| LoL CS | CS both-LESS ALL carry | 2,569 | data/spl158 stats/cs/ALL/CARRY/LOL-FIESTA-U oos_exact_485 hit_dist | 0.1946 | 0.1355 | 0.1067 | 0.5633 | +417.9% |
| LoL CS | CS both-LESS TIER1 carry | 721 | data/spl158 stats/cs/TIER1/CARRY/LOL-FIESTA-U oos_exact_485 hit_dist | 0.2122 | 0.1304 | 0.0943 | 0.5631 | +460.4% |
| LoL Assists | Assists snowball FAV ALL carry (primary) | 2,569 | data/spl158 stats/assists/ALL/CARRY/LOL-SNOW-FAV oos_exact_485 hit_dist | 0.1277 | 0.1491 | 0.1460 | 0.5773 | +254.8% |
| LoL Assists | Assists snowball FAV TIER1 carry | 721 | data/spl158 stats/assists/TIER1/CARRY/LOL-SNOW-FAV oos_exact_485 hit_dist | 0.1553 | 0.1262 | 0.1456 | 0.5728 | +319.4% |
| LoL Assists | Assists snowball A-MORE ALL carry | 2,569 | data/spl158 stats/assists/ALL/CARRY/LOL-SNOW-1 oos_exact_485 hit_dist | 0.1179 | 0.1355 | 0.1401 | 0.6065 | +227.6% |
| LoL Assists | Assists snowball A-MORE TIER1 carry | 721 | data/spl158 stats/assists/TIER1/CARRY/LOL-SNOW-1 oos_exact_485 hit_dist | 0.1470 | 0.0971 | 0.1470 | 0.6089 | +292.8% |
| LoL Kills | Kills snowball FAV ALL carry (primary) | 2,569 | data/spl158 stats/kills/ALL/CARRY/LOL-SNOW-FAV oos_exact_485 hit_dist | 0.0631 | 0.1530 | 0.2009 | 0.5831 | +96.3% |
| LoL Kills | Kills snowball FAV TIER1 carry | 721 | data/spl158 stats/kills/TIER1/CARRY/LOL-SNOW-FAV oos_exact_485 hit_dist | 0.0666 | 0.1637 | 0.1997 | 0.5700 | +107.2% |
| LoL Kills | Kills snowball A-MORE ALL carry | 2,569 | data/spl158 stats/kills/ALL/CARRY/LOL-SNOW-1 oos_exact_485 hit_dist | 0.0561 | 0.1421 | 0.1822 | 0.6197 | +75.8% |
| LoL Kills | Kills snowball A-MORE TIER1 carry | 721 | data/spl158 stats/kills/TIER1/CARRY/LOL-SNOW-1 oos_exact_485 hit_dist | 0.0569 | 0.1526 | 0.1748 | 0.6158 | +79.7% |
| Dota 2 Last Hits | LH both-MORE ALL core3 M12 (primary) | 12,990 | data/spl159 M12/last_hits/ALL/CORE3_LH/DOTA-LEN-O oos_exact_485 hit_dist | 0.1220 | 0.1349 | 0.1538 | 0.5893 | +238.2% |
| Dota 2 Last Hits | LH both-MORE PREM_PRO core3 M12 | 6,335 | data/spl159 M12/last_hits/PREM_PRO/CORE3_LH/DOTA-LEN-O oos_exact_485 hit_dist | 0.1692 | 0.1367 | 0.1242 | 0.5699 | +355.4% |
| Dota 2 Last Hits | LH both-LESS ALL core3 M12 | 12,990 | data/spl159 M12/last_hits/ALL/CORE3_LH/DOTA-LEN-U oos_exact_485 hit_dist | 0.1399 | 0.1190 | 0.1349 | 0.6062 | +278.9% |
| Dota 2 Last Hits | LH both-LESS PREM_PRO core3 M12 | 6,335 | data/spl159 M12/last_hits/PREM_PRO/CORE3_LH/DOTA-LEN-U oos_exact_485 hit_dist | 0.1848 | 0.1193 | 0.1094 | 0.5864 | +390.4% |
| Dota 2 Assists | Assists snowball FAV ALL core3 M12 (primary) | 12,990 | data/spl159 M12/assists/ALL/CORE3_LH/DOTA-SNOW-FAV oos_exact_485 hit_dist | 0.0943 | 0.1280 | 0.1548 | 0.6229 | +167.6% |
| Dota 2 Assists | Assists snowball FAV PREM_PRO core3 M12 | 6,335 | data/spl159 M12/assists/PREM_PRO/CORE3_LH/DOTA-SNOW-FAV oos_exact_485 hit_dist | 0.1091 | 0.1285 | 0.1536 | 0.6088 | +204.5% |
| Dota 2 Assists | Assists snowball A-MORE ALL core3 M12 | 12,990 | data/spl159 M12/assists/ALL/CORE3_LH/DOTA-SNOW-1 oos_exact_485 hit_dist | 0.0918 | 0.1288 | 0.1523 | 0.6272 | +161.3% |
| Dota 2 Assists | Assists snowball A-MORE PREM_PRO core3 M12 | 6,335 | data/spl159 M12/assists/PREM_PRO/CORE3_LH/DOTA-SNOW-1 oos_exact_485 hit_dist | 0.0993 | 0.1242 | 0.1476 | 0.6289 | +179.0% |
| CS2 MAPS 1-2 Kills | CS-ROUND-O MR15 conservative (2018-2020) (primary) | 8,852 | regenerated exact counts (saved spl156 hit_dist rounded to 4 dp) | 0.0667 | 0.1120 | 0.1609 | 0.6605 | +95.5% |
| CS2 MAPS 1-2 Kills | CS-ROUND-O real Dec 2026 MR12 lines (all) | 121 | regenerated exact counts (saved spl156 hit_dist rounded to 4 dp) | 0.1322 | 0.0909 | 0.1322 | 0.6446 | +254.0% |
| CS2 MAPS 1-2 Kills | CS-ROUND-O real Dec 2026 MR12 standard-only | 50 | regenerated exact counts (saved spl156 hit_dist rounded to 4 dp) | 0.0800 | 0.1200 | 0.1600 | 0.6400 | +130.4% |
| Soccer Passes Attempted | SOC-PASS DMF 1 DEF+1 MID+1 FWD HomeO (primary) | 2,578 | regenerated exact counts (spl153/spl154 saved no hit_dist) | 0.0543 | 0.1280 | 0.1897 | 0.6280 | +69.0% |
| Soccer Passes Attempted | SOC-PASS-1 Top-3 passers HomeO | 2,822 | regenerated exact counts (spl153/spl154 saved no hit_dist) | 0.0872 | 0.1361 | 0.1591 | 0.6176 | +151.5% |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O All OOS 5v5 (primary) | 3,689 | regenerated exact counts (spl162 saved no hit_dist) | 0.0485 | 0.1120 | 0.1805 | 0.6590 | +50.9% |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O VCT Tier-1 2023-26 | 1,344 | regenerated exact counts (spl162 saved no hit_dist) | 0.0461 | 0.1183 | 0.1704 | 0.6652 | +45.8% |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O VCT Tier-1 Bottom-3 | 1,080 | regenerated exact counts (spl162 saved no hit_dist) | 0.0583 | 0.1074 | 0.1778 | 0.6565 | +74.4% |
| UFC Significant Strikes | SIG 3-fight both-MORE 6-Flex (primary) | 17,000 | data/spl166 primary|sig|oos_exact_485 UFC-SIG-3G-O-6F hit_dist | 0.0549 | 0.1014 | 0.2164 | 0.6274 | +66.3% |
| UFC Significant Strikes | SIG 3-fight both-LESS 6-Flex | 17,000 | data/spl166 primary|sig|oos_exact_485 UFC-SIG-3G-U-6F hit_dist | 0.0524 | 0.0982 | 0.2169 | 0.6326 | +59.2% |
| UFC Significant Strikes | SIG 3-fight both-MORE 6-Power | 17,000 | data/spl166 primary|sig|oos_exact_485 UFC-SIG-3G-O-6P hit_dist | 0.0549 | 0.1014 | 0.2164 | 0.6274 | +106.0% |
| UFC Significant Strikes | SIG 3-fight both-LESS 6-Power | 17,000 | data/spl166 primary|sig|oos_exact_485 UFC-SIG-3G-U-6P hit_dist | 0.0524 | 0.0982 | 0.2169 | 0.6326 | +96.3% |
| CFB Passing T4/T2 | T4 hybrid 4+2 (CFB-6P-C2) 6-Flex (primary) | 1,542 | data/spl152 CFB_FBS_vs_FBS oos_exact_485 T4_hybrid_4+2|6_flex hit_dist (spl151 stores no hit_dist) | 0.0460 | 0.0973 | 0.2173 | 0.6394 | +43.2% |
| CFB Passing T4/T2 | T2 2-game trios 2x(QB1+WR1+WR2) 6-Flex | 1,542 | data/spl152 CFB_FBS_vs_FBS oos_exact_485 T2_2game_trios_2x(QB1+WR1+WR2)|6_flex hit_dist (spl151 stores no hit_dist) | 0.0415 | 0.1258 | 0.1933 | 0.6394 | +36.6% |

Saved hit_dist values are used as stored. spl158/spl159/spl166 store full precision; spl152 stores 5 dp (ROI reproduced within 0.01 pp). Soccer (spl153/spl154) and Valorant (spl162) saved no hit distribution, and spl155/spl156 saved CS2 hit_dist rounded to 4 dp, so those were regenerated by re-running the original deterministic backtests in memory with file writes suppressed; regenerated ROI matches the saved ROI exactly (checked in code).

## 3. Kelly, drawdown and confirmation sample size

Definitions: R = payout multiple - 1 per unit stake. Full Kelly f* maximises E[log(1 + f R)] over the exact discrete distribution (scipy minimize_scalar, bounded). Quarter-Kelly = 0.25 f*. Monte Carlo: 10,000 paths x 200 slips, iid draws from the empirical slip distribution, staking a fixed fraction of current bankroll; max drawdown is peak-to-trough on each path. Fixed 1% = 1% of current bankroll per slip. N_95 = slips needed so a one-sided 95% test of mean ROI > 0 has 80% power: normal approximation ((z_0.95 + z_0.80) sd / mean)^2, plus Monte Carlo confirmation using the sample-sd z test on iid resamples (gallop + bisection, 4,000 multinomial sims per candidate).

### 3.1 Primary variants at base payouts (all-rung 1.00x)

| Lead (primary) | ROI | sd | skew | full Kelly f* | quarter Kelly | E[log growth]/slip @ qK | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% flat median x | 1% flat p95 maxDD | 1% flat P(DD>=30%) | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CS both-MORE ALL carry | +416.3% | 9.76 | 1.53 | 0.2335 | 0.0584 | 0.13976 | 1180175570221.439 | 71.5% | 1.000 | 1504.195 | 18.9% | 0.000 | 34.0 | 28 |
| Assists snowball FAV ALL carry | +254.8% | 8.24 | 2.20 | 0.1547 | 0.0387 | 0.06328 | 275714.404 | 67.9% | 0.993 | 82.446 | 25.0% | 0.014 | 64.6 | 54 |
| LH both-MORE ALL core3 M12 | +238.2% | 8.09 | 2.28 | 0.1409 | 0.0352 | 0.05500 | 56348.951 | 66.7% | 0.989 | 61.771 | 26.3% | 0.020 | 71.3 | 60 |
| Assists snowball FAV ALL core3 M12 | +167.6% | 7.23 | 2.74 | 0.0984 | 0.0246 | 0.02906 | 324.234 | 62.2% | 0.946 | 17.478 | 32.2% | 0.082 | 115.2 | 98 |
| Kills snowball FAV ALL carry | +96.3% | 6.02 | 3.52 | 0.0628 | 0.0157 | 0.01142 | 9.290 | 54.6% | 0.728 | 4.789 | 39.3% | 0.229 | 241.5 | 207 |
| CS-ROUND-O MR15 conservative (2018-2020) | +95.5% | 6.19 | 3.42 | 0.0546 | 0.0137 | 0.01000 | 7.038 | 53.7% | 0.693 | 4.619 | 42.9% | 0.326 | 260.0 | 231 |
| SOC-PASS DMF 1 DEF+1 MID+1 FWD HomeO | +69.0% | 5.62 | 3.85 | 0.0420 | 0.0105 | 0.00571 | 3.027 | 48.3% | 0.488 | 2.908 | 46.7% | 0.432 | 411.3 | 370 |
| SIG 3-fight both-MORE 6-Flex | +66.3% | 5.66 | 3.84 | 0.0382 | 0.0096 | 0.00504 | 2.649 | 47.2% | 0.442 | 2.741 | 48.7% | 0.488 | 450.6 | 409 |
| VAL-ROUND-O All OOS 5v5 | +50.9% | 5.34 | 4.11 | 0.0296 | 0.0074 | 0.00306 | 1.818 | 41.9% | 0.283 | 2.110 | 52.1% | 0.582 | 680.2 | 624 |
| T4 hybrid 4+2 (CFB-6P-C2) 6-Flex | +43.2% | 5.21 | 4.25 | 0.0248 | 0.0062 | 0.00220 | 1.526 | 38.2% | 0.193 | 1.826 | 54.5% | 0.650 | 897.4 | 828 |

### 3.2 Haircut grid, primary variants

**CFB Passing T4/T2 - T4 hybrid 4+2 (CFB-6P-C2) 6-Flex** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +43.2% | 0.0248 | 0.0062 | 0.00220 | 1.526 | 38.2% | 0.193 | 1.826 | 54.5% | 897.4 | 828 |
| all-rung 0.85x | +21.8% | 0.0140 | 0.0035 | 0.00065 | 1.129 | 26.3% | 0.017 | 1.269 | 58.9% | 2,560.9 | 2,462 |
| all-rung 0.75x | +7.4% | 0.0053 | 0.0013 | 0.00009 | 1.014 | 11.7% | 0.000 | 0.992 | 62.0% | 17,076.0 | 16,876 |
| all-rung 0.65x | -6.9% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.771 | 65.5% | n/a | n/a |
| all-rung 0.55x | -21.2% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.597 | 69.1% | n/a | n/a |
| all-rung 0.50x | -28.4% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.524 | 71.0% | n/a | n/a |
| top 20x | +20.2% | 0.0146 | 0.0037 | 0.00063 | 1.126 | 26.0% | 0.016 | 1.260 | 56.9% | 2,628.5 | 2,465 |
| top 17.5x | +8.7% | 0.0073 | 0.0018 | 0.00014 | 1.025 | 14.4% | 0.000 | 1.041 | 58.6% | 10,855.3 | 10,601 |
| top 15x | -2.8% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.853 | 60.5% | n/a | n/a |
| top 12.5x | -14.3% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.698 | 62.7% | n/a | n/a |
| top 10x | -25.8% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.567 | 65.3% | n/a | n/a |

**CS2 MAPS 1-2 Kills - CS-ROUND-O MR15 conservative (2018-2020)** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +95.5% | 0.0546 | 0.0137 | 0.01000 | 7.038 | 53.7% | 0.693 | 4.619 | 42.9% | 260.0 | 231 |
| all-rung 0.85x | +66.1% | 0.0428 | 0.0107 | 0.00566 | 2.992 | 48.5% | 0.496 | 2.828 | 46.2% | 391.2 | 352 |
| all-rung 0.75x | +46.6% | 0.0333 | 0.0083 | 0.00319 | 1.844 | 42.7% | 0.304 | 2.025 | 48.9% | 613.8 | 573 |
| all-rung 0.65x | +27.0% | 0.0218 | 0.0054 | 0.00124 | 1.263 | 33.1% | 0.094 | 1.441 | 52.9% | 1,368.1 | 1,282 |
| all-rung 0.55x | +7.5% | 0.0070 | 0.0018 | 0.00011 | 1.018 | 13.6% | 0.000 | 1.019 | 57.8% | 12,738.4 | 12,388 |
| all-rung 0.50x | -2.3% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.855 | 60.7% | n/a | n/a |
| top 20x | +62.1% | 0.0449 | 0.0112 | 0.00559 | 2.961 | 48.2% | 0.490 | 2.694 | 44.3% | 392.5 | 354 |
| top 17.5x | +45.5% | 0.0378 | 0.0094 | 0.00352 | 1.980 | 43.6% | 0.333 | 2.041 | 45.6% | 561.4 | 518 |
| top 15x | +28.8% | 0.0282 | 0.0071 | 0.00171 | 1.387 | 36.3% | 0.150 | 1.535 | 47.6% | 1,029.3 | 968 |
| top 12.5x | +12.1% | 0.0145 | 0.0036 | 0.00038 | 1.072 | 22.1% | 0.002 | 1.145 | 50.7% | 4,040.2 | 3,873 |
| top 10x | -4.5% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.851 | 55.0% | n/a | n/a |

**Dota 2 Assists - Assists snowball FAV ALL core3 M12** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +167.6% | 0.0984 | 0.0246 | 0.02906 | 324.234 | 62.2% | 0.946 | 17.478 | 32.2% | 115.2 | 98 |
| all-rung 0.85x | +127.4% | 0.0846 | 0.0211 | 0.02000 | 53.411 | 59.4% | 0.892 | 8.925 | 34.2% | 143.9 | 125 |
| all-rung 0.75x | +100.7% | 0.0737 | 0.0184 | 0.01427 | 17.028 | 56.7% | 0.819 | 5.635 | 36.0% | 179.5 | 158 |
| all-rung 0.65x | +73.9% | 0.0609 | 0.0152 | 0.00896 | 5.932 | 52.4% | 0.682 | 3.531 | 38.1% | 250.2 | 226 |
| all-rung 0.55x | +47.2% | 0.0449 | 0.0112 | 0.00437 | 2.372 | 45.9% | 0.420 | 2.195 | 42.0% | 440.0 | 413 |
| all-rung 0.50x | +33.8% | 0.0351 | 0.0088 | 0.00248 | 1.633 | 40.2% | 0.240 | 1.724 | 44.5% | 708.8 | 665 |
| top 20x | +120.4% | 0.0893 | 0.0223 | 0.02002 | 53.317 | 59.1% | 0.894 | 8.059 | 32.5% | 142.4 | 125 |
| top 17.5x | +96.8% | 0.0826 | 0.0207 | 0.01534 | 21.193 | 57.1% | 0.830 | 5.392 | 33.0% | 168.4 | 148 |
| top 15x | +73.3% | 0.0736 | 0.0184 | 0.01066 | 8.340 | 54.1% | 0.728 | 3.604 | 33.9% | 216.1 | 196 |
| top 12.5x | +49.7% | 0.0607 | 0.0152 | 0.00615 | 3.404 | 49.1% | 0.534 | 2.378 | 35.5% | 326.5 | 294 |
| top 10x | +26.1% | 0.0406 | 0.0102 | 0.00224 | 1.554 | 39.3% | 0.213 | 1.546 | 38.8% | 760.3 | 728 |

**Dota 2 Last Hits - LH both-MORE ALL core3 M12** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +238.2% | 0.1409 | 0.0352 | 0.05500 | 56348.951 | 66.7% | 0.989 | 61.771 | 26.3% | 71.3 | 60 |
| all-rung 0.85x | +187.4% | 0.1255 | 0.0314 | 0.04094 | 3424.328 | 65.0% | 0.982 | 26.549 | 27.9% | 83.1 | 72 |
| all-rung 0.75x | +153.6% | 0.1136 | 0.0284 | 0.03164 | 535.999 | 63.2% | 0.966 | 14.918 | 29.0% | 96.4 | 85 |
| all-rung 0.65x | +119.8% | 0.0997 | 0.0249 | 0.02258 | 88.487 | 60.8% | 0.924 | 8.293 | 30.7% | 119.0 | 105 |
| all-rung 0.55x | +86.0% | 0.0827 | 0.0207 | 0.01401 | 16.059 | 56.9% | 0.817 | 4.554 | 33.0% | 165.4 | 153 |
| all-rung 0.50x | +69.1% | 0.0724 | 0.0181 | 0.01006 | 7.313 | 54.1% | 0.719 | 3.360 | 34.4% | 211.8 | 193 |
| top 20x | +177.2% | 0.1322 | 0.0330 | 0.04096 | 3490.600 | 64.7% | 0.980 | 22.803 | 26.5% | 82.1 | 71 |
| top 17.5x | +146.7% | 0.1259 | 0.0315 | 0.03344 | 780.434 | 63.3% | 0.968 | 13.645 | 26.6% | 91.5 | 79 |
| top 15x | +116.2% | 0.1174 | 0.0293 | 0.02561 | 163.998 | 61.4% | 0.941 | 8.068 | 27.0% | 107.0 | 93 |
| top 12.5x | +85.6% | 0.1052 | 0.0263 | 0.01759 | 33.080 | 58.5% | 0.870 | 4.704 | 27.7% | 136.4 | 121 |
| top 10x | +55.1% | 0.0863 | 0.0216 | 0.00967 | 6.811 | 53.4% | 0.695 | 2.708 | 29.3% | 210.6 | 199 |

**LoL Assists - Assists snowball FAV ALL carry** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +254.8% | 0.1547 | 0.0387 | 0.06328 | 275714.404 | 67.9% | 0.993 | 82.446 | 25.0% | 64.6 | 54 |
| all-rung 0.85x | +201.6% | 0.1382 | 0.0345 | 0.04762 | 12316.289 | 66.2% | 0.989 | 34.009 | 26.4% | 74.5 | 64 |
| all-rung 0.75x | +166.1% | 0.1255 | 0.0314 | 0.03721 | 1565.004 | 64.6% | 0.979 | 18.618 | 27.7% | 85.5 | 75 |
| all-rung 0.65x | +130.7% | 0.1109 | 0.0277 | 0.02699 | 206.730 | 62.4% | 0.951 | 10.065 | 29.1% | 103.8 | 90 |
| all-rung 0.55x | +95.2% | 0.0931 | 0.0233 | 0.01725 | 29.946 | 58.9% | 0.874 | 5.372 | 31.1% | 140.1 | 125 |
| all-rung 0.50x | +77.4% | 0.0824 | 0.0206 | 0.01270 | 12.145 | 56.3% | 0.795 | 3.907 | 32.4% | 174.9 | 159 |
| top 20x | +191.0% | 0.1462 | 0.0366 | 0.04796 | 13210.314 | 66.1% | 0.987 | 29.103 | 25.0% | 73.2 | 64 |
| top 17.5x | +159.1% | 0.1401 | 0.0350 | 0.03968 | 2569.522 | 64.7% | 0.980 | 16.960 | 25.2% | 80.6 | 70 |
| top 15x | +127.2% | 0.1318 | 0.0329 | 0.03101 | 460.971 | 62.9% | 0.963 | 9.795 | 25.3% | 92.5 | 82 |
| top 12.5x | +95.3% | 0.1199 | 0.0300 | 0.02200 | 77.257 | 60.3% | 0.915 | 5.589 | 25.8% | 114.2 | 103 |
| top 10x | +63.3% | 0.1015 | 0.0254 | 0.01292 | 12.787 | 56.3% | 0.787 | 3.142 | 27.1% | 165.2 | 149 |

**LoL CS - CS both-MORE ALL carry** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +416.3% | 0.2335 | 0.0584 | 0.13976 | 1180175570221.439 | 71.5% | 1.000 | 1504.195 | 18.9% | 34.0 | 28 |
| all-rung 0.85x | +338.9% | 0.2181 | 0.0545 | 0.11377 | 6736705082.825 | 70.8% | 0.999 | 418.718 | 19.6% | 37.1 | 34 |
| all-rung 0.75x | +287.2% | 0.2059 | 0.0515 | 0.09558 | 179743595.821 | 70.0% | 0.998 | 174.802 | 20.3% | 40.2 | 34 |
| all-rung 0.65x | +235.6% | 0.1916 | 0.0479 | 0.07674 | 4210142.086 | 68.7% | 0.998 | 71.691 | 21.0% | 44.8 | 40 |
| all-rung 0.55x | +184.0% | 0.1741 | 0.0435 | 0.05741 | 89584.804 | 66.8% | 0.994 | 28.868 | 21.7% | 52.6 | 47 |
| all-rung 0.50x | +158.2% | 0.1635 | 0.0409 | 0.04764 | 12815.144 | 65.6% | 0.993 | 18.187 | 22.2% | 58.9 | 53 |
| top 20x | +319.2% | 0.2259 | 0.0565 | 0.11224 | 4881203757.703 | 70.3% | 0.999 | 305.780 | 18.9% | 36.8 | 33 |
| top 17.5x | +270.7% | 0.2203 | 0.0551 | 0.09697 | 236563964.919 | 69.5% | 0.998 | 134.580 | 18.9% | 39.1 | 34 |
| top 15x | +222.1% | 0.2127 | 0.0532 | 0.08053 | 8894078.778 | 68.4% | 0.998 | 58.069 | 18.9% | 42.5 | 38 |
| top 12.5x | +173.5% | 0.2020 | 0.0505 | 0.06281 | 262620.522 | 67.0% | 0.994 | 24.633 | 19.0% | 48.1 | 42 |
| top 10x | +125.0% | 0.1852 | 0.0463 | 0.04379 | 5989.413 | 64.2% | 0.985 | 10.254 | 19.3% | 59.0 | 54 |

**LoL Kills - Kills snowball FAV ALL carry** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +96.3% | 0.0628 | 0.0157 | 0.01142 | 9.290 | 54.6% | 0.728 | 4.789 | 39.3% | 241.5 | 207 |
| all-rung 0.85x | +66.8% | 0.0482 | 0.0121 | 0.00638 | 3.450 | 49.5% | 0.540 | 2.915 | 43.1% | 362.0 | 324 |
| all-rung 0.75x | +47.2% | 0.0371 | 0.0093 | 0.00358 | 1.991 | 43.7% | 0.340 | 2.076 | 46.2% | 564.9 | 521 |
| all-rung 0.65x | +27.6% | 0.0241 | 0.0060 | 0.00140 | 1.302 | 34.0% | 0.111 | 1.471 | 50.4% | 1,243.1 | 1,163 |
| all-rung 0.55x | +8.0% | 0.0079 | 0.0020 | 0.00014 | 1.023 | 14.5% | 0.000 | 1.036 | 55.9% | 10,704.2 | 10,705 |
| all-rung 0.50x | -1.9% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.867 | 58.9% | n/a | n/a |
| top 20x | +64.7% | 0.0533 | 0.0133 | 0.00682 | 3.757 | 49.9% | 0.562 | 2.862 | 40.2% | 341.4 | 306 |
| top 17.5x | +49.0% | 0.0464 | 0.0116 | 0.00460 | 2.425 | 46.1% | 0.418 | 2.197 | 41.1% | 457.0 | 415 |
| top 15x | +33.2% | 0.0371 | 0.0093 | 0.00255 | 1.628 | 40.1% | 0.241 | 1.678 | 42.5% | 731.6 | 683 |
| top 12.5x | +17.5% | 0.0237 | 0.0059 | 0.00088 | 1.179 | 29.4% | 0.044 | 1.278 | 45.0% | 1,850.3 | 1,746 |
| top 10x | +1.7% | 0.0029 | 0.0007 | 0.00001 | 1.001 | 4.7% | 0.000 | 0.963 | 49.0% | 128,156.3 | 127,572 |

**Soccer Passes Attempted - SOC-PASS DMF 1 DEF+1 MID+1 FWD HomeO** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +69.0% | 0.0420 | 0.0105 | 0.00571 | 3.027 | 48.3% | 0.488 | 2.908 | 46.7% | 411.3 | 370 |
| all-rung 0.85x | +43.6% | 0.0297 | 0.0074 | 0.00265 | 1.663 | 40.4% | 0.244 | 1.897 | 50.5% | 742.9 | 685 |
| all-rung 0.75x | +26.7% | 0.0199 | 0.0050 | 0.00112 | 1.235 | 31.6% | 0.076 | 1.416 | 54.1% | 1,541.3 | 1,456 |
| all-rung 0.65x | +9.8% | 0.0082 | 0.0020 | 0.00017 | 1.031 | 16.0% | 0.000 | 1.052 | 58.5% | 8,568.9 | 8,284 |
| all-rung 0.55x | -7.1% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.779 | 63.2% | n/a | n/a |
| all-rung 0.50x | -15.5% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.669 | 65.7% | n/a | n/a |
| top 20x | +41.8% | 0.0321 | 0.0080 | 0.00275 | 1.699 | 40.8% | 0.254 | 1.872 | 48.2% | 716.7 | 661 |
| top 17.5x | +28.2% | 0.0250 | 0.0062 | 0.00148 | 1.323 | 34.4% | 0.122 | 1.490 | 49.6% | 1,205.3 | 1,150 |
| top 15x | +14.6% | 0.0153 | 0.0038 | 0.00048 | 1.092 | 23.8% | 0.007 | 1.182 | 51.8% | 3,298.8 | 3,208 |
| top 12.5x | +1.1% | 0.0014 | 0.0003 | 0.00000 | 1.000 | 2.6% | 0.000 | 0.933 | 54.5% | 431,854.3 | 431,872 |
| top 10x | -12.5% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.730 | 58.1% | n/a | n/a |

**UFC Significant Strikes - SIG 3-fight both-MORE 6-Flex** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +66.3% | 0.0382 | 0.0096 | 0.00504 | 2.649 | 47.2% | 0.442 | 2.741 | 48.7% | 450.6 | 409 |
| all-rung 0.85x | +41.3% | 0.0269 | 0.0067 | 0.00229 | 1.550 | 39.2% | 0.209 | 1.803 | 52.8% | 836.9 | 777 |
| all-rung 0.75x | +24.7% | 0.0177 | 0.0044 | 0.00093 | 1.189 | 30.0% | 0.050 | 1.356 | 55.9% | 1,823.6 | 1,747 |
| all-rung 0.65x | +8.1% | 0.0065 | 0.0016 | 0.00011 | 1.019 | 13.5% | 0.000 | 1.015 | 60.0% | 12,807.2 | 12,557 |
| all-rung 0.55x | -8.5% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.755 | 64.5% | n/a | n/a |
| all-rung 0.50x | -16.9% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.650 | 66.8% | n/a | n/a |
| top 20x | +38.8% | 0.0283 | 0.0071 | 0.00227 | 1.539 | 39.1% | 0.207 | 1.756 | 50.8% | 841.2 | 777 |
| top 17.5x | +25.1% | 0.0210 | 0.0053 | 0.00111 | 1.230 | 31.7% | 0.071 | 1.391 | 52.1% | 1,544.3 | 1,447 |
| top 15x | +11.3% | 0.0112 | 0.0028 | 0.00027 | 1.049 | 19.2% | 0.000 | 1.100 | 54.4% | 5,562.3 | 5,290 |
| top 12.5x | -2.4% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.865 | 57.3% | n/a | n/a |
| top 10x | -16.1% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.677 | 60.8% | n/a | n/a |

**Valorant MAPS 1-2 Kills - VAL-ROUND-O All OOS 5v5** (6-Flex, base top rung 25x)

| Scenario | ROI | full Kelly | quarter Kelly | qK log growth | qK median final x | qK p95 maxDD | qK P(DD>=30%) | 1% median x | 1% p95 maxDD | N_95 normal | N_95 MC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all-rung 1.00x | +50.9% | 0.0296 | 0.0074 | 0.00306 | 1.818 | 41.9% | 0.283 | 2.110 | 52.1% | 680.2 | 624 |
| all-rung 0.85x | +28.3% | 0.0185 | 0.0046 | 0.00110 | 1.236 | 31.4% | 0.068 | 1.440 | 56.5% | 1,593.1 | 1,509 |
| all-rung 0.75x | +13.2% | 0.0095 | 0.0024 | 0.00027 | 1.052 | 19.0% | 0.000 | 1.110 | 59.8% | 5,702.8 | 5,523 |
| all-rung 0.65x | -1.9% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.851 | 63.7% | n/a | n/a |
| all-rung 0.55x | -17.0% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.650 | 67.6% | n/a | n/a |
| all-rung 0.50x | -24.5% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.567 | 69.7% | n/a | n/a |
| top 20x | +26.7% | 0.0196 | 0.0049 | 0.00110 | 1.234 | 31.4% | 0.069 | 1.421 | 54.3% | 1,590.5 | 1,467 |
| top 17.5x | +14.5% | 0.0123 | 0.0031 | 0.00038 | 1.074 | 21.8% | 0.002 | 1.158 | 56.1% | 4,108.9 | 3,916 |
| top 15x | +2.4% | 0.0024 | 0.0006 | 0.00001 | 1.002 | 4.9% | 0.000 | 0.940 | 58.1% | 111,389.6 | 111,829 |
| top 12.5x | -9.7% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.760 | 60.6% | n/a | n/a |
| top 10x | -21.9% | 0.0000 | 0.0000 | 0.00000 | 1.000 | 0.0% | 0.000 | 0.612 | 63.4% | n/a | n/a |

### 3.3 All variants at base payouts and at all-rung 0.65x

| Lead | Variant | Scenario | ROI | quarter Kelly | qK p95 maxDD | qK P(DD>=30%) | N_95 MC |
|---|---|---|---:|---:|---:|---:|---:|
| LoL CS | CS both-MORE ALL carry | all-rung 1.00x | +416.3% | 0.0584 | 71.5% | 1.000 | 28 |
| LoL CS | CS both-MORE ALL carry | all-rung 0.65x | +235.6% | 0.0479 | 68.7% | 0.998 | 40 |
| LoL CS | CS both-MORE TIER1 carry | all-rung 1.00x | +510.2% | 0.0664 | 72.1% | 1.000 | 22 |
| LoL CS | CS both-MORE TIER1 carry | all-rung 0.65x | +296.7% | 0.0574 | 70.1% | 1.000 | 28 |
| LoL CS | CS both-LESS ALL carry | all-rung 1.00x | +417.9% | 0.0589 | 71.3% | 1.000 | 27 |
| LoL CS | CS both-LESS ALL carry | all-rung 0.65x | +236.7% | 0.0483 | 68.5% | 0.998 | 39 |
| LoL CS | CS both-LESS TIER1 carry | all-rung 1.00x | +460.4% | 0.0635 | 71.6% | 1.000 | 25 |
| LoL CS | CS both-LESS TIER1 carry | all-rung 0.65x | +264.2% | 0.0533 | 69.4% | 0.999 | 34 |
| LoL Assists | Assists snowball FAV ALL carry | all-rung 1.00x | +254.8% | 0.0387 | 67.9% | 0.993 | 54 |
| LoL Assists | Assists snowball FAV ALL carry | all-rung 0.65x | +130.7% | 0.0277 | 62.4% | 0.951 | 90 |
| LoL Assists | Assists snowball FAV TIER1 carry | all-rung 1.00x | +319.4% | 0.0457 | 69.0% | 0.998 | 41 |
| LoL Assists | Assists snowball FAV TIER1 carry | all-rung 0.65x | +172.6% | 0.0353 | 64.9% | 0.986 | 63 |
| LoL Assists | Assists snowball A-MORE ALL carry | all-rung 1.00x | +227.6% | 0.0335 | 66.8% | 0.988 | 65 |
| LoL Assists | Assists snowball A-MORE ALL carry | all-rung 0.65x | +112.9% | 0.0234 | 60.2% | 0.906 | 115 |
| LoL Assists | Assists snowball A-MORE TIER1 carry | all-rung 1.00x | +292.8% | 0.0395 | 69.2% | 0.997 | 46 |
| LoL Assists | Assists snowball A-MORE TIER1 carry | all-rung 0.65x | +155.3% | 0.0304 | 64.5% | 0.975 | 75 |
| LoL Kills | Kills snowball FAV ALL carry | all-rung 1.00x | +96.3% | 0.0157 | 54.6% | 0.728 | 207 |
| LoL Kills | Kills snowball FAV ALL carry | all-rung 0.65x | +27.6% | 0.0060 | 34.0% | 0.111 | 1,163 |
| LoL Kills | Kills snowball FAV TIER1 carry | all-rung 1.00x | +107.2% | 0.0180 | 56.9% | 0.793 | 175 |
| LoL Kills | Kills snowball FAV TIER1 carry | all-rung 0.65x | +34.7% | 0.0077 | 39.4% | 0.207 | 771 |
| LoL Kills | Kills snowball A-MORE ALL carry | all-rung 1.00x | +75.8% | 0.0119 | 50.4% | 0.562 | 307 |
| LoL Kills | Kills snowball A-MORE ALL carry | all-rung 0.65x | +14.3% | 0.0030 | 21.8% | 0.002 | 3,982 |
| LoL Kills | Kills snowball A-MORE TIER1 carry | all-rung 1.00x | +79.7% | 0.0128 | 51.6% | 0.607 | 279 |
| LoL Kills | Kills snowball A-MORE TIER1 carry | all-rung 0.65x | +16.8% | 0.0036 | 24.7% | 0.009 | 2,943 |
| Dota 2 Last Hits | LH both-MORE ALL core3 M12 | all-rung 1.00x | +238.2% | 0.0352 | 66.7% | 0.989 | 60 |
| Dota 2 Last Hits | LH both-MORE ALL core3 M12 | all-rung 0.65x | +119.8% | 0.0249 | 60.8% | 0.924 | 105 |
| Dota 2 Last Hits | LH both-MORE PREM_PRO core3 M12 | all-rung 1.00x | +355.4% | 0.0511 | 70.1% | 0.999 | 37 |
| Dota 2 Last Hits | LH both-MORE PREM_PRO core3 M12 | all-rung 0.65x | +196.0% | 0.0404 | 66.5% | 0.994 | 52 |
| Dota 2 Last Hits | LH both-LESS ALL core3 M12 | all-rung 1.00x | +278.9% | 0.0392 | 68.3% | 0.995 | 49 |
| Dota 2 Last Hits | LH both-LESS ALL core3 M12 | all-rung 0.65x | +146.3% | 0.0295 | 63.1% | 0.967 | 80 |
| Dota 2 Last Hits | LH both-LESS PREM_PRO core3 M12 | all-rung 1.00x | +390.4% | 0.0535 | 70.8% | 1.000 | 32 |
| Dota 2 Last Hits | LH both-LESS PREM_PRO core3 M12 | all-rung 0.65x | +218.7% | 0.0437 | 67.6% | 0.997 | 45 |
| Dota 2 Assists | Assists snowball FAV ALL core3 M12 | all-rung 1.00x | +167.6% | 0.0246 | 62.2% | 0.946 | 98 |
| Dota 2 Assists | Assists snowball FAV ALL core3 M12 | all-rung 0.65x | +73.9% | 0.0152 | 52.4% | 0.682 | 226 |
| Dota 2 Assists | Assists snowball FAV PREM_PRO core3 M12 | all-rung 1.00x | +204.5% | 0.0299 | 65.2% | 0.976 | 75 |
| Dota 2 Assists | Assists snowball FAV PREM_PRO core3 M12 | all-rung 0.65x | +97.9% | 0.0202 | 57.6% | 0.837 | 143 |
| Dota 2 Assists | Assists snowball A-MORE ALL core3 M12 | all-rung 1.00x | +161.3% | 0.0237 | 62.0% | 0.940 | 103 |
| Dota 2 Assists | Assists snowball A-MORE ALL core3 M12 | all-rung 0.65x | +69.8% | 0.0144 | 51.9% | 0.631 | 252 |
| Dota 2 Assists | Assists snowball A-MORE PREM_PRO core3 M12 | all-rung 1.00x | +179.0% | 0.0259 | 63.4% | 0.963 | 90 |
| Dota 2 Assists | Assists snowball A-MORE PREM_PRO core3 M12 | all-rung 0.65x | +81.3% | 0.0166 | 54.8% | 0.738 | 193 |
| CS2 MAPS 1-2 Kills | CS-ROUND-O MR15 conservative (2018-2020) | all-rung 1.00x | +95.5% | 0.0137 | 53.7% | 0.693 | 231 |
| CS2 MAPS 1-2 Kills | CS-ROUND-O MR15 conservative (2018-2020) | all-rung 0.65x | +27.0% | 0.0054 | 33.1% | 0.094 | 1,282 |
| CS2 MAPS 1-2 Kills | CS-ROUND-O real Dec 2026 MR12 lines (all) | all-rung 1.00x | +254.0% | 0.0336 | 67.1% | 0.993 | 58 |
| CS2 MAPS 1-2 Kills | CS-ROUND-O real Dec 2026 MR12 lines (all) | all-rung 0.65x | +130.1% | 0.0251 | 61.1% | 0.939 | 97 |
| CS2 MAPS 1-2 Kills | CS-ROUND-O real Dec 2026 MR12 standard-only | all-rung 1.00x | +130.4% | 0.0189 | 58.7% | 0.872 | 143 |
| CS2 MAPS 1-2 Kills | CS-ROUND-O real Dec 2026 MR12 standard-only | all-rung 0.65x | +49.8% | 0.0101 | 45.2% | 0.393 | 436 |
| Soccer Passes Attempted | SOC-PASS DMF 1 DEF+1 MID+1 FWD HomeO | all-rung 1.00x | +69.0% | 0.0105 | 48.3% | 0.488 | 370 |
| Soccer Passes Attempted | SOC-PASS DMF 1 DEF+1 MID+1 FWD HomeO | all-rung 0.65x | +9.8% | 0.0020 | 16.0% | 0.000 | 8,284 |
| Soccer Passes Attempted | SOC-PASS-1 Top-3 passers HomeO | all-rung 1.00x | +151.5% | 0.0228 | 61.6% | 0.924 | 112 |
| Soccer Passes Attempted | SOC-PASS-1 Top-3 passers HomeO | all-rung 0.65x | +63.5% | 0.0133 | 50.6% | 0.574 | 292 |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O All OOS 5v5 | all-rung 1.00x | +50.9% | 0.0074 | 41.9% | 0.283 | 624 |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O All OOS 5v5 | all-rung 0.65x | -1.9% | 0.0000 | 0.0% | 0.000 | n/a |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O VCT Tier-1 2023-26 | all-rung 1.00x | +45.8% | 0.0067 | 39.5% | 0.225 | 726 |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O VCT Tier-1 2023-26 | all-rung 0.65x | -5.2% | 0.0000 | 0.0% | 0.000 | n/a |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O VCT Tier-1 Bottom-3 | all-rung 1.00x | +74.4% | 0.0107 | 49.6% | 0.520 | 343 |
| Valorant MAPS 1-2 Kills | VAL-ROUND-O VCT Tier-1 Bottom-3 | all-rung 0.65x | +13.4% | 0.0027 | 20.5% | 0.001 | 4,849 |
| UFC Significant Strikes | SIG 3-fight both-MORE 6-Flex | all-rung 1.00x | +66.3% | 0.0096 | 47.2% | 0.442 | 409 |
| UFC Significant Strikes | SIG 3-fight both-MORE 6-Flex | all-rung 0.65x | +8.1% | 0.0016 | 13.5% | 0.000 | 12,557 |
| UFC Significant Strikes | SIG 3-fight both-LESS 6-Flex | all-rung 1.00x | +59.2% | 0.0085 | 44.7% | 0.364 | 473 |
| UFC Significant Strikes | SIG 3-fight both-LESS 6-Flex | all-rung 0.65x | +3.5% | 0.0007 | 6.3% | 0.000 | 65,081 |
| UFC Significant Strikes | SIG 3-fight both-MORE 6-Power | all-rung 1.00x | +106.0% | 0.0073 | 49.0% | 0.520 | 347 |
| UFC Significant Strikes | SIG 3-fight both-MORE 6-Power | all-rung 0.65x | +33.9% | 0.0036 | 31.4% | 0.066 | 1,524 |
| UFC Significant Strikes | SIG 3-fight both-LESS 6-Power | all-rung 1.00x | +96.3% | 0.0066 | 47.0% | 0.451 | 407 |
| UFC Significant Strikes | SIG 3-fight both-LESS 6-Power | all-rung 0.65x | +27.6% | 0.0030 | 26.9% | 0.023 | 2,240 |
| CFB Passing T4/T2 | T4 hybrid 4+2 (CFB-6P-C2) 6-Flex | all-rung 1.00x | +43.2% | 0.0062 | 38.2% | 0.193 | 828 |
| CFB Passing T4/T2 | T4 hybrid 4+2 (CFB-6P-C2) 6-Flex | all-rung 0.65x | -6.9% | 0.0000 | 0.0% | 0.000 | n/a |
| CFB Passing T4/T2 | T2 2-game trios 2x(QB1+WR1+WR2) 6-Flex | all-rung 1.00x | +36.6% | 0.0056 | 35.4% | 0.134 | 1,042 |
| CFB Passing T4/T2 | T2 2-game trios 2x(QB1+WR1+WR2) 6-Flex | all-rung 0.65x | -11.2% | 0.0000 | 0.0% | 0.000 | n/a |

## 3.4 Ranking

Two rankings are needed because paper strength and live availability disagree today.

Paper ranking (primary variant, base payouts), by quarter-Kelly expected log growth per slip, with the largest all-rung scale grid point and lowest top rung at which ROI stays positive:

| Rank | Lead (primary) | ROI | quarter Kelly | qK p95 maxDD | 1% flat p95 maxDD | N_95 MC | positive at all-rung | positive at top rung | live standard-leg capacity today |
|---:|---|---:|---:|---:|---:|---:|---|---|---|
| 1 | LoL CS - CS both-MORE ALL carry | +416.3% | 0.0584 | 71.5% | 18.9% | 28 | >= 0.50x | >= 10x | none (PP LoL 0 projections, UD none) |
| 2 | LoL Assists - Assists snowball FAV ALL carry | +254.8% | 0.0387 | 67.9% | 25.0% | 54 | >= 0.50x | >= 10x | none (PP LoL 0 projections, UD none) |
| 3 | Dota 2 Last Hits - LH both-MORE ALL core3 M12 | +238.2% | 0.0352 | 66.7% | 26.3% | 60 | >= 0.50x | >= 10x | none (PP Dota 2 0 projections, UD none) |
| 4 | Dota 2 Assists - Assists snowball FAV ALL core3 M12 | +167.6% | 0.0246 | 62.2% | 32.2% | 98 | >= 0.50x | >= 10x | none (PP Dota 2 0 projections, UD none) |
| 5 | LoL Kills - Kills snowball FAV ALL carry | +96.3% | 0.0157 | 54.6% | 39.3% | 207 | >= 0.55x | >= 10x | none (PP LoL 0 projections, UD none) |
| 6 | CS2 MAPS 1-2 Kills - CS-ROUND-O MR15 conservative (2018-2020) | +95.5% | 0.0137 | 53.7% | 42.9% | 231 | >= 0.55x | >= 12.5x | PP 2 full 3v3 matches (5/5 standard Kills each team) |
| 7 | Soccer Passes Attempted - SOC-PASS DMF 1 DEF+1 MID+1 FWD HomeO | +69.0% | 0.0105 | 48.3% | 46.7% | 370 | >= 0.65x | >= 12.5x | partial: 1 game (Mel Victory vs Wellington) with 3 std passes on both teams; EPL Leeds only |
| 8 | UFC Significant Strikes - SIG 3-fight both-MORE 6-Flex | +66.3% | 0.0096 | 47.2% | 48.7% | 409 | >= 0.65x | >= 15x | none (PP UFC 0 projections, UD none) |
| 9 | Valorant MAPS 1-2 Kills - VAL-ROUND-O All OOS 5v5 | +50.9% | 0.0074 | 41.9% | 52.1% | 624 | >= 0.75x | >= 15x | none (PP VAL 0 projections) |
| 10 | CFB Passing T4/T2 - T4 hybrid 4+2 (CFB-6P-C2) 6-Flex | +43.2% | 0.0062 | 38.2% | 54.5% | 828 | >= 0.75x | >= 17.5x | PP 24 team sides with std QB + >=2 std REC |

Top 3 on paper: LoL CS both-MORE, LoL Assists snowball FAV, Dota 2 Last Hits both-MORE. None of the three is posted on PrizePicks or Underdog this afternoon.

Top 3 among leads with live standard-leg capacity today: CS2 MAPS 1-2 Kills CS-ROUND-O (2 full 3v3 matches on PP), Soccer Passes DMF (1 buildable game, position mix not DMF), CFB T4 (24 eligible team sides on PP). CS2 is the only lead that is both strongly positive under haircuts and fully buildable on standard legs right now.

Staking caveat: at base payouts, quarter-Kelly stakes 0.6%-5.8% of bankroll per slip, and because 56%-66% of 6-Flex slips lose the stake, the 95th-percentile max drawdown over 200 slips is 38%-72% and P(maxDD >= 30%) is 19%-100%. A flat 1% of current bankroll keeps the p95 max drawdown at 19%-27% for the four strongest paper leads but is still 39%-55% for CS2, Soccer, UFC, Valorant and CFB. Stake sizing for confirmation should therefore be at or below 1%, and lower for the weaker leads, rather than raw quarter-Kelly.

## 4. Go / No-Go playbook

Gate order, all at $0 until the signed-in multiplier is read:

1. Board capacity: the slip must be buildable on standard legs (section 1).
2. Signed-in correlation-adjusted multiplier: read the slip quote, convert it to an all-rung scale S and a top-rung multiple, and look up the matching row in section 3.2. GO only if quarter-Kelly > 0 at that quote with margin (use the row at or below the quote).
3. Confirmation: paper-track at least N_95 slips at the quoted multiplier before any stake increase; N_95 assumes iid slips, so clustered same-slate slips make the true requirement larger.
4. Stake: the smaller of quarter-Kelly of the looked-up row and 1% of bankroll while the live multiplier and real-line questions are unresolved (see the staking caveat in 3.4).

## 5. Flaws and limits

- Every distribution except CS2 real Dec 2026 MR12 comes from synthetic IS-OLS / residual-quantile lines, not archived DFS lines.
- Monte Carlo treats slips as iid; slips from the same slate or card are correlated, so drawdowns are understated and N_95 is a lower bound.
- Kelly assumes the empirical OOS distribution is the true one; estimation error in p6 (the 25x tail) moves f* a lot, which is why quarter-Kelly is the staking rule.
- Top-rung haircuts of 20x..10x are applied to the 6-Power 37.5x top rung as absolute multiples too, a much deeper cut for Power than for Flex.
- The live board is one afternoon snapshot in a holiday week; esports boards rotate daily.
- Small real-line samples (CS2 MR12 n=121 / n=50) give wide uncertainty on p6.

