# NFL Passing-Volume DFS Correlation Stacks: Causal OOS Falsification (2019-2026)

Script: research/nfl_passing_volume_dfs_falsification.py
Data: data/spl163/ (compact zstd parquets + summary JSON, ~1.2 MB total)
Cost: $0 live capital, $0 paid APIs, $0 BigQuery.

## Verdict

**NO-GO.** NFL passing-volume stacks do not reproduce the high-frequency shared-script volume edge seen in LoL Creep Score, Dota 2 Last Hits, or Soccer Passes Attempted. At the primary vigged 48.5% leg regime on PrizePicks 6-Flex, the headline 1-game shootout NFL-VOL-1G-O (QB completions MORE + 2 receptions MORE on both teams) returns **+2.6% [-20.2%, +26.3%]**, with beScale = 0.975 (it breaks even after only a 2.5% all-rung haircut). The attempts version NFL-ATT-1G-O is **-8.9%**. The only volume topology with a CI above zero, the spread-oriented asymmetric NFL-*-1G-42, gets most of its apparent edge from residual favorite/underdog bias in the synthetic lines. Once that bias is neutralized, its CI spans zero.

## 1. Live MNF board check (NYG @ DET, Mon Dec 28 2026, snapshot 2:34 PM ET)

PrizePicks NFL (league_id=9), MNF only, 606 projections:

| Stat | Total | Standard | Goblin | Demon | Standard legs |
|---|---:|---:|---:|---:|---|
| Pass Attempts | 14 | 2 | 6 | 6 | Goff 31.5, McCarthy 32 (both two-way) |
| Pass Completions | 14 | 2 | 6 | 6 | Goff 22.5, McCarthy 18.5 (both two-way) |
| Receptions | 57 | 3 | 19 | 35 | Amon-Ra St. Brown 6, Malik Nabers 6, Brock Wright 0.5 (all two-way) |
| Pass Yards | 18 | 2 | 8 | 8 | Goff 257.5, McCarthy 223.5 |
| Receiving Yards | 89 | 13 | 25 | 51 | 11 two-way, 2 over-only (Nabers 74.5, Likely 52.5) |
| Rush Attempts | 26 | 3 | 11 | 12 | Gibbs 20.5, Skattebo 13, McCarthy 2.5 |
| Rec Targets | 9 | 9 | 0 | 0 | 5 two-way, 4 over-only |

Underdog MNF (334 lines):

| Stat | Lines | Both sides 1.0x | Adjusted multipliers |
|---|---:|---:|---|
| Pass Attempts | 2 | 2 | none |
| Passing Completions | 2 | 0 | McCarthy 1.05/0.91, Goff 1.05/0.94 |
| Receptions | 14 | 1 (Brock Wright 0.5) | 13 adjusted (e.g. St. Brown higher 1.09 / lower 0.85) |
| Pass Yards | 2 | 2 | none |
| Receiving Yards | 14 | 13 | 1 (Theo Johnson) |
| Rush Attempts | 7 | 3 | 3 adjusted, 1 one-sided |

Buildability tonight:
- **PrizePicks NFL-VOL-1G-O is not buildable on standard legs.** It needs 2 standard Receptions legs per team. DET has 2 (St. Brown, Brock Wright 0.5) but NYG has only 1 (Nabers). Both QBs have standard Completions and Attempts.
- Underdog has plenty of Receptions lines, but 13 of 14 carry adjusted multipliers, and both Completions lines are adjusted. So the stack cannot be priced at flat 1.0x legs.
- Distinct players: every topology tested uses 6 distinct players. QB Completions / QB Pass Attempts are never combined with another stat of the same QB, and each receiver appears once. PrizePicks allows only one pick per player, so this matters.
- The later Week 17 board (posted early) shows the same pattern: Receptions 23 standard / 54 goblin / 149 demon, Pass Completions 8 / 24 / 27, Pass Attempts 8 / 27 / 29.

## 2. Data and causal design

- nflverse stats_player_week for 2019-2026. 2021-2025 were already cached in data/spl95/. 2019, 2020, and a refreshed 2026 file (through Week 16, 239 games) were downloaded and then compacted. nflverse weekly rosters for 2019-2026 give the pregame candidate pool.
- 4,372 team-games. 4,142 were eligible, and 2,009 games had both teams eligible. After dropping games where a selected player has no stat line (treated as a voided prop), **1,594 games** remain: IS 2019-2021 = 556, OOS 2022-2026 = 1,038 (209 / 209 / 204 / 213 / 178 by season).
- **Causal player selection.** For each team-game, the candidate pool is the players listed ACT on that team's weekly roster. The starting QB is the rostered QB with the highest prior rolling attempts (last 8 appearances). The top pass catchers are the rostered WR/TE/RB/FB with the highest prior rolling targets (at least 3 prior appearances). The lead RB is the one with the highest prior rolling carries. No realized game stat is used. Rostered ACT players with no stat line get a zero appended to their history, so a benched QB's usage decays for future weeks. The selected QB is the realized primary passer in about 90% of team-games.
- Lines: IS-only OLS per leg on the player's rolling stat, team rolling pass volume, opponent rolling attempts allowed, pregame spread, and total. Discrete .5 lines use an IS-only shift.
- Regimes: oos_exact_50, oos_exact_485 (primary), oos_exact_470, and cal_disc_50. Bootstrap: 2,000 draws clustered by (season, week).
- Payouts: PP 6-Flex 25x/2x/0.4x, PP 5-Flex 10x/2x/0.4x, UD 5-Insured 10x/2.5x.

## 3. OOS results, primary 48.5% legs

| Topology | n | ROI | 95% CI | Lift | beTop | beScale | All-rung 0.85x / 0.75x |
|---|---:|---:|---|---:|---:|---:|---|
| NFL-VOL-1G-O (QB Cmp + 2 Rec, both teams MORE) | 1,038 | **+2.6%** | [-20.2%, +26.3%] | 2.31 | 24.13 | 0.975 | -13% / -23% |
| NFL-VOL-1G-U (both teams LESS) | 1,038 | +14.1% | [-14.3%, +46.5%] | 2.60 | 20.81 | 0.876 | -3% / -14% |
| NFL-ATT-1G-O (QB Att + 2 Rec, both MORE) | 1,038 | -8.9% | [-30.1%, +14.8%] | 1.93 | 28.57 | 1.098 | -23% / -32% |
| NFL-ATT-1G-U | 1,038 | -2.2% | [-26.7%, +25.9%] | 2.08 | 25.83 | 1.023 | -17% / -27% |
| NFL-VOL-5P-O PP 5-Flex / UD 5-Ins | 1,038 | -8.3% / -11.1% | spans 0 | 1.80 | 11.72 / 12.31 | 1.090 / 1.125 | neg |
| NFL-VOL-5P-U PP / UD | 1,038 | -2.0% / -3.9% | spans 0 | 2.09 | 10.36 / 10.70 | 1.020 / 1.041 | neg |
| NFL-VOL-1G-42 (dog: QB Cmp + 3 Rec MORE; fav: RB carries MORE + QB Cmp LESS) | 1,038 | +32.5% | [+4.0%, +62.8%] | 2.47 | 16.78 | 0.755 | +13% / -1% |
| NFL-ATT-1G-42 | 1,038 | +40.3% | [+9.5%, +73.3%] | 2.63 | 15.71 | 0.713 | +19% / +5% |
| NFL-VOL-1G-42-REV / ATT reverse | 1,038 | -22.1% / -18.1% | | | | | |
| NFL-VOL-2G-O 3+3, away teams / home teams | 493 | +33.3% / -0.5% | both span 0 | | | 0.750 / 1.005 | |
| NFL-VOL-2G-U, away / home | 493 | +2.9% / +5.1% | span 0 | | | | |
| NFL-ATT-2G-O, away / home | 493 | +13.1% / +2.2% | span 0 | | | | |
| NFL-VOL-4TEAM (4+2 hybrid) | 493 | +12.3% | [-21.5%, +48.3%] | 2.40 | 21.21 | 0.891 | -5% / -16% |
| NFL-ATT-4TEAM | 493 | +5.2% | [-26.4%, +41.6%] | 2.30 | 23.29 | 0.951 | |
| Benchmark NFL-YDS-1G-O (QB Pass Yds + 2 Rec Yds, both MORE) | 1,038 | **+29.6%** | [+0.5%, +62.3%] | 3.05 | 17.50 | 0.772 | +10% / -3% |
| Benchmark NFL-YDS-1G-U | 1,038 | +4.5% | [-16.8%, +28.0%] | 2.23 | 23.45 | 0.957 | |
| Benchmark NFL-YDS-2G-O, away / home | 493 | -1.3% / +28.8% | span 0 | | | | |
| CTRL-6P-O (cross-game shuffled) | 996 | -45.6% | [-60.5%, -29.3%] | 0.93 | 62.87 | 1.839 | |

Other regimes, NFL-VOL-1G-O: +15.5% [-8.3%, +40.4%] at 50%; -7.4% [-29.4%, +16.1%] at 47%; +37.4% [+12.6%, +62.2%] on discrete .5 lines. The discrete result is inflated because OOS discrete MORE rates run about 52-54% on QB and WR1 legs (mean leg hit rate 0.523), so it is not a fair test.

NFL-YDS-1G-O: +53.0% at 50%, +17.3% [-10.3%, +48.3%] at 47%.

### Favorite/underdog line-bias check on the asymmetric stack

The synthetic lines do not fully price game script. OOS, underdog QB attempts go MORE 51.6% of the time and favorite RB carries go MORE 51.1%, against a 48.5% target. Setting the 48.5% thresholds separately within dogs and within favorites gives:

| Stack | Raw (rebuild) | Dog/fav-neutral |
|---|---|---|
| NFL-VOL-1G-42 | +26.4% [+1.6%, +54.5%], beScale 0.791 | **+9.1% [-15.5%, +36.7%]**, beScale 0.917 |
| NFL-ATT-1G-42 | +29.9% [+1.1%, +61.3%], beScale 0.770 | **+17.0% [-11.3%, +49.1%]**, beScale 0.855 |

Real books price the spread into these lines, so the neutral version is the fair estimate. Neither survives.

### Season stability (48.5%)

| Season | VOL-1G-O | VOL-1G-U | ATT-1G-O | YDS-1G-O | VOL-1G-42 | ATT-1G-42 | VOL-4TEAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | +47.3% | +42.3% | -5.5% | +66.6% | -9.4% | -12.2% | +5.4% |
| 2023 | +15.2% | +15.4% | +16.1% | +33.4% | +2.1% | +26.8% | -23.8% |
| 2024 | -32.5% | +17.4% | -31.9% | -3.5% | -2.7% | -18.8% | -43.1% |
| 2025 | -3.6% | -22.6% | -15.7% | +75.4% | +85.7% | +103.9% | +23.9% |
| 2026 | -17.8% | -13.0% | -32.0% | +0.1% | +45.4% | +18.9% | -34.8% |
| IS 2019-2021 | +23.6% | +14.9% | +12.4% | +44.5% | +23.7% | +19.5% | -1.1% |

VOL-1G-O is positive in 2022-2023 and negative in 2024-2026. The asymmetric stacks are negative in 2022 and 2024.

## 4. Why volume fails in the NFL: correlation structure (OOS residuals)

| Pair | Spearman rho | phi (48.5% MORE) |
|---|---:|---:|
| Away QB completions vs away WR1 receptions | +0.419 | +0.279 |
| Away QB completions vs away WR2 / WR3 receptions | +0.337 / +0.350 | +0.259 / +0.263 |
| Home QB completions vs home WR1 / WR2 / WR3 receptions | +0.366 / +0.351 / +0.352 | +0.290 / +0.252 / +0.271 |
| Away QB attempts vs away WR1 receptions | +0.340 | +0.232 |
| Away QB pass yds vs away WR1 rec yds | +0.410 | +0.271 |
| Away WR1 vs away WR2 receptions (same team) | +0.007 | -0.007 |
| Away WR1 vs away WR3 receptions | +0.038 | +0.020 |
| Away QB completions vs home QB completions | -0.063 | -0.096 |
| Away QB attempts vs home QB attempts | -0.070 | -0.065 |
| Away QB pass yds vs home QB pass yds | +0.091 | +0.086 |
| Away QB completions vs home WR1 receptions | +0.036 | -0.011 |
| Home QB completions vs home RB carries | -0.159 | -0.099 |
| QB attempts vs own completions | +0.85 to +0.88 | +0.66 to +0.68 |

Within a team, the QB and his receivers are clearly correlated. But receptions are a split of one team's completions, so teammates' receptions are essentially uncorrelated with each other (rho about 0.01-0.04). And unlike a shared clock or shared round count, the two NFL offenses do not share a volume script: opposing QBs' completions and attempts are slightly negatively correlated (rho about -0.06 to -0.07). The both-teams-MORE shootout therefore only gets the within-team QB-receiver link. Yardage keeps a small positive cross-team link (+0.09), which is why the yardage benchmark beats volume on the same games. Even so, yardage's margin is thin (beScale 0.772) and its CI is barely above zero, consistent with the earlier finding that NFL yardage topologies are not robust.

## 5. Limitations

1. Lines are synthetic IS-fitted expectations, not archived sportsbook lines. Real lines price spread and game script better, which matters most for the asymmetric stack.
2. Selected players with no stat line are treated as voided props and the game is dropped. About 6% of selected QBs have no stat line.
3. Live correlation-adjusted slip multipliers were not observed. This does not change the verdict, because the un-haircut volume ROI is already about zero.
4. 2-game and 4+2 topologies are reported separately for away-team and home-team stacks (493 pairs).

## 6. What is left

NFL passing volume is closed as a DFS correlation lead. The surviving leads are still gated on live signed-in correlation-adjusted multipliers: CS2 CS-ROUND-O, Soccer SOC-PASS-1, CFB T4/T2, and LoL/Dota 2 CS/Last Hits and Assists.
