# Afternoon 4-Hour CLV and DFS Stale-Line Latency Audit

**Date:** Monday, December 28, 2026. Morning baseline from `data/spl147/` (10:02:47 AM, 10:07:26 AM, 10:12:06 AM ET). Afternoon snapshots: `T_pm0` started **1:45:59 PM ET** and `T_pm1` started **1:57:58 PM ET** (12.0 minutes later). Each paced snapshot took about 2 minutes.
**Slate:** NBA (4 games), NFL MNF (NYG @ DET), NHL (7 games).
**Cost & footprint:** $0 live capital, $0 paid APIs, $0 BigQuery. Read-only public unauthenticated GETs, paced at >= 1.05 s between requests. `data/spl160/` is 208 KB (two snapshots plus summary), gitignored. `src/` untouched.
**Script:** `research/afternoon_clv_and_dfs_stale_line_audit.py` (imports the fetch, normalization, devig and +EV logic of `research/soft_book_player_prop_ev_audit.py`; the file named in the brief, `research/live_player_prop_ev_audit.py`, does not exist).

All feeds returned HTTP 200 at both afternoon snapshots: Pinnacle guest API, FanDuel NJ, BetRivers/Kambi PA, Bovada, PrizePicks partner API, Underdog v1. Pinnacle props: 585 (NBA 138, NFL 51, NHL 396) at both afternoon snapshots vs 575 at 10:12 AM ET.

Morning reference for "the 8 morning legs" is the 10:12 AM ET snapshot (T2), which is the snapshot the morning report tabulated. The 10:02 AM ET snapshot (T0, 7 legs) is scored as a sensitivity check.

---

## Verdict: NO-GO on morning +EV persistence as a CLV signal, and NO-GO on stale DFS standard legs as a standalone edge

1. **None of the 8 morning >= +2% EV soft-book legs gained CLV by 1:46 PM ET.** Pinnacle's devigged fair probability of the bet side was unchanged on 4 legs and moved *toward* the soft book on 4 legs (5 of 8 by 1:58 PM ET). Mean CLV was **-0.19 probability points** at `T_pm0` and **-0.22** at `T_pm1`. The morning prices themselves were still positive vs the afternoon Pinnacle fair on all 8 (mean +4.01% -> +3.63%), but that is because Pinnacle barely moved, not because the market confirmed the morning edge. Meanwhile the soft books cut 5 of the 8 prices, so only **2 of 8** were still >= +2% EV at the price actually posted in the afternoon.
2. **3 of the 4 morning PrizePicks > 54.34% standard legs were no longer standard by the afternoon** (Lucas Raymond SOG 2.5 -> demon; Nikita Kucherov and Leon Draisaitl assists 0.5 -> goblin). The one that stayed standard (Jahmyr Gibbs receptions 4.5 under) slipped from 54.58% to 54.52%.
3. **Afternoon liquidity tightened Pinnacle only on NFL MNF** (mean hold 6.32% -> 5.37%; 6.33% -> 5.37% on the 39 NFL props quoted both times). NBA (6.51% -> 6.52%) and NHL (6.69% -> 6.66%) did not tighten. Soft-book >= +2% EV sides roughly doubled, **8/1,162 (0.69%) -> 17/1,166 (1.46%)**, still overwhelmingly Bovada.
4. **DFS boards lag, but the lag rarely creates a +EV standard leg.** Of 101 player-stats where Pinnacle or FanDuel moved >= 0.5 points or >= 3.0% fair probability between 10:12 AM and 1:46 PM ET, PrizePicks standard stayed on the same line in **48** cases and Underdog standard in **28**. Only **3** stale PrizePicks legs and **1** stale Underdog leg cleared 54.34% vs afternoon Pinnacle, all by <= 0.4 points, and the other books did not agree with Pinnacle on those legs. In the 12-minute window, 0 stale legs cleared.
5. **Best afternoon uncorrelated PrizePicks Flex slips are thin:** one leg per game, 5-pick **+1.81%** (`T_pm0`) / **+2.32%** (`T_pm1`), 6-pick **+1.82%** / **+2.30%**. Allowing same-game legs raises this to +3.30% / +4.52% (`T_pm0`) and +3.72% / +5.13% (`T_pm1`), but those slips pair teammates and are not independent. Underdog is negative everywhere (-4.2% to -7.3%).

---

## A. 4-Hour CLV on Morning +EV Legs

CLV is measured as the change in Pinnacle's worst-case (minimum of multiplicative, power, Shin) devigged probability of the bet side, morning -> afternoon, at the same line. "Morning-price EV vs afternoon fair" applies the morning posted odds to the afternoon Pinnacle fair probability. "Afternoon soft EV" applies the price the soft book posted in the afternoon.

### Soft-book legs from 10:12 AM ET (8 legs: 6 Bovada, 1 FanDuel, 1 BetRivers)

| Book | Sport | Player | Stat | Line | Side | Morning odds | Morning EV | Pin fair AM -> 1:46 PM | CLV (pts) | Morning price EV vs 1:46 PM fair | Soft odds at 1:46 PM | Afternoon soft EV | Verdict |
|---|---|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|---|
| Bovada | NHL | Rasmus Dahlin | shots_on_goal | 2.5 | over | +135 | +7.27% | 45.65% -> 45.65% | 0.00 | +7.27% | +135 | +7.27% | unchanged |
| FanDuel | NBA | Charles Bassey | points | 11.5 | over | +100 | +6.45% | 53.23% -> 53.02% | -0.21 | +6.04% | -122 | -3.52% | Pin moved toward soft |
| Bovada | NBA | RJ Barrett | assists | 4.5 | over | +125 | +3.74% | 46.11% -> 46.11% | 0.00 | +3.74% | +110 | -3.17% | unchanged (Pin -0.22 at 1:58 PM) |
| Bovada (alt) | NBA | Meleek Thomas | points | 8.5 | over | +110 | +3.59% | 49.33% -> 49.33% | 0.00 | +3.59% | -110 | -5.83% | unchanged |
| BetRivers | NBA | Collin Murray-Boyles | assists | 2.5 | over | +104 | +3.24% | 50.61% -> 50.61% | 0.00 | +3.24% | -113 | -4.61% | unchanged |
| Bovada | NHL | Joel Eriksson Ek | shots_on_goal | 2.5 | under | +110 | +3.10% | 49.10% -> 48.32% | -0.78 | +1.48% | +110 | +1.48% | Pin moved toward soft |
| Bovada | NBA | Jamal Murray | points | 26.5 | under | -110 | +2.69% | 53.79% -> 53.51% | -0.28 | +2.16% | -125 | -3.68% | Pin moved toward soft |
| Bovada | NFL | Cam Skattebo | rush_att | 12.5 | over | -115 | +2.04% | 54.58% -> 54.32% | -0.26 | +1.56% | -110 | +3.70% | Pin moved toward soft |

- **Gained CLV: 0/8.** Unchanged: 4/8 at 1:46 PM, 3/8 at 1:58 PM. Pinnacle moved toward the soft book: 4/8 at 1:46 PM, 5/8 at 1:58 PM.
- Mean morning EV **+4.01%**; mean morning-price EV vs afternoon Pinnacle fair **+3.63%** (1:46 PM) and **+3.57%** (1:58 PM). 6/8 morning prices were still >= +2% vs the afternoon fair, 8/8 still > 0%.
- At the afternoon posted soft price, only **2/8** were still >= +2%: Dahlin (+7.27%, Bovada never moved) and Skattebo (+3.70%, Bovada actually improved -115 -> -110). Bassey, Barrett, Thomas, Murray-Boyles and Jamal Murray were cut to negative EV.
- Sensitivity, 10:02 AM ET T0 legs (7): 0 gained CLV, 5 moved toward soft by 1:46 PM (6 by 1:58 PM). Mean CLV **-0.79 pts**; mean morning-price EV +4.24% -> +2.56%. Tage Thompson SOG 3.5 over fell from +3.16% to **-2.48%**, and Brady Tkachuk SOG 3.5 over from +3.90% to +0.31%. Both were the legs where Pinnacle had already moved toward Bovada within the morning window.

**Read:** The morning +EV legs did not gain CLV. Where Pinnacle moved at all, it moved toward the soft price, which matches the morning report's warning that early Pinnacle prop openers are noisy. The apparent morning edge mostly survived on paper only because Pinnacle did not move, while the soft books removed most of the prices.

### PrizePicks standard legs > 54.34% at 10:12 AM ET (4 legs)

| Sport | Player | Stat | Line | Side | Morning p_worst | 1:46 PM p_worst | CLV (pts) | PrizePicks tier at 1:46 PM / 1:58 PM |
|---|---|---|---:|---|---:|---:|---:|---|
| NHL | Lucas Raymond | shots_on_goal | 2.5 | under | 55.41% | 55.92% | +0.51 | demon / demon |
| NHL | Nikita Kucherov | assists | 0.5 | over | 54.85% | 54.85% | 0.00 | goblin / goblin |
| NHL | Leon Draisaitl | assists | 0.5 | over | 54.58% | 54.85% | +0.27 | goblin / goblin |
| NFL | Jahmyr Gibbs | receptions | 4.5 | under | 54.58% | 54.52% | -0.06 | standard / standard |

Two legs gained a little CLV on Pinnacle, but PrizePicks had already reclassified them to demon/goblin, so they were no longer playable as standard 1.0x legs. Kucherov was reclassified to goblin with no Pinnacle move. Only Gibbs stayed standard, and it lost 0.06 pts.

---

## B. Afternoon +EV Count and Hold Structure

### Pinnacle hold

| Snapshot | Pinnacle props | All | NBA | NFL | NHL |
|---|---:|---:|---:|---:|---:|
| 10:12 AM ET | 575 | 6.62% | 6.51% (138) | 6.32% (41) | 6.69% (396) |
| 1:46 PM ET | 585 | 6.51% | 6.52% (138) | **5.37%** (51) | 6.66% (396) |
| 1:58 PM ET | 585 | 6.51% | 6.52% (138) | **5.37%** (51) | 6.65% (396) |

Soft-book holds were flat: FanDuel NBA 6.50%, NFL 6.00%, NHL 6.27%; BetRivers NBA 7.02%, NFL 6.63%; Bovada main 6.18%-6.37%.

### Soft books vs Pinnacle (worst-case devig)

| Snapshot | Matched sides | > 0% | >= +2% | >= +5% | Bovada main / alt >= +2% | FanDuel >= +2% | BetRivers >= +2% |
|---|---:|---:|---:|---:|---|---:|---:|
| 10:12 AM ET | 1,162 | 23 | 8 (0.69%) | 2 | 5 / 1 | 1 | 1 |
| 1:46 PM ET | 1,166 | 41 | **17 (1.46%)** | 2 | 8 / 3 | 3 | 3 |
| 1:58 PM ET | 1,168 | 41 | **17 (1.46%)** | 3 | 8 / 3 | 3 | 3 |

By sport at 1:46 PM ET: NBA 9/686, NFL 3/98, NHL 5/382 >= +2%. Top afternoon legs at 1:46 PM: Bovada Dahlin SOG 2.5 over +7.27%, Bovada Evan Mobley threes 1.5 under +5.13%, Bovada Derrick White points 14.5 over +4.87%, Bovada Sam Bennett SOG 1.5 over +4.04%, BetRivers Charles Bassey points 11.5 over +4.00%. At 1:58 PM Bovada Jarrett Allen points 10.5 under (alt) reached +6.05%.

### DFS standard legs vs Pinnacle

| Venue | Snapshot | Standard legs | Matched to Pinnacle | > 54.34% | By sport | Max p_worst |
|---|---|---:|---:|---:|---|---:|
| PrizePicks | 10:12 AM ET | 558 | 146 | 4 | NHL 3, NFL 1 | 55.41% |
| PrizePicks | 1:46 PM ET | 659 | 137 | **6** | NHL 2, NBA 2, NFL 2 | 55.30% |
| PrizePicks | 1:58 PM ET | 680 | 137 | **7** | NHL 2, NBA 3, NFL 2 | 55.11% |
| Underdog | 10:12 AM ET | 253 | 98 | 0 | - | 53.79% |
| Underdog | 1:46 PM ET | 389 | 85 | **1** | NFL 1 | 54.71% |
| Underdog | 1:58 PM ET | 391 | 85 | **1** | NFL 1 | 54.64% |

PrizePicks clears at 1:46 PM: Brayden Point points 0.5 over 55.30% (Pinnacle only), Shayne Gostisbehere SOG 1.5 over 54.77%, J.J. McCarthy pass yds 223.5 over 54.71%, Jahmyr Gibbs receptions 4.5 under 54.52%, Payton Pritchard points 14.5 under 54.46%, Nikola Jokic threes 1.5 under 54.38%. At 1:58 PM, LaMelo Ball points 21.5 under 55.11% was added: PrizePicks had moved that standard line to 20.5 by 1:46 PM and moved it back to 21.5 by 1:58 PM, while Pinnacle stayed at 21.5. Underdog's only clear at both afternoon snapshots is McCarthy pass yds 223.5 over.

The raw PrizePicks/Underdog standard counts rose partly because both DFS feeds carry later NFL slates (Dec 31 - Jan 4); those legs do not match today's Pinnacle props. PrizePicks also labels some derivative NFL stats as standard ("Rush Yards in First 5 Attempts", "Rush Yards Per Carry", "Yards on First Reception", "Consecutive Pass Completions", "Completions in First 10 Pass Attempts"), and the shared normalizer maps them onto full-game stats. None of those derivative lines matched a Pinnacle line exactly, and the stale-line classifier picks the standard line closest to the sharp main line.

---

## C. Direct DFS Stale-Line Lag

A sharp move is a Pinnacle or FanDuel change of >= 0.5 line points, or >= 3.0% devigged fair probability at the same line, on the same player-stat. A DFS leg is **stale** if it was standard at the start and the same standard line was still posted at the end. Direction is scored by which side the sharp market moved toward.

### 10:12 AM ET -> 1:46 PM ET (101 sharp-moved player-stats: NBA 70, NFL 19, NHL 12; Pinnacle moved on 36, FanDuel on 78)

| Venue | Stale (same standard line) | Moved with sharp | Moved against sharp | Moved, sharp books disagreed | Retiered to non-standard | Not standard at start | Not listed at start |
|---|---:|---:|---:|---:|---:|---:|---:|
| PrizePicks | **48** | 21 | 9 | 4 | 6 | 13 | 0 |
| Underdog | **28** | 9 | 1 | 3 | 11 | 39 | 10 |

| Venue | Stale legs | Of which Pinnacle moved | Priced at exact line by afternoon Pinnacle | Mean Pinnacle p_worst of stale legs | Stale legs > 54.34% |
|---|---:|---:|---:|---:|---:|
| PrizePicks | 48 | 17 | 18 | 52.21% | **3** |
| Underdog | 28 | 7 | 10 | 51.85% | **1** |

Stale legs that cleared 54.34% vs afternoon Pinnacle:

| Venue | Player | Stat | Line | Side | Morning Pinnacle p | Afternoon Pinnacle | Afternoon p_worst | FanDuel | BetRivers | Bovada |
|---|---|---|---:|---|---:|---|---:|---:|---:|---:|
| PrizePicks | Nikola Jokic | threes | 1.5 | under | 50.61% | 105/-139 | 54.38% | 51.92% | - | 54.08% |
| PrizePicks | Payton Pritchard | points | 14.5 | under | 50.61% | 105/-140 | 54.46% | 53.23% | 50.40% | 52.03% |
| PrizePicks + Underdog | J.J. McCarthy | pass_yds | 223.5 | over | 50.20% | -137/109 | 54.71% | 50.00% | - | - |

All three clears are Pinnacle-driven moves that FanDuel, BetRivers and Bovada did not follow (McCarthy: FanDuel stayed -113/-113). They clear by only 0.04-0.37 points, inside normal book disagreement. Other stale legs where Pinnacle moved did not become +EV: Derrick White points 14.5 over reached 53.71%, J.J. McCarthy pass attempts 31.5 over 52.93%, and Derik Queen points 8.5 under fell from 53.79% to 50.61%.

PrizePicks did follow sharp moves on 21 player-stats, and Underdog on 9. Underdog also converted 11 standard legs to variable multipliers on moved markets.

### 1:46 PM ET -> 1:58 PM ET (12 sharp-moved player-stats: NBA 10, NFL 1, NHL 1; Pinnacle 3, FanDuel 9)

| Venue | Stale | Moved with sharp | Not standard at start | Not listed at start | Stale legs > 54.34% |
|---|---:|---:|---:|---:|---:|
| PrizePicks | **10** | 0 | 2 | 0 | **0** |
| Underdog | **4** | 1 | 4 | 3 | **0** |

Only 2 of the 10 stale PrizePicks legs had Pinnacle move; the only one priced by Pinnacle (Paul George points 18.5 over) was 51.01%. No stale leg cleared in the 12-minute window.

**Read:** DFS standard lines frequently do not move when sportsbooks move (about half of PrizePicks standard legs on moved markets stayed put over ~3.5 hours). But most of that staleness sits on combo markets or on FanDuel-only moves, and the stale legs that Pinnacle prices average about 52%, below the 54.34% Flex hurdle. The few clears are Pinnacle outliers that the rest of the market did not confirm.

---

## D. Afternoon Flex Portfolio EV (standard 1.0x legs vs Pinnacle)

Exact expected ROI under independence, using the Poisson-binomial distribution of heterogeneous leg probabilities. Payouts: 5-pick Flex 10x / 2x / 0.4x; 6-pick Flex 25x / 2x / 0.4x (the same tables the morning audit applied to both venues). "Uncorrelated" = at most one leg per game. Probabilities are worst-case Pinnacle devig.

| Venue | Snapshot | Matched standard legs | > 54.34% | 5-Flex, one per game | 6-Flex, one per game | 5-Flex, one per player | 6-Flex, one per player |
|---|---|---:|---:|---:|---:|---:|---:|
| PrizePicks | 10:12 AM ET | 146 | 4 | +3.10% | +3.33% | +3.10% | +3.42% |
| PrizePicks | 1:46 PM ET | 137 | 6 | **+1.81%** | **+1.82%** | +3.30% | +4.52% |
| PrizePicks | 1:58 PM ET | 137 | 7 | **+2.32%** | **+2.30%** | +3.72% | +5.13% |
| Underdog | 10:12 AM ET | 98 | 0 | -5.46% | -8.51% | - | - |
| Underdog | 1:46 PM ET | 85 | 1 | **-4.20%** | **-6.57%** | -4.20% | -6.57% |
| Underdog | 1:58 PM ET | 85 | 1 | **-4.81%** | **-7.26%** | -4.18% | -6.55% |

Best uncorrelated PrizePicks slips:

- 1:46 PM, 5-pick (+1.81%): Brayden Point points 0.5 over 55.30%, J.J. McCarthy pass yds 223.5 over 54.71%, Payton Pritchard points 14.5 under 54.46%, Nikola Jokic threes 1.5 under 54.38%, Immanuel Quickley rebounds 3.5 over 53.79%.
- 1:46 PM, 6-pick (+1.82%): the same five plus Jordan Goodwin threes 1.5 over 53.79%.
- 1:58 PM, 5-pick (+2.32%): LaMelo Ball points 21.5 under 55.11%, Brayden Point points 0.5 over 55.04%, J.J. McCarthy pass yds 223.5 over 54.64%, Payton Pritchard points 14.5 under 54.46%, Jordan Goodwin threes 1.5 over 53.79%.
- 1:58 PM, 6-pick (+2.30%): the same five plus Yves Missi points 5.5 under 53.71%.

The one-per-player slips add a teammate from the same game (Gostisbehere with Point at 1:46 PM; Gostisbehere with Point and Gibbs with McCarthy at 1:58 PM). Their +3.3% to +5.1% assumes independence that same-game legs do not have.

---

## Limits

1. This is one slate and one afternoon. CLV here is measured against Pinnacle about 3.5 hours after the morning snapshot, not against the closing line before tipoff/kickoff.
2. Pinnacle player-prop hold is 5.4%-6.7%, and books disagree by 2-5 points on several of the flagged legs, so a 0.1-0.4 point clear of 54.34% is not distinguishable from noise.
3. DFS correlation-adjusted slip multipliers are still unobserved; the Flex EV above assumes independent legs and the standard payout tables.
4. Underdog Flex EV uses the PrizePicks Flex payout tables for comparability with the morning audit; Underdog's own insured payouts may differ.

