# Fixed-Payout DFS Pick'em: Breakeven Math and Intra-Game Correlation Falsification

Date: Dec 27, 2026 (ET). Cost: $0 live capital, $0 BigQuery, $0 paid APIs. No orders placed. `src/` untouched.
Script: `research/dfs_pickem_correlation_falsification.py`. Scratch data and `results.json` live in `data/spl95/` (gitignored, not committed).

## Verdict: CONDITIONAL for NFL correlation stacks, NO-GO for NBA, NO-GO for independent-leg mispricing

- **Breakeven is steep.** With independent legs, the PrizePicks 5-pick Flex (10x/2x/0.4x) needs **54.25%** per leg and the 6-pick Flex (25x/2x/0.4x) needs **54.21%**. At fair 50% legs the 5-pick Flex loses **25.0%** and the 6-pick Flex loses **32.8%**.
- **NFL correlation is real and large, and at full base payouts it beats the vig.** On the held-out 2024-2026 seasons, with each leg's line shifted so that leg hits about 50%, a two-team-legal 5-pick stack (QB pass yds, WR1 rec yds, WR1 receptions, WR2 rec yds, opposing QB pass yds) returned **+18.0% [+2.2%, +35.3%]**. The matching 6-pick stack returned **+83.7% [+51.5%, +115.4%]**. Independent slips built the same way lost 9% to 16%.
- **That profit only exists if the app pays the base multiplier.** Underdog says outright that QB over passing yards + WR over receiving "decrease[s] your multiplier". PrizePicks says payouts "may be adjusted" by combination. The 5-pick legal stack breaks even once its 10x top rung is cut to **7.54x**, or once every rung is scaled to **84.7%**. The 6-pick legal stack breaks even at a top rung of **11.00x** instead of 25x, or at **54.4%** of all rungs. Stacks without the same-player WR yards+receptions pair are thinner: they break even at a 6-pick top rung of **14.73x**.
- **Cross-team shootout stacks are weaker, not a loophole.** Opposing-QB over/over correlation is only phi +0.04 to +0.05, and its CI includes 0. The 5-pick shootout at fair legs is +14.6% [-7.8%, +39.7%], which is not significant.
- **NBA: no correlation edge.** Every NBA template at fair legs is negative: the two-team teammate stack is -18.7% on 5 picks and -24.2% on 6 picks. NBA pair correlations are modest (phi +0.10 to +0.18).
- **Independent-leg mispricing is not demonstrated.** We have no historical PrizePicks/Underdog lines, so we cannot measure how often DFS lines differ from sharp lines. Kalshi prop ladders can't stand in for that comparison (see section 5).

So NFL stacking is the only candidate, and it stays unproven until we see the actual discounted multipliers the apps quote on these exact slips. Nothing here justifies live entries.

## 1. Exact breakeven math (independent, identical legs)

Per-leg breakeven `p*` solves E[payout] = 1. "Hold at 50%" is the expected loss per $1 entry when every leg is a coin flip.

| Structure | Payouts (correct legs: multiple) | Breakeven per leg | As American odds | Hold at 50% legs | EV at 53% | EV at 55% |
|---|---|---|---|---|---|---|
| PP 2-pick Power | 2: 3x | 57.74% | -137 | 25.0% | -15.7% | -9.2% |
| PP 3-pick Power | 3: 6x | 55.03% | -122 | 25.0% | -10.7% | -0.2% |
| PP 4-pick Power | 4: 10x | 56.23% | -128 | 37.5% | -21.1% | -8.5% |
| PP 5-pick Power | 5: 20x | 54.93% | -122 | 37.5% | -16.4% | +0.7% |
| PP 6-pick Power | 6: 37.5x | 54.66% | -121 | 41.4% | -16.9% | +3.8% |
| PP 3-pick Flex | 3: 3x, 2: 1x | 57.74% | -137 | 25.0% | -15.7% | -9.2% |
| PP 4-pick Flex | 4: 6x, 3: 1.5x | 55.03% | -122 | 25.0% | -10.7% | -0.2% |
| **PP 5-pick Flex** | 5: 10x, 4: 2x, 3: 0.4x | **54.25%** | -119 | 25.0% | -7.9% | +5.0% |
| **PP 6-pick Flex** | 6: 25x, 5: 2x, 4: 0.4x | **54.21%** | -118 | 32.8% | -10.5% | +7.5% |
| Legacy 3-pick Power | 3: 5x | 58.48% | -141 | 37.5% | -25.6% | -16.8% |
| UD 2-pick Standard | 2: 3.5x | 53.45% | -115 | 12.5% | -1.7% | +5.9% |
| UD 3-pick Standard | 3: 6.5x | 53.58% | -115 | 18.8% | -3.2% | +8.1% |
| UD 4-pick Standard | 4: 12x | 53.73% | -116 | 25.0% | -5.3% | +9.8% |
| UD 5-pick Standard | 5: 20x | 54.93% | -122 | 37.5% | -16.4% | +0.7% |
| UD 6-pick Standard | 6: 35x | 55.29% | -124 | 45.3% | -22.4% | -3.1% |
| UD 4-pick Flex | 4: 6x, 3: 1.4x | 55.59% | -125 | 27.5% | -13.5% | -3.2% |
| UD 5-pick Flex | 5: 10x, 4: 2.5x | 54.75% | -121 | 29.7% | -11.8% | +1.8% |
| UD 6-pick Flex | 6: 25x, 5: 2.6x, 4: 0.25x | 53.82% | -117 | 30.7% | -7.4% | +11.5% |

Sources: PrizePicks help-center "Payouts" page (last updated Dec 10, 2026) for the PP base rates. Underdog help-center "Pick'em Standard & Flex Entry Payouts" (Sep 25, 2026) for the UD base rates. A third-party tracker says Underdog cut the 4-pick Flex 3/4 rung to 1.2x in Nov 2026, which would raise that breakeven to about 54.7%. The slip tests below use the PP 5-pick and 6-pick Flex base payouts. Underdog's 6-pick Flex (53.82%) is the lowest hurdle among the 5-6 leg entries.

## 2. Data and causal line construction

- **NFL:** nflverse weekly player stats, regular season 2021-2026: 1,584 games and 3,168 team-games. The 2021-2024 files are free nflverse-data release downloads. The 2025-2026 files were already on disk.
- **NBA:** ESPN player game logs for 2026-27, already on disk under `data/spl90/`. After dropping DNPs, the usable span is Oct 22 - Dec 26, 2026: 452 games and 902 team-games. It is a short sample.
- **Roles are assigned causally.** NFL QB1 is the QB with the most trailing pass attempts (last 8 games). WR1/WR2 are the WR/TE with the most trailing targets. RB1 is the RB with the most trailing carries. NBA PG is the rotation player (trailing minutes >= 15) with the most trailing assists. SC1/SC2 are the top trailing scorers other than the PG.
- **Lines are causal.** Each leg's line is a half-point number chosen so the player's own prior games (at least 4 in the NFL, at least 5 in the NBA) split as close to 50/50 over/under as possible.
- **The causal lines are not fair in the test period.** Trailing lines lag role changes, so in 2024-26 NFL WR1 receiving yards went over only 43.3% of the time and WR1 receptions 44.6%. NBA overs ran 53-57%. Always taking the over on a trailing line is therefore not a 50% leg.
- **Scenario lines.** For the "each leg hits p" scenarios, each leg type's threshold is shifted so that its over-rate in the evaluation sample is as close to p as the stat's discreteness allows. This is a scenario definition, not a tradable rule. It uses evaluation-sample marginals, but it never uses joint outcomes. Discrete stats can't always hit the target: receptions sit at 44.6% from p=0.50 through p=0.55. The achieved average leg hit rate is reported for every row.
- **Walk-forward split.** NFL slips are evaluated on 2024-2026 (lines are causal throughout). NBA slips are evaluated on the second half of the sample by date. Bootstrap: 2,000 resamples by NFL season-week or NBA game-date.

## 3. Empirical intra-game correlation (binary over/under, causal lines)

phi is the Pearson correlation of the two over/under indicators. The full-sample columns cover NFL 2021-2026 and the full NBA span. Test columns cover NFL 2024-2026 and the NBA second half. 95% CIs are cluster bootstraps.

| Pair | Type | Full n | Full phi [95% CI] | Test n | Test phi [95% CI] | Full: P(both hit) vs independent |
|---|---|---|---|---|---|---|
| NFL QB pass yds O + WR1 rec yds O | same team | 2609 | **+0.151 [+0.112, +0.190]** | 1390 | +0.164 [+0.109, +0.220] | 0.296 vs 0.259 |
| NFL QB pass yds O + WR2 rec yds O | same team | 2616 | +0.143 [+0.105, +0.179] | 1404 | +0.129 [+0.081, +0.176] | 0.292 vs 0.256 |
| NFL QB pass TDs O + WR1 rec yds O | same team | 2609 | +0.072 [+0.037, +0.106] | 1390 | +0.084 [+0.041, +0.128] | 0.256 vs 0.238 |
| NFL WR1 rec yds O + WR1 receptions O | same player | 2808 | **+0.700 [+0.670, +0.728]** | 1447 | +0.713 [+0.669, +0.754] | 0.402 vs 0.227 |
| NFL WR1 rec yds O + WR2 rec yds O | same team | 2618 | -0.014 [-0.053, +0.025] | 1382 | -0.040 [-0.098, +0.015] | 0.216 vs 0.219 |
| NFL QB1 pass yds O + opp QB pass yds O | cross-team shootout | 2608 | +0.044 [-0.013, +0.105] | 1408 | +0.054 [-0.017, +0.129] | 0.310 vs 0.299 |
| NFL WR1 rec yds O + opp WR1 rec yds O | cross-team shootout | 2600 | +0.015 [-0.043, +0.068] | 1360 | +0.012 [-0.072, +0.095] | 0.232 vs 0.229 |
| NFL RB1 rush yds O + QB pass yds O | game script | 2667 | -0.007 [-0.038, +0.027] | 1431 | +0.003 [-0.041, +0.045] | 0.253 vs 0.254 |
| NFL RB1 rush yds U + QB pass yds O | game script, aligned | 2667 | +0.007 [-0.025, +0.037] | 1431 | -0.003 [-0.045, +0.040] | 0.289 vs 0.287 |
| NBA PG ast O + teammate SC1 pts O | same team | 762 | +0.115 [+0.054, +0.174] | 428 | +0.096 [+0.026, +0.165] | 0.320 vs 0.292 |
| NBA PG ast O + teammate SC2 pts O | same team | 757 | +0.081 [+0.019, +0.143] | 427 | +0.052 [-0.021, +0.135] | 0.326 vs 0.306 |
| NBA PG ast O + PG pts O | same player | 767 | +0.063 [-0.005, +0.132] | 431 | +0.027 [-0.064, +0.111] | 0.325 vs 0.309 |
| NBA SC1 pts O + SC1 reb O | same player | 775 | +0.156 [+0.080, +0.228] | 433 | +0.153 [+0.051, +0.259] | 0.308 vs 0.270 |
| NBA SC1 pts O + SC1 ast O | same player | 775 | +0.170 [+0.101, +0.233] | 433 | +0.183 [+0.081, +0.287] | 0.345 vs 0.303 |
| NBA SC1 pts O + SC2 pts O | same team | 763 | -0.015 [-0.087, +0.055] | 429 | -0.005 [-0.107, +0.094] | 0.296 vs 0.300 |
| NBA SC1 pts O + opp SC1 pts O | cross-team pace/OT | 764 | +0.043 [-0.065, +0.149] | 430 | +0.094 [-0.053, +0.249] | 0.293 vs 0.282 |
| NBA PG pts O + opp PG pts O | cross-team pace/OT | 750 | +0.012 [-0.079, +0.102] | 426 | +0.022 [-0.104, +0.140] | 0.323 vs 0.320 |

What the matrix says:
- The dominant NFL dependence is **same-player WR yards + receptions (phi about 0.70)**. When WR1 goes over on yards, receptions also go over 83.8% of the time.
- QB + WR is moderate (about +0.15).
- Game-script RB/QB correlation is **zero** at the over/under level.
- Cross-team shootout correlation is weak and not significant.
- Two WR teammates are slightly negatively correlated, which fits a target-competition effect.
- NBA dependence is modest and concentrated in same-player combos and PG assists with a teammate's points.

## 4. Out-of-sample Flex slip ROI

Payouts are the PrizePicks base Flex rates: 5-pick 10x/2x/0.4x and 6-pick 25x/2x/0.4x. "Indep." is the ROI that independent legs would give at the same achieved average leg hit rate. It separates the correlation effect from marginal drift.

PrizePicks requires picks from at least two teams, so the same-team-only stacks are shown only as diagnostics. The "two-team legal" rows add one opposing-team leg.

### NFL (test seasons 2024-2026)

| Slip template | Scenario | Slips | Avg leg hit | ROI [95% CI] | Indep. ROI | Breakeven top rung | Breakeven scale, all rungs |
|---|---|---|---|---|---|---|---|
| 5: same-team stack + opp QB (two-team legal) | fair ~50% | 1271 | 0.500 | **+18.0% [+2.2, +35.3]** | -25.0% | 7.54x (from 10x) | 0.847 |
| 5: same-team stack + opp QB (two-team legal) | ~55% | 1271 | 0.530 | +40.9% [+23.8, +58.7] | -8.1% | 5.52x | 0.710 |
| 5: same-team stack + opp QB (two-team legal) | raw causal line | 1271 | 0.479 | +7.7% [-6.2, +22.5] | -35.4% | 8.85x | 0.929 |
| 6: same-team stack + opp QB (two-team legal) | fair ~50% | 1271 | 0.503 | **+83.7% [+51.5, +115.4]** | -31.0% | 11.00x (from 25x) | 0.544 |
| 6: same-team stack + opp QB (two-team legal) | ~55% | 1271 | 0.528 | +113.8% [+79.2, +150.7] | -12.5% | 8.75x | 0.468 |
| 6: same-team stack, no same-player pair, + opp WR1 | fair ~50% | 1217 | 0.520 | +44.7% [+11.5, +82.0] | -18.6% | 14.73x | 0.691 |
| 6: same-team stack, no same-player pair, + opp WR1 | ~55% | 1217 | 0.539 | +60.8% [+27.4, +94.6] | -2.9% | 12.25x | 0.622 |
| 5: cross-team shootout | fair ~50% | 1201 | 0.515 | +14.6% [-7.8, +39.7] | -16.6% | 7.89x | 0.873 |
| 5: cross-team shootout | ~55% | 1201 | 0.550 | +40.3% [+17.9, +64.9] | +4.7% | 5.43x | 0.713 |
| 6: cross-team shootout | fair ~50% | 1148 | 0.518 | +49.9% [+0.2, +113.2] | -20.1% | 14.40x | 0.667 |
| 6: 3 games x (QB + WR1) | fair ~50% | 1513 | 0.507 | -6.9% [-32.9, +20.6] | -28.4% | 27.83x | 1.074 |
| 6: 3 games x (WR1 yds + rec), same player | fair ~50% | 1697 | 0.479 | +48.7% [+10.8, +89.3] | -45.3% | 15.05x | 0.673 |
| 5: independent, 5 games | fair ~50% | 1533 | 0.523 | -15.7% [-34.3, +3.8] | -12.1% | 14.71x | 1.186 |
| 6: independent, 6 games | fair ~50% | 1441 | 0.523 | -9.3% [-41.8, +31.6] | -16.2% | 29.17x | 1.102 |
| 5: same-team only (diagnostic, not legal) | fair ~50% | 1330 | 0.488 | +36.0% [+20.3, +52.6] | -31.0% | 6.32x | 0.735 |
| 6: same-team only (diagnostic, not legal) | fair ~50% | 1330 | 0.493 | +123.0% [+89.3, +155.9] | -37.4% | 9.12x | 0.448 |

The 52%, 53% and 54% scenarios fall between the 50% and 55% rows. Full grids are in `data/spl95/results.json`.

### NBA (test: second half of Oct 22 - Dec 26, 2026)

| Slip template | Scenario | Slips | Avg leg hit | ROI [95% CI] | Indep. ROI |
|---|---|---|---|---|---|
| 5: teammate stack + opp SC1 pts (two-team legal) | fair ~50% | 421 | 0.503 | -18.7% [-38.6, +5.1] | -23.6% |
| 5: teammate stack + opp SC1 pts (two-team legal) | ~55% | 421 | 0.550 | +10.7% [-14.0, +37.0] | +4.7% |
| 6: teammate stack + opp SC1 pts (two-team legal) | fair ~50% | 421 | 0.508 | -24.2% [-50.0, +3.4] | -27.7% |
| 6: teammate stack + opp SC1 pts (two-team legal) | ~55% | 421 | 0.547 | -0.5% [-31.2, +32.5] | +4.3% |
| 5: cross-team pace | fair ~50% | 416 | 0.491 | -26.5% [-44.9, -7.7] | -29.7% |
| 6: cross-team pace | fair ~50% | 412 | 0.491 | -48.2% [-75.8, -13.7] | -38.4% |
| 6: 3 games x (PG ast + SC1 pts) | fair ~50% | 974 | 0.528 | +8.5% [-31.4, +53.9] | -12.4% |
| 5: independent, 5 games | fair ~50% | 773 | 0.474 | -42.1% [-65.3, -12.4] | -37.6% |

No NBA template is significantly positive in any scenario. The NBA sample is small, and discrete stats make the 52-55% scenarios collapse onto the same thresholds.

## 5. Correlation-discount stress test

Two nerf models:
- **Top-rung nerf:** only the perfect-slip multiplier is cut (for example, 6-pick 25x becomes 18x or 15x). The lower rungs stay at base.
- **Proportional shift:** every rung is scaled by the same factor. This matches Underdog's "shifted payouts" description.

ROI at reduced top rungs, NFL test period, fair ~50% legs:

| Slip template | Full | Discounted top rungs |
|---|---|---|
| 5: legal stack + opp QB | 10x: +18% [+3, +34] | 9x: +11% [-3, +26]; 8x: +3% [-10, +17]; 7.5x: -0% [-13, +13]; 7x: -4%; 6x: -11% |
| 5: no same-player pair | 10x: +21% [+7, +36] | 9x: +14% [+1, +29]; 8x: +7% [-4, +19]; 7.5x: +3%; 7x: -1% |
| 5: cross-team shootout | 10x: +15% [-6, +41] | 9x: +8%; 8x: +1%; 7.5x: -3% |
| 6: legal stack + opp QB | 25x: +84% [+50, +117] | 22x: +66%; 20x: +54%; 18x: +42% [+18, +67]; 15x: +24% [+4, +44]; 12x: +6% [-12, +20]; 10x: -6% |
| 6: no same-player pair + opp WR1 | 25x: +45% [+12, +81] | 22x: +32% [+3, +64]; 20x: +23% [-5, +51]; 18x: +14% [-10, +40]; 15x: +1% [-20, +20]; 12x: -12% |
| 6: cross-team shootout | 25x: +50% [+3, +119] | 22x: +36% [-8, +89]; 18x: +17%; 15x: +3%; 12x: -11% |
| 6: legal stack + opp QB, ~55% legs | 25x: +114% | 15x: +44% [+21, +65]; 12x: +23% [+4, +41]; 10x: +9% [-7, +25] |

Exact breakeven nerf thresholds (fair legs):
- **5-pick legal stack:** top rung 7.54x, or all rungs at 84.7%.
- **6-pick legal stack:** top rung 11.00x, or all rungs at 54.4%.
- **6-pick stack without the same-player pair:** top rung 14.73x, or all rungs at 69.1%.
- **6-pick cross-team shootout:** top rung 14.40x.

How to read this: the same-player yards+receptions pair carries most of the 6-pick edge. It is also the most obvious correlation an app would price in. Without the same-player pair, a 6-pick stack only survives if the discounted top rung stays above about 15x, and even then the CI includes 0 at 15x-20x. We did **not** observe actual discounted multipliers. Neither app publishes a discount schedule; both compute it per slip.

## 6. Sharp-line hurdle and Kelly

Kalshi settled prop ladders on disk: NFL `data/spl89/` (KXNFLRECYDS/REC/RSHYDS, 32 games) and NBA `data/spl90/` (KXNBAPTS/REB/AST, 34 games). For each player-stat-game, the "main line" is the strike whose pregame mid is closest to 50c.

| Market | Horizon | Player-stat-games | Median abs(mid - 50c) | Share of main lines with favoured side >= 54.25% | Favoured side realized hit | Ladders straddling 50c |
|---|---|---|---|---|---|---|
| NFL props | T-2h | 955 | 4.0c | 49.2% | 55.6% | 80.0% |
| NFL props | T-30m | 964 | 4.0c | 49.4% | 56.5% | 80.9% |
| NBA props | T-2h | 1273 | 8.5c | 77.2% | 58.3% | 90.6% |
| NBA props | T-30m | 1340 | 8.5c | 77.5% | 59.6% | 92.9% |

This does **not** show that DFS legs clear 54.25%. Kalshi strikes are spaced (NBA ladders step by 5 points), so the strike nearest 50c is often 8c away even though 80-93% of ladders have strikes on both sides of 50c. A DFS operator sets its own half-point line near 50/50. The right measurement is historical DFS lines against no-vig sportsbook probabilities for the same player and stat, and we have neither on disk. So the independent-leg mispricing question is **unanswered**, not answered in our favour. Prior work found Kalshi prop mids well calibrated, so beating the 54% hurdle needs a real line discrepancy, not a model edge over the market.

Kelly, using the empirical payout distribution at full base payouts and fair legs:
- NFL 5-pick legal stack: full Kelly 3.4% of bankroll, quarter Kelly 0.85%.
- NFL 6-pick legal stack: full Kelly 5.2%, quarter Kelly 1.3%.
- At the breakeven nerf, Kelly is 0.

These are upper bounds. They assume base payouts, and they are estimated in-sample on the test payouts. Weekly capacity is limited by app entry maximums and by the number of distinct games, about 14-16 NFL games a week. Correlated slips from the same game are also dependent across entries.

## 7. Caveats

- Scenario lines are re-centered on evaluation-sample marginals. Real DFS lines are set by the operator, and the side a bettor picks matters. Stacking all-overs assumes the overs are the chosen side.
- Trailing-median lines are a proxy, not app lines. Correlation measured at app lines could differ somewhat.
- Pushes, DNPs and "reverted" lineups are not modeled. Half-point proxy lines never push. NFL players who did not record a stat row are treated as absent.
- Payouts change often. The tables use the base rates published as of the cited dates.
- The NBA sample covers about two months of one season.

## 8. What remains

1. **Live payout-discount capture (decisive, $0 if done by hand or from public pages):** record the quoted multipliers for specific NFL slips on PrizePicks and Underdog: QB+WR1 yards, WR1 yards+receptions, two-team stacks with an opposing QB, and cross-team shootouts. Compare each quote with the breakeven thresholds above: 7.54x on the 5-pick top rung, 11.0x on the 6-pick top rung with the same-player pair, and 14.7x without it. This needs no entry and no capital.
2. Historical DFS line archive vs no-vig sportsbook props, to measure independent-leg mispricing against the 54.25% hurdle. This needs a data source we don't have.
3. More NBA seasons, if the NBA question is worth revisiting. Current evidence is negative.

## Capital and cost

$0 live capital staked, $0 BigQuery, $0 paid APIs. Data came from files already on disk plus four free nflverse GitHub release downloads (2021-2024 weekly stats).
