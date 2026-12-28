# Underdog Adjusted-Multiplier Leg Audit (NFL MNF, NBA, NHL, Dec 28, 2026)

Script: research/underdog_adjusted_multiplier_audit.py
Snapshot: data/spl165/snapshot_live.json.gz (not committed). Public, unauthenticated GETs, paced.
Capital: $0 live. $0 paid APIs. $0 BigQuery.

## Verdict: NO-GO

Underdog does not give away edge on adjusted-multiplier legs. It charges more for them. Across 1,282 two-sided lines on tonight's board, the internal hold implied by Underdog's own multipliers averages **9.86%** on standard 1.0x/1.0x lines and **16.70%** on lines where at least one side is adjusted (5-pick Standard basis). Against de-vigged sharp sportsbook prices at the exact same line, every multiplier bucket, every sport, and every discrete stat has a negative mean leg EV. No sharp-matched leg reaches 0% EV on a 5-pick Standard basis. The best 5-pick slips are negative. The only positive slip is a 3-pick Standard at **+4.96%**. It rests on three legs that only FanDuel prices, and Bovada prices all three lower. With Bovada folded into the consensus, the best 3-pick Standard is only **+1.20%**, and it uses a different set of legs. If the slip is restricted to legs where at least two sharp books agree within 3 points, the best 3-pick is **-0.77%**.

## 1. Snapshot

| Source | Time (ET) | Result |
| --- | --- | --- |
| Underdog /v1/over_under_lines (start) | 2:45:09 PM | HTTP 200 |
| Pinnacle guest API | by 2:45:13 PM | NBA 138, NFL 51, NHL 405 props |
| FanDuel NJ | by 2:45:15 PM | NBA 331, NFL 31, NHL 79 |
| BetRivers (Kambi) | by 2:45:17 PM | NBA 184, NFL 26, NHL 0 two-way |
| Bovada | by 2:45:18 PM | NBA 1,220 (incl. alternates), NFL 89, NHL 85 |
| Underdog (end) | 2:45:18 PM | HTTP 200. 0 of 2,989 NFL/NBA/NHL lines changed multiplier or line during the pull |

The whole pull took 9.5 s.

Tonight's Underdog board: 1,870 lines and 3,152 active options. By sport, that is NFL NYG @ DET 334 lines, NBA 585 lines across 4 games, and NHL 951 lines across 6 games. 1,282 lines are two-sided and 588 are higher-only (mostly Anytime/First TD or Goal, Double-Double, Steals, and similar). **2,329 of 3,152 options (73.9%) carry an adjusted multiplier.** Receptions: 26 of 28 options are adjusted. Completions: 4 of 4.

Underdog sets has_alternates=true on 1,108 of tonight's lines, but the public endpoint returns only one stat_value per player/stat (maximum distinct lines per player/stat = 1). So the alternate ladder itself is not public. What is public is the adjusted multiplier on the posted line, and that is what this audit prices. Every sharp-matched Underdog line equals the book's main line, so no matched leg is an off-main alternate.

BetRivers/Kambi NHL player props are one-sided "Yes" milestone offers ("Player's shots on goal", "Player to score at least 1 points"), so they cannot be de-vigged. NHL sharp references are therefore Pinnacle and FanDuel, with Bovada as a cross-check.

## 2. How the payout multiplier works (from the payload)

Each Underdog option carries four prices: payout_multiplier (M), a top-level decimal_price/american_price, and odds.fantasy.{decimal, american, probability}.

- **M tracks Underdog's own probability.** Median M x odds.fantasy.probability = **0.500** in every bucket. Underdog sets M so that each leg contributes about half a "unit" of probability-weighted multiplier.
- **odds.fantasy.decimal is the per-leg payout factor.** All 823 standard M=1.0 options have fantasy decimal **1.87** and fantasy probability 50. And 1.87^2 = 3.497, 1.87^3 = 6.539, 1.87^4 = 12.23. Those match the current published Standard ladder of **3.5x / 6.5x / 12x** for 2, 3 and 4 picks. The 5-pick pays 20x, below 1.87^5 = 22.87, so the 5-pick carries extra hold.
- **The brief's 3x / 6x / 10x ladder is out of date.** Underdog raised 2-pick and 3-pick Standard payouts to 3.5x and 6.5x in February 2026. The 3x/6x/10x sequence belongs to Streaks. Both ladders are reported below.
- **The top-level decimal_price is not the pick'em price.** It varies from 1.82 to 2.00 across M=1.0 options and differs between the two sides of a standard line (for example -105 / -118 with both multipliers at 1.0). It behaves like an underlying market quote.
- fantasy decimal / M drifts with M: 1.90 for deep discounts, 1.87 at standard, and 1.78 for heavy boosts. So M is a slightly rounded relative scaler. The audit uses the brief's rule, payout = B_K x product(M_i), which is exact for standard legs and close for adjusted legs.

Per-leg breakeven at M = 1.0: 2-pick 3.5x gives 53.45%, 3-pick 6.5x gives 53.58%, 5-pick 20x gives 54.93%. On the legacy 3-pick 6x it is 55.03%.

Leg EV contribution = p_fair x M x B_K^(1/K) - 1. Single-line synthetic hold = 1/(M_high x B^(1/K)) + 1/(M_low x B^(1/K)) - 1.

Flex: Underdog's help pages say a losing selection's multiplier is not applied, and that the 1-loss Flex payout "could be different depending on the multiplier of the loss". The primary 5-pick Flex calculation (10x / 2.5x) therefore drops the losing leg's multiplier on the 4/5 tier and enumerates all 32 outcomes exactly. The version that keeps every multiplier is reported as a sensitivity.

## 3. Internal hold from Underdog's own multipliers (all two-sided lines, matched or not)

| Group | Lines | Mean hold, 5-pick basis | Mean hold, 3-pick 6.5x basis |
| --- | --- | --- | --- |
| All two-sided | 1,282 | 14.57% (median 13.28%) | 11.77% |
| Standard 1.0x / 1.0x | 399 | 9.86% | 7.17% |
| At least one adjusted side | 883 | **16.70%** | **13.85%** |
| NFL | 217 | 13.46% | 10.68% |
| NBA | 470 | 12.18% | 9.44% |
| NHL | 595 | 16.86% | 14.00% |

Underdog's own displayed probabilities on the two sides of a line sum to 1.043 on average. The top-level decimal prices imply only a 4.78% hold, so the extra margin sits in the pick'em multiplier, not in the market quote.

## 4. True edge against sharp books, by multiplier bucket

Reference: median over Pinnacle, FanDuel and BetRivers of the median of the multiplicative, power and Shin de-vigged probabilities, at the exact (player, stat, line). Only quotes with hold <= 8% are used; every captured book quote met that. 1,205 legs matched a sharp book: 733 on one sharp book, 318 on two, 154 on three. Another 100 legs matched only Bovada (mean 5-pick leg EV -10.42%, 0 above 0).

| Bucket | Legs | Sharp-matched | Mean M | Mean internal hold (5-pick) | Mean leg EV, 5-pick | Mean leg EV, 3-pick 6.5x | Mean leg EV, 2-pick 3.5x | Legs > 0 (5-pick / 3-pick) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Deep discount M <= 0.80 | 415 | 108 | 0.717 | 20.42% | -11.58% | -9.36% | -9.14% | 0 / 0 |
| Mild discount 0.80 < M < 0.98 | 545 | 313 | 0.876 | 13.69% | -12.26% | -10.06% | -9.84% | 0 / 0 |
| Standard 0.98 <= M <= 1.02 | 829 | 354 | 1.000 | 9.86% | **-8.97%** | **-6.69%** | -6.46% | 0 / 2 |
| Mild boost 1.02 < M <= 1.25 | 743 | 393 | 1.097 | 15.69% | -14.44% | -12.29% | -12.07% | 0 / 4 |
| Heavy boost M > 1.25 | 620 | 37 | 4.975 | 20.35% | **-27.25%** | -25.42% | -25.24% | 0 / 0 |
| All | 3,152 | 1,205 | | 14.57% | -12.40% | -10.20% | | 0 / 6 |

Standard legs are the least bad bucket. Every adjusted bucket is worse, and the further M sits from 1.0 the worse it gets, on both the discount side and the boost side. The earlier standard-leg audits (41b3655, 6832025) found -4.2% to -7.3% EV. The -6.69% here on the 3-pick basis is consistent with that.

By sport (5-pick / 3-pick mean leg EV): NFL -11.97% / -9.77% (87 matched), NBA -10.86% / -8.62% (603), NHL -14.28% / -12.13% (515).
By side: Higher -13.08% / -10.90%, Lower -11.71% / -9.49% (5-pick / 3-pick).

Leg EV quantiles, 5-pick basis: min -36.44%, p5 -25.55%, median -11.33%, p95 -5.33%, max -0.50%. On the 3-pick basis: median -9.10%, max +1.99%.

### Discrete and volume stats (mean leg EV, 5-pick / 3-pick; sharp-matched legs)

| Stat | Matched | All buckets | Notes |
| --- | --- | --- | --- |
| NFL Receptions | 18 | -12.79% / -10.60% | deep discount -13.66%, mild discount -12.14%, mild boost -13.27% |
| NFL Passing Completions | 4 | -10.22% / -7.97% | |
| NBA 3-Pointers Made | 72 | -13.15% / -10.97% | mild boost -15.86%, heavy boost -24.67% |
| NBA Assists | 64 | -13.46% / -11.28% | mild boost -15.45% |
| NBA Rebounds | 99 | -11.84% / -9.62% | |
| NBA Pts + Rebs + Asts | 74 | -9.22% / -6.94% | |
| NBA Points | 102 | -9.98% / -7.72% | |
| NHL Shots on Goal | 162 | -12.57% / -10.37% | mild boost -15.01% |
| NHL Points | 173 | -14.29% / -12.14% | mild boost -17.63% |
| NHL Assists | 164 | -16.42% / -14.32% | mild boost -18.76%, heavy boost -29.82% |
| NFL Anytime TD | 13 | -19.45% / -17.42% | |

No stat clears 0% in any bucket.

### Underdog's own probability vs sharp

Underdog's displayed probability averages **1.84 points above** the sharp fair probability on matched legs. By bucket the gap is +2.03 (deep discount), +2.13 (mild discount), 0.00 (standard), +2.73 (mild boost) and **+6.82 (heavy boost)**. So on adjusted legs Underdog's multiplier is set off a probability that is shaded against the bettor, most heavily on longshot boosts. That is the mechanism behind the higher hold.

## 5. Positive legs and the stale vs mispriced check

Six sharp-matched legs are above 0% on the 3-pick 6.5x basis. None is above 0% on the 5-pick basis.

| Leg | M | Sharp p_fair | Books (de-vigged side prob) | EV 3-pick | EV 3-pick, consensus incl. Bovada | EV 5-pick |
| --- | --- | --- | --- | --- | --- | --- |
| NBA Jordan Goodwin Reb+Ast higher 6.5 | 1.05 | 52.05% | FanDuel 52.05, Bovada 48.92 | +1.99% | -1.07% | -0.50% |
| NBA Derik Queen Pts+Ast higher 10.5 | 1.05 | 52.05% | FanDuel 52.05, Bovada 50.00 | +1.99% | -0.01% | -0.50% |
| NBA Jamal Murray Reb+Ast higher 9.5 | 1.00 | 54.06% | FanDuel 54.06, Bovada 50.00 | +0.89% | -2.90% | -1.58% |
| NHL Ilya Protas SOG higher 1.5 | 1.09 | 49.57% | Pinnacle 49.57, Bovada 44.22 | +0.83% | -4.61% | -1.64% |
| NHL Tom Wilson SOG higher 1.5 | 1.05 | 51.42% | Pinnacle 51.08, FanDuel 51.75, Bovada 48.92 | +0.75% | +0.10% | -1.71% |
| NBA Jamal Murray PRA higher 35.5 | 1.00 | 53.81% | BetRivers 53.81, Bovada 51.08 | +0.43% | -2.12% | -2.03% |

Five of the six are priced by only one sharp book, and in every case Bovada sits 1.4 to 5.4 points lower. The one leg with two agreeing sharp books, Tom Wilson SOG, is +0.75% on the 3-pick basis and negative on the 5-pick basis. Across the board, 396 of the 472 legs priced by two or more sharp books agree within 3 points. These positives look like single-book disagreement, not stale Underdog lines. Underdog's board did not move at all between the start and end pulls.

## 6. Best uncorrelated slips (distinct players, distinct games; exact enumeration)

| Slip | Sharp consensus | Worst of 3 de-vig methods | Consensus incl. Bovada | >= 2 sharp books agree |
| --- | --- | --- | --- | --- |
| 2-pick Standard 3.5x | +4.54% | +4.00% | +1.71% | |
| 3-pick Standard 6.5x | **+4.96%** | +4.32% | +1.20% | **-0.77%** |
| 3-pick Standard, legacy 6x | -3.12% | | | |
| 5-pick Standard 20x | **-6.55%** | -7.59% | -10.77% | -15.10% |
| 5-pick Flex 10x / 2.5x, losing leg's multiplier dropped | **-1.15%** | -2.02% | -4.86% | -9.33% |
| 5-pick Flex, all multipliers kept (sensitivity) | +1.77% | | | |
| Adjusted-only 3-pick Standard 6.5x | +4.89% | | | |
| Adjusted-only 5-pick Flex | -1.86% | | | |

The +4.96% 3-pick is Goodwin Reb+Ast higher 6.5 (M 1.05), Queen Pts+Ast higher 10.5 (M 1.05) and Murray Reb+Ast higher 9.5 (M 1.00). All three are FanDuel-only, and Bovada prices each of them lower. The best 5-pick Standard is -6.55%: the same three legs plus Protas SOG higher 1.5 (M 1.09) and Marco Rossi Points lower 0.5 (M 1.06).

The Flex sensitivity that keeps every multiplier reaches +1.77%, but only under the reading least favourable to the house, and only with the unconfirmed FanDuel-only legs. It is not evidence of edge.

## 7. Caveats

- One snapshot, one evening, 1,205 matched legs. This is a pricing audit, not an outcome backtest.
- The slip-level payout with adjusted legs is shown only in the app's slip builder. The multiplicative rule B_K x product(M_i) is the brief's rule. It is consistent with the payload for standard legs (fantasy decimal 1.87 compounding to 3.5x / 6.5x / 12x) but was not confirmed on a real slip with adjusted legs.
- Correlation adjustments on same-game slips are not public. The slips here use distinct games to avoid them.
- 588 higher-only lines have no opposite side, so they have no internal hold. Most of them also have no two-way sportsbook match.

## 8. What remains

- Read the actual slip multiplier for a 3-pick Standard entry containing adjusted legs in the app, without submitting, to confirm B_K x product(M_i).
- Repeat the snapshot closer to lock, when books are sharpest, to see whether the single-book disagreements persist.
- Underdog alternate ladders are not in the public endpoint, so they remain unaudited.

## 9. Spend and disk

$0 staked, $0 paid APIs, $0 BigQuery. data/spl165/ holds the compact snapshot, legs and results, under 1 MB.
