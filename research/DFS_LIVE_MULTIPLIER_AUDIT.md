# Live DFS NFL Correlation Rules and Multiplier Audit

Date: Sun Dec 27, 2026, snapshots taken 3:01-3:03 PM ET, before the 4:05 PM and 4:25 PM Week 17 games and before SNF.
Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Read-only public GETs. No logins, no sign-ups, no slips built or entered. `src/` untouched.
Script: `research/dfs_live_leg_spotcheck.py`. Raw snapshots and `leg_spotcheck.json` are in `data/spl96/` (gitignored, not committed).

## Verdict: CONDITIONAL on NFL correlation stacks, unchanged. NO-GO on independent-leg mispricing.

- **Same-player combos are legal on PrizePicks and Underdog, and banned on Sleeper.** The brief assumed most DFS apps ban them. That is wrong for the two apps that matter. PrizePicks "Stacks" (launched Sep 4, 2025) allow up to 3 different stats of the same player in one Power or Flex lineup, and the current Player Picks help page says a player cannot appear more than once "unless Stacks are available for that player". Underdog announced on Oct 1, 2025 that up to 3 picks from the same player are allowed, and today's public board marks `multiple_picks_allowed: true` on all 182 NFL and all 160 NBA appearances. Sleeper's Player Picks rules (Feb 13, 2026) say "You may not include multiple picks for the same player". So the 6-pick legal stack that carries the same-player WR yards + receptions pair can be built on PrizePicks and Underdog, but not on Sleeper.
- **The exact correlation-adjusted slip multipliers were not observable.** None of the three public boards returns a slip-level or correlation-adjusted multiplier. PrizePicks' public board has no payout field at all. Underdog and Sleeper publish a per-leg `payout_multiplier` only. Both PrizePicks and Underdog say the adjusted payout is shown on the slip before submission, which means seeing it requires the app's slip builder. We did not log in, so the comparison against 7.54x / 11.00x / 14.73x is still open.
- **What is documented is that the apps do discount these stacks.** Underdog's help center: "Mahomes over passing yards + Kelce over receiving ... decrease your multiplier". PrizePicks' payouts page (updated Dec 10, 2026): "Lineups with multiple athletes playing in the same game may have reduced payout rates" and payouts depend on "the specific combination". A public Oct 30, 2025 PrizePicks test quoted a 2-pick QB + same-team WR pair at **1.7x** against the 3x base (57% of base), and QB + RB receiving yards at 1.9x. An Aug 2025 write-up says PrizePicks prices correlation into Stacks and caps near-perfectly correlated same-player legs near the odds of the least likely leg. None of these is a quote for today's 5- or 6-pick Flex stacks.
- **Independent legs do not clear 54.25% on the markets that feed the stacks.** Across 141 standard NFL receiving-yards and passing-yards legs on the three apps, **0** had a Kalshi-implied best side at or above 54.25%. The best was 52.8%. PrizePicks standard legs overall: 9 of 205 clear (4.4%), median best side 51.3%.
- **Receptions are the exception on hit rate, and Underdog charges for it.** Underdog and Sleeper receptions legs clear 54.25% on 28 of 43 (65%), because receptions are a discrete, skewed stat and those apps post half-point lines off the median. But on Underdog the favoured side's leg multiplier is cut: 38 of the 42 Underdog legs that clear have a favoured-side multiplier below 1.0 (0.72x to 0.94x). Across all 225 matched Underdog legs, favoured-side multiplier times Kalshi probability has median 0.505, and only 1.8% exceed 0.5425. The higher hit rate is paid for in the multiplier, so it is not free edge.

Nothing here supports live entries. The correlation question stays CONDITIONAL only because the decisive number, the quoted multiplier on the actual stack, is still unseen.

## 1. Same-player legality

| App | Same player, two stats, one slip? | Evidence |
|---|---|---|
| PrizePicks | **Yes**, up to 3 different stats, NFL included, Power and Flex, still needs 2+ teams. Not in Colorado. | Playbook "Introducing Stacks: Pick One Player 3x in the Same Lineup" (Sep 4, 2025). Help center Player Picks: "You can not have the same player in your lineup more than once, unless Stacks are available for that player." Today's board lists both standard Receiving Yards and standard Receptions for 27 NFL players. |
| Underdog | **Yes**, up to 3 picks from the same player. | Underdog announcement, Oct 1, 2025. Live public board `/v1/over_under_lines`: `multiple_picks_allowed` true for 182/182 NFL and 160/160 NBA appearances (false only for international basketball and CS). 54 NFL players have both Receiving Yards and Receptions listed. |
| Sleeper | **No.** | Sleeper Player Picks Rules (Feb 13, 2026): "You may not include multiple picks for the same player". |

Sleeper is also a different product: pool contests with a guaranteed payout based on a VS Score, not the fixed Flex table used in the study. Treat Sleeper as out of scope for the stack test.

Consequence for the study: the strongest template, the 6-pick legal stack with the same-player pair (+83.7%, breakeven top rung 11.00x), is buildable on PrizePicks and Underdog. It is also the most obvious correlation on the board, so it is the one most likely to be discounted hardest.

## 2. Public boards and payout fields

| Source | Endpoint | Result |
|---|---|---|
| PrizePicks | `api.prizepicks.com/projections` | HTTP 403 captcha challenge. Not bypassed. |
| PrizePicks | `partner-api.prizepicks.com/projections` | HTTP 200, 25,300 projections, public, no auth. Fields include `line_score`, `odds_type` (standard/demon/goblin), `allowed_wager_types`, `adjusted_odds`, `probability_of_more` (filled only for demons/goblins). **No payout or multiplier field.** |
| Underdog | `api.underdogfantasy.com/beta/v5/over_under_lines` (also v3, v6) | HTTP 426 "upgrade_required". |
| Underdog | `api.underdogfantasy.com/v1/over_under_lines` | HTTP 200, 5,715 lines, public. Per-option `payout_multiplier` and `odds.fantasy.probability`. **Per leg only, no slip or correlation field.** |
| Sleeper | `api.sleeper.app/lines/available` | HTTP 200, 2,907 lines, public. Per-side `payout_multiplier` in decimal-odds form (for example 1.82 / 1.74). **Per leg only.** |

So the discounted slip multiplier can only be read inside the slip builder. Underdog says the shift "will be displayed when building your entry"; PrizePicks says the payout is disclosed on the details screen before submission. Neither publishes a discount table.

### Documented or published correlation discounts

| Source | What it says | Number |
|---|---|---|
| Underdog help, "Correlated Picks" (updated ~3 weeks before today) | Positive correlation lowers the multiplier, negative raises it; shown while building. | none |
| Underdog help, "Shifted Payouts" (Sep 9, 2026) | A combination can carry a percentage modifier (example: 20% reduction) that persists if a leg voids. | example only |
| PrizePicks help, "Payouts" (Dec 10, 2026) | Base Flex 5-pick 10x/2x/0.4x, 6-pick 25x/2x/0.4x. Same-game combinations "may have reduced payout rates". Demon/goblin lineups carry altered rates. | base only |
| Reddit r/PrizePicksPlays, Oct 30, 2025 (search excerpt; page itself returned 403) | 2-pick QB + same-team WR paid 1.7x vs 3x base; QB + RB receiving yards 1.9x. | 1.7x, 1.9x |
| Upside, "PrizePicks NFL Strategy" (Sep 6, 2026) | QB passing yards Over + his receiver's receiving yards Over "pays a lower multiplier than an uncorrelated pair". | none |
| Upside, MLB correlation map (Jul 29, 2026) | PrizePicks reprices correlated pairs except one eligible pair on a 6-man Power. MLB, not NFL. | none |
| patiencebets, Aug 16, 2025 | PrizePicks accounts for correlation in Stacks; near-perfectly correlated same-player legs capped near the least likely leg's odds. | qualitative |

Breakeven thresholds from the study, for reference: 5-pick legal stack top rung 7.54x (from 10x), or all rungs at 84.7%. 6-pick legal stack with same-player pair 11.00x (from 25x), or all rungs at 54.4%. 6-pick without the same-player pair 14.73x, or all rungs at 69.1%.

Rough scaling only, not a measurement: if the 2-pick 1.7x/3x ratio (0.567) carried over to every rung, the 5-pick top rung would be about 5.7x (below 7.54x) and the 6-pick top rung about 14.2x (above 11.00x, below 14.73x). A 2-pick ratio does not transfer cleanly to Flex rungs or to a stack with several correlated pairs, and the same-player pair is more correlated than QB+WR. This is a reason to expect heavy discounting, not evidence of the actual quote.

## 3. Independent-leg spot check vs Kalshi

Pregame only. NFL: TEN @ LV (4:05 PM), SF @ KC (4:25 PM), JAX @ DAL (8:20 PM), NYG @ DET (Mon). The six 1 PM games were in the 3rd quarter and were excluded, including from Kalshi. NBA: all 12 Dec 27 games scheduled.

Kalshi ladders (`KXNFLRECYDS`, `KXNFLREC`, `KXNFLPASSYDS`, `KXNBAPTS`) were read with at least 1.25 s between calls. Mid = (yes bid + yes ask) / 2, quotes with spread above 10c dropped. P(over) at the DFS line is interpolated in strike between bracketing Kalshi strikes; integer DFS lines are scored conditional on no push. A leg "clears" if its better allowed side is at least 54.25%.

Standard lines only (PrizePicks standard, Underdog balanced, Sleeper normal):

| App | Market | Matched legs | Best side >= 54.25% | Median best side | Max best side |
|---|---|---|---|---|---|
| PrizePicks | NFL receiving yards | 38 | 0 | 50.9% | 52.7% |
| PrizePicks | NFL receptions | 23 | 2 | 51.5% | 54.5% |
| PrizePicks | NFL passing yards | 8 | 0 | 51.3% | 52.8% |
| PrizePicks | NBA points | 136 | 7 | 51.5% | 60.1% |
| Underdog | NFL receiving yards | 39 | 0 | 50.9% | 52.5% |
| Underdog | NFL receptions | 43 | 28 | 56.5% | 64.0% |
| Underdog | NFL passing yards | 8 | 0 | 51.1% | 51.7% |
| Underdog | NBA points | 135 | 14 | 51.5% | 60.1% |
| Sleeper | NFL receiving yards | 40 | 0 | 50.8% | 52.3% |
| Sleeper | NFL receptions | 43 | 28 | 56.0% | 62.5% |
| Sleeper | NFL passing yards | 8 | 0 | 51.1% | 52.0% |

Totals: PrizePicks standard 9/205 clear, Underdog 42/225, Sleeper 28/91. NFL receiving yards plus passing yards across all apps: 0/141.

How to read the clears:
- **Receptions.** Underdog and Sleeper post receptions at half-points that often sit off 50/50 for a discrete stat, so one side is 55-64% by construction. Underdog lowers that side's leg multiplier: favoured multiplier below 1.0 on 38 of 42 clearing Underdog legs. Example: Tony Pollard receptions 3.5, Kalshi P(under) 64.0%, Underdog under multiplier 0.78x. Of the 42 clearing Underdog legs, only 4 still exceed 0.5425 after multiplying by the favoured-side leg multiplier. Sleeper prices each side as decimal odds (favoured receptions sides about 1.42-1.69), and the favoured decimal odds times Kalshi probability has median 0.903 across Sleeper legs, so the vig is in the price.
- **NBA points.** Kalshi NBA point ladders step by 5, so most DFS lines fall between strikes and the interpolated probability is rough. 18 of the 20 NBA clearing legs are interpolated, and most sit between 54.5% and 56%. Underdog's own quoted probability for Siakam and Kenrich Williams, both flagged as clearing, is 50%. Treat NBA clears as interpolation noise unless confirmed against a strike at the line.
- **PrizePicks goblins and demons** are not standard legs. Goblins are easier lines with reduced payout: 470 of 504 matched goblin legs have a Kalshi best side at or above 54.25% (median 67.5%), which is exactly what a discounted payout is for. They do not show mispricing.

Underdog's own per-leg probability tracks Kalshi: median absolute difference 1.5 points over 225 matched legs (Sleeper devigged: 0.9 points over 91). The apps are not posting stale or off-market standard lines on these stats.

Limits: Kalshi mid is a proxy for the sharp probability, and interpolation adds error, especially on 5-point NBA ladders. Matching is by player name; unmatched legs are mostly players Kalshi does not list or lines outside the quoted ladder. This is one snapshot, not a history.

## 4. Capital and cost

$0 live capital staked. $0 BigQuery. $0 paid APIs. Public unauthenticated GETs only: 2 PrizePicks, 4 Underdog (3 rejected with 426), 2 Sleeper, 5 Kalshi market pages, 2 ESPN scoreboards. No login, no slip built, no entry.

## 5. What remains

1. **Quoted stack multipliers (decisive).** In the PrizePicks and Underdog apps, build without submitting: (a) 5-pick legal stack, (b) 6-pick legal stack with WR yards + receptions, (c) 6-pick stack without the same-player pair, (d) the same stacks with the opposing QB leg. Record the displayed Flex multipliers and compare with 7.54x, 11.00x and 14.73x. This needs an account session in the app; it was out of scope for this read-only, no-login audit. No entry is needed.
2. If those quotes are below the thresholds, NFL correlation stacking is NO-GO and the DFS track closes.
3. Independent-leg mispricing has no support on today's standard receiving-yards, passing-yards or points lines. Receptions clears are offset by Underdog leg multipliers.

