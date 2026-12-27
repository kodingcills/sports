# In-Play Kalshi Sports Falsification: KXNBAGAME and KXNFLGAME (December 2026)

**Verdict: NO-GO.** Every prior sports test was pregame. This one covers live play, and it finds no net-of-fee edge in Kalshi in-play NBA or NFL moneylines. In-play prices are calibrated once both sides of each game are pooled. Price jumps neither reliably revert nor reliably continue, and every taker jump trade loses after the spread and fees. Passive in-play market making earns about +0.2¢ per contract if every quote fills. Once fills are restricted to strict cross-throughs, it loses about 0.9–1.3¢ per fill, and the 5-minute markouts after those fills are negative. ESPN's free public win probability, aligned causally by its wallclock timestamps, does not beat the Kalshi mid. It does lag Kalshi slightly in NFL: after an ESPN win-probability jump of 5¢ or more, Kalshi moves another +2.05¢ [+1.57, +2.52] in the same direction over the next minute. That lag is real but too small to trade. Following it as a taker and exiting one minute later loses -1.84¢ [-2.31, -1.37], and following it as a strict-fill maker loses -5.78¢ [-11.41, -0.25].

Code: research/inplay_sports_falsification.py. Cached inputs and results.json are under data/spl92/ (gitignored).

## Scope, sample, cost

| | KXNBAGAME | KXNFLGAME |
|---|---|---|
| Settled games (ET dates) | 163 (Dec 1–26, 2026) | 48 (Dec 3–26, 2026) |
| Markets (2 per game) | 326 | 96 |
| In-play volume, both markets, contracts | 1,288,215,823 | 1,238,884,389 |
| Total volume incl. pregame, contracts | 1,420,739,284 | 1,468,360,062 |
| In-play 1-min candles, home side, valid quotes | 20,684 | 7,966 |
| ESPN PBP games with wallclock + win probability | 163 / 163 | 48 / 48 |

- The sample is every settled December 2026 game that matched an ESPN game, not a hand-picked subset. Three December NFL games involving New Orleans (KXNFLGAME-26DEC06GBNO, -26DEC13NOCAR, -26DEC20NOTB) did not match ESPN in the ticker join and are excluded. That is 48 of 51 NFL games.
- One NFL game ended in a tie (KXNFLGAME-26DEC20BALPIT) and settled at $0.50. It is scored with y = 0.5.
- In-play means candle end ≥ ESPN scheduled start, candle end ≤ market close_time, and ESPN period ≥ 1. A valid quote has 0 < bid < ask < 1 and spread ≤ 10¢. Minutes where the book had collapsed to 0/1 at the end of the game are dropped.
- Capital and cost: $0 live capital, $0 BigQuery, $0 paid APIs. There were 93 Kalshi public REST calls, all HTTP 200, with 0 429s. Calls were paced across processes with fcntl.flock on data/.kalshi_rest_pace.lock and a ≥ 1.25 s global gap. ESPN calls are free.
- All confidence intervals are game-cluster bootstraps with 2,000 resamples (500 for calibration-slope intervals).

## Fees (verified from /series/{ticker})

| Series | fee_type | fee_multiplier | Taker fee | Maker fee |
|---|---|---|---|---|
| KXNBAGAME | quadratic_with_maker_fees | 1 | 0.07·p·(1−p) = 1.75¢ at 50¢ | 0.0175·p·(1−p) = 0.44¢ at 50¢ |
| KXNFLGAME | quadratic_with_maker_fees | 1 | 0.07·p·(1−p) = 1.75¢ at 50¢ | 0.0175·p·(1−p) = 0.44¢ at 50¢ |

**These are not 0¢-maker series.** Both game-winner series charge makers the quadratic maker fee. Every maker EV below is net of that fee, and every taker EV is net of the taker fee.

## Test A: in-play calibration and favorite-longshot bias

A home-side-only analysis is biased here. NBA home teams won only 47.2% of games in December while the pregame home mid averaged 52.9%, so home-side outcome−mid averages about −4.7¢ and the away side is the mirror image. Calibration is therefore measured on **both team markets of every game**, which cancels that imbalance. Errors are outcome − mid, in cents.

| Price bucket | KXNBAGAME | KXNFLGAME |
|---|---|---|
| 0–10¢ | −2.42 [−4.38, +0.52] | +3.24 [−4.83, +14.41] |
| 10–20¢ | +2.03 [−5.04, +9.78] | +7.56 [−7.78, +23.46] |
| 20–30¢ | +1.84 [−5.33, +9.52] | +4.67 [−10.07, +20.36] |
| 30–40¢ | +3.45 [−3.86, +10.56] | −1.03 [−12.18, +10.52] |
| 40–50¢ | +2.75 [−2.15, +7.47] | +6.02 [−3.44, +14.68] |
| 50–60¢ | −2.74 [−6.94, +2.08] | −5.99 [−14.50, +3.18] |
| 60–70¢ | −3.38 [−10.22, +3.52] | +0.88 [−10.30, +11.35] |
| 70–80¢ | −2.10 [−9.50, +5.36] | −4.58 [−20.67, +11.42] |
| 80–90¢ | −1.89 [−9.87, +5.49] | −7.51 [−23.76, +6.80] |
| 90–100¢ | +2.38 [−0.39, +4.39] | −3.27 [−14.96, +4.81] |

- Calibration slope: NBA 0.974 [0.759, 1.224], ECE 2.53¢. NFL 0.792 [0.491, 1.416], ECE 4.43¢. Both intervals include 1.
- Longshots (≤ 20¢), outcome − mid: NBA −0.07¢ [−4.54, +4.88], NFL +5.39¢ [−4.98, +18.03]. Favorites (≥ 80¢): NBA +0.11¢ [−4.79, +4.47], NFL −5.40¢ [−18.33, +5.06]. There is no favorite-longshot bias in NBA. NFL leans toward underpriced longshots and overpriced favorites, but every interval spans zero.
- Taker EV on longshots and favorites, buying or fading, is negative or spans zero in both series. Examples: NBA buy longshot −1.23¢ [−5.34, +3.87]; NFL buy longshot +4.25¢ [−6.05, +16.96]; NFL fade favorite +4.25¢ [−6.12, +16.63]. Buying YES at the ask on every in-play minute loses −1.75¢ in NBA and −1.70¢ in NFL, which is just the half-spread plus fee.
- By game state (both sides):

| State | KXNBAGAME | KXNFLGAME |
|---|---|---|
| Leader, favored | −0.27 [−4.75, +3.72] | −5.02 [−15.49, +4.25] |
| Leader, underdog | +9.10 [−3.61, +20.76] | −5.10 [−24.16, +15.21] |
| Trailer, favored | −9.05 [−20.56, +3.49] | +5.16 [−15.39, +24.98] |
| Trailer, underdog | +0.24 [−3.75, +4.66] | +5.01 [−4.38, +15.44] |

- Two minute-weighted period × state cells have intervals that exclude zero. NBA Q2 "leader, underdog" is +18.11¢ [+3.69, +31.11], and its mirror, Q2 "trailer, favored", is −18.24¢. NFL Q3 "trailer, favored" is +28.82¢ [+10.79, +38.35], and its mirror is −28.93¢. Both are artifacts of minute weighting. A game that stays in the state longer gets more weight, and with about 40 state cells tested, some will clear 95% by chance. Taking one entry per game at the first qualifying minute:
  - NBA Q2 leader-underdog: error +6.36¢ [−3.99, +17.07], taker buy +4.19¢ [−6.49, +14.52], 82 games.
  - NFL Q3 trailer-favored: error +7.23¢ [−16.43, +30.35], taker buy +4.89¢ [−19.80, +28.12], 13 games.
  - Neither survives.
- By period and by clutch (Q4/last 20 minutes before close) the pooled errors are ≈ 0 by construction, because both sides are included. The home-only breakdowns are in results.json under test_A and carry the home-outcome bias described above.

## Test B: scoring-run / price-jump overreaction vs momentum

Jumps are measured on the home-side mid over 1-minute and 3-minute windows, at |Δmid| ≥ 5¢, 8¢ and 12¢. Events within a game are de-duplicated with a 10-minute cooldown. "Continuation" is the signed move in the jump direction, so negative means mean-reversion. Taker trades cross the spread and pay the taker fee. Maker trades rest at the touch in the fade direction (after an up-jump, rest a YES ask) and fill only on a strict cross-through within the next 5 minutes, net of the maker fee.

| Series / window / threshold | Events | Cont. +5m | Cont. +10m | Cont. to settlement | Taker momentum → settle | Taker fade → settle | Taker fade, exit +5m | Maker fade, strict (fill %) |
|---|---|---|---|---|---|---|---|---|
| NBA 1m ≥5¢ | 1,154 | −0.16 [−0.89, +0.51] | −0.50 [−1.33, +0.28] | −0.34 [−2.46, +1.75] | −2.24 [−4.33, −0.04] | −1.57 [−3.67, +0.52] | −3.61 [−4.25, −2.90] | −1.06 [−3.36, +1.25] (83%) |
| NBA 1m ≥8¢ | 591 | +0.35 [−0.59, +1.23] | −1.00 [−2.39, +0.35] | **+3.22 [+0.23, +6.27]** | +1.28 [−1.68, +4.28] | −5.17 [−8.18, −2.19] | −4.38 [−5.33, −3.43] | −4.89 [−7.96, −1.79] (85%) |
| NBA 1m ≥12¢ | 216 | −0.32 [−2.36, +1.91] | −1.18 [−4.12, +1.88] | +2.20 [−3.07, +7.42] | +0.25 [−4.85, +5.67] | −4.16 [−9.57, +1.09] | −3.61 [−5.71, −1.53] | −3.73 [−9.28, +1.58] (92%) |
| NBA 3m ≥5¢ | 1,468 | −0.15 [−0.75, +0.42] | −0.37 [−1.11, +0.37] | +0.53 [−1.55, +2.52] | −1.32 [−3.29, +0.75] | −2.39 [−4.40, −0.44] | −3.56 [−4.13, −2.95] | −1.94 [−4.00, +0.10] (82%) |
| NBA 3m ≥8¢ | 1,034 | −0.61 [−1.31, +0.04] | **−1.50 [−2.40, −0.53]** | +0.34 [−1.94, +2.27] | −1.54 [−3.84, +0.61] | −2.24 [−4.36, −0.10] | −3.24 [−3.91, −2.59] | −2.21 [−4.61, +0.16] (81%) |
| NBA 3m ≥12¢ | 563 | −0.07 [−1.17, +0.98] | −0.18 [−1.60, +1.16] | +2.46 [−0.95, +6.00] | +0.54 [−2.89, +3.87] | −4.40 [−7.93, −0.72] | −3.76 [−4.88, −2.68] | −2.61 [−6.19, +0.91] (82%) |
| NFL 1m ≥5¢ | 342 | −0.05 [−1.13, +0.98] | +0.18 [−1.19, +1.62] | +0.61 [−4.27, +5.07] | −1.32 [−5.83, +3.23] | −2.54 [−6.87, +2.24] | −3.87 [−4.97, −2.69] | −1.64 [−6.08, +2.98] (78%) |
| NFL 1m ≥8¢ | 186 | −1.26 [−3.09, +0.50] | −1.70 [−4.36, +1.16] | +1.97 [−3.63, +7.83] | −0.02 [−5.36, +5.77] | −3.97 [−9.81, +1.39] | −3.12 [−4.66, −1.52] | −2.78 [−9.29, +3.28] (79%) |
| NFL 1m ≥12¢ | 82 | −2.39 [−5.51, +0.80] | −1.42 [−5.98, +3.60] | +7.07 [−3.67, +16.88] | +5.01 [−4.89, +14.95] | −9.16 [−19.24, +0.74] | −3.96 [−6.82, −1.13] | −12.09 [−21.83, −2.50] (77%) |
| NFL 3m ≥5¢ | 468 | −0.07 [−0.91, +0.80] | −0.44 [−1.67, +0.83] | −1.33 [−4.26, +1.76] | −3.23 [−6.17, −0.01] | −0.58 [−3.50, +2.41] | −3.89 [−4.79, −2.99] | −0.15 [−3.50, +3.33] (81%) |
| NFL 3m ≥8¢ | 301 | +0.21 [−1.22, +1.62] | +0.40 [−1.37, +2.16] | −1.51 [−5.34, +2.67] | −3.46 [−7.31, +0.96] | −0.45 [−4.51, +3.43] | −4.03 [−5.30, −2.67] | +0.13 [−4.25, +4.40] (75%) |
| NFL 3m ≥12¢ | 148 | +0.18 [−1.84, +2.15] | −0.80 [−4.14, +2.42] | −0.53 [−7.33, +7.15] | −2.52 [−9.19, +5.36] | −1.48 [−9.13, +5.12] | −4.39 [−6.46, −2.26] | −2.97 [−11.29, +4.64] (76%) |

- Short-horizon moves after a jump are small, within about ±1.5¢. The only significant short-horizon reversion is NBA 3-minute jumps ≥ 8¢ at +10 minutes: −1.50¢ [−2.40, −0.53]. That is smaller than the roughly 2.7¢ cost of a round-trip taker trade.
- To settlement, the only significant result goes the other way: NBA 1-minute jumps ≥ 8¢ continue +3.22¢ [+0.23, +6.27]. Following them as a taker still earns only +1.28¢ [−1.68, +4.28].
- Every taker fade that exits after 5 minutes loses 3–4.4¢, with intervals entirely below zero. Maker fades on strict fills are negative or span zero in all 12 cells.

## Test C: in-play passive market making and adverse selection

Quotes are posted at the touch on the home market every in-play minute: a YES bid at the bid, and a YES ask at the ask. They rest for the next W minutes. A touch fill means the opposite quote or a trade reached the resting price. A strict fill means it went through the resting price by at least 1¢. EV is per filled contract, held to settlement, net of the maker fee.

| Series / rest window | Median spread | Naive two-sided | Touch two-sided (fill %) | Strict two-sided (fill %) | Strict bid-side 5m markout | Strict ask-side 5m markout |
|---|---|---|---|---|---|---|
| NBA, 1 min | 1¢ | +0.20 [+0.19, +0.21] | +0.25 [−0.07, +0.57] (bid 91% / ask 98%) | **−0.85 [−1.36, −0.34]** (42% / 47%) | −1.49 [−1.88, −1.11] | −0.47 [−0.86, −0.08] |
| NBA, 5 min | 1¢ | +0.20 [+0.19, +0.21] | +0.05 [−0.07, +0.17] (96% / 99%) | **−1.26 [−1.64, −0.92]** (71% / 75%) | −1.45 [−1.76, −1.15] | −0.53 [−0.87, −0.19] |
| NFL, 1 min | 1¢ | +0.21 [+0.19, +0.24] | +0.23 [−0.10, +0.56] (96% / 99%) | −0.93 [−2.11, +0.15] (35% / 41%) | −1.23 [−2.04, −0.50] | −0.58 [−1.21, −0.00] |
| NFL, 5 min | 1¢ | +0.21 [+0.19, +0.24] | +0.18 [+0.04, +0.33] (98% / 100%) | **−0.98 [−1.63, −0.32]** (67% / 73%) | −1.04 [−1.52, −0.55] | −0.75 [−1.17, −0.31] |

- The half-spread is about 0.51¢. After the roughly 0.3–0.44¢ maker fee, the naive two-sided EV is only about +0.2¢ per contract.
- Touch fills look roughly break-even, but a touch fill assumes queue priority at the front of the book. Strict cross-throughs, which fill regardless of queue position, lose about 1¢ per fill. Their 5-minute markouts are negative on both sides, which is adverse selection from live scoring.
- By phase, NBA strict two-sided EV with a 5-minute rest is −1.19¢ [−1.76, −0.64] in the first half and −1.35¢ [−1.68, −1.03] in the second half.

## Test D: ESPN public win probability vs Kalshi in-play mid

ESPN game summaries carry a wallclock timestamp on every play (wallclockAvailable = true for all 211 games) and an ESPN win probability per play. For each Kalshi candle ending at time t, the ESPN state is the last play with wallclock ≤ t, so the alignment is strictly causal. ΔLL is log loss of ESPN WP minus log loss of the Kalshi mid, so negative means ESPN is better.

| | KXNBAGAME | KXNFLGAME |
|---|---|---|
| Log loss, Kalshi mid / ESPN WP | 0.5276 / 0.5382 | 0.5604 / 0.5598 |
| ΔLL ESPN − Kalshi | +0.0106 [−0.0052, +0.0278] | −0.0006 [−0.0341, +0.0300] |
| ΔLL ESPN lagged 60 s − Kalshi | +0.0152 [−0.0020, +0.0336] | +0.0028 [−0.0283, +0.0343] |
| Walk-forward blend ΔLL vs mid | +0.0076 [−0.0137, +0.0275] | +0.0391 [−0.0310, +0.1153] (22 games) |
| Blend coefficients (mid, WP) | 0.66, 0.14 | −0.12, 1.00 |
| ESPN-WP taker, edge ≥ 5¢ | −1.75¢ [−8.84, +5.14] | +2.92¢ [−12.48, +16.53] |
| ESPN-WP taker, edge ≥ 10¢ | +1.58¢ [−10.74, +12.63] | +8.28¢ [−15.78, +30.04] |
| Blend taker, edge ≥ 3¢ | +0.74¢ [−7.85, +9.68] | −5.62¢ [−20.96, +11.46] |

- ESPN WP is slightly worse than Kalshi in NBA and tied in NFL. Adding it to the Kalshi logit walk-forward does not improve log loss.
- The NFL blend is unstable. NFL games fall on a few dates, so the walk-forward starts late and covers only 22 games.
- Every ESPN-based taker rule has an interval spanning zero.

Lag, measured as the correlation between the ESPN WP change and the subsequent Kalshi mid change:

| Horizon | NBA: ESPN → future Kalshi | NBA: Kalshi → future ESPN | NFL: ESPN → future Kalshi | NFL: Kalshi → future ESPN |
|---|---|---|---|---|
| 1 min | +0.043 | −0.029 | **+0.158** | −0.024 |
| 3 min | −0.016 | −0.033 | +0.070 | +0.026 |

Trading the lag: after a one-minute ESPN WP move of at least the threshold, trade in the ESPN direction at the Kalshi quote at that minute's close. Events are de-duplicated with a 5-minute cooldown.

| Series / ESPN jump | Events | Kalshi mid follow, next 1m | Taker follow, exit +1m | Taker follow → settlement | Maker follow, strict (fill %) |
|---|---|---|---|---|---|
| NBA ≥ 5¢ | 1,929 | +0.34 [+0.13, +0.56] | −3.52 [−3.73, −3.30] | −2.15 [−3.75, −0.44] | −0.60 [−3.28, +2.15] (57%) |
| NBA ≥ 8¢ | 1,160 | +0.70 [+0.39, +1.03] | −3.25 [−3.56, −2.94] | +0.32 [−1.87, +2.56] | +0.55 [−2.97, +3.87] (59%) |
| NFL ≥ 5¢ | 468 | +2.05 [+1.57, +2.52] | −1.84 [−2.31, −1.37] | −4.46 [−9.31, +0.62] | −5.78 [−11.41, −0.25] (46%) |
| NFL ≥ 8¢ | 221 | +1.49 [+0.83, +2.19] | −2.45 [−3.21, −1.64] | −6.44 [−12.84, −0.36] | −8.11 [−13.48, −2.51] (51%) |
| NFL ≥ 12¢ | 91 | +2.73 [+0.53, +4.98] | −1.15 [−3.37, +1.15] | +2.30 [−6.87, +12.07] | +6.33 [−4.13, +19.12] (52%) |

Kalshi has already priced most of each ESPN move by the time the candle closes. The part left over is 0.3–2.7¢, which is less than the roughly 2.5–4¢ cost of a taker round trip. A resting maker order in the ESPN direction gets filled mainly when the price comes back against it.

## Caveats

- One-minute candles cannot show sub-minute reactions. A faster feed than ESPN's public wallclock, such as a courtside or stadium feed or a sportsbook live line, could capture the NFL lag sooner. That is untested, and it would need data we do not have for free at historical scale.
- Fill modelling uses candle highs and lows of trades and quotes. It does not model queue position, so touch-fill results are optimistic.
- Candle quotes are end-of-minute snapshots. A trade placed "at the close" assumes that quote was available.
- The NFL sample is 48 games, so its intervals are wide (often ±10–20¢ on state cells).

## Unanswered questions and remaining tests

- Whether a sub-second or low-latency live feed beats Kalshi in-play NFL by more than the roughly 2.5¢ taker cost. This needs recorded live data, not historical candles.
- Whether live Kalshi L2 queue position would make in-play touch-fill market making better than the strict-fill result. The recorded ws_recorder L2 tape covers KXHIGH weather, not sports.
- Other in-play sports series (NHL, college basketball/football, soccer) and in-play spreads/totals were not tested. Given the 1¢ spreads, maker fees, and adverse selection seen here, the prior is poor, but they are untested.
