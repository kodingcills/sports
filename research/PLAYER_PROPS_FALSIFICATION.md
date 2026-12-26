# 0¢-maker player props: market-structure audit and causal fair-value falsification

**Verdict: NO-GO.** Kalshi `KXNFLTD` anytime-TD props are liquid and tightly quoted (median spread 1¢), and the series charges no maker fee. But a strictly causal model built from free nflverse player stats, opponent TD rates and pregame Vegas lines does **not** beat the Kalshi pregame price. Every standalone public-data model has worse log loss than the Kalshi mid, with game-cluster CIs above zero. Blending the stats into the Kalshi logit makes log loss worse, not better. No taker or 0¢-maker trading rule built on these models has a PnL CI above zero, except one recalibration artifact confined to a single week (details below).

Script: `research/player_props_falsification.py` (offline, reads cached files in `data/player_props/`, which is not committed). Cost: $0 capital, $0 BigQuery, 43 Kalshi REST requests (42 succeeded, 1 got a 429 and was retried). Minimum gap between request starts was 1.80 s. No edits to `src/` or the daemons. No `KXHIGH` holdout data touched.

## Part A: microstructure and fees

| | KXNFLTD (Pro Football Touchdowns) | KXNBAPTS (NBA Player Points) |
|---|---|---|
| `fee_type` / `fee_multiplier` | `quadratic` / 1: taker pays `0.07·P·(1−P)`, maker pays 0 | `quadratic` / 1: same |
| Open markets (snapshot Dec 25, ~7:11 PM ET) | 634 across 14 events | 160 across 3 events |
| Contested (10–90¢) per event, median | 17.5 (range 3–23) | 40 (range 24–42) |
| Median spread, contested | 1¢ on 1+ (anytime); 2¢ on 2+ | 1¢ on most thresholds; 2¢ on 5+ |
| Share of contested with spread ≥ 5¢ | 1.9% (1+) | 0–4% (5+: 14%) |
| Median touch size, contested | 1+: bid 220 / ask 1,218 contracts; bid ≈ $51 at touch | bid 61–167 / ask 345–974 contracts; bid ≈ $27–54 |
| Median volume per open contract | 202 (27% have zero volume, mostly newly listed) | 1,219 |
| Settled sample | 5,000 markets, 106 events, Nov 5 – Dec 25; 2,315 anytime (1+) contracts; median settled volume 67,268 per anytime contract | 2,000 markets, 41 events, Dec 20 – Dec 25; median volume 4,908 |
| Settled results, anytime | no 1,809 / yes 408 / **scalar 98** (fair-price settlement) | no 1,209 / yes 718 / scalar 73 |

Orderbook samples:
- `KXNFLTD-26DEC27ARINO-NOTETIENNE3-1` (Etienne anytime TD): 0.47 / 0.49. Within 2¢ of touch: 1,013 contracts on the bid (≈ $462) and 31,287 on the ask.
- `KXNBAPTS-26DEC25OKCMIN-MINDDIVINCENZO0-15`: 0.07 / 0.15, an 8¢ spread. Within 2¢: 2,810 contracts on the bid and 357 on the ask.

Settlement rules:
- **KXNFLTD:** YES if the player scores at least N touchdowns. If the player is active but never appears in a live play, the market settles at the fair market price before game start.
- **KXNBAPTS:** YES if the player records N+ points. If the player is inactive or never takes the court, the market settles at a fair price. A postponement that starts within 48 h still counts; otherwise the market settles at a fair price.

These scalar settlements (98 of 2,315 anytime contracts, 4.2%) are the injury/inactive channel. They were excluded from binary scoring.

**Liquidity read:** the anytime-TD books are not untradable. Spreads are 1¢ and settled volume is large. The thin side is the bid: median ≈ $51 at the touch on contested anytime contracts, and ≈ $27 on most NBA points thresholds. Size beyond a few hundred dollars per contract is not realistic on the bid side. Related series: `KXNFLANYTD`, `KXNFLFIRSTTD` and `KXNFL2TD` are `quadratic_with_maker_fees`, so they are not 0¢-maker. `KXNFLRECYDS`, `KXNFLRSHYDS`, `KXNFLPASSYDS`, `KXNBAREB` and `KXNBAAST` are `quadratic`.

## Part B: causal falsification on settled KXNFLTD anytime TD

**Data**
- Settled 2026 `KXNFLTD` 1+ contracts, Nov 5 – Dec 25 (weeks 9–16). 106 of 106 events matched to nflverse games. 105 games had final scores; the one excluded game was still in progress.
- 2,132 anytime contracts after dropping D/ST.
- Hourly candles from the batch endpoint. The quote is the last candle that ended at or before T−30m (primary) or T−2h, measured from the nflverse kickoff. Quotes older than 3 h were dropped.
- Contested means a two-sided quote with mid between 10¢ and 90¢.
  - T−30m: 1,364 contested, of which 1,340 settled yes/no and 24 scalar.
  - T−2h: 1,351 contested, of which 1,329 yes/no and 22 scalar.
  - Median pregame spread on contested contracts: 1¢.
- nflverse `stats_player_week_2025/2026` and `games.csv` (spread and total lines, known pregame). A anytime-TD label built from rushing + receiving + special-teams TDs matched the Kalshi result on 1,845 of 1,845 matched player-games. Kalshi results were used as labels. The 2026 week-16 player stats were not published yet, which does not matter because labels come from Kalshi and features use only earlier weeks.

**Models** (ridge logistic, walk-forward by week; every feature uses only weeks before the game week, including 2025)
- `team`: zero player stats. Team implied points from the Vegas spread and total, opponent TD-scorers allowed, team TD-scorers.
- `stats_nv`: player stats model pretrained on nflverse skill-position player-games. Features: shrunk 2026 and 2025 TD rates, last-4 TD rate, carries and targets per game, position, implied points, opponent and team TD rates.
- `stats_listed`: the same features, trained only on earlier listed Kalshi anytime contracts.
- `recal`: market-only recalibration, `logit(y) = a + b·logit(mid)`, fit on earlier listed contracts.
- `blend`: `logit(mid)` offset plus the stats features. `blend_team`: `logit(mid)` offset plus team-only features.
- Evaluation covers weeks 11–16, after two weeks of listed history for the listed-trained models.

### T−30m: 1,035 contested binary contracts, 76 games, weeks 11–16 (YES rate 26.3%, mean mid 25.3%)

Kalshi mid log loss 0.5326, Brier 0.1755. ΔLL is relative to the mid; positive means worse than the market. CIs are 95% game-cluster bootstrap.

| Model | ΔLL vs mid [95% CI] | ΔBrier | ΔLL vs recal |
|---|---|---|---|
| team (no player stats) | +0.0642 [+0.0397, +0.0881] | +0.0244 | |
| stats_nv | +0.0110 [+0.0013, +0.0203] | +0.0038 | |
| stats_listed | +0.0148 [+0.0036, +0.0264] | +0.0054 | |
| recal (market only) | +0.0017 [−0.0019, +0.0053] | +0.0004 | |
| blend (mid + stats) | +0.0063 [−0.0011, +0.0137] | +0.0025 | +0.0046 [−0.0022, +0.0120] |
| blend_team (mid + team) | +0.0021 [−0.0035, +0.0073] | +0.0007 | +0.0004 [−0.0038, +0.0049] |

The stats model does carry information: it beats the team-only model by −0.0532 [−0.0757, −0.0310]. But the Kalshi price already contains that information and more. Adding stats to the market logit makes it worse.

**Trading PnL, ¢ per contract** (game-cluster bootstrap 95% CI). Taker buys YES at the ask or NO at 1 − bid and pays `0.07·q·(1−q)`. The maker column is an upper bound: 0 fee, filled at your own quote (buy YES at bid, sell YES at ask), assuming every order fills and ignoring queue position and adverse selection.

| Model | taker ≥2¢ edge | taker ≥5¢ | maker UB ≥2¢ | maker UB ≥5¢ |
|---|---|---|---|---|
| team | +0.35 [−2.84, +3.57] (723) | −0.82 [−5.07, +3.14] (517) | +1.88 [−1.12, +4.87] | +2.53 [−1.01, +5.84] |
| stats_nv | −0.27 [−3.78, +2.88] (523) | +1.58 [−2.88, +6.18] (253) | +1.64 [−1.34, +4.49] | +2.53 [−1.46, +6.50] |
| stats_listed | +1.37 [−2.05, +4.73] (639) | +1.04 [−3.07, +4.90] (367) | +1.64 [−1.07, +4.15] | +3.42 [−0.25, +6.83] |
| recal | **+10.49 [+4.32, +17.08] (51)** | no trades | +0.46 [−2.81, +3.59] | no trades |
| blend | −2.32 [−5.62, +1.16] (460) | −1.61 [−7.89, +4.23] (170) | +0.54 [−2.16, +3.20] | +0.68 [−2.95, +4.38] |
| blend_team | +0.07 [−4.26, +4.10] (316) | +5.09 [−3.54, +13.75] (67) | +0.88 [−2.16, +3.95] | +4.10 [−1.60, +9.57] |

Blind baselines: taker buy YES on every row −0.78¢, taker buy NO −2.63¢. Maker upper bound buy YES at bid +1.46¢, sell YES at ask −0.43¢.

**The one positive CI is not an edge.** The recalibration taker ≥2¢ result (+10.49¢, 51 trades) is entirely week 11: all 51 trades are NO bets in week 11, with mid 18.5–26.5¢. In week 11 the recalibration was fit on only weeks 9–10 and had not yet settled toward the identity. From week 12 on it produced no ≥2¢ trades. Calibration by mid bucket is not monotone either: 10–20¢ contracts scored slightly *more* often than the mid, and 20–30¢ slightly less. Treat it as a small-sample artifact.

### T−2h robustness: 1,027 contracts, 76 games

The picture is the same:
- team +0.0652 [+0.0418, +0.0898]
- stats_nv +0.0113 [+0.0019, +0.0200]
- stats_listed +0.0151 [+0.0034, +0.0263]
- recal +0.0014 [−0.0021, +0.0051]
- blend +0.0062 [−0.0009, +0.0135]; blend vs recal +0.0048 [−0.0022, +0.0119]
- blend_team +0.0020 [−0.0033, +0.0074]

Taker ≥2¢:
- blend −2.12 [−5.37, +1.05]
- stats_nv +0.51 [−2.54, +3.64]
- stats_listed +1.30 [−2.00, +4.57]
- recal +10.15 [+3.86, +15.46], again all 60 trades in week 11

## Caveats

- The maker numbers are upper bounds. Real resting fills depend on queue position, and fills cluster when news moves against the resting order: inactives, late scratches, and the scalar fair-price settlements.
- Pregame anytime prices mostly sit at 10–30¢, where the taker fee is ≈ 0.7–1.5¢ plus a 0.5¢ half-spread.
- Six evaluation weeks, one season.
- `KXNBAPTS` was audited for microstructure only. It was not scored, because NFL anytime TD had the cleaner settled volume and free stats.

## What remains open

- `KXNBAPTS` fair value against free NBA box scores.
- Yardage props (`KXNFLRECYDS`/`RSHYDS`/`PASSYDS`), where the earlier scout saw wider spreads.
- Kalshi props vs sportsbook prop lines. This needs a free historical prop-line archive, which we do not have.
- A forward log of prop books around inactive announcements, to measure the news-latency angle directly.
