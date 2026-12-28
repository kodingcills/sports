# NCAAB opponent-adjusted efficiency, fatigue and mid-major spreads/totals falsification

**Verdict: NO-GO** for the pre-specified model test (walk-forward opponent-adjusted efficiency + fatigue + 3PT-luck models vs closing spreads and totals, overall and in mid-major/low-major games). Two narrow pockets are **weakly conditional** and need a pre-registered forward test before anyone treats them as edge: (a) fading net 3PT luck in power-conference games, and (b) the spread residual-ridge model at |edge| >= 1 point, which shows positive closing-line value but did not work in 2019-21.

$0 offline falsification. No live orders, no paid APIs, no BigQuery. Script: `research/ncaab_midmajor_spreads_falsification.py`. Scratch data lives in `data/spl113/` (gitignored).

## 1. Data

| Source | What |
|---|---|
| sportsdataverse-data release `espn_mens_college_basketball_schedules` | ESPN D-I schedules 2017-18 .. 2026-27 (to Dec 23, 2026): scores, dates, neutral-site flag, team ids |
| release `espn_mens_college_basketball_game_team_splits` | possessions, 3PT makes/attempts per team-game |
| release `espn_mens_college_basketball_standings` | team -> conference per season (defines D-I membership and tier) |
| ESPN core API `.../events/{id}/competitions/{id}/odds` | every provider's spread/total per game (open/close fields where ESPN stores them) |

- Completed games: 55,900. D-I vs D-I: 51,097. Duplicate game ids: 0. One same-teams/same-date pair exists in the full schedule (non-D-I rows included); none inside the model sample.
- Closing line = median across real sportsbooks listed by ESPN (DraftKings, Caesars variants, Unibet, Westgate, MGM, ESPN BET, Betfair, PointsBet, SugarHouse, Titanbets, Wynn, CG Technology, ...). Model/projection providers (teamrankings, accuscore, numberfire) and "Live Odds" providers are excluded. Median books per game: 6 (2018-2020), 8-11 (2021-2024), 1 (2025-2027, ESPN BET or DraftKings only).
- **Sign convention check:** the ESPN `spread` field matched the `details` text (home perspective) in 284,745 / 284,745 provider rows. corr(margin, -close spread) = 0.637 overall (0.60-0.74 by season); mean(margin + close spread) = +0.06; home covered 49.4% of OOS games (pushes 0.8%). corr(total points, close total) = 0.493.
- **Data trap caught:** in 2022-23 the ESPN BET `close.pointSpread` field holds the spread juice (-125 etc.), not the line (5,577 rows), and `close.total` likewise. Values with |spread| > 60 or total outside [80, 220] are discarded and the line is taken from `details`/`spread`. Without this fix the 2022-23 consensus would have been corrupted.
- Splits points match schedule scores for 98.8% of team-games; possessions available for 96.3% of D-I games (games without possessions are skipped when fitting ratings).

Coverage of D-I vs D-I games with a closing spread:

| Season | D-I games | with spread | with total | median books |
|---|---|---|---|---|
| 2017-18 | 5,540 | 3,950 | 3,939 | 6 |
| 2018-19 | 5,603 | 5,464 | 5,462 | 6 |
| 2019-20 | 5,328 | 5,310 | 5,310 | 6 |
| 2020-21 | 3,944 | 3,844 | 3,844 | 8 |
| 2021-22 | 5,485 | 5,416 | 5,416 | 10 |
| 2022-23 | 5,721 | 5,715 | 5,715 | 11 |
| 2023-24 | 5,726 | 5,724 | 5,724 | 10 |
| 2024-25 | 5,764 | 5,763 | 5,762 | 1 |
| 2025-26 | 5,752 | 5,744 | 5,749 | 1 |
| 2026-27 (to Dec 23) | 2,234 | 2,233 | 2,233 | 1 |

Model sample (D-I vs D-I with closing spread): **49,163 games**; totals 49,142. Held-out OOS 2021-22 .. 2026-27: **30,595 spread games / 30,594 totals games**. OOS tier split: mid/low-major vs mid/low-major **21,424**, power vs power **5,297**, mixed power vs mid/low **3,874**. Power = ACC, Big 12, Big East, Big Ten, SEC, Pac-12 (while it existed), by that season's standings.

## 2. Features (strictly causal)

- **Opponent-adjusted efficiency:** ridge regression refit every day on games with date strictly before the target date in the same season: pts/100 poss = mu + O_off - D_def + hca * home. Prior-season final ratings (shrunk x0.7) enter as pseudo-observations (~10 games). Adjusted net = O + D; adjusted tempo fit the same way on possessions.
- Schedule/fatigue: rest days, back-to-back, games in previous 3 and 7 days, neutral site, home court, conference game.
- 3PT luck: season-to-date team 3P% and opponent 3P% allowed minus the league 3P% to date (strictly earlier dates).
- Tier flags: power / mid-low / mixed.

Leakage control: ratings and team histories only use earlier dates (same-day games excluded); walk-forward models train on prior seasons plus earlier weeks of the current season; hyperparameters are chosen on the last completed prior season.

## 3. Models

Weekly walk-forward Ridge (numpy) and LightGBM (`lgb.train`), for spreads and totals, each as:
- **pure fundamental**: predict margin (or total) from features only;
- **market-residual**: predict margin + close spread (or total - close total).
Totals also get a market-aware variant that adds the closing total as a feature (`mkt_`).

Bets settle at -110 and -105; pushes return stake. Edge thresholds 0, 1, 2, 3, 4 points. 95% CIs are date-clustered bootstrap with 2,000 resamples.

## 4. Results: accuracy vs the close (OOS)

RMSE difference = model - market (negative = model better).

| Slice | Market RMSE (margin) | Fundamental avg | Residual ridge | Residual avg | Raw adj-eff (no ML) |
|---|---|---|---|---|---|
| Overall | 11.192 | 12.080 (+0.888 [+0.795, +0.986]) | 11.183 (**-0.009** [-0.015, -0.003]) | 11.185 (-0.007 [-0.012, -0.002]) | 12.823 (+1.631) |
| Power vs power | 11.207 | 11.468 (+0.261 [+0.184, +0.342]) | 11.198 (-0.008 [-0.022, +0.003]) | 11.198 (-0.009 [-0.021, +0.003]) | 11.937 (+0.731) |
| Mid/low vs mid/low | 11.018 | 11.778 (+0.761 [+0.677, +0.849]) | 11.011 (-0.007 [-0.014, +0.000]) | 11.012 (-0.006 [-0.012, -0.000]) | 12.537 (+1.519) |
| Mixed | 12.092 | 14.333 (+2.240 [+1.935, +2.539]) | 12.073 (-0.020 [-0.044, +0.005]) | 12.081 (-0.011 [-0.031, +0.009]) | 15.317 (+3.225) |
| Neutral site | 11.326 | 12.068 (+0.742) | 11.319 (-0.007 [-0.026, +0.013]) | | |
| Early (Nov-Dec) | 11.565 | 13.221 (+1.656) | 11.553 (-0.012 [-0.023, -0.002]) | | |
| Conference play (Jan-Apr) | 10.909 | 11.165 (+0.256) | 10.903 (-0.006 [-0.012, +0.001]) | | |
| Mid/low, early | 11.295 | 12.813 (+1.518) | 11.286 (-0.009) | | |
| Mid/low, conference play | 10.846 | 11.104 (+0.258) | 10.841 (-0.005) | | |

Totals (RMSE of total points):

| Slice | Market RMSE | Fundamental avg | Residual ridge | Market-aware fundamental avg | Market-aware residual avg |
|---|---|---|---|---|---|
| Overall | 16.585 | 16.934 (+0.349 [+0.294, +0.414]) | 16.565 (-0.020 [-0.030, -0.011]) | 16.571 (-0.014 [-0.026, -0.002]) | 16.563 (-0.023 [-0.031, -0.014]) |
| Power | 16.443 | 16.709 (+0.266) | 16.429 (-0.014 [-0.035, +0.006]) | 16.431 (-0.012) | 16.423 (-0.020) |
| Mid/low | 16.681 | 16.988 (+0.307) | 16.658 (-0.024 [-0.034, -0.013]) | 16.664 (-0.017) | 16.657 (-0.024) |
| Mixed | 16.243 | 16.941 (+0.698) | 16.232 (-0.011) | | |

Read: pure efficiency models are clearly worse than the closing line everywhere, and worst in mixed and early-season games. Residual models beat closing RMSE by only ~0.01 (spreads) and ~0.02 (totals). For totals, part of that is a constant shift: mean(total points - close total) = +0.755 because the posted total tracks the median of a right-skewed distribution, and the residual totals models bet the over on 86-89% of games.

**The mid-major premise is not supported by accuracy:** the closing line is *more* accurate in mid/low vs mid/low games (market RMSE 11.02) than in power vs power games (11.21), and the fundamental model's gap to the market is larger in mid/low games (+0.76) than in power games (+0.26).

## 5. Results: betting (OOS, threshold 0 unless noted)

### Spreads

| Slice | Model | Bets | Win rate | ROI -110 [95% CI] | ROI -105 [95% CI] |
|---|---|---|---|---|---|
| Overall | fundamental avg | 30,595 | 50.9% | -2.8% [-3.9, -1.7] | -0.6% [-1.7, +0.5] |
| Overall | residual ridge | 30,595 | 51.1% | -2.5% [-3.6, -1.5] | -0.3% [-1.4, +0.7] |
| Overall | residual ridge, edge >= 1 | 2,066 | 54.1% | +3.3% [-0.5, +7.1] | +5.6% [+1.7, +9.3] |
| Overall | residual avg | 30,595 | 51.0% | -2.6% [-3.6, -1.6] | -0.4% [-1.5, +0.7] |
| Power | fundamental avg | 5,297 | 50.6% | -3.4% [-6.2, -0.6] | -1.2% [-4.1, +1.5] |
| Power | residual ridge | 5,297 | 51.7% | -1.4% [-4.1, +1.2] | +0.8% [-1.8, +3.5] |
| Power | residual ridge, edge >= 1 | 198 | 56.9% | +8.5% [-5.0, +22.1] | +10.9% [-2.9, +24.7] |
| Mid/low | fundamental avg | 21,424 | 50.9% | -2.8% [-4.1, -1.5] | -0.6% [-2.0, +0.6] |
| Mid/low | residual ridge | 21,424 | 50.8% | -2.9% [-4.1, -1.7] | -0.7% [-2.0, +0.5] |
| Mid/low | residual ridge, edge >= 1 | 1,253 | 54.4% | +3.9% [-1.1, +9.1] | +6.2% [+0.7, +11.2] |
| Mixed | fundamental avg | 3,874 | 51.3% | -2.0% [-4.9, +0.9] | +0.2% [-2.9, +3.3] |
| Mixed | residual ridge | 3,874 | 51.4% | -1.8% [-5.0, +1.3] | +0.4% [-2.6, +3.7] |
| Neutral | fundamental avg | 3,988 | 52.1% | -0.6% | +1.7% |
| Early Nov-Dec | residual ridge | 12,976 | 51.1% | -2.4% | -0.2% |
| Conference play | residual ridge | 17,619 | 51.0% | -2.6% | -0.4% |
| Mid/low neutral | fundamental avg | 2,289 | 52.5% | +0.3% | +2.5% |

Fundamental models at higher thresholds never clear zero at -110 (overall fundamental ridge edge >= 3: -0.4% [-2.0, +1.3]; edge >= 4: -0.2% [-2.1, +1.7]).

Season by season, ROI at -110, threshold 0:

| Model / slice | 2021-22 | 2022-23 | 2023-24 | 2024-25 | 2025-26 | 2026-27 |
|---|---|---|---|---|---|---|
| Spread fundamental avg, overall | -2.8% | -3.2% | -2.2% | -2.0% | -3.3% | -4.4% |
| Spread residual ridge, overall | -2.3% | -1.9% | -1.3% | -2.0% | -4.1% | -4.9% |
| Spread residual ridge, mid/low | -2.9% | -1.7% | -0.7% | -3.5% | -4.6% | -6.5% |
| Spread residual ridge, power | +2.0% | -1.3% | -4.9% | +0.8% | -2.1% | -5.7% |
| Spread residual ridge, edge >= 1, overall | +3.4% | +1.3% | +12.1% | +0.2% | +2.1% | -1.8% |
| Spread residual ridge, edge >= 1, mid/low | +2.5% | +4.0% | +13.4% | -1.4% | +4.2% | -1.1% |

The residual ridge |edge| >= 1 rule lost money in the pre-OOS seasons it could be scored on: 2019-20 and 2020-21 combined 620 bets, **-1.6%** at -110 (+0.6% at -105); mid/low +0.7%. So the OOS gain is not stable across periods.

### Totals

| Slice | Model | Bets | Win rate | ROI -110 [95% CI] | ROI -105 [95% CI] |
|---|---|---|---|---|---|
| Overall | fundamental avg | 30,594 | 50.3% | -4.0% [-5.1, -2.9] | -1.8% [-3.0, -0.7] |
| Overall | residual ridge | 30,594 | 50.9% | -2.9% [-4.0, -1.7] | -0.7% [-1.9, +0.6] |
| Overall | market-aware fundamental avg | 30,594 | 50.9% | -2.8% [-3.9, -1.7] | -0.6% [-1.7, +0.5] |
| Overall | market-aware fundamental avg, edge >= 2 | 1,807 | 53.0% | +1.2% [-2.9, +5.3] | +3.5% [-0.5, +7.9] |
| Power | fundamental avg | 5,297 | 50.1% | -4.3% [-7.1, -1.7] | -2.2% [-4.7, +0.6] |
| Power | residual ridge | 5,297 | 51.0% | -2.6% [-5.4, +0.1] | -0.4% [-3.4, +2.3] |
| Mid/low | fundamental avg | 21,424 | 50.4% | -3.8% [-5.2, -2.4] | -1.6% [-3.0, -0.3] |
| Mid/low | residual ridge | 21,424 | 50.8% | -2.9% [-4.2, -1.5] | -0.7% [-2.1, +0.7] |
| Mid/low | market-aware fundamental avg, edge >= 2 | 1,388 | 53.4% | +1.9% [-2.6, +6.4] | +4.2% [-0.7, +8.8] |

Totals residual ridge, threshold 0, by season (overall): -2.4%, +0.1%, -2.6%, -3.1%, -5.0%, -6.0%. Market-aware fundamental avg edge >= 2 by season: +1.9%, +7.6%, -2.5%, +1.7%, -14.7%, +13.9%. Nothing holds up.

## 6. Standalone sub-signals (OOS, -110)

| Signal | Bets | Win rate | ROI -110 [95% CI] | ROI -105 |
|---|---|---|---|---|
| Fade net 3PT luck, top 20% gap, **power vs power** | 911 | 56.6% | **+8.1% [+1.2, +14.8]** | +10.5% |
| Fade net 3PT luck, top 20%, overall | 4,482 | 53.7% | +2.5% [-0.6, +5.6] | +4.8% |
| Fade net 3PT luck, top 20%, mid/low | 3,290 | 52.8% | +0.8% [-2.7, +4.3] | +3.1% |
| Away team on B2B, home rested: bet home, mid/low | 441 | 56.8% | +8.3% [-0.5, +17.8] | +10.7% |
| Away team on B2B, home rested: bet home, overall | 634 | 54.9% | +4.7% [-3.5, +13.8] | +7.0% |
| Rest advantage >= 2 days: bet rested team | 7,715 | 49.0% | -6.5% [-8.5, -4.5] | -4.4% |
| Away team 2+ games in previous 3 days, home not: bet home | 173 | 42.4% | -18.9% [-31.1, -6.5] | -17.0% |
| Both teams B2B: bet under | 1,187 | 48.4% | -7.5% [-12.8, -2.2] | -5.4% |
| Both hot from 3, top 20%: bet under | 4,482 | 49.6% | -5.3% [-8.3, -2.7] | -3.2% |
| Both cold from 3, bottom 20%: bet over | 4,482 | 51.3% | -2.1% [-5.3, +0.9] | +0.1% |
| Always home | 30,595 | 49.8% | -5.0% | -2.8% |
| Always favorite / always underdog | 30,487 | 49.4% / 50.6% | -5.6% / -3.4% | -3.5% / -1.2% |
| Always under / always over | 30,594 | 49.6% / 50.4% | -5.3% / -3.8% | -3.1% / -1.6% |

**Power-conference 3PT luck fade, checked further:**
- Pre-OOS 2018-19 .. 2020-21: 451 bets, +5.1% at -110, CI [-4.1, +14.0]. Same sign, not significant.
- All seasons 2018-19 .. 2026-27: 1,362 bets, +7.4% [+2.1, +12.6].
- OOS by season: 2021-22 +16.0%, 2022-23 +10.2%, 2023-24 +5.3%, 2024-25 +0.5%, 2025-26 +12.5%, 2026-27 -7.8% (29 bets).
- OOS split: Nov-Dec 163 bets -4.0%; Jan-Apr 748 bets +10.7%.
- It is one of roughly 40 sub-signal/tier combinations, so a single CI above zero is expected by chance some of the time. It is also a power-conference effect, the opposite of the mid-major hypothesis.

## 7. Opening vs closing lines (opening lines stored only for 2023-24 onward; 19,464 OOS games)

- corr(open spread, close spread) = 0.979; mean absolute open-to-close move 1.14 points; 71% of games move.
- Following the move loses: move >= 0.5 gives -5.2% at -110; move >= 2.5 gives -6.6%. Fading the move: -3.8% and -2.4%.
- Power games, fade move >= 2.5: 344 bets, +5.7% [-4.5, +15.4]; fade move >= 3.5: 138 bets, +10.7% [-6.5, +25.9]. Mid/low fade move >= 2.5: 1,292 bets, -5.0% [-10.2, +0.0]. Not significant.
- Residual ridge spread edge >= 1 (2023-24 .. 2026-27, 1,143 bets): mean CLV vs the open **+0.53 points [+0.38, +0.70]**; settled at the close +4.0% [-1.3, +9.4]; settled at the open line +5.3% [0.0, +10.6] at -110. The fundamental spread model has negative CLV (-0.41 points at threshold 0).
- Caveat: ESPN "open" is the first stored line, not a guaranteed bettable opening price, and the residual model uses the closing line as an input, so this is not an opening-line strategy.

## 8. Verdict

**NO-GO** on the main hypothesis. Across 30,595 held-out games:
- Pure opponent-adjusted efficiency models are worse than the close by 0.26-2.24 RMSE points in every slice.
- Market-residual models tie or barely beat the close on RMSE (about 0.01 on spreads, 0.02 on totals) but lose at -110 in every tier at threshold 0 (spreads -1.4% to -2.9%, totals -2.6% to -2.9%).
- Mid/low-major closing lines are not softer than power-conference lines on accuracy, and mid/low betting results are no better than overall.

Weakly conditional, not actionable:
1. Power-conference net 3PT luck fade: OOS +8.1% [+1.2, +14.8], pre-OOS +5.1% (CI spans zero), one of ~40 sub-signal cuts, weak in Nov-Dec.
2. Spread residual ridge |edge| >= 1: OOS +3.3% [-0.5, +7.1] at -110, positive CLV, but -1.6% in 2019-21 and negative in 2026-27.

## 9. Unanswered questions and remaining tests

- Opening lines before 2023-24 are not stored by ESPN, so open-to-close tests cover only 2023-24 onward.
- 2024-25 onward the consensus is a single book (ESPN BET or DraftKings); multi-book line shopping and best-price execution were not tested.
- Single-book limits, stale mid-major lines early in the day, and first-half markets were not tested.
- Remaining tests: pre-register the power 3PT luck fade and the residual ridge |edge| >= 1 rule and score them on 2026-27 games after Dec 23, 2026 (forward, no refit); test whether the 3PT luck effect is shooting luck or opponent defense (split the net measure); NCAAB first-half spreads/totals if free data exists.

## 10. Cost

$0 live capital, $0 BigQuery, $0 paid APIs. Offline backtest only; no live P&L. Stake figures above are unit returns per bet (ROI), not dollars.
